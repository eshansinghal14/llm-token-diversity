
import copy
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

import utils as utils
from utils import extract_final_answer, format_prompt, load_model, parse_answer


class Gsm8kTrainDataset(Dataset):
    def __init__(
        self,
        tokenizer,
        max_length: int,
        max_examples: Optional[int] = None,
        add_eos: bool = True,
    ) -> None:
        try:
            from datasets import load_dataset
        except Exception as e:
            raise ImportError(
                "GSM8K training requires the 'datasets' package (pip install datasets)."
            ) from e

        ds = load_dataset("gsm8k", "main", split="train")
        if max_examples is not None:
            ds = ds.select(range(min(max_examples, len(ds))))
        self.ds = ds
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.add_eos = add_eos

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ex = self.ds[idx]
        prompt = format_prompt(ex)["prompt"]
        raw_answer = ex["answer"]
        final_num = parse_answer(raw_answer, r"####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)")
        if final_num is None:
            response = raw_answer
        else:
            rationale = raw_answer.split("####")[0].rstrip()
            response = f"{rationale}\n\\boxed{{{final_num}}}\n"

        if self.add_eos and not response.endswith(self.tokenizer.eos_token):
            response = response + self.tokenizer.eos_token

        prompt_ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        resp_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]

        input_ids = (prompt_ids + resp_ids)[: self.max_length]
        prompt_len = min(len(prompt_ids), self.max_length)

        labels = input_ids.copy()
        for i in range(prompt_len):
            labels[i] = -100

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "prompt_len": prompt_len,
        }


def get_entropies_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=-1)
    ent = -(probs * torch.log(probs.clamp_min(1e-12))).sum(dim=-1)
    return ent


def calculate_embedding_cossim_from_hidden(
    hidden_states: List[torch.Tensor],
    logits: torch.Tensor,
    prompt_len: int,
    attention_mask: torch.Tensor,
    max_tokens: Optional[int] = None,
) -> torch.Tensor:
    num_layers = len(hidden_states) - 1
    if num_layers <= 0:
        raise ValueError("hidden_states must include at least one layer")

    start = num_layers // 3
    end = (2 * num_layers) // 3
    layer_indices = range(start, end + 1)

    token_slice_start = max(prompt_len, 0)
    token_slice_end = attention_mask.shape[0]
    if max_tokens is not None:
        token_slice_end = min(token_slice_end, token_slice_start + max_tokens)

    if token_slice_end - token_slice_start <= 1:
        return logits.new_tensor(0.0)

    middle_layers = [hidden_states[i][token_slice_start:token_slice_end, :] for i in layer_indices]
    syntactic_embeddings = torch.stack(middle_layers, dim=0).mean(dim=0)

    emb = F.normalize(syntactic_embeddings, p=2, dim=-1)
    cos_sim = emb @ emb.T

    token_logits = logits[token_slice_start:token_slice_end, :]
    entropies = get_entropies_from_logits(token_logits)
    entropy_weights = entropies[:, None] * entropies[None, :]

    seq_len = emb.shape[0]
    positions = torch.arange(seq_len, device=emb.device)
    distance = torch.abs(positions[:, None] - positions[None, :])
    distance_weights = torch.exp(-distance.to(dtype=emb.dtype))

    total_weights = entropy_weights * distance_weights
    weighted_cos_sim = (1.0 - cos_sim) * total_weights

    mask = torch.triu(torch.ones_like(weighted_cos_sim, dtype=torch.bool), diagonal=1)
    denom = total_weights[mask].sum().clamp_min(1e-8)
    return weighted_cos_sim[mask].sum() / denom


def distillation_kl(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    valid = labels != -100
    if valid.sum().item() == 0:
        return student_logits.new_tensor(0.0)

    s = student_logits[valid] / temperature
    t = teacher_logits[valid] / temperature

    log_p = F.log_softmax(s, dim=-1)
    q = F.softmax(t, dim=-1)
    kl = F.kl_div(log_p, q, reduction="batchmean")
    return kl * (temperature**2)


def _load_gsm8k_test_dataset(max_examples: Optional[int] = None):
    try:
        from datasets import load_dataset
    except Exception as e:
        raise ImportError(
            "GSM8K evaluation requires the 'datasets' package (pip install datasets)."
        ) from e

    ds = load_dataset("gsm8k", "main", split="test")
    ds = ds.map(format_prompt)
    if max_examples is not None:
        ds = ds.select(range(min(max_examples, len(ds))))
    return ds


def train(
    model_name: str = "Qwen/Qwen2-0.5B-Instruct",
    max_length: int = 1024,
    batch_size: int = 1,
    epochs: int = 1,
    lr: float = 2e-5,
    seed: int = 0,
    kl_weight: float = 1.0,
    distill_temp: float = 1.0,
    cossim_weight: float = 0.0,
    cossim_max_tokens: int = 128,
    eval_every: int = 1,
    gsm8k_eval_max_examples: int = 32,
    gsm8k_train_max_examples: Optional[int] = None,
    gsm8k_eval_batch_size: int = 1,
) -> None:
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, tokenizer = load_model(model_name)
    model.train()

    orig_model = copy.deepcopy(model)
    orig_model.eval()
    for p in orig_model.parameters():
        p.requires_grad_(False)

    ds = Gsm8kTrainDataset(
        tokenizer=tokenizer,
        max_length=max_length,
        max_examples=gsm8k_train_max_examples,
        add_eos=True,
    )

    def collate(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        input_ids = [f["input_ids"] for f in features]
        labels = [f["labels"] for f in features]
        prompt_lens = torch.tensor([f["prompt_len"] for f in features], dtype=torch.long)

        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids,
            batch_first=True,
            padding_value=tokenizer.pad_token_id,
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels,
            batch_first=True,
            padding_value=-100,
        )
        attention_mask = (input_ids != tokenizer.pad_token_id).long()
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "prompt_lens": prompt_lens,
        }
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    global_step = 0
    model.to(device)
    orig_model.to(device)

    gsm8k_loaded = False

    for epoch in range(epochs):
        for batch in dl:
            optimizer.zero_grad(set_to_none=True)

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            prompt_lens = batch["prompt_lens"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
            )
            logits = outputs.logits

            with torch.no_grad():
                t_out = orig_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                )
                teacher_logits = t_out.logits

            kl = distillation_kl(logits, teacher_logits, labels, temperature=distill_temp)

            emb_losses: List[torch.Tensor] = []
            hs = outputs.hidden_states
            for b in range(input_ids.shape[0]):
                seq_len = int(attention_mask[b].sum().item())
                if seq_len <= 1:
                    continue
                prompt_len = int(prompt_lens[b].item())
                emb_loss = calculate_embedding_cossim_from_hidden(
                    hidden_states=[h[b, :seq_len, :] for h in hs],
                    logits=logits[b, :seq_len, :],
                    prompt_len=prompt_len,
                    attention_mask=attention_mask[b, :seq_len],
                    max_tokens=cossim_max_tokens,
                )
                emb_losses.append(emb_loss)

            if emb_losses:
                emb = torch.stack(emb_losses).mean()
            else:
                emb = kl.new_tensor(0.0)

            loss = kl_weight * kl + cossim_weight * emb
            loss.backward()
            optimizer.step()
            global_step += 1

            if eval_every > 0 and (global_step % eval_every == 0):
                try:
                    if not gsm8k_loaded:
                        utils.test_dataset = _load_gsm8k_test_dataset(max_examples=gsm8k_eval_max_examples)
                        gsm8k_loaded = True

                    results = utils.test_gsm8k(
                        model=model,
                        tokenizer=tokenizer,
                        filename=None,
                        batch_size=gsm8k_eval_batch_size,
                    )
                    if results:
                        acc = sum(extract_final_answer(r["response"], r["answer"]) for r in results) / len(results)
                    else:
                        acc = 0.0
                    print(f"gsm8k_acc={acc:.4f} (step={global_step})")
                except Exception as e:
                    print(f"gsm8k_eval_failed (step={global_step}): {e}")

            print(f"step={global_step} loss={loss.item():.4f} kl={kl.item():.4f} cossim={emb.item():.4f}")

if __name__ == "__main__":
    train()

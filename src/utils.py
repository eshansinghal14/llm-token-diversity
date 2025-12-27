import random
import json
import re
import torch
import boto3
import io

from constants import HF_TOKEN

logged_in = False


def load_model(model_name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from huggingface_hub import login

    global logged_in
    if not logged_in:
        login(HF_TOKEN)
        logged_in = True

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else None,
    ).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'
    return model, tokenizer


def test_gsm8k(model, tokenizer, filename=None, batch_size=1):
  results = []
  for i in range(0, len(test_dataset) - batch_size, batch_size):
    print(f'processing {i}/{len(test_dataset)}')
    prompts = test_dataset['prompt'][i: i + batch_size]
    input_ids = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    outputs = model.generate(**input_ids, max_length=512, pad_token_id=tokenizer.pad_token_id, output_scores=True, output_hidden_states=True,
                             return_dict_in_generate=True)
    responses = tokenizer.batch_decode(outputs.sequences, skip_special_tokens=True)

    for k, resp in enumerate(responses):
      # resp_ids = outputs.sequences[k][len(input_ids['input_ids'][k]):]
      # tokens = [tokenizer.decode([token_id]) for token_id in resp_ids]
      # batch_scores = torch.stack([s[k] for s in outputs.scores])
      # visualize_entropies(tokens, batch_scores)

      results.append({'response': resp, 'answer': test_dataset['answer'][i + k]})
  if filename is not None:
    with open(filename, 'w') as f:
      json.dump(results, f, indent=4)
  return results


def parse_answer(completion, search_str, nums=False):
  ans_matches = list(re.finditer(search_str, completion, re.IGNORECASE))
  if not ans_matches:
    return None
  last_match = ans_matches[-1]
  if nums:
    pred_ans = float(last_match.group().replace(',', ''))
  else:
    pred_ans = float(last_match.group(1).replace(',', ''))
  if pred_ans.is_integer():
    pred_ans = int(pred_ans)
  return pred_ans


def format_prompt(example):
  prompt = f"""Question: {example['question']}

Solve this step-by-step.
IMPORTANT: Provide you final answer in this exact format:
\\boxed{{YOUR ANSWER}}

Solution:"""
  return {
      "prompt": prompt,
      "answer": parse_answer(example['answer'], r'####\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)',)
  }

def extract_final_answer(completion, true_ans):
  pred_ans = parse_answer(completion, r'\\boxed\{(-?\d+(?:,\d{3})*(?:\.\d+)?)\}')
  if pred_ans is None:
    last_num = parse_answer(completion, r'-?\d+(?:,\d{3})*(?:\.\d+)?', True)
    if last_num is None:
      return 0.0
    if last_num == true_ans:
      return 1.0
    return 0.0
  if pred_ans == true_ans:
    return 1.0
  return 0.0
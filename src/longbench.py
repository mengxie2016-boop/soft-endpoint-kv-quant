"""LongBench prompts and official scoring for LCC, TriviaQA and HotpotQA.

Prompt templates and metrics follow the official LongBench evaluation code.
LCC uses the raw prompt; TriviaQA and HotpotQA use the Qwen2.5-Instruct chat template
with a concise-answer system instruction.
"""
from __future__ import annotations

import json
import os
import re
import string
import urllib.request
import zipfile
from collections import Counter

LONGBENCH_ZIP_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"

DATASET2PROMPT = {
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "triviaqa": "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
    "lcc": "Please complete the code given below. \n{context}Next line of code:\n",
}
DATASET2MAXGEN = {"hotpotqa": 32, "triviaqa": 32, "lcc": 64}
TASK_METRIC_NAME = {"hotpotqa": "QA F1", "triviaqa": "QA F1", "lcc": "Code Sim"}
CHAT_TASKS = {"triviaqa", "hotpotqa"}
CHAT_SYSTEM = "Answer the question concisely with only the short answer."
FIRST_LINE_TASKS = {"triviaqa"}


def ensure_longbench(data_dir: str) -> str:
    root = os.path.join(data_dir, "data")
    if os.path.isdir(root) and os.path.exists(os.path.join(root, "lcc.jsonl")):
        return root
    os.makedirs(data_dir, exist_ok=True)
    zp = os.path.join(data_dir, "data.zip")
    if not os.path.exists(zp):
        urllib.request.urlretrieve(LONGBENCH_ZIP_URL, zp)
    with zipfile.ZipFile(zp) as z:
        z.extractall(data_dir)
    return root


def load_task(root: str, task: str):
    with open(os.path.join(root, f"{task}.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def normalize_answer(s):
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    return " ".join(s.split())


def f1_score(prediction, ground_truth):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    p = num_same / len(prediction)
    r = num_same / len(ground_truth)
    return 2 * p * r / (p + r)


def qa_f1_score(prediction, ground_truth):
    return f1_score(normalize_answer(prediction).split(), normalize_answer(ground_truth).split())


def _levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def fuzz_ratio(a, b):
    """Equivalent of fuzzywuzzy.fuzz.ratio: round(100 * (len(a)+len(b) - lev) / (len(a)+len(b)))."""
    if len(a) + len(b) == 0:
        return 100
    return int(round(100.0 * (len(a) + len(b) - _levenshtein(a, b)) / (len(a) + len(b))))


def lcc_pred_line(prediction):
    for line in prediction.lstrip("\n").split("\n"):
        if ("`" not in line) and ("#" not in line) and ("//" not in line):
            return line
    return ""


def code_sim_score(prediction, ground_truth):
    return fuzz_ratio(lcc_pred_line(prediction), ground_truth) / 100


TASK_METRIC = {"hotpotqa": qa_f1_score, "triviaqa": qa_f1_score, "lcc": code_sim_score}


def score_example(task, prediction, answers) -> float:
    if task in FIRST_LINE_TASKS:
        prediction = prediction.lstrip("\n").split("\n")[0]
    return float(max(TASK_METRIC[task](prediction, gt) for gt in answers))


def first_line_qa_score(prediction, answers) -> float:
    p = prediction.lstrip("\n").split("\n")[0]
    return float(max(qa_f1_score(p, gt) for gt in answers))


def build_prompt_ids(tok, task, ex, max_input_len):
    """Official raw prompt with middle truncation."""
    prompt = DATASET2PROMPT[task].format(**ex)
    ids = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]
    raw_len = int(ids.numel())
    truncated = False
    if raw_len > max_input_len:
        half = int(max_input_len / 2)
        prompt = tok.decode(ids[:half], skip_special_tokens=True) + tok.decode(ids[-half:], skip_special_tokens=True)
        ids = tok(prompt, truncation=False, return_tensors="pt").input_ids[0]
        truncated = True
    return ids, raw_len, truncated


def build_prompt_ids_chat(tok, task, ex, max_input_len):
    """LCC: raw prompt.  QA: official prompt inside the Instruct chat template."""
    if task not in CHAT_TASKS:
        return build_prompt_ids(tok, task, ex, max_input_len)
    prompt = DATASET2PROMPT[task].format(**ex)

    def render(p):
        msgs = [{"role": "system", "content": CHAT_SYSTEM}, {"role": "user", "content": p}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(text, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]

    ids = render(prompt)
    raw_len = int(ids.numel())
    truncated = False
    if raw_len > max_input_len:
        p_ids = tok(prompt, truncation=False, return_tensors="pt", add_special_tokens=False).input_ids[0]
        budget = max_input_len - (raw_len - int(p_ids.numel()))
        half = int(budget / 2)
        prompt = tok.decode(p_ids[:half], skip_special_tokens=True) + tok.decode(p_ids[-half:], skip_special_tokens=True)
        ids = render(prompt)
        truncated = True
    return ids, raw_len, truncated

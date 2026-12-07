import collections
import os
import string

import numpy as np
from tqdm import tqdm

from original_seal.utils.prompt import SQUAD_GRADE_TEMPLATE_QWEN_INSTRUCT
from utils.utils import append_record, load_jsonl


def normalize(text):
    text = text.lower()
    text = "".join(ch for ch in text if ch not in string.punctuation)
    words = [w for w in text.split() if w not in ("a", "an", "the")]
    return " ".join(words)

def f1(pred, gold):
    pred_words = normalize(pred).split()
    gold_words = normalize(gold).split()
    shared_words = collections.Counter(pred_words) & collections.Counter(gold_words)
    n_shared = sum(shared_words.values())
    if n_shared == 0:
        return 0.0
    P = n_shared / len(pred_words)
    R = n_shared / len(gold_words)
    return 2 * P * R / (P + R)


def contains(pred, gold):
    return normalize(gold) in normalize(pred)


def grade_f1(record):
    return f1(record["answer"], record["gt_answer"])

def grade_contains(record):
    return int(contains(record["answer"], record["gt_answer"]))



def grade_judge(judge_tok, judge_model, record):
    prompt = SQUAD_GRADE_TEMPLATE_QWEN_INSTRUCT.format(
        question="Topic: "+record["title"]+"\n"+record["question"],
        gold=record["gt_answer"],
        pred=record["answer"],
    )
    prompt_tokens = judge_tok(prompt, return_tensors="pt")["input_ids"].to(judge_model.device)
    pred_tokens = judge_model.generate(prompt_tokens, do_sample=False, max_new_tokens=5)
    ans_tokens = pred_tokens[:, prompt_tokens.shape[-1]:]
    raw_output = judge_tok.decode(ans_tokens[0], skip_special_tokens=True)
    clean_output = raw_output.strip().lower()
    yes_out = clean_output.startswith("yes")
    if not clean_output.startswith("no") and not yes_out:
        print(raw_output)
    return yes_out


def knowledge_eval(tok, model, judge_tok, judge_model, record, grader, max_new_tokens=64):
    answers = generate_qa(tok, model, record, max_new_tokens)
    grades = []
    for ans in answers:
        if grader=="f1":
            grade = grade_f1(ans)
        elif grader=="contains":
            grade = grade_contains(ans)
        elif grader=="judge":
            grade = grade_judge(judge_tok, judge_model, ans)
        else:
            raise ValueError(f"grader error {grader}")
        grades += [grade]
        ans["grade"] = grade

    return np.array(grades).mean(), answers


def generate_qa(tok, model, record, max_new_tokens):
    title = record["title"]
    answers = []
    for quest in record["questions"]:
        question = quest["question"]
        prompt = f"Let's answer a question directly and concisely.\nQuestion: Topic: {title}\n{question}\nAnswer:\n"
        prompt_tokens = tok.encode(prompt, return_tensors="pt").to(model.device)
        full_tokens = model.generate(prompt_tokens, do_sample=False, max_new_tokens=max_new_tokens)
        ans_tokens = full_tokens[:, prompt_tokens.shape[-1]:]
        raw_output = tok.decode(ans_tokens[0])
        answer = tok.decode(ans_tokens[0], skip_special_tokens=True)
        clean_ans = answer.strip().split("\n")[0].strip()
        answers.append({
            "id": record["id"],
            "title": title,
            "question": question,
            "gt_answer": quest["answer"],
            "raw_output": raw_output,
            "answer": clean_ans,
        })
    return answers


def passage_accuracy(records, key):
    # mean over questions, then over passages
    by_passage = collections.defaultdict(list)
    for r in records:
        by_passage[r["id"]].append(float(r[key]))
    per_passage = [sum(v) / len(v) for v in by_passage.values()]
    return sum(per_passage) / len(per_passage)


def knowledge_collect_data_no_adapt(tok, model, judge_tok, judge_model, records, grader, max_new_tokens, out_path, model_id):
    if os.path.exists(out_path):   # greedy answers, so reuse
        wanted = {r["id"] for r in records}
        saved = [a for a in load_jsonl(out_path) if a["id"] in wanted]
        missing = wanted - {a["id"] for a in saved}
        if missing:
            raise FileExistsError(f"{out_path} exists but lacks passages {sorted(missing)}; move it away to recompute")
        print(f"Row 1 reused from {out_path} ({len(wanted)} passages)")
        return passage_accuracy(saved, "grade")
    all_answers = []
    for passage in tqdm(records):
        _, answers = knowledge_eval(tok, model, judge_tok, judge_model, passage, grader, max_new_tokens)
        for ans in answers:
            ans["condition"] = "no_adapt"
            ans["model"] = model_id
            append_record(out_path, ans)
        all_answers += answers
    return passage_accuracy(all_answers, "grade")


def rewards_accuracy(rewards):
    """Mean over passages of each passage's mean reward."""
    per_passage = [sum(rs) / len(rs) for rs in rewards.values() if rs]
    return sum(per_passage) / len(per_passage) if per_passage else float("nan")

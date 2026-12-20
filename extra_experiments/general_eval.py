import argparse
import os
from collections import defaultdict

import numpy as np
import torch
import yaml
from datasets import load_dataset

from knowledge_main import load_passages
from utils.knowledge_eval import knowledge_eval, normalize
from utils.utils import append_record, load_model, to_namespace

LETTERS = "ABCD"
INSTRUCTION = "Let's answer a question directly and concisely.\n"
QUESTION = "Question: {}\nAnswer:\n"


def get_letter_token_id(tok, letter):
    ids = tok.encode(f" {letter}", add_special_tokens=False)
    assert len(ids) == 1
    return ids[0]


def build_mmlu_prompts():
    mmlu_dev, mmlu_test = load_dataset("cais/mmlu", "all", split=["dev", "test"])
    prefix_prompt = "The following are multiple choice questions (with answers) about {}.\n\n"
    question_prompt = "{}\nA. {}\nB. {}\nC. {}\nD. {}\nAnswer:"

    dev_examples = defaultdict(list)
    for dev_item in mmlu_dev:
        dev_examples[dev_item["subject"]].append(dev_item)

    prefixes = {}
    for subject, examples in dev_examples.items():
        prompt = prefix_prompt.format(subject.replace("_", " "))
        for ex in examples:
            prompt += question_prompt.format(ex["question"], *ex["choices"])
            prompt += " " + LETTERS[ex["answer"]] + "\n\n"
        prefixes[subject] = prompt

    prompts = [prefixes[item["subject"]] + question_prompt.format(item["question"], *item["choices"]) for item in mmlu_test]
    return prompts, list(mmlu_test["answer"])


@torch.no_grad()
def mmlu_predictions(tok, model, prompts, batch_size=16):
    padding_side, tok.padding_side = tok.padding_side, "left"
    letter_tokens = [get_letter_token_id(tok, l) for l in LETTERS]
    preds = []
    for start in range(0, len(prompts), batch_size):
        inputs = tok(prompts[start:start + batch_size], add_special_tokens=False, return_tensors="pt", padding=True).to(model.device)
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        preds += logits[:, letter_tokens].argmax(dim=-1).tolist()
    tok.padding_side = padding_side
    return preds



def load_triviaqa(n, seed, n_shots=5):
    train, val = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split=["train", "validation"])
    # short answers, so the examples show the expected format
    short = [d for d in train.shuffle(seed=seed).select(range(200)) if len(d["answer"]["value"].split()) <= 3]
    shots = "".join(QUESTION.format(d["question"]) + d["answer"]["value"] + "\n\n" for d in short[:n_shots])
    val = val.shuffle(seed=seed).select(range(n))
    return shots, [d["question"] for d in val], [[a for a in d["answer"]["normalized_aliases"] if normalize(a)] for d in val]


@torch.no_grad()
def triviaqa_answers(tok, model, questions, aliases, shots="", batch_size=32, max_new_tokens=64):
    # closed-book, correct if any answer alias appears in the first line of the answer
    padding_side, tok.padding_side = tok.padding_side, "left"
    records = []
    for start in range(0, len(questions), batch_size):
        batch = questions[start:start + batch_size]
        inputs = tok([INSTRUCTION + shots + QUESTION.format(q) for q in batch], return_tensors="pt", padding=True).to(model.device)
        outputs = model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
        answers = tok.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for question, answer, answer_aliases in zip(batch, answers, aliases[start:start + batch_size]):
            answer = answer.strip().split("\n")[0]
            correct = any(normalize(a) in normalize(answer) for a in answer_aliases)
            records.append({"question": question, "aliases": answer_aliases, "answer": answer, "correct": correct})
    tok.padding_side = padding_side
    return records


class GeneralEval:
    # knowledge outside the passages of a sequence: MMLU, closed-book TriviaQA and QA on SEAL's training passages.
    # light skips MMLU and 0-shot TriviaQA and uses fewer questions, 500 TriviaQA and 20 passages of each SEAL round
    def __init__(self, cfg, n_triviaqa=1000, light=False):
        self.cfg, self.light = cfg, light
        self.shots, self.questions, self.aliases = load_triviaqa(500 if light else n_triviaqa, cfg.seed)
        self.train_passages = [p for start in cfg.round_train_starts
                               for p in load_passages(cfg.train_file, cfg.n_train_passages, cfg.seed, start=start)[:20 if light else None]]
        if not light:
            self.mmlu_prompts, self.mmlu_answers = build_mmlu_prompts()

    def __call__(self, tok, model, judge_tok, judge_model):
        model.eval()
        # with examples the answer format is given, so a drop only without them is a change of style
        self.triviaqa = {"5shot": triviaqa_answers(tok, model, self.questions, self.aliases, self.shots)}
        if not self.light:
            self.triviaqa["0shot"] = triviaqa_answers(tok, model, self.questions, self.aliases)
        train_qa = [knowledge_eval(tok, model, judge_tok, judge_model, p, self.cfg.grader, self.cfg.eval.qa_max_new_tokens)[0]
                    for p in self.train_passages]
        scores = {f"triviaqa_{k}": float(np.mean([r["correct"] for r in v])) for k, v in self.triviaqa.items()}
        scores["seal_train_qa"] = float(np.mean(train_qa))
        if not self.light:
            preds = mmlu_predictions(tok, model, self.mmlu_prompts)
            scores["mmlu"] = float(np.mean([p == a for p, a in zip(preds, self.mmlu_answers)]))
        return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--model_id", default=None, help="defaults to cfg.model_id (the base model)")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/general_{os.path.basename(model_id.rstrip('/'))}.jsonl"
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")

    general_eval = GeneralEval(cfg)
    judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    tok, model = load_model(device, model_id=model_id)
    scores = general_eval(tok, model, judge_tok, judge_model)
    append_record(out_path, {"model_id": model_id, **scores, "triviaqa": general_eval.triviaqa})
    print(f"{model_id}: {scores}")


if __name__ == "__main__":
    main()

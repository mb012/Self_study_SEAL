import argparse
import json
import os
from collections import defaultdict

import numpy as np
import torch
import yaml

from EM import KnowledgeExpectation
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import rewards_accuracy
from utils.utils import append_record, load_jsonl, load_model, set_seed, to_namespace


def rescore(expectation, records, in_path, out_path):
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    units = expectation.split_units(records)
    rewards = defaultdict(list)
    for r in load_jsonl(in_path):
        if r["self_edit"] is None:
            continue
        reward = expectation.compute_reward(units[r["unit_id"]], r["self_edit"])
        rewards[r["unit_id"]].append(reward)
        append_record(out_path, {
            **{k: r[k] for k in ("unit_id", "self_edit_prompt", "model_ans", "self_edit")},
            "reward": reward,
            "source_reward": r["reward"],
            **expectation.reward_details(),
        })
    return rewards


def convert_authors(authors_file, eval_file, records, out_path, parse):
    ids = {r["context"]: i for i, r in enumerate(json.load(open(eval_file)))}
    wanted = {r["id"] for r in records}
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    for a in json.load(open(authors_file)):
        unit_id = ids[a["context"]]
        if unit_id in wanted:
            completion = a["completions"][0]
            append_record(out_path, {"unit_id": unit_id, "self_edit_prompt": a["prompt"], "model_ans": completion,
                                     "self_edit": parse(completion), "reward": None})


def convert_passage_repeat(self_edits_file, records, out_path):
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    contexts = {r["id"]: r["context"] for r in records}
    for r in load_jsonl(self_edits_file):
        if r["self_edit"] is None:
            continue
        append_record(out_path, {"unit_id": r["unit_id"], "self_edit_prompt": "", "model_ans": "",
                                 "self_edit": [contexts[r["unit_id"]]] * len(r["self_edit"]), "reward": r["reward"]})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--check", required=True, choices=["authors", "passage_repeat"])
    parser.add_argument("--model", required=True, help="hub id or saved model folder")
    parser.add_argument("--self_edits_file", help="for passage_repeat: an eval_*_self_edits_*.jsonl file")
    parser.add_argument("--authors_file", help="for authors: e.g. data/authors_3b/base.json")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    set_seed(cfg.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_dir = f"{cfg.folder}/diagnostics"
    os.makedirs(out_dir, exist_ok=True)
    model_name = os.path.basename(args.model.rstrip("/"))
    tag = f"{model_name}_{cfg.grader}_seed{cfg.seed}"

    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    tok, model = load_model(device, model_id=args.model)
    judge_tok, judge_model = None, None
    if cfg.grader == "judge":
        judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    expectation = KnowledgeExpectation(None, tok, model, judge_tok, judge_model, cfg.lora_data_generation,
                                       cfg.grader, cfg.eval.qa_max_new_tokens)

    if args.check == "authors":
        source = "authors_" + os.path.basename(args.authors_file).removesuffix(".json")
        converted = f"{out_dir}/{source}.jsonl"
        if not os.path.exists(converted):
            convert_authors(args.authors_file, cfg.eval_file, eval_records, converted, KnowledgeSelfEditGenerator(None, None).parse)
    else:
        source = "passage_repeat_" + os.path.basename(args.self_edits_file).removesuffix(".jsonl")
        converted = f"{out_dir}/{source}.jsonl"
        if not os.path.exists(converted):
            convert_passage_repeat(args.self_edits_file, eval_records, converted)

    out_path = f"{out_dir}/rescore_{source}_by_{tag}.jsonl"
    rewards = rescore(expectation, eval_records, converted, out_path)
    print(f"{source}, TTT on {model_name} ({cfg.grader}): {rewards_accuracy(rewards):.3f}")

    if args.check == "passage_repeat":
        records = load_jsonl(out_path)
        diff = np.array([r["reward"] - r["source_reward"] for r in records])
        print(f"source self-edits: {np.mean([r['source_reward'] for r in records]):.3f}, "
              f"paired diff: {diff.mean():+.3f} ± {diff.std(ddof=1) / np.sqrt(len(diff)):.3f} (n={len(diff)})")


if __name__ == "__main__":
    main()

import argparse
import os
import random
from collections import defaultdict

import numpy as np
import torch
import yaml

from EM import KnowledgeExpectation, KnowledgeMaximization
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import rewards_accuracy
from utils.utils import append_record, load_jsonl, load_model, set_seed, to_namespace


class TrainOnAll(KnowledgeMaximization):
    # the records are already one per passage, picked beforehand, so nothing is selected here
    @staticmethod
    def select_records(records):
        return records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config_7b.yaml")
    parser.add_argument("--pick", default="random", choices=["random", "worst"],
                        help="which round 1 self-edit of each training passage to fine-tune on")
    return parser.parse_args()


def pick(rest_em_path, out_path, mode, seed):
    # one of the round 1 self-edits of each training passage, at random or the one with the lowest reward,
    # instead of the one with the best reward
    groups = defaultdict(list)
    for r in load_jsonl(rest_em_path):
        if r["self_edit"] is not None:
            groups[r["unit_id"]].append(r)
    rng = random.Random(seed)
    picked = []
    for unit_id in sorted(groups):
        group = groups[unit_id][:]
        if mode == "random":
            picked.append(rng.choice(group))
        else:
            rng.shuffle(group)  # ties for the lowest reward are broken at random
            picked.append(min(group, key=lambda r: r["reward"]))
    for r in picked:
        append_record(out_path, r)
    best = [max(g, key=lambda r: r["reward"])["reward"] for g in groups.values()]
    print(f"{len(picked)} passages, reward of the {mode} pick {np.mean([r['reward'] for r in picked]):.3f}, "
          f"of the best {np.mean(best):.3f}", flush=True)


def evaluate(device, model_path, judge, eval_records, out_path, cfg):
    # the SEAL row of the main table: the model writes one self-edit per passage, is trained on it and answers
    if os.path.exists(out_path):
        print(f"{out_path} exists, skipped", flush=True)
        return
    tok, model = load_model(device, model_id=model_path)
    generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
    expectation = KnowledgeExpectation(generator, tok, model, *judge, cfg.lora_data_generation, cfg.grader,
                                       cfg.eval.qa_max_new_tokens)
    rewards = expectation.collect_data(eval_records, out_path, cfg.self_edit.n_per_passage_eval, seed=cfg.seed)
    print(f"{model_path}: {rewards_accuracy(rewards):.3f}", flush=True)
    del tok, model, generator, expectation
    torch.cuda.empty_cache()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    set_seed(cfg.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    folder = cfg.folder
    eval_tag = f"{cfg.grader}_seed{cfg.seed}"
    picked_path = f"{folder}/{args.pick}_pick_data_round1.jsonl"
    picked_model_path = f"{folder}/{args.pick}_pick_model_round1"

    # 1. fine-tune the base model on the picks, with the settings of SEAL's round 1
    if not os.path.isdir(picked_model_path):
        if not os.path.exists(picked_path):
            pick(f"{folder}/rest_em_data_round1.jsonl", picked_path, args.pick, cfg.seed)
        tok, model = load_model(device, model_id=cfg.model_id)
        TrainOnAll(tok, model, cfg.lora_model_optimization).optimize(picked_path, picked_model_path)
        del tok, model
        torch.cuda.empty_cache()

    # 2. evaluate it, and SEAL round 1 for a one round against one round comparison
    judge = load_model(device, model_id=cfg.eval.judge_model_id)
    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    evaluate(device, picked_model_path, judge, eval_records,
             f"{folder}/eval_{args.pick}_pick_self_edits_round1_{eval_tag}.jsonl", cfg)
    evaluate(device, f"{folder}/seal_model_round1", judge, eval_records,
             f"{folder}/eval_seal_self_edits_round1_{eval_tag}.jsonl", cfg)


if __name__ == "__main__":
    main()

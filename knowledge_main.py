import argparse
import json
import os
import random

import torch
import yaml

from EM import KnowledgeExpectation, KnowledgeMaximization
from utils.knowledge_checks import check_model_edit, check_save
from utils.knowledge_eval import knowledge_collect_data_no_adapt, rewards_accuracy
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.utils import load_model, set_seed, to_namespace


def load_passages(path, n, seed, start=0):
    with open(path) as f:
        records = json.load(f)
    for i, r in enumerate(records):
        r["id"] = i
    random.Random(seed).shuffle(records)
    return records[start:] if n is None else records[start:start + n]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    set_seed(cfg.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    folder = cfg.folder
    os.makedirs(folder, exist_ok=True)
    r = cfg.round
    eval_tag = f"{cfg.grader}_seed{cfg.seed}"
    rest_em_path = f"{folder}/rest_em_data_round{r}.jsonl"
    no_adapt_path = f"{folder}/eval_no_adapt_{eval_tag}.jsonl"
    passage_only_path = f"{folder}/eval_passage_only_{eval_tag}.jsonl"
    base_self_edits_path = f"{folder}/eval_base_self_edits_{eval_tag}.jsonl"
    seal_self_edits_path = f"{folder}/eval_seal_self_edits_round{r}_{eval_tag}.jsonl"
    base_model_path = cfg.model_id if r == 1 else f"{folder}/seal_model_round{r - 1}"
    new_model_path = f"{folder}/seal_model_round{r}"
    train_start = cfg.round_train_starts[r - 1]   # new passages each round

    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)

    tok, model = load_model(device, model_id=cfg.model_id if cfg.mode == "eval" else base_model_path)
    judge_tok, judge_model = None, None
    if cfg.grader == "judge" and cfg.mode in ("E", "eval"):
        judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)

    if cfg.mode == "E":
        train_records = load_passages(cfg.train_file, cfg.n_train_passages, cfg.seed, start=train_start)
        generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
        expectation = KnowledgeExpectation(generator, tok, model, judge_tok, judge_model, cfg.lora_data_generation, cfg.grader,
                                           cfg.eval.qa_max_new_tokens)
        expectation.collect_data(train_records, rest_em_path, cfg.self_edit.n_per_passage, seed=cfg.seed)
    elif cfg.mode == "M":
        if os.path.exists(new_model_path):
            raise FileExistsError(f"{new_model_path} exists")
        maximization = KnowledgeMaximization(tok, model, cfg.lora_model_optimization)
        maximization.optimize(rest_em_path, new_model_path)
    elif cfg.mode == "check":
        check_save(device, new_model_path, base_model_path)
        check_records = load_passages(cfg.train_file, cfg.n_check_passages, cfg.seed, start=train_start)
        print("=== new model")
        check_model_edit(device, new_model_path, check_records, cfg)
        print("=== base model")
        check_model_edit(device, base_model_path, check_records, cfg)
    elif cfg.mode == "eval":
        if not os.path.isdir(new_model_path):
            raise FileNotFoundError(f"SEAL model folder {new_model_path} not found; run mode 'M' first")
        # Row 1: no adaptation
        no_adapt_acc = knowledge_collect_data_no_adapt(
            tok, model, judge_tok, judge_model, eval_records, cfg.grader,
            cfg.eval.qa_max_new_tokens, no_adapt_path, cfg.model_id,
        )
        generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
        expectation = KnowledgeExpectation(generator, tok, model, judge_tok, judge_model, cfg.lora_data_generation, cfg.grader,
                                           cfg.eval.qa_max_new_tokens)
        # Row 2: TTT on the passage only
        passage_only_rewards = expectation.collect_data(eval_records, passage_only_path,
                                                        cfg.n_passage_only_eval, fixed_self_edit=[], seed=cfg.seed)
        # Row 3: TTT on passage + base model self-edits
        base_rewards = expectation.collect_data(eval_records, base_self_edits_path, cfg.self_edit.n_per_passage_eval, seed=cfg.seed)
        # Row 4: TTT on passage + SEAL self-edits, with the SEAL model
        del model, generator, expectation
        torch.cuda.empty_cache()
        seal_tok, seal_model = load_model(device, model_id=new_model_path)
        generator = KnowledgeSelfEditGenerator.from_config(seal_tok, seal_model, cfg.self_edit)
        seal_expectation = KnowledgeExpectation(generator, seal_tok, seal_model, judge_tok, judge_model,
                                                cfg.lora_data_generation, cfg.grader, cfg.eval.qa_max_new_tokens)
        seal_rewards = seal_expectation.collect_data(eval_records, seal_self_edits_path, cfg.self_edit.n_per_passage_eval, seed=cfg.seed)

        print(f"No adaptation   ({cfg.grader}): {no_adapt_acc:.3f}")
        print(f"Passage only    ({cfg.grader}): {rewards_accuracy(passage_only_rewards):.3f}")
        print(f"Base self-edits ({cfg.grader}): {rewards_accuracy(base_rewards):.3f}")
        print(f"SEAL self-edits ({cfg.grader}): {rewards_accuracy(seal_rewards):.3f}")
    else:
        raise ValueError(f"unknown mode {cfg.mode}")


if __name__ == "__main__":
    main()

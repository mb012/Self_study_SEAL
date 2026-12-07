import argparse

import torch
import yaml

from EM import KnowledgeExpectation
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import rewards_accuracy
from utils.utils import load_model, to_namespace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--round", type=int, required=True)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_path = f"{cfg.folder}/eval_seal_self_edits_round{args.round}_{cfg.grader}_seed{cfg.seed}.jsonl"
    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)

    tok, model = load_model(device, model_id=f"{cfg.folder}/seal_model_round{args.round}")
    judge_tok, judge_model = None, None
    if cfg.grader == "judge":
        judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
    expectation = KnowledgeExpectation(generator, tok, model, judge_tok, judge_model, cfg.lora_data_generation,
                                       cfg.grader, cfg.eval.qa_max_new_tokens)
    rewards = expectation.collect_data(eval_records, out_path, cfg.self_edit.n_per_passage_eval, seed=cfg.seed)
    print(f"SEAL round {args.round} self-edits ({cfg.grader}): {rewards_accuracy(rewards):.3f}")


if __name__ == "__main__":
    main()

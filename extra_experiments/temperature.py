import argparse
import copy

import torch
import yaml

from extra_experiments.random_pick import evaluate
from knowledge_main import load_passages
from utils.utils import load_model, set_seed, to_namespace


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config_7b.yaml")
    parser.add_argument("--model_id", default=None, help="defaults to cfg.model_id (the base model)")
    parser.add_argument("--temperatures", default=[0.3, 0.6], type=float, nargs="+")
    return parser.parse_args()


def main():
    # the SEAL row of the main table for a model that writes its self-edit at a lower temperature
    args = parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    set_seed(cfg.seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    name = "base" if model_id == cfg.model_id else model_id.rstrip("/").split("/")[-1]
    judge = load_model(device, model_id=cfg.eval.judge_model_id)
    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    for temperature in args.temperatures:
        run_cfg = copy.deepcopy(cfg)
        run_cfg.self_edit.temperature = temperature
        evaluate(device, model_id, judge, eval_records,
                 f"{cfg.folder}/eval_{name}_self_edits_temp{temperature}_{cfg.grader}_seed{cfg.seed}.jsonl", run_cfg)


if __name__ == "__main__":
    main()

import argparse
import os
import random

import numpy as np
import torch
import yaml

from EM import KnowledgeExpectation
from knowledge_main import load_passages
from utils.knowledge_eval import knowledge_eval
from utils.utils import append_record, create_lora, load_jsonl, load_model, to_namespace

# name: (init varies, order varies)
CONDITIONS = {
    "both_fixed": (False, False),
    "init_only": (True, False),
    "order_only": (False, True),
    "both": (True, True),
}


def ttt_run(expectation, unit, inputs, labels, init_seed, order_seed):
    torch.manual_seed(init_seed)   # LoRA A matrix
    lora_model = create_lora(expectation.model, expectation.lora_cfg)
    random.seed(order_seed)        # random.shuffle in the trainer
    train_cfg = expectation.lora_cfg.training
    expectation.trainer.train(expectation.model, inputs, labels, lr=train_cfg.lr, n_epochs=train_cfg.n_epochs)
    expectation.model.eval()
    score, _ = knowledge_eval(expectation.tok, expectation.model, expectation.judge_tok, expectation.judge_model,
                              unit, expectation.grader, expectation.qa_max_new_tokens)
    lora_model.unload()
    return score


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--self_edits_file", required=True)
    parser.add_argument("--n_passages", type=int, default=20)
    parser.add_argument("--n_runs", type=int, default=5)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/ttt_noise.jsonl"
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(device, model_id=cfg.model_id)
    judge_tok, judge_model = None, None
    if cfg.grader == "judge":
        judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    expectation = KnowledgeExpectation(None, tok, model, judge_tok, judge_model, cfg.lora_data_generation,
                                       cfg.grader, cfg.eval.qa_max_new_tokens)

    units = expectation.split_units(load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed))
    self_edits = [r for r in load_jsonl(args.self_edits_file) if r["self_edit"] is not None][:args.n_passages]

    variances = {name: [] for name in CONDITIONS}
    for i, r in enumerate(self_edits):
        unit = units[r["unit_id"]]
        inputs, labels = expectation.build_ttt_data(unit, r["self_edit"])
        for name, (init_varies, order_varies) in CONDITIONS.items():
            scores = [ttt_run(expectation, unit, inputs, labels,
                              init_seed=1000 + run if init_varies else 0,
                              order_seed=2000 + run if order_varies else 0)
                      for run in range(args.n_runs)]
            variances[name].append(np.var(scores, ddof=1))
            append_record(out_path, {"unit_id": r["unit_id"], "condition": name, "scores": scores})
        print(f"passage {i + 1}/{len(self_edits)} done")

    for name, v in variances.items():
        print(f"{name:12s} run-to-run std: {np.sqrt(np.mean(v)):.3f}")


if __name__ == "__main__":
    main()

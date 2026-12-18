import argparse
import os

import numpy as np
import torch
import yaml

from EM import KnowledgeExpectation
from knowledge_main import load_passages
from utils.knowledge_eval import knowledge_eval
from utils.utils import append_record, create_lora, load_jsonl, load_model, set_seed, to_namespace


def main():
    # trains each self-edit a continual run wrote on the unchanged model, to separate the self-edits from the changed model
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config_7b.yaml")
    parser.add_argument("--model_id", required=True, help="the model that wrote the self-edits, before any passage")
    parser.add_argument("--continual_file", required=True, help="output of forgetting_continual_passage.py")
    parser.add_argument("--lr", type=float, required=True, help="same lr as the continual run")
    parser.add_argument("--n_pool", type=int, default=2067, help="same pool as the continual run")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    out_path = args.continual_file.replace("passage_continual_", "fresh_model_")
    assert out_path != args.continual_file
    done = {(r["seq"], r["step"]) for r in load_jsonl(out_path)} if os.path.exists(out_path) else set()

    # the self-edit written at each step for the passage trained then, and the accuracy before any training
    self_edits, before = [], {}
    for r in load_jsonl(args.continual_file):
        if r["step"] == 0:
            before[(r["seq"], r["passage_idx"])] = r["acc"]
        elif r["passage_idx"] == r["step"] - 1 and (r["seq"], r["step"]) not in done:
            self_edits.append(r)
    self_edits.sort(key=lambda r: (r["seq"], r["step"]))
    passages = {p["id"]: p for p in load_passages(cfg.eval_file, args.n_pool, cfg.seed)}

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tok, model = load_model(device, model_id=args.model_id)
    judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    expectation = KnowledgeExpectation(None, tok, model, judge_tok, judge_model, cfg.lora_data_generation,
                                       cfg.grader, cfg.eval.qa_max_new_tokens)

    for r in self_edits:
        passage = passages[r["unit_id"]]
        set_seed(cfg.seed + 8 * r["seq"] + r["step"])
        inputs, labels = expectation.build_ttt_data(passage, r["self_edit"])
        lora_model = create_lora(model, cfg.lora_data_generation)
        expectation.trainer.train(model, inputs, labels, lr=args.lr, n_epochs=cfg.lora_data_generation.training.n_epochs)
        model.eval()
        accuracy, answers = knowledge_eval(tok, model, judge_tok, judge_model, passage, cfg.grader, cfg.eval.qa_max_new_tokens)
        lora_model.unload()
        before_acc = before[(r["seq"], r["passage_idx"])]
        append_record(out_path, {"seq": r["seq"], "step": r["step"], "passage_idx": r["passage_idx"], "unit_id": r["unit_id"],
                                 "acc": accuracy, "before": before_acc, "continual_acc": r["acc"], "n_items": r["n_items"],
                                 "answers": answers})
        print(f"seq {r['seq']} step {r['step']}: fresh {accuracy - before_acc:+.2f}, continual {r['acc'] - before_acc:+.2f}", flush=True)

    records = load_jsonl(out_path)
    for name, steps in (("passage 1", [1]), ("passages 2-8", range(2, 9))):
        fresh = [x["acc"] - x["before"] for x in records if x["step"] in steps]
        continual = [x["continual_acc"] - x["before"] for x in records if x["step"] in steps]
        print(f"{name}: gain on the unchanged model {np.mean(fresh):+.3f}, in the sequence {np.mean(continual):+.3f}")


if __name__ == "__main__":
    main()

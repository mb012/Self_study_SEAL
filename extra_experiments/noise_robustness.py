import argparse
import os
import random

import numpy as np
import torch
import yaml
from tqdm import tqdm

from EM import KnowledgeExpectation
from extra_experiments.drift import lora_factors
from extra_experiments.forgetting_continual_passage import write_self_edit
from extra_experiments.general_eval import GeneralEval, build_mmlu_prompts, mmlu_predictions
from extra_experiments.intruders import qv_modules
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import knowledge_eval
from utils.utils import append_record, create_lora, load_jsonl, load_model, set_seed, to_namespace

N_MMLU = 1000
LORA_PREFIX = "base_model.model."


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config_7b.yaml")
    parser.add_argument("--data", default="self_edit", choices=("self_edit", "paraphrase"),
                        help="SEAL round 2 trained on its own self-edit, or the base model on the 5 saved paraphrases")
    parser.add_argument("--model_id", default=None,
                        help="defaults to SEAL round 2 for self_edit, the base model for paraphrase")
    parser.add_argument("--lr", default=5e-4, type=float)
    parser.add_argument("--betas", default=[0, 0.5, 1, 2, 4], nargs="+", type=float,
                        help="noise sizes, as a multiple of the Frobenius norm of the passage's update to each matrix")
    parser.add_argument("--n_noise_seeds", default=3, type=int, help="noise draws for each size on older knowledge")
    return parser.parse_args()


def snapshot(model):
    return {name: module.weight.detach().clone() for name, module in qv_modules(model)}


@torch.no_grad()
def restore(model, weights):
    for name, module in qv_modules(model):
        module.weight.copy_(weights[name])


def train_passage(model, expectation, record, documents, lr, cfg):
    # one test-time training, merged. The factors give the exact update, before the bf16 rounding of the merge
    inputs, labels = expectation.build_ttt_data(record, documents)
    lora_model = create_lora(model, cfg.lora_data_generation)
    expectation.trainer.train(model, inputs, labels, lr=lr, n_epochs=cfg.lora_data_generation.training.n_epochs)
    factors = {name.removeprefix(LORA_PREFIX): f for name, f in lora_factors(lora_model).items()}
    model = lora_model.merge_and_unload()
    model.eval()
    expectation.model = expectation.generator.model = model
    return model, factors


def update_norm(B, A):
    return ((B.T @ B) * (A @ A.T)).sum().sqrt().item()    # ||B A||_F without forming B A


@torch.no_grad()
def add_noise(model, weights, norms, beta, seed):
    # isotropic Gaussian noise on each q/v matrix, with Frobenius norm beta * norms[name]. The same seed gives the
    # same direction for every beta, so the sizes are points along one line
    generator = torch.Generator(device=model.device).manual_seed(seed)
    for name, module in qv_modules(model):
        noise = torch.randn(module.weight.shape, generator=generator, device=model.device)
        noise *= beta * norms[name] / noise.norm()
        module.weight.copy_((weights[name].float() + noise).to(module.weight.dtype))


def done_keys(path, key):
    return {key(r) for r in load_jsonl(path)} if os.path.exists(path) else set()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or (f"{cfg.folder}/seal_model_round2" if args.data == "self_edit" else cfg.model_id)
    folder = f"{cfg.folder}/extra_experiments"
    path = f"{folder}/noise_robustness_{args.data}_lr{args.lr:g}.jsonl"
    general_path = path.replace(".jsonl", "_general.jsonl")
    if args.data == "paraphrase":
        paraphrases = {r["unit_id"]: r["versions"] for r in load_jsonl(f"{folder}/augmentation_versions.jsonl")
                       if r["condition"] == "paraphrase"}

    records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    judge = load_model(device, model_id=cfg.eval.judge_model_id)
    tok, model = load_model(device, model_id=model_id)
    model.eval()
    clean = snapshot(model)
    generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
    expectation = KnowledgeExpectation(generator, tok, model, *judge, cfg.lora_data_generation, cfg.grader,
                                       cfg.eval.qa_max_new_tokens)

    # 1. the passage's own facts: train on it, then answer its questions under noise of each size
    done = done_keys(path, lambda r: r["unit_id"])
    for record in tqdm(records, desc="passages"):
        if record["id"] in done:
            continue
        set_seed(cfg.seed + record["id"])
        documents = (write_self_edit(generator, record)["self_edit"] if args.data == "self_edit"
                     else paraphrases[record["id"]])
        model, factors = train_passage(model, expectation, record, documents, args.lr, cfg)
        norms = {name: update_norm(B, A) for name, (B, A) in factors.items()}
        trained = snapshot(model)
        accuracy = {}
        for beta in args.betas:
            add_noise(model, trained, norms, beta, cfg.seed + record["id"])
            accuracy[f"{beta:g}"] = knowledge_eval(tok, model, *judge, record, cfg.grader,
                                                   cfg.eval.qa_max_new_tokens)[0]
        restore(model, clean)
        append_record(path, {"unit_id": record["id"], "n_documents": len(documents) + 1, "accuracy": accuracy,
                             "norms": norms})
        print(f"passage {record['id']}: {accuracy}", flush=True)

    # 2. older knowledge on the untrained model, under noise of the average size of a passage's update
    passages = load_jsonl(path)
    mean_norms = {name: float(np.mean([p["norms"][name] for p in passages])) for name in passages[0]["norms"]}
    general_eval = GeneralEval(cfg, light=True)
    prompts, answers = build_mmlu_prompts()
    mmlu = random.Random(cfg.seed).sample(range(len(prompts)), N_MMLU)
    done = done_keys(general_path, lambda r: (r["beta"], r["seed"]))
    for beta in args.betas:
        for seed in range(1 if beta == 0 else args.n_noise_seeds):
            if (beta, seed) in done:
                continue
            add_noise(model, clean, mean_norms, beta, cfg.seed + seed)
            scores = general_eval(tok, model, *judge)
            preds = mmlu_predictions(tok, model, [prompts[i] for i in mmlu])
            scores["mmlu"] = float(np.mean([p == answers[i] for p, i in zip(preds, mmlu)]))
            append_record(general_path, {"beta": beta, "seed": seed, **scores})
            print(f"beta {beta:g} seed {seed}: {scores}", flush=True)
    restore(model, clean)


if __name__ == "__main__":
    main()

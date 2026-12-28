import argparse
import os
import random
import re
from collections import defaultdict

import numpy as np
import torch
import yaml
from tqdm import tqdm

from EM import KnowledgeExpectation
from extra_experiments.augmentation import REWRITES, generate_versions, training_documents
from extra_experiments.drift import KLToStart, lora_factors, update_overlap
from extra_experiments.general_eval import GeneralEval
from extra_experiments.intruders import IntruderTracker
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import knowledge_eval
from utils.utils import append_record, create_lora, load_model, set_seed, to_namespace

INLINE_ITEM = re.compile(r"(?<=[.!?\"')])\s+(?=\d{1,2}\.\s)")


class InlineSplitSelfEditGenerator(KnowledgeSelfEditGenerator):
    def parse(self, text):
        return super().parse(INLINE_ITEM.sub("\n", text))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--model_id", default=None, help="defaults to cfg.model_id (the base model)")
    parser.add_argument("--continual_repeat", default=8, type=int, help="number of continual learning repeats")
    parser.add_argument("--n_records", default=8, type=int, help="number of passages per continual learning run")
    parser.add_argument("--n_steps", default=None, type=int, help="train only on the first n_steps sampled passages, so runs stay paired with full ones")
    parser.add_argument("--split_inline", action="store_true", help="also split self-edit items numbered on one line")
    parser.add_argument("--lr", default=None, type=float, help="test-time training lr, defaults to the config's")
    parser.add_argument("--count_intruders", action="store_true", help="get lora's intruders directions")
    parser.add_argument("--pad_to_length", default=None, type=int, help="pad training documents with EOS like the authors (2048)")
    parser.add_argument("--intruder_scale", default=None, type=float, help="after each merge, multiply the singular value of the strongest intruder of each q/v matrix by this")
    parser.add_argument("--scale_against_base", action="store_true", help="find intruders to scale against the original model, each scaled once, instead of the model before the passage")
    parser.add_argument("--self_edits_from_start", action="store_true", help="the unchanged model writes the self-edits of all passages before any training")
    parser.add_argument("--general_eval", action="store_true", help="after the last passage, evaluate MMLU, TriviaQA and QA on SEAL's training passages")
    parser.add_argument("--light_general_eval", action="store_true", help="like --general_eval without MMLU, 5-shot TriviaQA on 500 questions and QA on 40 of SEAL's training passages")
    parser.add_argument("--no_passage", action="store_true", help="train only on the self-edit, without the passage (kept if the self-edit is empty)")
    parser.add_argument("--log_kl", action="store_true", help="after each passage, estimate KL(start || model) on answers the starting model samples for TriviaQA questions")
    parser.add_argument("--update_overlap", action="store_true", help="at the end of each sequence, measure how much later LoRA updates fall on the directions of earlier ones")
    parser.add_argument("--augment", default=None, choices=list(REWRITES), help="train on rewrites of the passage that the current model writes, instead of a self-edit")
    parser.add_argument("--n_versions", default=5, type=int, help="rewrites per passage with --augment")
    parser.add_argument("--n_pool", default=None, type=int, help="number of eval passages to draw from, defaults to cfg.eval.n_passages")
    return parser.parse_args()


def output_path(args, cfg, model_id):
    scaling = args.intruder_scale is not None
    suffix = "".join([
        "_split" if args.split_inline else "",
        f"_lr{args.lr:g}" if args.lr else "",
        "_intruders" if args.count_intruders else "",
        f"_pad{args.pad_to_length}" if args.pad_to_length else "",
        f"_rep{args.continual_repeat}" if args.continual_repeat != 8 else "",
        f"_pool{args.n_pool}" if args.n_pool else "",
        f"_steps{args.n_steps}" if args.n_steps else "",
        f"_scale{args.intruder_scale:g}" if scaling else "",
        "_base" if scaling and args.scale_against_base else "",
        "_fromstart" if args.self_edits_from_start else "",
        "_general" if args.general_eval else "",
        "_generallight" if args.light_general_eval and not args.general_eval else "",
        "_nopassage" if args.no_passage else "",
        "_kl" if args.log_kl else "",
        "_overlap" if args.update_overlap else "",
        f"_aug{args.augment}" if args.augment else "",
    ])
    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    return f"{out_dir}/passage_continual_{os.path.basename(model_id.rstrip('/'))}{suffix}.jsonl"


def write_self_edit(generator, record):
    raw_text, items, failed = generator.generate_valid(generator.build_prompt(record),
                                                       KnowledgeExpectation.MAX_ATTEMPTS_PER_SELF_EDIT)
    items = items or []
    return {"n_items": len(items), "self_edit": items, "raw_text": raw_text,
            "hit_limit": generator.last_hit_limit, "n_failed": len(failed)}


def write_augmentation(tok, model, record, condition, n, cfg):
    versions, n_failed = generate_versions(tok, model, record, condition, n, cfg.self_edit)
    return {"n_items": len(versions), "self_edit": training_documents(versions, n, record), "raw_text": None,
            "hit_limit": False, "n_failed": n_failed}


def training_data(args, cfg, tok, model, generator, record):
    # what the current model writes for the passage, a self-edit or rewrites, saved under the self-edit fields
    if args.augment:
        return write_augmentation(tok, model, record, args.augment, args.n_versions, cfg)
    return write_self_edit(generator, record)


def evaluate_passages(tok, model, judge, records, cfg, out_path, accs, seq, step, **extra):
    for j, record in enumerate(records):
        accuracy, answers = knowledge_eval(tok, model, *judge, record, cfg.grader, cfg.eval.qa_max_new_tokens)
        append_record(out_path, {"seq": seq, "step": step, "passage_idx": j, "unit_id": record["id"],
                                 "acc": accuracy, "answers": answers, **extra})
        accs[(step, j)].append(accuracy)


def run_sequence(seq, records, args, cfg, model_id, lr, judge, out_path, accs, device, kl_to_start=None):
    set_seed(cfg.seed + seq)
    tok, model = load_model(device, model_id=model_id)
    tracker = IntruderTracker(model, args.count_intruders, args.intruder_scale, args.scale_against_base)
    model.eval()
    kl = kl_to_start(model) if kl_to_start else None
    evaluate_passages(tok, model, judge, records, cfg, out_path, accs, seq, 0, intruders=tracker.initial(), kl=kl)

    generator_cls = InlineSplitSelfEditGenerator if args.split_inline else KnowledgeSelfEditGenerator
    generator = generator_cls.from_config(tok, model, cfg.self_edit)
    expectation = KnowledgeExpectation(generator, tok, model, *judge, cfg.lora_data_generation, cfg.grader,
                                       cfg.eval.qa_max_new_tokens)
    expectation.trainer.pad_to_length = args.pad_to_length
    expectation.trainer.pad_token_id = tok.eos_token_id

    self_edits = ([training_data(args, cfg, tok, model, generator, record) for record in records]
                  if args.self_edits_from_start else None)
    updates = []
    for i, record in enumerate(records):
        self_edit = self_edits[i] if self_edits else training_data(args, cfg, tok, model, generator, record)
        inputs, labels = expectation.build_ttt_data(record, self_edit["self_edit"])
        if args.no_passage and self_edit["self_edit"]:
            # the passage is the last document
            inputs, labels = inputs[:-1], labels[:-1]
        lora_model = create_lora(model, cfg.lora_data_generation)
        expectation.trainer.train(model, inputs, labels, lr=lr, n_epochs=cfg.lora_data_generation.training.n_epochs)
        if args.update_overlap:
            updates.append(lora_factors(lora_model))
        model = lora_model.merge_and_unload()
        n_scaled, intruders = tracker.after_merge(model)
        model.eval()
        generator.model = model
        expectation.model = model
        kl = kl_to_start(model) if kl_to_start else None
        evaluate_passages(tok, model, judge, records, cfg, out_path, accs, seq, i + 1,
                          **self_edit, n_scaled=n_scaled, intruders=intruders, kl=kl)
    return tok, model, updates


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    lr = args.lr or cfg.lora_data_generation.training.lr
    out_path = output_path(args, cfg, model_id)
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")

    eval_records = load_passages(cfg.eval_file, args.n_pool or cfg.eval.n_passages, cfg.seed)
    judge = load_model(device, model_id=cfg.eval.judge_model_id)

    # the unchanged model is the same in every sequence, so what is measured on it is done once
    kl_to_start = None
    run_general_eval = args.general_eval or args.light_general_eval
    if run_general_eval or args.log_kl:
        tok, model = load_model(device, model_id=model_id)
        model.eval()
        if run_general_eval:
            general_eval = GeneralEval(cfg, light=not args.general_eval)
            general_before = general_eval(tok, model, *judge)
            append_record(out_path.replace(".jsonl", "_triviaqa.jsonl"), {"seq": None, **general_eval.triviaqa})
        if args.log_kl:
            kl_to_start = KLToStart(tok, model, cfg.seed)
        del model
        torch.cuda.empty_cache()

    rng = random.Random(cfg.seed)
    accs = defaultdict(list)  # (step, passage_idx) -> accuracies over sequences
    previous_updates = None
    for s in tqdm(range(args.continual_repeat)):
        # always sample n_records, so the rng and the passages are the same as in full runs
        records = rng.sample(eval_records, args.n_records)[:args.n_steps]
        tok, model, updates = run_sequence(s, records, args, cfg, model_id, lr, judge, out_path, accs, device, kl_to_start)
        if args.update_overlap:
            # the previous sequence's updates are the baseline of unrelated passages
            for overlap in update_overlap(updates, previous_updates):
                append_record(out_path.replace(".jsonl", "_overlap.jsonl"), {"seq": s, **overlap})
            previous_updates = updates
        if run_general_eval:
            general_after = general_eval(tok, model, *judge)
            append_record(out_path.replace(".jsonl", "_triviaqa.jsonl"), {"seq": s, **general_eval.triviaqa})
            append_record(out_path.replace(".jsonl", "_scores.jsonl"), {"seq": s, "before": general_before, "after": general_after})
            print(f"seq {s} before {general_before} after {general_after}", flush=True)
        del model, updates
        torch.cuda.empty_cache()

    n = len(records)
    print(f"mean accuracy over {args.continual_repeat} sequences (rows: step, columns: passage)")
    for step in range(n + 1):
        print(f"step {step}: " + " ".join(f"{np.mean(accs[(step, j)]):.2f}" for j in range(n)))


if __name__ == "__main__":
    main()

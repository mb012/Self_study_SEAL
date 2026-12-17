import argparse
import os
from collections import defaultdict

import numpy as np
import torch
import yaml
import random
import re
from tqdm import tqdm

from EM import KnowledgeExpectation
from extra_experiments.intruders import count_intruders, get_qv_singular_vectors, scale_intruder_dimensions
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.utils import append_record, create_lora, load_model, set_seed, to_namespace
from utils.knowledge_eval import knowledge_eval

INLINE_ITEM = re.compile(r"(?<=[.!?\"')])\s+(?=\d{1,2}\.\s)")  


class InlineSplitSelfEditGenerator(KnowledgeSelfEditGenerator):
    def parse(self, text):
        return super().parse(INLINE_ITEM.sub("\n", text))


def main():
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
    parser.add_argument("--n_pool", default=None, type=int, help="number of eval passages to draw from, defaults to cfg.eval.n_passages")

    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    lr = args.lr or cfg.lora_data_generation.training.lr
    suffix = ("_split" if args.split_inline else "") + (f"_lr{args.lr:g}" if args.lr else "") + \
            ("_intruders" if args.count_intruders else "") + (f"_pad{args.pad_to_length}" if args.pad_to_length else "")
    if args.continual_repeat != 8:
        suffix += f"_rep{args.continual_repeat}"
    if args.n_pool:
        suffix += f"_pool{args.n_pool}"
    if args.n_steps:
        suffix += f"_steps{args.n_steps}"
    if args.intruder_scale is not None:
        suffix += f"_scale{args.intruder_scale:g}" + ("_base" if args.scale_against_base else "")
    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/passage_continual_{os.path.basename(model_id.rstrip('/'))}{suffix}.jsonl"
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    rng = random.Random(cfg.seed)

    eval_records = load_passages(cfg.eval_file, args.n_pool or cfg.eval.n_passages, cfg.seed)
    judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)

    accs = defaultdict(list)  # (step, passage_idx) 
    for s in tqdm(range(args.continual_repeat)):
        set_seed(cfg.seed + s)
        tok, model = load_model(device, model_id=model_id)
        scaling = args.intruder_scale is not None
        base_U = get_qv_singular_vectors(model) if args.count_intruders or scaling else None
        reference_U = dict(base_U) if scaling else None
        intruders = None
        if args.count_intruders:
            intruders = count_intruders(base_U, base_U)
            # sanity check, the model compared with itself has no intruders
            assert all(count == 0 for matrix in intruders.values() for count in matrix["counts"].values())
        model.eval()

        # always sample n_records, so the rng and the passages are the same as in full runs
        current_eval_records = rng.sample(eval_records, args.n_records)[:args.n_steps]
        n = len(current_eval_records)

        for i, record in enumerate(current_eval_records):
            accuracy, answers = knowledge_eval(tok, model, judge_tok, judge_model, record, cfg.grader,
                                               cfg.eval.qa_max_new_tokens)
            append_record(out_path, {"seq": s, "step": 0, "passage_idx": i, "unit_id": record["id"], "acc": accuracy,
                                     "answers": answers, "intruders": intruders})
            accs[(0, i)].append(accuracy)

        generator_cls = InlineSplitSelfEditGenerator if args.split_inline else KnowledgeSelfEditGenerator
        generator = generator_cls.from_config(tok, model, cfg.self_edit)
        expectation = KnowledgeExpectation(generator, tok, model, judge_tok, judge_model, cfg.lora_data_generation, cfg.grader,
                                                               cfg.eval.qa_max_new_tokens)
        expectation.trainer.pad_to_length = args.pad_to_length
        expectation.trainer.pad_token_id = tok.eos_token_id
        for i, record in enumerate(current_eval_records):
            raw_text, items, failed = generator.generate_valid(generator.build_prompt(record), expectation.MAX_ATTEMPTS_PER_SELF_EDIT)
            hit_limit = generator.last_hit_limit
            items = items if items is not None else []
            inputs, labels = expectation.build_ttt_data(record, items)
            lora_model = create_lora(model, cfg.lora_data_generation)
            expectation.trainer.train(model, inputs, labels, lr=lr,
                                      n_epochs=cfg.lora_data_generation.training.n_epochs)
            model = lora_model.merge_and_unload()
            n_scaled, model_U = None, None
            if scaling:
                model_U, scaled = scale_intruder_dimensions(reference_U, model, args.intruder_scale)
                n_scaled = len(scaled)
                if args.scale_against_base:
                    # each intruder is scaled once, its direction joins the reference so it is skipped later
                    for name, u in scaled.items():
                        reference_U[name] = torch.cat([reference_U[name], u], dim=1)
                else:
                    # only the intruders the next passage adds are scaled, so compare with this model
                    reference_U = model_U
            if args.count_intruders:
                intruders = count_intruders(base_U, model_U if model_U is not None else get_qv_singular_vectors(model))
            model.eval()
            generator.model = model
            expectation.model = model

            for j in range(n):
                accuracy, answers = knowledge_eval(tok, model, judge_tok, judge_model, current_eval_records[j], cfg.grader,
                                                               cfg.eval.qa_max_new_tokens)
                append_record(out_path, {"seq": s, "step": i+1, "passage_idx": j, 
                                         "unit_id": current_eval_records[j]["id"], "acc": accuracy, "n_items": len(items),
                                         "self_edit": items, "raw_text": raw_text, "hit_limit": hit_limit,
                                         "n_failed": len(failed), "answers": answers, "n_scaled": n_scaled,
                                         "intruders": intruders})
                accs[(i + 1, j)].append(accuracy)

        del model, lora_model, generator, expectation, base_U, reference_U, model_U
        torch.cuda.empty_cache()

    print(f"mean accuracy over {args.continual_repeat} sequences (rows: step, columns: passage)")
    for step in range(n + 1):
        print(f"step {step}: " + " ".join(f"{np.mean(accs[(step, j)]):.2f}" for j in range(n)))


if __name__ == "__main__":
    main()

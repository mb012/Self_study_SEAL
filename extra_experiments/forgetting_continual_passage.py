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
    parser.add_argument("--split_inline", action="store_true", help="also split self-edit items numbered on one line")
    parser.add_argument("--lr", default=None, type=float, help="test-time training lr, defaults to the config's")

    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    lr = args.lr or cfg.lora_data_generation.training.lr
    suffix = ("_split" if args.split_inline else "") + (f"_lr{args.lr:g}" if args.lr else "")
    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/passage_continual_{os.path.basename(model_id.rstrip('/'))}{suffix}.jsonl"
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    rng = random.Random(cfg.seed)

    eval_records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)

    accs = defaultdict(list)  # (step, passage_idx) 
    for s in tqdm(range(args.continual_repeat)):
        set_seed(cfg.seed + s)
        tok, model = load_model(device, model_id=model_id)
        model.eval()

        current_eval_records = rng.sample(eval_records, args.n_records)

        for i, record in enumerate(current_eval_records):
            accuracy, answers = knowledge_eval(tok, model, judge_tok, judge_model, record, cfg.grader,
                                               cfg.eval.qa_max_new_tokens)
            append_record(out_path, {"seq": s, "step": 0, "passage_idx": i, "unit_id": record["id"], "acc": accuracy,
                                     "answers": answers})
            accs[(0, i)].append(accuracy)

        generator_cls = InlineSplitSelfEditGenerator if args.split_inline else KnowledgeSelfEditGenerator
        generator = generator_cls.from_config(tok, model, cfg.self_edit)
        expectation = KnowledgeExpectation(generator, tok, model, judge_tok, judge_model, cfg.lora_data_generation, cfg.grader,
                                                               cfg.eval.qa_max_new_tokens)
        for i, record in enumerate(current_eval_records):
            raw_text, items, failed = generator.generate_valid(generator.build_prompt(record), expectation.MAX_ATTEMPTS_PER_SELF_EDIT)
            hit_limit = generator.last_hit_limit
            items = items if items is not None else []
            inputs, labels = expectation.build_ttt_data(record, items)
            lora_model = create_lora(model, cfg.lora_data_generation)
            expectation.trainer.train(model, inputs, labels, lr=lr,
                                      n_epochs=cfg.lora_data_generation.training.n_epochs)
            model = lora_model.merge_and_unload()
            model.eval()
            generator.model = model
            expectation.model = model

            for j in range(args.n_records):
                accuracy, answers = knowledge_eval(tok, model, judge_tok, judge_model, current_eval_records[j], cfg.grader,
                                                               cfg.eval.qa_max_new_tokens)
                append_record(out_path, {"seq": s, "step": i+1, "passage_idx": j, 
                                         "unit_id": current_eval_records[j]["id"], "acc": accuracy, "n_items": len(items),
                                         "self_edit": items, "raw_text": raw_text, "hit_limit": hit_limit,
                                         "n_failed": len(failed), "answers": answers})
                accs[(i + 1, j)].append(accuracy)

        del model, lora_model, generator, expectation
        torch.cuda.empty_cache()

    print(f"mean accuracy over {args.continual_repeat} sequences (rows: step, columns: passage)")
    for step in range(args.n_records + 1):
        print(f"step {step}: " + " ".join(f"{np.mean(accs[(step, j)]):.2f}" for j in range(args.n_records)))


if __name__ == "__main__":
    main()

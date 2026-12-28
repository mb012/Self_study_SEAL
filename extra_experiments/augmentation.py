import argparse
import os
from difflib import SequenceMatcher

import torch
import yaml
from tqdm import tqdm

from EM import KnowledgeExpectation
from knowledge_main import load_passages
from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.knowledge_eval import contains
from utils.utils import append_record, load_jsonl, load_model, set_seed, to_namespace

PROMPT = "Let's read the following passage and {task}\n\nPassage:\n{title}\n{context}\n\n{answer_header}:\n"
# condition: (task, answer header, max word overlap with the passage, above which the output counts as a copy)
REWRITES = {
    "paraphrase": ("rewrite it in different words. Keep every fact, but change the wording and the sentence "
                   "structure.", "Rewritten passage", 0.8),
    "shuffle": ("write it again with its sentences in a different order. Keep the original wording and every fact. "
                "Only change what the new order needs to read well, such as replacing a pronoun with the name it "
                "refers to.", "Reordered passage", 0.95),
    "paraphrase_shuffle": ("rewrite it in different words, presenting the facts in a different order. Keep every "
                           "fact, and make sure the result reads well on its own.", "Rewritten passage", 0.8),
}
# repeat trains on n identical copies of the passage, the same amount of text. self_edits trains on n self-edits
# sampled with SEAL's prompt and none picked, each self-edit one document
CONDITIONS = (*REWRITES, "repeat", "self_edits")
MAX_ROUNDS = 5    # rounds of n samples
COMPLETE_ENDINGS = (".", "!", "?", '"', "'", ")")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config_7b.yaml")
    parser.add_argument("--n_versions", type=int, default=5, help="rewrites of each passage per condition")
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    return parser.parse_args()


def parse_version(text, record, max_overlap):
    lines = text.strip().split("\n\n")[0].strip().split("\n")
    if lines[0].strip() == record["title"]:
        lines = lines[1:]
    text = " ".join(line.strip() for line in lines)
    words, original = text.split(), record["context"].split()
    if not text.endswith(COMPLETE_ENDINGS) or not 0.6 * len(original) <= len(words) <= 1.6 * len(original):
        return None
    if SequenceMatcher(None, words, original).ratio() > max_overlap:
        return None
    return text


@torch.no_grad()
def sample_valid(tok, model, prompt, n, max_new_tokens, cfg, parse, stop_strings=None):
    inputs = tok(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
    valid, n_failed = [], 0
    for _ in range(MAX_ROUNDS):
        outputs = model.generate(**inputs, do_sample=True, temperature=cfg.temperature, top_p=cfg.top_p,
                                 max_new_tokens=max_new_tokens, num_return_sequences=n, stop_strings=stop_strings,
                                 tokenizer=tok, pad_token_id=tok.pad_token_id)
        for ids in outputs[:, inputs["input_ids"].shape[-1]:]:
            parsed = parse(tok.decode(ids, skip_special_tokens=True))
            if parsed is None:
                n_failed += 1
            elif len(valid) < n:
                valid.append(parsed)
        if len(valid) == n:
            break
    return valid, n_failed


def generate_versions(tok, model, record, condition, n, cfg):
    if condition == "repeat":
        return [record["context"]], 0
    if condition == "self_edits":
        generator = KnowledgeSelfEditGenerator(tok, model)
        return sample_valid(tok, model, generator.build_prompt(record), n, cfg.max_new_tokens, cfg, generator.parse)
    task, answer_header, max_overlap = REWRITES[condition]
    prompt = PROMPT.format(task=task, title=record["title"], context=record["context"], answer_header=answer_header)
    max_new_tokens = int(1.6 * len(tok(record["context"])["input_ids"])) + 32
    return sample_valid(tok, model, prompt, n, max_new_tokens, cfg,
                        lambda text: parse_version(text, record, max_overlap), stop_strings=["\n\n"])


def to_documents(versions):
    # a self-edit is a list of statements, joined into one document like a rewrite
    return ["\n".join(version) if isinstance(version, list) else version for version in versions]


def training_documents(distinct, n, record):
    # too few valid rewrites are repeated, so every condition trains on n of them
    versions = [distinct[i % len(distinct)] for i in range(n)] if distinct else [record["context"]] * n
    return to_documents(versions)


def done_keys(path, key):
    return {key(r) for r in load_jsonl(path)} if os.path.exists(path) else set()


def main():
    args = parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    folder = f"{cfg.folder}/extra_experiments"
    os.makedirs(folder, exist_ok=True)
    records = load_passages(cfg.eval_file, cfg.eval.n_passages, cfg.seed)
    tok, model = load_model(device, model_id=cfg.model_id)

    # 1. rewrites of every passage, by the model that is then trained on them, saved so they can be read
    versions_path = f"{folder}/augmentation_versions.jsonl"
    done = done_keys(versions_path, lambda r: (r["unit_id"], r["condition"]))
    for condition in args.conditions:
        for record in tqdm(records, desc=f"{condition} versions"):
            if (record["id"], condition) not in done:
                set_seed(cfg.seed + record["id"])
                versions, n_failed = generate_versions(tok, model, record, condition, args.n_versions, cfg.self_edit)
                append_record(versions_path, {"unit_id": record["id"], "condition": condition,
                                              "versions": versions, "n_failed": n_failed})
    versions = {(r["unit_id"], r["condition"]): r["versions"] for r in load_jsonl(versions_path)}

    # 2. test-time training on the passage plus n rewrites, scored like the main table
    judge_tok, judge_model = load_model(device, model_id=cfg.eval.judge_model_id)
    expectation = KnowledgeExpectation(None, tok, model, judge_tok, judge_model, cfg.lora_data_generation, cfg.grader,
                                       cfg.eval.qa_max_new_tokens)
    for condition in args.conditions:
        path = f"{folder}/augmentation_{condition}.jsonl"
        done = done_keys(path, lambda r: r["unit_id"])
        for record in tqdm(records, desc=condition):
            if record["id"] in done:
                continue
            distinct = versions[(record["id"], condition)]
            documents = training_documents(distinct, args.n_versions, record)
            inputs, _ = expectation.build_ttt_data(record, documents)
            set_seed(cfg.seed + record["id"])
            reward = expectation.compute_reward(record, documents)
            text = " ".join(to_documents(distinct))
            append_record(path, {
                "unit_id": record["id"],
                "condition": condition,
                "n_distinct": len(distinct),
                "n_tokens": sum(ids.shape[-1] for ids in inputs),
                "coverage": sum(contains(text, q["answer"]) for q in record["questions"]) / len(record["questions"]),
                "reward": reward,
                **expectation.reward_details(),
            })
        rewards = [r["reward"] for r in load_jsonl(path)]
        print(f"{condition}: {sum(rewards) / len(rewards):.3f} over {len(rewards)} passages", flush=True)


if __name__ == "__main__":
    main()

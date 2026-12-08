import argparse
import os
from collections import defaultdict

import torch
import yaml
from datasets import load_dataset

from utils.utils import append_record, load_model, to_namespace

LETTERS = "ABCD"


def get_letter_token_id(tok, letter):
    ids = tok.encode(f" {letter}", add_special_tokens=False)
    assert len(ids) == 1
    return ids[0]


@torch.no_grad
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--model_id", default=None, help="defaults to cfg.model_id (the base model)")
    parser.add_argument("--batch_size", type=int, default=16)
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f))

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model_id = args.model_id or cfg.model_id
    out_dir = f"{cfg.folder}/extra_experiments"
    os.makedirs(out_dir, exist_ok=True)
    out_path = f"{out_dir}/mmlu_{os.path.basename(model_id.rstrip('/'))}.jsonl"
    if os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists")
    mmlu_dev, mmlu_test = load_dataset("cais/mmlu", "all", split=["dev", "test"])

    tok, model = load_model(device, model_id=model_id)
    tok.padding_side = "left"
    model.eval()

    prefix_prompt = "The following are multiple choice questions (with answers) about {}.\n\n"
    question_prompt = "{}\nA. {}\nB. {}\nC. {}\nD. {}\nAnswer:"
    letter_tokens = [get_letter_token_id(tok, l) for l in LETTERS]

    dev_examples = defaultdict(list)
    for dev_item in mmlu_dev:
        dev_examples[dev_item["subject"]].append(dev_item)

    prefixes = {}
    for subject, examples in dev_examples.items():
        prompt = prefix_prompt.format(subject.replace("_", " "))
        for ex in examples:
            prompt += question_prompt.format(ex["question"], *ex["choices"])
            prompt += " " + LETTERS[ex["answer"]] + "\n\n"
        prefixes[subject] = prompt

    prompts = []
    answers = []
    subjects = []
    for test_item in mmlu_test:
        prompt = prefixes[test_item["subject"]] + question_prompt.format(test_item["question"], *test_item["choices"])
        prompts += [prompt]
        answers += [test_item["answer"]]
        subjects += [test_item["subject"]]

    n_correct = 0
    for start in range(0, len(prompts), args.batch_size):
        prompt_batch = prompts[start:start + args.batch_size]
        answer_batch = answers[start:start + args.batch_size]
        subject_batch = subjects[start:start + args.batch_size]
        inputs = tok(prompt_batch, add_special_tokens=False, return_tensors="pt", padding=True).to(device)
        logits = model(**inputs, logits_to_keep=1, use_cache=False).logits[:, -1, :]
        preds = logits[:, letter_tokens].argmax(dim=-1).tolist()
        for pred, answer, subject in zip(preds, answer_batch, subject_batch):
            correct = pred == answer
            n_correct += correct
            append_record(out_path, {"subject": subject, "answer": answer,
                                     "pred": pred, "correct": correct})

    print(f"MMLU 5-shot accuracy ({model_id}): {n_correct / len(prompts):.3f}")


if __name__ == "__main__":
    main()

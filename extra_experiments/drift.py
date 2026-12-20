import torch

from extra_experiments.general_eval import INSTRUCTION, QUESTION, load_triviaqa


@torch.no_grad()
def completion_logprobs(model, input_ids, attention_mask, n):
    # log-probabilities over the vocabulary at the positions that predict the last n tokens
    position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
    logits = model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                   logits_to_keep=n + 1, use_cache=False).logits[:, :-1]
    return logits.float().log_softmax(-1)


class KLToStart:
    # KL(start || model) on answers the starting model samples for fixed TriviaQA questions,
    # summed over the answer tokens, with the exact KL over the vocabulary at each position
    def __init__(self, tok, model, seed, n=200, max_new_tokens=32, batch_size=32, skip=1000):
        # questions after the first `skip`, so they are not the ones TriviaQA accuracy is measured on
        _, questions, _ = load_triviaqa(skip + n, seed)
        questions = questions[skip:]
        padding_side, tok.padding_side = tok.padding_side, "left"
        torch.manual_seed(seed)
        self.batches = []
        for start in range(0, n, batch_size):
            prompts = [INSTRUCTION + QUESTION.format(q) for q in questions[start:start + batch_size]]
            inputs = tok(prompts, return_tensors="pt", padding=True).to(model.device)
            # plain sampling, so the answers follow the starting model's distribution
            outputs = model.generate(**inputs, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                                     repetition_penalty=1.0, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            completion = outputs[:, inputs["input_ids"].shape[1]:]
            is_eos = completion == tok.eos_token_id
            # keep the tokens up to and including the first EOS
            completion_mask = (is_eos.cumsum(-1) - is_eos.int()) == 0
            attention_mask = torch.cat([inputs["attention_mask"], completion_mask.long()], dim=1)
            start_logprobs = completion_logprobs(model, outputs, attention_mask, completion.shape[1])
            # kept on the CPU in half precision, about 2 GB for 200 answers of 32 tokens
            self.batches.append((outputs, attention_mask, completion_mask, start_logprobs.half().cpu()))
        tok.padding_side = padding_side

    def __call__(self, model):
        # per answer and per answer token, in nats
        total, answers, tokens = 0.0, 0, 0
        for input_ids, attention_mask, completion_mask, start_logprobs in self.batches:
            logprobs = completion_logprobs(model, input_ids, attention_mask, completion_mask.shape[1])
            start_logprobs = start_logprobs.to(logprobs.device).float()
            kl = (start_logprobs.exp() * (start_logprobs - logprobs)).sum(-1)
            total += (kl * completion_mask).sum().item()
            answers += len(input_ids)
            tokens += completion_mask.sum().item()
        return {"kl": total / answers, "kl_per_token": total / tokens}


def lora_factors(lora_model):
    # ΔW = B A for each LoRA module, with the scaling folded into B
    factors = {}
    for name, module in lora_model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            B = module.lora_B["default"].weight.detach().float() * module.scaling["default"]
            factors[name] = (B, module.lora_A["default"].weight.detach().float())
    return factors


def _overlap_sums(B_i, A_i, B_later, A_later):
    Q_in, Q_out = torch.linalg.qr(A_i.T).Q, torch.linalg.qr(B_i).Q
    later = ((B_later.T @ B_later) * (A_later @ A_later.T)).sum().item()  # ||B A||_F^2 without forming B A
    return {"later": later,
            "in": (B_later @ (A_later @ Q_in)).pow(2).sum().item(),
            "out": ((Q_out.T @ B_later) @ A_later).pow(2).sum().item(),
            # a random subspace of the same rank would catch this share
            "in_random": later * Q_in.shape[1] / Q_in.shape[0],
            "out_random": later * Q_out.shape[1] / Q_out.shape[0]}


def _later(steps, i, name):
    return (torch.cat([steps[j][name][0] for j in range(i + 1, len(steps))], dim=1),
            torch.cat([steps[j][name][1] for j in range(i + 1, len(steps))], dim=0))


@torch.no_grad()
def update_overlap(steps, other=None):
    # steps: lora_factors of each passage in order. For passage i, the share of the later updates that falls on
    # the input and output directions of i's own update, against two baselines: a random subspace of the same rank,
    # and the later updates of another sequence (unrelated passages), which shows what any two updates share
    records = []
    for i in range(len(steps) - 1):
        own = sum(((B.T @ B) * (A @ A.T)).sum().item() for B, A in steps[i].values())
        runs = {"": steps} | ({"_other": other} if other else {})
        record = {"passage_idx": i}
        for tag, later_steps in runs.items():
            totals = {}
            for name, (B_i, A_i) in steps[i].items():
                for key, value in _overlap_sums(B_i, A_i, *_later(later_steps, i, name)).items():
                    totals[key] = totals.get(key, 0.0) + value
            record |= {f"in_fraction{tag}": totals["in"] / totals["later"],
                       f"out_fraction{tag}": totals["out"] / totals["later"],
                       f"in_vs_own{tag}": (totals["in"] / own) ** 0.5,
                       f"later_vs_own{tag}": (totals["later"] / own) ** 0.5}
            if not tag:
                record |= {"in_fraction_random": totals["in_random"] / totals["later"],
                           "out_fraction_random": totals["out_random"] / totals["later"]}
        records.append(record)
    return records

import random
import numpy as np
import torch
import json
from types import SimpleNamespace
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model


def load_model(device, model_id):
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map=device
    )
    return tok, model

def append_record(path, record):
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")

def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def to_namespace(d, keep_as_dict=()):
    """Nested dicts to SimpleNamespaces, except keys in keep_as_dict."""
    if isinstance(d, dict):
        return SimpleNamespace(**{k: v if k in keep_as_dict else to_namespace(v, keep_as_dict) for k, v in d.items()})
    return d

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def create_lora(model, lora_cfg):
    return get_peft_model(
        model = model,
        peft_config = LoraConfig(
            r = lora_cfg.r,
            lora_alpha = lora_cfg.alpha,
            target_modules = lora_cfg.target_modules,
            task_type="CAUSAL_LM",
        ),
    )

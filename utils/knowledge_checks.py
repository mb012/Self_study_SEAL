import numpy as np
import torch
from tqdm import tqdm

from self_edit.knowledge_self_edit import KnowledgeSelfEditGenerator
from utils.utils import load_model, set_seed


def check_save(device, new_model, base_model):
    tok, model = load_model(device, model_id=base_model)
    my_tok, my_model = load_model(device, model_id=new_model)
    w_base = model.model.layers[0].mlp.down_proj.weight
    w_seal = my_model.model.layers[0].mlp.down_proj.weight
    assert not torch.equal(w_base, w_seal), "down_proj unchanged"
    w_base = model.model.embed_tokens.weight
    w_seal = my_model.model.embed_tokens.weight
    assert torch.equal(w_base, w_seal), "embed_tokens changed"


def check_model_edit(device, new_model, passages, cfg, repeat=5):
    tok, model = load_model(device, model_id=new_model)
    generator = KnowledgeSelfEditGenerator.from_config(tok, model, cfg.self_edit)
    set_seed(cfg.seed)

    none_num = 0
    n_items = []
    tokens_length = []
    hit_limit = 0
    example = None

    for passage in tqdm(passages):
        prompt = generator.build_prompt(passage)
        for _ in range(repeat):
            self_edit_ans = generator.generate(prompt)
            tokens_length.append(generator.last_n_tokens)
            hit_limit += generator.last_hit_limit
            parsed_text = generator.parse(self_edit_ans)
            if parsed_text is None:
                none_num += 1
                continue
            n_items.append(len(parsed_text))
            if example is None:
                example = self_edit_ans

    total = len(tokens_length)
    print(f"valid: {total - none_num}/{total}, hit limit: {hit_limit}/{total}")
    print(f"items:  mean {np.mean(n_items):.1f}, median {np.median(n_items)}")
    print(f"tokens: mean {np.mean(tokens_length):.0f}, median {np.median(tokens_length)}")
    print("example:\n" + (example or "(no valid self-edit)"))

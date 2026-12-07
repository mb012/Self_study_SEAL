from collections import Counter, defaultdict
import json

import torch
from tqdm import tqdm

from EM import ArcMaximization
from self_edit.arc_self_edit import ArcSelfEditGenerator
from utils.arc_data_edit import group_tasks
from utils.utils import load_jsonl, load_model, set_seed


def check_save(device, out_dir, base_model, path):
    tok, model = load_model(device, model_id=base_model)
    my_tok, my_model = load_model(device, model_id=out_dir)
    w_base = model.model.layers[0].mlp.down_proj.weight
    w_seal = my_model.model.layers[0].mlp.down_proj.weight
    assert not torch.equal(w_base, w_seal), "down_proj unchanged"
    w_base = model.model.layers[0].self_attn.k_proj.weight
    w_seal = my_model.model.layers[0].self_attn.k_proj.weight
    assert torch.equal(w_base, w_seal), "k_proj changed"

    records = ArcMaximization.select_records(load_jsonl(path))
    r = records[0]
    generator = ArcSelfEditGenerator(my_tok, my_model)
    self_edit_ans = generator.generate(r["self_edit_prompt"])
    json_self_edit = generator.parse(self_edit_ans)
    print("generated:", self_edit_ans)
    assert json_self_edit is not None


def check_model_edit(device, out_dir, tasks, repeat=20, seed=0):
    set_seed(seed)
    my_tok, my_model = load_model(device, model_id=out_dir)
    generator = ArcSelfEditGenerator(my_tok, my_model)
    groups = group_tasks(tasks)

    none_num = 0
    learning_rates = defaultdict(int)
    configs = Counter()
    for base_name, group in tqdm(list(groups.items())):
        full_self_edit_prompt = generator.build_prompt(group)
        for _ in range(repeat):
            self_edit_ans = generator.generate(full_self_edit_prompt)
            json_self_edit = generator.parse(self_edit_ans)
            if json_self_edit is None:
                none_num += 1
                continue
            lr = json_self_edit["training"]["learning_rate"]
            learning_rates[lr] += 1
            configs[json.dumps(json_self_edit, sort_keys=True)] += 1

    print("num of none:", none_num, "learning rates:", learning_rates)
    print("distinct configs:", len(configs))
    for cfg, n in configs.most_common(5):
        print(n, cfg)

    n_valid = sum(learning_rates.values())
    n_bad = sum(learning_rates[lr] for lr in (1.0, 0.1, 0.01))
    print(f"bad lr: {n_bad}/{n_valid} = {n_bad / n_valid:.1%}")

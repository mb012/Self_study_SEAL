from collections import defaultdict

import torch

from EM.maximization import Maximization
from utils.constants import IGNORE_INDEX


class KnowledgeMaximization(Maximization):

    @staticmethod
    def select_records(records):
        filtered_records = defaultdict(list)
        for rec in records:
            if rec["self_edit"] is None:
                continue
            filtered_records[rec["unit_id"]].append(rec)
        rewards = []
        for record_group in filtered_records.values():
            rewards.append(max(record_group, key=lambda r: r["reward"]))
        return rewards

    def build_rest_data(self, records):
        inputs, labels = [], []
        for r in records:
            model_ans = "\n".join(r["self_edit"])
            text = r["self_edit_prompt"] + model_ans + self.tok.eos_token
            tokens = self.tok(text, add_special_tokens=False, return_tensors="pt")['input_ids']
            prompt_tokens = self.tok(r["self_edit_prompt"], add_special_tokens=False, return_tensors="pt")['input_ids']
            assert torch.equal(tokens[:, :prompt_tokens.shape[1]], prompt_tokens)
            label = tokens.clone()
            label[:, :len(prompt_tokens[0])] = IGNORE_INDEX
            inputs.append(tokens)
            labels.append(label)
        return inputs, labels

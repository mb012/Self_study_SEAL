import torch

from EM.maximization import Maximization
from utils.constants import IGNORE_INDEX


class ArcMaximization(Maximization):
    END_OF_TURN = "<|eot_id|>"

    @staticmethod
    def select_records(records):
        return [r for r in records if r["reward"] == 1.0]

    def build_rest_data(self, records):
        inputs, labels = [], []
        for r in records:
            text = r["self_edit_prompt"] + r["model_ans"] + self.END_OF_TURN
            tokens = self.tok(text, add_special_tokens=False, return_tensors="pt")['input_ids']
            prompt_tokens = self.tok(r["self_edit_prompt"], add_special_tokens=False, return_tensors="pt")['input_ids']
            assert torch.equal(tokens[:, :prompt_tokens.shape[1]], prompt_tokens)
            label = tokens.clone()
            label[:, :len(prompt_tokens[0])] = IGNORE_INDEX
            inputs.append(tokens)
            labels.append(label)
        return inputs, labels

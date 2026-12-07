from abc import ABC, abstractmethod
import os
from collections import defaultdict

from tqdm import tqdm

from utils.utils import append_record, set_seed


class Expectation(ABC):
    """E step: sample self-edits for each unit and reward them."""
    MAX_ATTEMPTS_PER_SELF_EDIT = 5

    def __init__(self, generator):
        self.generator = generator

    @abstractmethod
    def split_units(self, data):
        """Return {unit_id: unit}."""

    @abstractmethod
    def build_ttt_data(self, unit, self_edit):
        """TTT data for the unit. Returns (inputs, labels)."""

    @abstractmethod
    def compute_reward(self, unit, self_edit):
        """TTT on the self-edit, score on the unit, undo."""

    def reward_details(self):
        """Extra fields to log for the last reward."""
        return {}

    def collect_data(self, data, path, n_self_edits, fixed_self_edit=None, seed=0):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists")
        set_seed(seed)

        rewards = defaultdict(list)
        max_attempts = self.MAX_ATTEMPTS_PER_SELF_EDIT * n_self_edits
        for unit_id, unit in tqdm(list(self.split_units(data).items())):
            prompt = self.generator.build_prompt(unit)
            n_valid = 0
            n_attempts = 0
            while n_valid < n_self_edits and n_attempts < max_attempts:
                if fixed_self_edit is not None:
                    answer, self_edit, failed = None, fixed_self_edit, []
                else:
                    answer, self_edit, failed = self.generator.generate_valid(prompt, max_attempts - n_attempts)

                n_attempts += len(failed)
                for failed_answer in failed:
                    append_record(path, {
                        "unit_id": unit_id,
                        "self_edit_prompt": prompt,
                        "model_ans": failed_answer,
                        "self_edit": None,
                        "reward": 0.0,
                    })
                if self_edit is None:
                    break

                n_attempts += 1
                n_valid += 1
                reward = self.compute_reward(unit, self_edit)
                rewards[unit_id].append(reward)
                append_record(path, {
                    "unit_id": unit_id,
                    "self_edit_prompt": prompt,
                    "model_ans": answer,
                    "self_edit": self_edit,
                    "reward": reward,
                    **self.reward_details(),
                })
            print("unit", unit_id, "n_valid", n_valid, "n_attempts", n_attempts)
        return rewards


import random

import torch

from utils.arc_data_edit import get_augmenters, get_test_time_train_data, group_tasks
from utils.arc_eval import arc_evaluate
from utils.constants import DATE_STRING, IGNORE_INDEX
from EM.expectation import Expectation
from trainer import Trainer
from utils.utils import create_lora

class ArcExpectation(Expectation):
    """ARC E step. A unit is one puzzle (all its test inputs)."""

    MAX_SEQ_LEN = 8192
    MAX_TTT_EXAMPLES = 250

    def __init__(self, generator, tok, model, representer, lora_cfg):
        super().__init__(generator)
        self.tok = tok
        self.model = model
        self.representer = representer
        self.lora_cfg = lora_cfg
        self.trainer = Trainer(lora_cfg.training)

    def split_units(self, tasks):
        return group_tasks(tasks)

    def build_ttt_data(self, unit, self_edit):
        task = unit[0]   # same training examples for the whole puzzle
        augmenters = self._augmenters(self_edit)
        train_on_all_tokens = self_edit["training"]["strategy"] == "train_using_all_tokens"

        train_tasks = (get_test_time_train_data(task, augmenters, n=1)
                       + get_test_time_train_data(task, augmenters, n=2))
        random.shuffle(train_tasks)

        inputs, labels = [], []
        for train_task in train_tasks:
            tokenized = self._tokenize(train_task)
            if tokenized is None:
                continue
            full, prompt_len = tokenized
            label = full.clone()
            if not train_on_all_tokens:
                label[:, :prompt_len] = IGNORE_INDEX
            inputs.append(full)
            labels.append(label)
            if len(inputs) >= self.MAX_TTT_EXAMPLES:
                break
        return inputs, labels

    @staticmethod
    def _augmenters(self_edit):
        augmentation_config = self_edit["data_generation"]
        return get_augmenters(
            include_basic=augmentation_config["use_basic_augmentations"],
            include_size=augmentation_config["use_size_augmentations"],
            include_chain=augmentation_config["use_chain_augmentations"],
            include_repeat=augmentation_config["use_repeat_augmentations"],
            include_concat=False
        )

    def _tokenize(self, train_task):
        """Return (tokens, prompt length), or None if too long."""
        prompt_messages, answer_message = self.representer.encode(train_task)
        if prompt_messages is None or answer_message is None:
            return None
        full = self.tok.apply_chat_template(prompt_messages + [answer_message], add_generation_prompt=False,
                                            return_tensors="pt", date_string=DATE_STRING)["input_ids"]
        if len(full[0]) > self.MAX_SEQ_LEN:
            return None
        prompt = self.tok.apply_chat_template(prompt_messages, add_generation_prompt=True,
                                              return_tensors="pt", date_string=DATE_STRING)["input_ids"]
        assert torch.equal(full[:, :prompt.shape[1]], prompt)
        return full, prompt.shape[1]

    def compute_reward(self, unit, self_edit):
        inputs, labels = self.build_ttt_data(unit, self_edit)
        training_config = self_edit["training"]
        lora_model = create_lora(self.model, self.lora_cfg)
        self.trainer.train(self.model, inputs, labels,
                           lr=training_config["learning_rate"], n_epochs=training_config["num_train_epochs"])
        reward = float(arc_evaluate(self.tok, self.model, self.representer, unit) == 1.0)
        lora_model.unload()
        return reward

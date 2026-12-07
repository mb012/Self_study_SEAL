import json

from original_seal.utils.prompt import system_message, self_edit_prompt
from self_edit.self_edit import SelfEditGenerator


class ArcSelfEditGenerator(SelfEditGenerator):
    VALID_STRATEGIES = ("train_using_all_tokens", "train_using_output_tokens")
    AUG_KEYS = ("use_basic_augmentations", "use_size_augmentations",
                "use_chain_augmentations", "use_repeat_augmentations")

    def build_prompt(self, unit):
        task = unit[0]   # same training examples for the whole puzzle
        C = self._format_examples(task.serialize()['train'])
        return ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            f"{system_message}<|eot_id|>"
            "<|start_header_id|>user<|end_header_id|>\n\n"
            f"{C+self_edit_prompt}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n")

    @staticmethod
    def _format_examples(x):
        prompt = ""
        for sample in x:
            prompt += "Input:\n"
            prompt += "\n".join(" ".join(str(c) for c in row) for row in sample['input'])
            prompt += "\n\n"

            if "output" in sample.keys():
                prompt += "Output:\n"
                prompt += "\n".join(" ".join(str(c) for c in row) for row in sample['output'])
                prompt += "\n\n"

        prompt += "------"
        prompt += "\n\n"
        return prompt

    def parse(self, text):
        try:
            cfg = json.loads(text)
        except json.JSONDecodeError:
            return None

        try:
            data_gen = cfg["data_generation"]
            training = cfg["training"]
            if not isinstance(data_gen, dict) or not isinstance(training, dict):
                return None
            if not all(isinstance(data_gen[k], bool) for k in self.AUG_KEYS):
                return None

            if training["strategy"] not in self.VALID_STRATEGIES:
                return None

            epochs = training["num_train_epochs"]
            if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 0:
                return None

            lr = training["learning_rate"]
            if isinstance(lr, bool) or not isinstance(lr, (int, float)) or lr <= 0:
                return None

        except (KeyError, TypeError):
            return None

        return cfg

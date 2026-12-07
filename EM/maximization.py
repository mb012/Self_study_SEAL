from abc import ABC, abstractmethod

from trainer import Trainer
from utils.utils import create_lora, load_jsonl


class Maximization(ABC):
    """M step: fine-tune the model on the selected self-edits."""

    def __init__(self, tok, model, lora_cfg):
        self.tok = tok
        self.model = model
        self.lora_cfg = lora_cfg
        self.trainer = Trainer(lora_cfg.training)

    @staticmethod
    @abstractmethod
    def select_records(records):
        """Return the E-step records to train on."""

    def get_rest_data(self, path):
        records = load_jsonl(path)
        return self.select_records(records)

    @abstractmethod
    def build_rest_data(self, records):
        """Prompt + self-edit tokens, loss only on the self-edit."""

    def optimize(self, path, out_dir):
        inputs, labels = self.build_rest_data(self.get_rest_data(path))
        lora_model = create_lora(self.model, self.lora_cfg)
        self.trainer.train(lora_model, inputs, labels,
                           lr=self.lora_cfg.training.lr, n_epochs=self.lora_cfg.training.n_epochs)
        merged = lora_model.merge_and_unload()
        merged.save_pretrained(out_dir)
        self.tok.save_pretrained(out_dir)

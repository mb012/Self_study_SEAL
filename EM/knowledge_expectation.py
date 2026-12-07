import numpy as np

from EM.expectation import Expectation
from trainer import Trainer
from utils.utils import create_lora
from utils.knowledge_eval import knowledge_eval

class KnowledgeExpectation(Expectation):
    """Knowledge E step."""

    def __init__(self, generator, tok, model, judge_tok, judge_model, lora_cfg, grader, qa_max_new_tokens):
        super().__init__(generator)
        self.tok = tok
        self.model = model
        self.judge_tok = judge_tok
        self.judge_model = judge_model
        self.lora_cfg = lora_cfg
        self.grader = grader
        self.qa_max_new_tokens = qa_max_new_tokens
        self.trainer = Trainer(lora_cfg.training)

    def split_units(self, records):
        return {r["id"]: r for r in records}

    def build_ttt_data(self, unit, self_edit):
        title = unit["title"]
        documents = [f"{title}\n{item}" for item in self_edit] + [f"{title}\n{unit['context']}"]
        inputs, labels = [], []
        for doc in documents:
            ids = self.tok(doc + self.tok.eos_token, add_special_tokens=False, return_tensors="pt")["input_ids"]
            inputs.append(ids)
            labels.append(ids.clone())
        return inputs, labels

    def compute_reward(self, unit, self_edit):
        inputs, labels = self.build_ttt_data(unit, self_edit)
        rewards = []
        self.last_answers = []
        for _ in range(self.lora_cfg.n_reward_runs):
            lora_model = create_lora(self.model, self.lora_cfg)
            self.trainer.train(self.model, inputs, labels,
                            lr=self.lora_cfg.training.lr, n_epochs=self.lora_cfg.training.n_epochs)
            self.model.eval()
            mean, answers = knowledge_eval(self.tok,
                                            self.model,
                                            self.judge_tok,
                                            self.judge_model,
                                            unit,
                                            self.grader,
                                            self.qa_max_new_tokens)
            lora_model.unload()
            rewards += [mean]
            self.last_answers.append([{k: a[k] for k in ("question", "gt_answer", "answer", "raw_output", "grade")}
                                      for a in answers])
        self.last_run_rewards = rewards
        return np.array(rewards).mean()

    def reward_details(self):
        return {"run_rewards": self.last_run_rewards, "answers": self.last_answers}

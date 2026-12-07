from abc import ABC, abstractmethod


class SelfEditGenerator(ABC):
    def __init__(self, tok, model, temperature=0.8, max_new_tokens=128, top_p=None):
        self.tok = tok
        self.model = model
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens
        self.top_p = top_p

    @abstractmethod
    def build_prompt(self, unit):
        """Self-edit prompt for one unit."""

    @abstractmethod
    def parse(self, text):
        """Return the parsed self-edit if valid, else None."""

    def generate(self, prompt, do_sample=True):
        inputs = self.tok(prompt, add_special_tokens=False, return_tensors="pt").to(self.model.device)
        sampling = {"temperature": self.temperature}
        if self.top_p is not None:
            sampling["top_p"] = self.top_p
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=do_sample, **sampling)
        new_ids = output[0][inputs["input_ids"].shape[-1]:]
        self.last_n_tokens = len(new_ids)
        self.last_hit_limit = self.last_n_tokens >= self.max_new_tokens
        return self.tok.decode(new_ids, skip_special_tokens=True)

    def generate_valid(self, prompt, max_attempts, do_sample=True):
        failed = []
        for _ in range(max_attempts):
            text = self.generate(prompt, do_sample=do_sample)
            parsed = self.parse(text)
            if parsed is not None:
                return text, parsed, failed
            failed.append(text)
        return None, None, failed

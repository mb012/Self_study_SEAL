import re

from original_seal.utils.prompt import MAKE_SQUAD_DATA
from self_edit.self_edit import SelfEditGenerator


class KnowledgeSelfEditGenerator(SelfEditGenerator):
    ITEM = re.compile(r"^(\d+\.|-)\s+\S")    # "3. text" or "- text"
    COMPLETE_ENDINGS = (".", "!", "?", '"', "'", ")")

    @classmethod
    def from_config(cls, tok, model, cfg):
        return cls(tok, model, temperature=cfg.temperature, top_p=cfg.top_p, max_new_tokens=cfg.max_new_tokens)

    def build_prompt(self, unit):
        title, context = unit["title"], unit["context"]
        return MAKE_SQUAD_DATA.format(title=title, context=context)


    def parse(self, text):
        items = []
        for line in text.split("\n"):
            line = line.strip()
            if not line:
                continue
            match = self.ITEM.match(line)
            if match is None:
                if items:
                    break
                continue
            items.append(line)
        if items and not items[-1].endswith(self.COMPLETE_ENDINGS):
            items = items[:-1]
        return items or None
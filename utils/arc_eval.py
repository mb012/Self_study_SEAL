import torch

from utils.arc_data_edit import group_tasks
from utils.constants import DATE_STRING


def arc_evaluate(tok, model, representer, tasks):
    model.eval()
    accuracy = 0
    for t in tasks:
        prompt_messages, answer_message = representer.encode(t)
        if prompt_messages is None or answer_message is None:
            continue
        tokens = tok.apply_chat_template(prompt_messages, add_generation_prompt=True, return_tensors="pt", date_string=DATE_STRING)["input_ids"].to(model.device)
        answer_tokens = tok(answer_message["content"], return_tensors="pt")["input_ids"]
        with torch.no_grad():
            res = model.generate(tokens, max_new_tokens=answer_tokens.shape[1]+5, do_sample=False)
        model_answer = res[:, tokens.shape[1]:]
        model_answer = tok.decode(model_answer[0], skip_special_tokens=True)
        accuracy += model_answer.strip()==answer_message['content'].strip()
    accuracy = accuracy / len(tasks)
    model.train()
    return accuracy

def icl_eval(tok, model, representer, tasks):
    groups = group_tasks(tasks)
    scores = {name: float(arc_evaluate(tok, model, representer, g) == 1.0) for name, g in groups.items()}
    print("ICL accuracy", sum(scores.values()) / len(scores), scores)
    return scores

def summarize(name, rewards):
    all_r = [r for rs in rewards.values() for r in rs]
    print(f"{name}: {sum(all_r):.0f}/{len(all_r)} = {sum(all_r) / len(all_r):.1%}")
    for task_name, rs in rewards.items():
        print(f"{task_name}: {sum(rs):.0f}/{len(rs)}")




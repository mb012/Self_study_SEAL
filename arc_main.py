import argparse
import os

import torch
import yaml

from EM import ArcExpectation, ArcMaximization
from original_seal.arclib.arc import read_tasks_from_single_file
from original_seal.arclib.messagers import GPTTextMessageRepresenterV2
from original_seal.arclib.representers import TextTaskRepresenter, TextExampleRepresenter, PythonListGridRepresenter
from self_edit.arc_self_edit import ArcSelfEditGenerator
from utils.arc_checks import check_save, check_model_edit
from utils.arc_eval import icl_eval, summarize
from utils.utils import load_model, set_seed, to_namespace




def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/arc_config.yaml")
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = to_namespace(yaml.safe_load(f), keep_as_dict=("oracle_cfg",))   # self-edits are dicts
    set_seed(cfg.seed)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    folder = cfg.folder
    os.makedirs(folder, exist_ok=True)
    path = f"{folder}/oracle_results.jsonl" if cfg.oracle else f"{folder}/rest_em_data.jsonl"
    out_dir = f"{folder}/seal_model"

    tok, model = load_model(device, model_id=cfg.model_id)

    tasks = read_tasks_from_single_file(
        challenge_file=cfg.train_tasks.challenge_file,
        solution_file=cfg.train_tasks.solution_file,
    )
    eval_tasks = read_tasks_from_single_file(
        challenge_file=cfg.eval_tasks.challenge_file,
        solution_file=cfg.eval_tasks.solution_file,
    )
    representer = GPTTextMessageRepresenterV2(
        task_representer=TextTaskRepresenter(
            example_representer=TextExampleRepresenter(
                io_sep=" -> ", input_header="", output_header="",
                output_footer="#", grid_representer=PythonListGridRepresenter(),
            )
        )
    )

    if cfg.mode == "E":
        icl_eval(tok, model, representer, tasks)
        expectation = ArcExpectation(ArcSelfEditGenerator(tok, model), tok, model, representer, cfg.lora_data_generation)
        expectation.collect_data(tasks, path, cfg.n_self_edits,
                                 fixed_self_edit=cfg.oracle_cfg if cfg.oracle else None, seed=cfg.seed)
    elif cfg.mode == "M":
        maximization = ArcMaximization(tok, model, cfg.lora_model_optimization)
        maximization.optimize(path, out_dir)
    elif cfg.mode == "check":
        check_save(device, out_dir, cfg.model_id, path)
        check_model_edit(device, out_dir, tasks)
    elif cfg.mode == "eval":
        if not os.path.isdir(out_dir):
            raise FileNotFoundError(f"SEAL model folder {out_dir} not found; run mode 'M' first")
        # Row 1: ICL
        icl_eval(tok, model, representer, eval_tasks)
        # Row 2: base model self-edits
        expectation = ArcExpectation(ArcSelfEditGenerator(tok, model), tok, model, representer, cfg.lora_data_generation)
        base_rewards = expectation.collect_data(eval_tasks, f"{folder}/eval_base_self_edits_seed{cfg.seed}.jsonl",
                                                cfg.n_self_edits_eval, seed=cfg.seed)
        # Row 4: oracle config
        oracle_rewards = expectation.collect_data(eval_tasks, f"{folder}/eval_oracle_seed{cfg.seed}.jsonl",
                                                  cfg.n_oracle_eval, fixed_self_edit=cfg.oracle_cfg, seed=cfg.seed)
        # Row 3: SEAL self-edits, with the SEAL model
        del model, expectation
        torch.cuda.empty_cache()
        seal_tok, seal_model = load_model(device, model_id=out_dir)
        seal_expectation = ArcExpectation(ArcSelfEditGenerator(seal_tok, seal_model), seal_tok, seal_model,
                                          representer, cfg.lora_data_generation)
        seal_rewards = seal_expectation.collect_data(eval_tasks, f"{folder}/eval_seal_self_edits_seed{cfg.seed}.jsonl",
                                                     cfg.n_self_edits_eval, seed=cfg.seed)

        summarize("Base self-edits", base_rewards)
        summarize("SEAL self-edits", seal_rewards)
        summarize("Oracle", oracle_rewards)







if __name__ == "__main__":
    main()

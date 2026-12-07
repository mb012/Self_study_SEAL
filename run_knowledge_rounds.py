import argparse
import os
import subprocess
import sys
import time

import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/knowledge_config.yaml")
    parser.add_argument("--rounds", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    folder = cfg["folder"]
    os.makedirs(f"{folder}/logs", exist_ok=True)
    step_config = f"{folder}/config.yaml"

    steps = [(r, mode) for r in args.rounds for mode in ("E", "M", "check")]
    steps.append((args.rounds[-1], "eval"))

    for r, mode in steps:
        name = f"round{r}_{mode}"
        done = f"{folder}/logs/{name}_done.txt"
        if os.path.exists(done):
            print(name, "already done")
            continue
        print(time.strftime("%H:%M"), name)
        cfg["round"], cfg["mode"] = r, mode
        with open(step_config, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        cmd = [sys.executable, "-u", "knowledge_main.py", "--config", step_config]
        with open(f"{folder}/logs/{name}.txt", "w") as log:
            result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            sys.exit(f"{name} failed, see {folder}/logs/{name}.txt")
        open(done, "w").close()
    print(time.strftime("%H:%M"), "done")


if __name__ == "__main__":
    main()

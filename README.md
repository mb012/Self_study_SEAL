# Self study: SEAL reimplementation

My reimplementation of [Self-Adapting Language Models (SEAL)](https://arxiv.org/abs/2506.10943).

In SEAL the model writes its own training data ("self-edits"), gets fine-tuned on it, and is rewarded by how well it does after the update. The outer loop is ReST-EM. It samples self-edits, keeps the ones with the best reward, fine-tunes the model on them and repeats.

I implemented both parts of the paper:
- **ARC** (few-shot abstract reasoning): the self-edit is a config that chooses data augmentations and training hyperparameters for test-time training.
- **Knowledge incorporation** (SQuAD): the self-edit is a list of implications of a passage. The model is fine-tuned on them and then has to answer questions about the passage without seeing it.

## Structure

```
EM/                    E step (collect self-edits + rewards) and M step (fine-tune on the best ones)
                       base classes + ARC and knowledge versions
self_edit/             self-edit generators: build the prompt, sample, parse
trainer.py             small training loop for the LoRA runs
utils/                 evaluation, data, sanity checks
configs/               one yaml per task
arc_main.py            ARC: modes E / M / check / eval
knowledge_main.py      knowledge: modes E / M / check / eval, per round
run_knowledge_rounds.py  runs the knowledge rounds (E, M, check for each round, then eval)
extra_experiments/     experiments not in the paper, and rescoring the authors' self-edits
original_seal/         code taken from the authors' repo (ARC data handling, prompts)
```

The shared logic is in the base classes (`Expectation`, `Maximization`, `SelfEditGenerator`), and each task only implements its own parts (prompt, parsing, test-time training data, reward, which records to keep).

## Reproduced results

### ARC (Llama-3.2-1B-Instruct)

| | Accuracy |
|---|---|
| Base model self-edits (no RL) | 8% |
| SEAL | 57% |
| Oracle TTT config | 70% |

The paper reports 20% / 72.5% / 100%, with a different evaluation (see below).

### Knowledge incorporation (Qwen2.5-3B, 100 SQuAD validation passages, Qwen2.5-14B-Instruct as judge)

| | My self-edits | Authors' self-edits |
|---|---|---|
| No adaptation | 22.2 | |
| Train on passage only | 31.2 | |
| Passage + base model self-edits | 39.9 | 40.4 |
| Passage + SEAL self-edits (1 round) | 45.8 | 43.1 |
| Passage + SEAL self-edits (2 rounds) | 44.9 | 42.8 |
| Passage + GPT-4.1 self-edits (84 passages) | 43.8 | |

The GPT-4.1 self-edits and the authors' self-edits are taken from the authors' repo and scored with my test-time training and judge. My pipeline scores their base self-edits the same as mine, so the setups match.

SEAL vs base self-edits on the same passages: +5.0 ± 1.9 (paper, 3B: +5.1). On the 84 GPT-4.1 passages SEAL scores 45.8, the same as GPT-4.1 within noise (−1.9 ± 2.4). The absolute numbers are not comparable to the paper due to implementation differences (see below).

## Extra experiments

Additional experiments that are not in the paper, all on the knowledge task.

**Content or extra training?** Training on the passage repeated as many times as there are items in a base self-edit is barely better than training on it once. The gain from self-edits comes from what they say, not from more training steps.

**What SEAL learned.** SEAL self-edits contain the gold answer much more often than base self-edits (73% vs 55%), at the same length. It learned to restate the specific facts of the passage.

**One round or two?** The round 1 model already gets the full gain, and round 2 adds nothing. The authors' self-edits show the same, round 1 and round 2 score the same in my pipeline. In the paper (7B) round 2 still adds about 3 points. They give no per-round numbers for 3B. After round 1 the self-edits of a passage are more alike, so best-of-5 has less to choose from and the round 2 signal is weaker against the same noise.

**Effect on general knowledge.** The SEAL training rounds fine-tune the model on its best self-edits, which could hurt what it already knows. It does not. MMLU (5-shot) stays the same after round 1 and drops by only half a point after round 2 (`extra_experiments/forgetting_mmlu.py`).

**Learning passages one after the other.** Here the model learns a series of passages, and each update is merged into the weights before the next one (`extra_experiments/forgetting_continual_passage.py`). Earlier passages are forgotten, and the damage goes further. Each merged update also hurts passages the model has not trained on yet, and its self-edits get shorter, so later passages are learned worse. The SEAL model forgets as much as the base model. With a ten times smaller learning rate (`--lr 1e-4`) nothing is forgotten and the self-edits stay full, but each passage is learned much less. In the end the base model knows a little more than at the start, while with the larger learning rate it knows less. So the damage comes from the strong updates, not from learning many passages.

![Learning passages one after the other](figures/continual_forgetting.png)

**Reward noise.** The same self-edit trained several times gets quite different scores, and even after averaging 3 runs this noise is about as large as the real quality differences between the self-edits of one passage. So each best-of-5 pick is noisy. With 20 passages per round SEAL did not beat the base model, with 50 it did. In `extra_experiments/ttt_noise.py` I fixed the two sources of randomness in test-time training separately (20 passages × 5 runs):

| Random | Run-to-run std |
|---|---|
| Nothing | 0.000 |
| LoRA init only | 0.179 |
| Document order only | 0.212 |
| Both | 0.216 |

Either source alone gives almost all the noise, so fixing one of them does not help.

## Differences from the paper

ARC
- One greedy prediction on the original test input instead of voting over augmented test inputs.
- A task counts as solved only if all its test inputs are correct.
- Invalid self-edits are sampled again instead of being trained with 0 epochs.

Knowledge incorporation
- Judge: Qwen2.5-14B-Instruct instead of GPT-4.1.
- 100 evaluation passages instead of 200, and 3 test-time training runs per self-edit in evaluation instead of 1 (training uses 3 in both).
- Test-time training on the parsed items (one document per item, plus the passage) instead of the raw completion.

## Credit

The code in `original_seal/`, `data/filter_dataset.py` and the prompts are from the authors' repo ([Continual-Intelligence/SEAL](https://github.com/Continual-Intelligence/SEAL), MIT license).

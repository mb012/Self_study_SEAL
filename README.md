# Self study: SEAL reimplementation

My reimplementation of [Self-Adapting Language Models (SEAL)](https://arxiv.org/abs/2506.10943).

In SEAL the model writes its own training data ("self-edits"), gets fine-tuned on it, and is rewarded by how well it does after the update. The outer loop is ReST-EM. It samples self-edits, keeps the ones with the best reward, fine-tunes the model on them and repeats.

I implemented all three parts of the paper:
- **ARC** (few-shot abstract reasoning): the self-edit is a config that chooses data augmentations and training hyperparameters for test-time training.
- **Knowledge incorporation** (SQuAD): the self-edit is a list of implications of a passage. The model is fine-tuned on them and then has to answer questions about the passage without seeing it.
- **Continual learning** (SQuAD): the model learns passages one after the other, and each update stays in the weights.

## Structure

```
EM/                    E step (collect self-edits + rewards) and M step (fine-tune on the best ones)
                       base classes + ARC and knowledge versions
self_edit/             self-edit generators: build the prompt, sample, parse
trainer.py             small training loop for the LoRA runs
utils/                 evaluation, data, sanity checks
configs/               one yaml per task, and one for the 7B knowledge runs
arc_main.py            ARC: modes E / M / check / eval
knowledge_main.py      knowledge: modes E / M / check / eval, per round
run_knowledge_rounds.py  runs the knowledge rounds (E, M, check for each round, then eval)
extra_experiments/     continual learning, experiments not in the paper, rescoring the authors' self-edits
original_seal/         code taken from the authors' repo (ARC data handling, prompts)
figures/               figures of this README and the script that makes them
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

**Effect on general knowledge.** The SEAL training rounds fine-tune the model on its best self-edits, which could hurt what it already knows. It does not. MMLU (5-shot) stays the same after round 1 and drops by only half a point after round 2.

**Reward noise.** The same self-edit trained several times gets quite different scores, and even after averaging 3 runs this noise is about as large as the real quality differences between the self-edits of one passage. So each best-of-5 pick is noisy. With 20 passages per round SEAL did not beat the base model, with 50 it did. I fixed the two sources of randomness in test-time training separately (20 passages × 5 runs):

| Random | Run-to-run std |
|---|---|
| Nothing | 0.000 |
| LoRA init only | 0.179 |
| Document order only | 0.212 |
| Both | 0.216 |

Either source alone gives almost all the noise, so fixing one of them does not help.

## Continual learning

Here the model learns 8 passages one after the other. For each passage it writes one self-edit and trains on it, and the update is merged into the weights before the next passage. After every step all 8 passages are evaluated. This follows the continual learning experiment of the paper (Figure 6), with 64 sequences of random passages, the same for every model.

**Every model forgets.** With the paper's learning rate a passage is learned right after training on it and then forgotten over the next steps. Each update also hurts passages the model has not trained on yet. In the end every model knows less than at the start, at 3B and at 7B, with and without SEAL. The authors' figure shows the same pattern, with higher scores overall, already before any training.

![Learning passages one after the other](figures/continual_all_models.png)

*Each row is the accuracy on all 8 passages after training on the passages so far, averaged over 64 sequences. The boxed cell is the passage just trained on, cells below it are passages trained earlier and italic cells are passages not trained yet. All runs use the paper's learning rate (1e-3). My answers are graded by Qwen2.5-14B-Instruct and the authors' by GPT-4.1, so compare the pattern and not single cells. The authors only evaluated passages already trained (gray).*

**My model or my code?** To find where the gap to the paper comes from, I ran the authors' released SEAL model in my code, and my 7B SEAL model in the authors' code with my judge.

| | Before | Just trained − before | End − before |
|---|---|---|---|
| My model, my code | 0.26 | +0.10 | −0.05 |
| Authors' model, my code | 0.26 | +0.07 | −0.05 |
| My model, authors' code | 0.25 | +0.11 | −0.03 |
| Authors' figure | 0.31 | +0.11 | −0.06 |

Neither swap closes the gap, and all differences are within noise. The gap starts before any training, so it most likely comes from the judge (GPT-4.1 in the paper) or the random passages.

**A smaller learning rate.** With half the learning rate (5e-4) most of the forgetting goes away. Each passage is learned at least as well, passages not trained yet are barely hurt, and both models end better than they started. The self-edits also stay long. With the larger learning rate they get shorter along the sequence, so later passages get less training data. Going five times lower (1e-4) removes almost all the forgetting, but each passage is also learned much less, and SEAL ends below where it ends with 5e-4.

**SEAL vs base.** At the smaller learning rate SEAL learns each passage clearly better than the base model, by about 5 points right after training. The advantage is largest on the first passage, where the model is still unchanged like in SEAL's training. There SEAL is about 10 points ahead of base, and on later passages only about 4. It also seems to forget more, and after all 8 passages the difference is small and within noise. SEAL's reward only looks at the model right after a single update, so nothing in its training asks for knowledge that lasts.

**Why the advantage shrinks.** After the first passage the model is no longer the one SEAL was trained on. Both the model that writes the self-edit and the model that is trained on it have changed. To separate the two I reran passages 2 to 8 with self-edits written by the original SEAL model, and trained each self-edit again on the original model instead of the changed one. The table shows the average gain on passages 2 to 8 for SEAL at 5e-4.

| Self-edit written by | Trained on the changed model | Trained on the original model |
|---|---|---|
| Changed model | 0.18 ± 0.01 | 0.20 ± 0.01 |
| Original model | 0.20 ± 0.01 | 0.21 ± 0.01 |

The changed model writes slightly worse self-edits and also learns from them slightly worse, by about 2 points each.

**Intruder dimensions.** [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) showed that LoRA adds new high-ranking directions to the weights, called intruder dimensions, and that scaling down the strongest one in each matrix after a fine-tune reduces forgetting. In its continual learning experiment, with six complete datasets trained one after the other, it also linked the loss of earlier tasks to them, but only counted them there. My setting is different, each update is a LoRA on the q and v matrices trained on a single passage, a much smaller change than a fine-tune on a whole dataset. I counted intruders after every passage, top singular vectors with similarity below 0.5 to all original ones. They grow with every passage, and the smaller learning rate cuts them about five times, together with the forgetting. SEAL has more than base mostly because its longer self-edits give more training documents.

**Scaling them down.** To test whether intruders cause the forgetting I applied the paper's scaling (λ = 0.3) after every passage at lr 5e-4, in two experiments. In the first, intruders are identified against the model before the passage, which affects 1 to 4 of the 56 q and v matrices at each step. This catches the new ones of each passage, but small changes that build up over several passages are missed, and about two thirds of the intruders remain. In the second, they are identified against the original weights, which affects 4 to 7 matrices at each step and removes most of them. In both, learning and forgetting do not change. With the second, TriviaQA and MMLU also drop as much as without scaling. The paper fine-tuned on large task datasets, which add a few strong new directions to the weights. Here a passage at 5e-4 barely moves the top singular vectors, so the facts that are lost seem to sit outside them, where the scaling does not reach.

![Qwen2.5-7B at different learning rates](figures/continual_learning_rates.png)

*Top, the same heatmaps for the 7B base and SEAL round 2 models at 1e-3 and 5e-4, and for SEAL round 2 at 1e-4. Bottom left, how much better SEAL is than base. Both models get the same 64 sequences, so for each sequence I subtract the base accuracy from the SEAL accuracy, once for the passage just trained on (the boxed cells) and once after all 8 passages (the last row). Hollow is lr 1e-3, filled is 5e-4. Bottom middle, the number of statements in each self-edit along the sequence. Bottom right, the number of intruder dimensions in the merged weights. Dotted is SEAL at 1e-4. Error bars and bands are one standard error over the 64 sequences. Answers are graded by Qwen2.5-14B-Instruct.*

**Older knowledge.** The updates also hurt what the model knew before. I tested MMLU, TriviaQA and questions on the passages SEAL was trained on. Recalled facts suffer much more than MMLU, where the model only has to pick the right option. The TriviaQA answers keep their length, so this is real forgetting and not a change in answer style. The passages of the sequence itself are forgotten the most.

| | Start | Change after 8 passages | Relative | Change with intruder scaling | Relative with intruder scaling |
|---|---|---|---|---|---|
| Passages of the sequence | 0.45 | −0.11 | −23 ± 3% | −0.10 | −23 ± 2% |
| SEAL training passages | 0.26 | −0.04 | −16 ± 5% | −0.02 | −7 ± 3% |
| TriviaQA (5-shot) | 0.52 | −0.08 | −15 ± 3% | −0.07 | −14 ± 3% |
| MMLU (5-shot) | 0.74 | −0.02 | −3 ± 0.2% | −0.02 | −3 ± 0.2% |

SEAL round 2 at 5e-4. For the passages of the sequence, start is the score on each passage right after training on it, and the change is how much of that is lost by the end of the sequence. The last passage is left out since nothing is trained after it. This row uses 64 sequences, the others 8. ± is one standard error over the sequences.

**Do the updates overwrite each other?** An update could also erase an earlier passage by changing the same directions in the weights. A LoRA update ΔW = BA reads its input from the directions of A and writes its output to the directions of B. For every passage I measured how much of the later updates falls on these directions, compared with random directions and with the later updates of another sequence, whose passages have nothing to do with this one.

```
for each passage i in 1..7
    for each q and v matrix
        Q_in     = orthonormal basis of the rows of A_i         # d_in × 32, the input directions of update i
        Q_out    = orthonormal basis of the columns of B_i      # d_out × 32, the output directions of update i
        ΔW_later = ΔW_{i+1} + ... + ΔW_8                         # d_out × d_in, all updates after passage i
        in    += ‖ΔW_later Q_in‖²                                # squared Frobenius norm
        out   += ‖Q_outᵀ ΔW_later‖²
        total += ‖ΔW_later‖²
    input share = in / total,   output share = out / total

random baseline     a random set of 32 directions gets 32 / d of the total on average
unrelated baseline  the same computation with ΔW_later from the previous sequence, whose passages are unrelated
```

Later updates land on a passage's directions more than random ones would, but updates from an unrelated sequence also land there, on the output side almost as much. So a large part of what the updates share is a general direction that any training on a passage takes, not the facts of a particular passage. How much a passage is forgotten does not follow how much later updates overlap with it (Pearson r = 0.11 ± 0.04).

![Overlap between updates](figures/update_overlap.png)

*Left, the share of the later updates that falls on a passage's own input and output directions, averaged over passages 1 to 7. Right, the input (top) and output (bottom) share for each passage. Passage 1 is compared with the sum of the updates of passages 2 to 8, passage 7 only with the update of passage 8. SEAL round 2 at 5e-4, 64 sequences. Base gives the same numbers.*

**Passages are not forgotten as a whole.** A passage has about five questions, and after training on it the answers keep changing in both directions. Of the questions answered right after training 39% are wrong at the end, but 14% of the wrong ones become right. To see how much of the spread between passages is real, I split the questions of each passage into two random halves and compared the forgetting on the two halves. They barely agree (Pearson r = 0.06 ± 0.04), so whether one fact of a passage is lost says almost nothing about the others.

## Differences from the paper

ARC
- One greedy prediction on the original test input instead of voting over augmented test inputs.
- A task counts as solved only if all its test inputs are correct.
- Invalid self-edits are sampled again instead of being trained with 0 epochs.

Knowledge incorporation
- Judge: Qwen2.5-14B-Instruct instead of GPT-4.1.
- 100 evaluation passages instead of 200, and 3 test-time training runs per self-edit in evaluation instead of 1 (training uses 3 in both).
- Test-time training on the parsed items (one document per item, plus the passage) instead of the raw completion.
- The judge sees only the first line of an answer instead of the whole answer.
- Training documents are not padded by default. The authors pad each one to 2048 tokens with EOS tokens that count in the loss.

## Credit

The code in `original_seal/`, `data/filter_dataset.py`, the prompts and the continual learning results in `figures/authors_continual_7b.json` are from the authors' repo ([Continual-Intelligence/SEAL](https://github.com/Continual-Intelligence/SEAL), MIT license).

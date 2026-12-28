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
extra_experiments/     continual learning, the self-edit experiments, rescoring the authors' self-edits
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

### Knowledge incorporation (Qwen2.5-7B, same passages and judge)

| | Accuracy |
|---|---|
| No adaptation | 29.4 |
| Train on passage only | 34.0 |
| Passage + base model self-edits | 40.7 |
| Passage + SEAL self-edits (1 round) | 46.7 |
| Passage + SEAL self-edits (2 rounds) | 47.8 |

On the same passages SEAL beats the base self-edits by 7.1 ± 2.2 points after two rounds and 6.0 ± 2.0 after one.

## A closer look at self-edits

SEAL clearly beats the base model's self-edits. The experiments below ask where that gain comes from, all on the knowledge task and, unless noted, with the 7B model and the setup of the table above.

| | Accuracy | Gold answer in the written text |
|---|---|---|
| Train on passage only | 34.0 | |
| Passage repeated 6 times | 32.4 | |
| Passage + base model self-edits | 40.7 | 48% |
| Passage + base model self-edits, temperature 0.6 | 42.1 | 55% |
| Passage + base model self-edits, temperature 0.3 | 45.5 | 59% |
| Passage + SEAL self-edits (1 round, worst pick) | 42.8 | 54% |
| Passage + SEAL self-edits (1 round, random pick) | 45.2 | 60% |
| Passage + SEAL self-edits (1 round, best pick) | 46.7 | 63% |
| Passage + SEAL self-edits (2 rounds, best pick) | 47.8 | 70% |
| Passage + 5 base model self-edits | 53.7 | 81% |
| Passage + 5 reorderings | 51.1 | 98% |
| Passage + 5 paraphrases | 53.6 | 81% |
| Passage + 5 paraphrased reorderings | 54.4 | 87% |

Self-edits are sampled at temperature 1 unless noted. Worst and random pick are SEAL round 1 fine-tuned on the self-edit with the lowest reward, or a random one, of each training passage instead of the best one. The last four rows train on five versions per passage, all written by the base model, with nothing picked. The last column is the share of questions whose gold answer appears in what the model wrote, in all five versions together for the last four rows. The passage itself contains all of them.

**Content or extra training?** Training on the passage six times, as many as there are items in a base self-edit, is no better than training on it once. The gain from self-edits comes from what they say, not from more training steps.

**Selection or fine-tuning?** SEAL self-edits contain the gold answer more often than base self-edits. But fine-tuning on a random self-edit of each training passage gets almost the same gain as on the best one, and even the worst one gets part of it. The base model at temperature 0.3, with no training, matches the random pick model in accuracy and in how often the gold answer appears. So most of SEAL's gain is lower entropy sampling, a closer restatement of the passage, not better self-edits found by the reward. This resembles [Spurious Rewards](https://arxiv.org/abs/2506.10947), where RL with random rewards improves Qwen2.5-Math almost as much as with real ones. There the effect did not carry over to other model families, and all my knowledge runs use Qwen.

**More versions instead of a better one.** Training on five base self-edits of a passage instead of one beats SEAL by 6 points, with no RL. Five paraphrases of the passage do the same, at the same number of tokens and the same share of gold answers. This matches [Physics of Language Models 3.1](https://arxiv.org/abs/2309.14316), where rephrasing and reordering the training text makes its facts extractable. Containing the answer is not enough, reorderings contain almost all of them but score lower than paraphrases. What helps here is seeing the same facts several times in different words, and this is what self-edits do too. A self-edit is one more restatement of the passage, and five of them help more than one better one.

**Reward noise.** This also explains why the selection adds so little. The same self-edit trained several times gets quite different scores, and even after averaging 3 runs this noise is about as large as the real quality differences between the self-edits of one passage. With 20 passages per round SEAL did not beat the base model, with 50 it did. I fixed the two sources of randomness in test-time training separately (3B, 20 passages × 5 runs):

| Random | Run-to-run std |
|---|---|
| Nothing | 0.000 |
| LoRA init only | 0.179 |
| Document order only | 0.212 |
| Both | 0.216 |

Either source alone gives almost all the noise, so fixing one of them does not help.

**One round or two?** At 3B the round 1 model already gets the full gain, and round 2 adds nothing, also with the authors' self-edits. At 7B round 2 adds a point, within noise. In the paper (7B) round 2 still adds about 3 points. After round 1 the self-edits of a passage are more alike, so best-of-5 has less to choose from and the round 2 signal is weaker against the same noise.

**Effect on general knowledge.** The SEAL rounds fine-tune the model on its own self-edits, which could hurt what it already knows. It does not. MMLU (5-shot) stays the same after round 1 and drops by only half a point after round 2.

## Continual learning

Here the model learns 8 passages one after the other. For each passage it writes one self-edit and trains on it, and the update is merged into the weights before the next passage. After every step all 8 passages are evaluated. This follows the continual learning experiment of the paper (Figure 6), with 64 sequences of random passages, the same for every model, so runs can be compared sequence by sequence.

**Every model forgets.** With the paper's learning rate a passage is learned right after training on it and then forgotten over the next steps. Each update also hurts passages the model has not trained on yet. In the end every model knows less than at the start, at 3B and at 7B, with and without SEAL. The authors' figure shows the same pattern, with higher scores overall, already before any training. Running the authors' SEAL model in my code, or my model in their code, does not close that gap, so it most likely comes from the judge or the random passages.

![Learning passages one after the other](figures/continual_all_models.png)

*Each row is the accuracy on all 8 passages after training on the passages so far, averaged over 64 sequences. The boxed cell is the passage just trained on, cells below it are passages trained earlier and italic cells are passages not trained yet. All runs use the paper's learning rate (1e-3). The authors' answers are graded by GPT-4.1, so compare the pattern and not single cells. The authors only evaluated passages already trained (gray).*

**A smaller learning rate.** With half the learning rate (5e-4) most of the forgetting goes away. Each passage is learned at least as well, untrained passages are barely hurt, and both models end above where they started. At 1e-4 almost nothing is forgotten, but much less is learned.

![Qwen2.5-7B at different learning rates](figures/continual_learning_rates.png)

*Top, the same heatmaps for the 7B base and SEAL round 2 models at 1e-3 and 5e-4, and for SEAL round 2 at 1e-4. Bottom left, SEAL minus base for each sequence, for the passage just trained on and after all 8 passages. Hollow is lr 1e-3, filled is 5e-4. Bottom middle, the number of statements in each self-edit along the sequence. Bottom right, the number of intruder dimensions in the merged weights. Error bars and bands are one standard error over the 64 sequences.*

**Augmentation instead of self-edits.** I ran the same sequences at 5e-4 with the base model training on five paraphrased reorderings of each passage instead of a self-edit. It learns each passage better than base and as well as SEAL, forgets them at the same rate, and ends level with SEAL. The cost is older knowledge. With about six passage-length documents per step the model moves further, and TriviaQA drops by 11 points instead of 7 to 8.

![Augmentation instead of self-edits](figures/continual_augmentation.png)

*The same heatmaps as above for the 7B base and SEAL round 2 models with a self-edit, and for the base model with five paraphrased reorderings of each passage, all at 5e-4 on the same 64 sequences. Right, the change on TriviaQA (5-shot, 500 questions) after all 8 passages, with one standard error over the sequences.*

**Older knowledge.** The updates also hurt what the model knew before. Recalled facts suffer much more than MMLU, where the model only has to pick the right option. The TriviaQA answers keep their length, so this is real forgetting and not a change in answer style. The passages of the sequence itself are forgotten the most.

| | Start | Change after 8 passages | Relative |
|---|---|---|---|
| Passages of the sequence | 0.45 | −0.11 | −23 ± 3% |
| SEAL training passages | 0.26 | −0.04 | −16 ± 5% |
| TriviaQA (5-shot) | 0.52 | −0.08 | −15 ± 3% |
| MMLU (5-shot) | 0.74 | −0.02 | −3 ± 0.2% |

SEAL round 2 at 5e-4. For the passages of the sequence, start is the score on each passage right after training on it, and the change is how much of that is lost by the end of the sequence, without the last passage. This row uses 64 sequences, the others 8. ± is one standard error over the sequences.

**Intruder dimensions.** [LoRA vs Full Fine-tuning: An Illusion of Equivalence](https://arxiv.org/abs/2410.21228) showed that LoRA adds new high-ranking directions to the weights, called intruder dimensions, and that scaling down the strongest one in each matrix after a fine-tune reduces forgetting. Here they grow with every passage, and the smaller learning rate cuts them about five times, together with the forgetting. But scaling them down after every passage (λ = 0.3), against the previous model or against the original weights, changes neither learning nor forgetting, nor the drop on TriviaQA and MMLU. The paper fine-tuned on whole datasets, which add a few strong new directions. A single passage at 5e-4 barely moves the top singular vectors, so the facts that are lost seem to sit outside them.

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

**Passages are not forgotten as a whole.** A passage has about five questions, and after training on it the answers keep changing in both directions. Of the questions answered right after training 39% are wrong at the end, but 14% of the wrong ones become right. I split the questions of each passage into two random halves and compared the forgetting on the two halves. They barely agree (Pearson r = 0.06 ± 0.04), so whether one fact of a passage is lost says almost nothing about the others.

**Are new facts fragile?** If new facts were stored fragilely, any small change to the weights would erase them. After training on a passage at 5e-4 I added random noise to every q and v matrix, up to four times the size of the passage's own update, and asked its questions again. Nothing changed, for SEAL with its self-edit and for the base model with paraphrases, and TriviaQA and MMLU stayed the same under the same noise.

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

# Language Model Circuits Use Fewer Neurons at Higher Learning Rates

Code, stored scores and logs, and LaTeX source for the paper [`paper.pdf`](paper.pdf) (Marcos Hernanz, 2026), [arXiv:2612.05505](https://arxiv.org/abs/2612.05505).

We train 35 Llama-style language models at three sizes, from 90M to 371M parameters, which differ within a size only in the peak learning rate and the seed. For three grammatical rules, we count the fewest attribution-ranked MLP neurons, at the token that decides the rule, that are both necessary and sufficient for half of the behavior. This count falls roughly in inverse proportion to the learning rate: at 153M parameters, a 16-fold rise in the learning rate cuts it 25-fold, from an average of 154 neurons per rule to 6. At 153M parameters, the number of residual-stream directions that the same rules need stays near three at every learning rate. We also score 88 public models that vary the weight decay, the training length, and the optimizer. The practical point is that a neuron count compared across models reflects the training recipe as well as the behavior.

## What is here

| Folder | Contents | Paper |
|---|---|---|
| `train/` | `train.py`, the training script | §4.1, Appendix A |
| `experiments/mechanism/` | 153M models over learning rates and weight decays, and the scripts that launched and watched the training runs of this and every later experiment (`fleet.sh`, `run.sh`, `watch.sh`) | §4.1, §5, §6.3 |
| `experiments/edge/` | learning rates at and above the one with the best loss | §5.1, §5.2 |
| `experiments/size/` | the 371M models | §5.1, §5.2, §5.4, §6.2, Appendix C |
| `experiments/small/` | the 90M models | §5.1, §5.2, §5.4, §6.2, Appendix C |
| `experiments/tasks/` | `task_k50.py`, which scores the rules, the verb form, and the fact with every measure (neurons, directions, layers), the scores of the 153M runs, and more tasks and checks on them | §3, §5.1, §5.5, Figures 1 and 2, Table 8 |
| `experiments/measure/` | stronger rankings, directions, and layers | §5.1, §5.3 to §5.6, §6.3 |
| `experiments/public/` | the public OLMo-2 grid and the EvoLM series | §4.2, §5.6, §5.7 |
| `experiments/optimizers/` | the 48 public optimizer models | §4.2, §5.7, §6.1 |
| `experiments/seeds/` | weight decay 0.1 against 1 over six seeds | §5.6 |
| `experiments/pilot/`, `pilots/public-sweeps/` | the two pilots that came first, one on our own models and one on the public weight-decay sweeps of Han et al. The paper uses neither pilot's own scores. These folders hold the scorers of greater-than (`gt_k50.py`) and of agreement (`sweep_k50.py`) in our runs, and the pilot's final checkpoints are scored again in `seeds/` as seed 0 | §3.1, §5.6, §6.3, Appendix D |
| `paper/` | the LaTeX source, the figures, and the scripts that make the figures and the numbers in the text | |

The 35 runs of the main comparison (§4.1) are listed in `experiments/measure/checkpoints.txt`. At 153M, they come from three experiments: `seeds/` (learning rate 0.0006), `mechanism/` (0.0012 to 0.0048), and `edge/` (two more seeds at 0.0024 and three at 0.0096). The 90M and 371M runs come from `small/` and `size/`.

Each folder under `experiments/` has a `README.md` with the plan and the decision criteria as they were written before the runs or the scoring, how the runs went, and the results. Its `results/` folder holds the scores of every model it scored, the logs of every run it trained (no weights), and the tables that the analysis scripts write. The READMEs were written as the work went, in this order: `pilot`, `seeds`, `mechanism`, `tasks`, `edge`, `size`, `small`, `public`, `measure`, `optimizers`. They call `experiments/mechanism/` "experiment 3", after the pilot and the seed experiment.

The READMEs use working names that differ from the paper's:

| In the READMEs | In the paper |
|---|---|
| `dn`, `gender`, `bracket`, `verb`, `capital` | the determiner, gender, bracket, verb form, and fact tasks |
| SVA, SVA-PP, `pp` | subject-verb agreement across a prepositional phrase |
| SVA-RC | agreement across a relative clause (not in the paper) |
| `language`, `city`, `continent`, `capital4`, fact index | more fact tasks, and the geometric mean of `capital`, `language`, and `city` (not in the paper, whose fact is `capital` alone) |
| template seed | prompt set |
| k50, d50, L50 | the same names. A run's value on a task is the geometric mean over template seeds. |
| k_cap, "k at half of its ceiling" | half-height count |
| ceiling, fact ceiling (everywhere except `measure` and `optimizers`) | the height that a neuron curve reaches (§3.4, Table 8), not the paper's ceiling |
| "whole output" (in `measure`), `full`, "ceiling" in `optimizers` | the ceiling (§3.3) |
| "one direction a layer", `one` | the measure with only the first direction of every layer replaced (§3.3) |
| `attr`, `exact`, `mask`, `best` | the attribution, single-neuron, mask, and best rankings (§3.2) |
| rule index | the neuron count of a model. In `edge`, `size`, and `small`, it also includes the greater-than task, which the paper's main count leaves out. In `public`, it uses the half-height count, as the paper does for the public grid. In `measure`, it is over two prompt sets. |
| unit | one task on one prompt set of one model. In the definitions of d50 and L50 in `measure`, also one direction or one layer, as in §3.3. |
| rule 1, Rule A, decision rule, "holds", "missed" | a criterion fixed in advance and its outcome (§4.3, Table 7), not one of the three grammatical rules |
| circuit, circuit size, "the circuit shrinks" | the top-ranked neurons up to the count, and the neuron count (§3.2) |
| gate | the accuracy threshold of 0.85 (§3.4) |
| cell | one setting of weight decay, learning rate, and schedule |
| switch | a run that changes the weight decay during training (§4.1) |
| same-λ re-run | a run repeated from its saved state at step 2,000 with the same weight decay (not in the paper) |
| tuned cell, best η | the learning rate with the best loss at a weight decay (§5.2, §5.6) |
| the grid | the earlier grid of 36 runs at 153M (§4.1). In `public` and `measure`, the public OLMo-2 grid. |
| generic baseline | the same count for predicting the next token of ordinary text (not in the paper) |
| λ, η, 6e-4 to 9.6e-3 | weight decay, peak learning rate, 0.0006 to 0.0096 |
| g1 to g8, e1 to e7, z1 to z8, y1 to y8 | the GPU instances of each launch, with one job list each in `jobs/` |
| "the seed experiment", "the measure check" | `experiments/seeds/`, `experiments/measure/` |

## Reproducing the tables and figures

The tables, the figures, and the numbers in the text can be recomputed from the stored scores on a laptop, without a GPU, in about five minutes. With Python 3.12, the analysis needs NumPy, Matplotlib, and PyTorch (for one fit in `experiments/measure/analyze.py`):

```bash
pip install numpy==2.5.4 matplotlib==3.11.2 torch==2.15.0
```

Then, from the root of the repository:

```bash
python experiments/measure/analyze.py
python experiments/measure/budget.py
python experiments/small/analyze.py
python experiments/size/analyze.py
python experiments/edge/analyze.py
python experiments/public/analyze.py
python experiments/optimizers/analyze.py        # about four minutes
python experiments/mechanism/analyze.py
python experiments/seeds/analyze.py experiments/seeds/results
python experiments/pilot/analyze.py experiments/pilot/results
python experiments/tasks/analyze.py
python paper/make_figures.py > paper/figures.txt
python paper/make_numbers.py > paper/numbers.txt
```

Each `analyze.py` rewrites the main table of its folder (`results/*.md`) and, where it has one, its figure. Tables 3, 4, 9, and 10 and the loss, direction, and layer rows of Table 2 come from `analyze.py` in `measure`, `small`, `edge`, `public`, and `optimizers`. `make_figures.py` rewrites the three figures of the paper and prints the values behind them, Table 8 and the neuron rows of Table 2 included. `budget.py` gives the numbers of §5.5, and `make_numbers.py` prints the other numbers of the text that are not in a README. Afterward, `git diff` shows no change.

Two results are not remade by these commands: the overlap between ranking and measuring pairs (§3.1), which `experiments/tasks/overlap.py` computes with the GPT-2 tokenizer and stores in `experiments/tasks/results/overlap.txt`, and the probe of the learned mask in §6.3, which is reported in `experiments/measure/README.md`. The READMEs name the other analysis scripts and their settings.

`latexmk` in `paper/` builds the paper to `paper/build/main.pdf`, and `paper.pdf` is a copy of it.

## Using the scores and the scorer

The scores of the three rules, the verb form, and the fact are in one file per model, `RUN.json`: for the 153M runs in `experiments/tasks/results/`, for the 90M and 371M runs in `experiments/small/results/tasks/` and `experiments/size/results/tasks/`, and for the public models in `experiments/public/results/` and `experiments/optimizers/results/`. A file maps each checkpoint to entries named `task/tSEED/src`, where `tSEED` is the prompt set and `src` the token position. An entry holds the accuracy on the clean and on the corrupted prompts (`acc`, `acc_s`), `k50`, the curve (necessity and sufficiency at each number of neurons), and the first 1,024 neurons of the ranking (`top`). The files in `experiments/measure/results/` add the stronger rankings and the counts of directions and layers. In `mechanism`, `seeds`, `edge`, `size`, and `small`, the folder `results/RUN/` holds the training log of a run and its agreement and greater-than scores at every checkpoint (`sva_pp*.json`, `gt*.json`).

To score another model on the three rules over four prompt sets:

```bash
TASKS=dn,gender,bracket TSEEDS=0,1,2,3 python experiments/tasks/task_k50.py out.json NAME=path/to/checkpoint
```

This works for any Hugging Face causal language model with `layers[i].mlp.down_proj`, such as Llama and OLMo-2 models, after `pip install -r requirements.txt`. It runs on an NVIDIA GPU (in bfloat16) or on Apple silicon (in float32), and there is no CPU path. Setting `MEASURES=exact,mask,dirs` adds the stronger rankings and the direction and layer counts. The header of `task_k50.py` describes every setting.

## Checkpoints

The checkpoints of all of our runs are in a public Hugging Face bucket, `hf://buckets/marcoshernanz/wd-circuit-sparsity` (about 740 GB). Reading it needs no account.

| In the bucket | Runs |
|---|---|
| `mechanism/runs/NAME` | the 54 runs of `experiments/mechanism/` at 153M: 26 runs over learning rate and weight decay, 15 that switch the weight decay, 7 re-runs, and 6 with another schedule. With the 10 runs under `seeds/`, the 26 make up the paper's earlier grid of 36 runs, and the 15 switches and the 6 schedule runs are its 21 further runs (§4.1). The 7 re-runs repeat a run from its saved state at step 2,000 with the same weight decay and are not in the paper. |
| `edge/runs/NAME` | seven more 153M runs |
| `small/runs/NAME`, `size/runs/NAME` | the 90M and the 371M runs |
| `seeds/NAME`, `pilot/` | the runs of the seed experiment and six checkpoints of the pilot |
| `*/hosts/LABEL` | the logs of each GPU instance |
| `scores/` | copies of the `results/` and `figures/` folders as they were when each experiment ended, and the neuron sizes written by `experiments/tasks/checks.py` (`scores/*/sizes`), which are not in this repository |

A run is named `s{seed}_wd{weight decay}_lr{peak learning rate}`, for example `s1_wd0.1_lr4.8e-3`, with `d576_` in front at 90M and `d1152_` at 371M. Runs at the learning rate 0.0006 leave out `_lr`: those of the seed experiment (`seeds/s1_wd0.1`), the six `_wsd` runs in `mechanism/runs`, whose schedule is warmup-stable-decay, and the continued runs. A continued run `s{seed}_wd{A}to{B}_at{N}` continues `seeds/s{seed}_wd{A}` from step N with weight decay B, and with B = A, it is one of the seven re-runs. The pilot's two runs are `wd0.1` and `wd1.0` under `pilot/`.

A run's folder has its checkpoints `ckpt/stepN`, the training log, and the state for resuming. A 153M run trained from the start has 24 checkpoints, the last at step 4,768, except the pilot's two runs, of which three each were kept. A 90M or 371M run has 8, and a continued run has only those after its start. The two 371M runs at the learning rate 0.0096 were stopped early and have 3. A checkpoint is a `LlamaForCausalLM` with the GPT-2 tokenizer. With the packages of `requirements.txt` installed, which include the `hf` command:

```bash
hf sync hf://buckets/marcoshernanz/wd-circuit-sparsity/mechanism/runs/s1_wd0.1_lr4.8e-3/ckpt/step4768 ckpt
```

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
model, tok = AutoModelForCausalLM.from_pretrained('ckpt'), AutoTokenizer.from_pretrained('ckpt')
```

The scoring scripts (`experiments/tasks/score_stored.py`, `experiments/measure/score.py`, `experiments/public/score_public.py`, `experiments/optimizers/score.py`) download each model, score it, and delete the weights. They run on a GPU or, more slowly, on Apple silicon.

## Training

`train/train.py` trains one model on one GPU. Its defaults are the 153M shape and 2.5B training tokens:

```bash
python train/train.py --out runs/s1_wd0.1_lr4.8e-3 --data DATA --wd 0.1 --lr 4.8e-3 --seed 1 --data_seed 1 --micro 64 \
    --ckpt_steps 50,100,200,300,400,500,600,800,1000,1250,1500,1750,2000,2250,2500,2750,3000,3250,3500,3750,4000,4250,4500,4768
```

This repeats the stored run of that name. GPU arithmetic is not exactly reproducible, so the weights come out close to the stored ones but not equal. A run at 153M takes 3.3 hours on one NVIDIA RTX PRO 6000 Blackwell. `DATA` is a folder with the pre-tokenized FineWeb-Edu shards of `kjj0/finewebedu10B-gpt2`, of which the runs use the first 2.5B tokens. `experiments/pilot/setup.sh` prepares a fresh Ubuntu GPU instance: it installs `uv` from its website, makes the environment, and downloads the shards to `/home/ubuntu/data`.

Each run's own arguments are in the job lists under `experiments/*/jobs/`, and the shared ones, with the steps of the 24 checkpoints, in `COMMON` of `experiments/mechanism/run.sh`. In a job list, `--parent` names a saved state in the bucket, which `run.sh` downloads and passes to `train.py` as `--branch_from`. The seed experiment and the pilot set their arguments in their own `run.sh`.

`experiments/mechanism/fleet.sh` and `run.sh` are how the runs were started on rented GPU instances, and they act on your accounts and machines. `fleet.sh` reads the AWS settings (profile, key pair, security group, subnets) from environment variables and starts spot `g7e.4xlarge` instances in us-east-1, billed to that account, which terminate when they shut down. It copies the repository and your Hugging Face token to each instance. On the instance, `run.sh` trains the jobs, scores each checkpoint, backs the runs up to `BUCKET`, and then powers the machine off (`SHUTDOWN=0` keeps it on). `BUCKET` defaults to our bucket, so set it to one you can write to.

## Citation

```bibtex
@misc{hernanz2026circuits,
  title         = {Language Model Circuits Use Fewer Neurons at Higher Learning Rates},
  author        = {Hernanz, Marcos},
  year          = {2026},
  eprint        = {2612.05505},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.05505}
}
```

## License

The code is released under the MIT License (`LICENSE`). The text and figures of the paper (`paper/main.tex`, `paper/figures/`, `paper.pdf`) and the stored scores and logs (the `results/` folders) are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

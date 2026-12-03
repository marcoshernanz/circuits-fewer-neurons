# Pilot on public weight-decay sweeps

The first pilot of the project. It scores the 45 final checkpoints of the weight-decay sweeps that Han et al. (arXiv:2602.11137) released, which are listed in `models.txt`. They are Llama-style models of 0.5B and 1B parameters, with one seed for each weight decay.

- `sweep_k50.py` counts the MLP neurons that subject-verb agreement needs (k50, defined in `experiments/tasks/README.md`). The same script scores agreement in our own runs.
- `heads_k50.py` is the same count over attention heads, for indirect-object identification and for induction.
- `confound.py` is a generic baseline: the same counts for predicting the next token of ordinary text, and the number of live neurons.
- `run_wd.sh` and `run_c.sh` are how the three scripts were run on one GPU instance.
- `results/` holds their output, with one entry for each model: `sva.json`, `heads.json`, and `conf.json`.

The paper does not use these scores. Its public models are scored in `experiments/public/`.

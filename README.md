# autoresearch: forest cover types

A small experiment applying the idea of
[karpathy/autoresearch](https://github.com/karpathy/autoresearch) to a classic
classification problem. An AI agent (Claude Code) changes the model, measures the
result, keeps or discards the change, and repeats.

## The problem

Predict the forest cover type (7 classes) of a 30 x 30 m patch of land from
elevation, slope, soil type, distances to water and roads, and similar features.
The data is scikit-learn's `fetch_covtype`.

The metric is **macro F1**, because the classes are very imbalanced and each one
should count equally.

## How it works

| File | Purpose | Changed by |
|---|---|---|
| `program.md` | Goal, rules and workflow for the agent | human |
| `src/autoresearch/train.py` | Features and model | agent |
| `src/autoresearch/evaluate.py` | Fixed data split and scoring | nobody |
| `results.tsv` | Log of all experiments (local, not in Git) | agent |

Each experiment is scored with 5-fold cross-validation on a fixed sample of 20,000
rows. A change is kept only if the score improves by at least 0.003, at least 4 of
5 folds improve, and the run stays within the time limit in `program.md`.
Kept changes are committed, everything else is reverted.

## Usage

Requires [uv](https://docs.astral.sh/uv/) and Python 3.14.
The dataset is downloaded on the first run.

```bash
uv sync
uv run src/autoresearch/evaluate.py
```

To run the agent, start `claude` in the project root and enter:

> Read program.md and run the experiments.

## Results

Cross-validated macro F1 after 50 experiments, 5 of which were kept:

| Exp. | Change | Macro F1 |
|---|---|---|
| 0 | Baseline: Extra Trees, 200 trees, raw features | 0.7444 |
| 1 | Consider all features at each split | 0.7937 |
| 2 | Combine distance and elevation features | 0.8200 |
| 5 | Collapse one-hot soil and wilderness columns into codes | 0.8287 |
| 6 | Entropy as split criterion | 0.8317 |
| 30 | Blend with one-vs-rest Extra Trees | **0.8356** |

Neural networks did not beat the forests on their own (best: 0.8018). A blend of
forests and a neural network reached the highest score overall (0.8414), but was
discarded because only 3 of 5 folds improved.

These scores are probably slightly optimistic, since all experiments were selected
on the same folds. The held-out test set is meant to be used once, at the very end:

```bash
uv run src/autoresearch/evaluate.py --test
```

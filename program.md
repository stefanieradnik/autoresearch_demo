# Goal
Maximize the score (macro F1) reported by `uv run src/autoresearch/evaluate.py`.
Run all commands from the project root.

# Rules
- Only modify `src/autoresearch/train.py`. Never modify `src/autoresearch/evaluate.py`.
- Never run `evaluate.py` with `--test`, and do not use any other data.
- `features()` must work row by row. Anything that learns from data
  (e.g. a scaler) belongs in a pipeline inside `build_model()`.
- Do not install new packages.

# Workflow
First, measure the baseline and log it in `results.tsv` in the project root.
Then run exactly 10 experiments:

1. Read `results.tsv` and pick ONE new idea.
2. Modify `train.py` and run the evaluation.
3. Keep the change only if all of these are true, compared to the current best:
   - the score improves by at least 0.003
   - at least 4 of 5 folds improve
   - the run takes less than 120 seconds
4. If kept: commit only `src/autoresearch/train.py`.
   Otherwise, or if the run crashes: `git restore src/autoresearch/train.py`.
5. Log every experiment in `results.tsv`, including failures.

# Log format
Tab-separated, with this header:

nr      score   folds   seconds status  idea

`status` is one of: baseline, keep, discard, crash.

# Finish
After 10 experiments, stop and summarize what helped, what did not,
and how the best score compares to the baseline.
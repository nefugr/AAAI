# Method contract — how to plug a detector into the benchmark

A method is a directory `methods/<name>/` containing a `run.py` (plus any vendored code)
that implements ONE command:

```
python methods/<name>/run.py --task-dir <TASK> --out-dir <OUT> --gpu <G> [--observer <PATH>]
```

- `--task-dir TASK`: a composed task cell with `train.jsonl` and `test.jsonl`. Each jsonl
  line is a pair: `{"original": <human text>, "rewritten": <AI text>, "domain": ...}`
  (human -> label 0, AI -> label 1). The method decides how to use train (trained methods
  fit on it; zero-shot methods still SCORE it so the framework can pick a train threshold).
- `--out-dir OUT`: the method MUST write two files of per-sample scores:
    - `OUT/train_scores.jsonl`
    - `OUT/test_scores.jsonl`
  each line: `{"score": <float, higher = more likely AI>, "label": <0|1>}`.
  Optionally also `OUT/meta.json` (model, config, timing).
- `--gpu G`: CUDA device index to use (framework schedules one method+task per GPU).
- `--observer PATH` (optional): shared observer/backbone model path for methods that use one.

That is the ONLY contract. The framework (`core/metrics.py`) computes ALL metrics
(AUC, TPR@5%FPR, F1@train-threshold) from these raw scores, identically for every method,
so comparisons are always consistent. Methods never compute their own headline metrics.

## Adding a NEW method
1. `mkdir methods/mymethod`, add `run.py` implementing the command above.
2. Register it in `configs/methods.json` (name, kind: trained|zeroshot|calibrated, cmd).
3. Run: `bash run_method.sh mymethod` (all tasks) — done. It appears in every table.

## Adding a NEW task
1. Drop a `tasks/<cellname>/manifest.json` describing train/test domain×model splits.
2. `python core/compose.py` rebuilds the cell from `data/splits/`.
3. Re-run methods; the new cell appears in per-cell results (and its scenario type in
   the balanced tables if it matches one).

## Score convention
`score` is an AI-likelihood: larger = more likely machine-generated. If a method's native
score is "lower = AI" (e.g. Binoculars ratio), the wrapper negates it before writing.
Calibrated classifiers (RIDR, RoBERTa) additionally emit probabilities where 0.5 is the
train-calibrated operating point; the framework reports both F1@0.5 and F1@train-best-F1.

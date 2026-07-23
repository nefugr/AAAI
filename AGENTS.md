# AGENTS.md — guidance for AI agents working in this benchmark

This file tells an automated agent how to work in `detection_benchmark/` without breaking
its guarantees. Read it before changing code, adding a method, or launching runs.

## What this project is
A self-contained benchmark comparing 10 machine-generated-text detectors (RIDR, L2R,
RepreGuard, RoBERTa, HLD, ImBD, DNA-DetectLLM, Binoculars, Fast-DetectGPT, LastDE++) across 52
transfer tasks under a **single
uniform metric protocol**. See `README.md` for the full picture. The headline result is
RIDR #1 on AUC / TPR@5% / F1.

## Non-negotiable invariants (do not violate)
1. **Metrics are computed in ONE place** — `core/metrics.py`, from each method's raw
   per-sample `train_scores.jsonl` + `test_scores.jsonl`. Methods never report their own
   headline metric. If you add a metric, add it here so every method gets it identically.
2. **No test leakage in F1.** The F1 threshold is chosen on TRAIN only. `calibrated` methods
   (RIDR, RoBERTa) use τ=0.5; others use train-best-F1. Never select a threshold on test.
3. **Self-containment.** All *code* and *data* used by a run must live inside
   `detection_benchmark/`. The only allowed external references are model *weights*
   (`.cache/...`), which are too large to vendor. Before finishing, grep for stray paths:
   `grep -rnE "/ssd/guorui/benchmark/(experiment|method)|/ssd/guorui/(RepreGuard|Binoculars|fast-detect-gpt|Lastde_Detector)" --include=*.py --include=*.sh . | grep -v __pycache__`
   → must be empty (docstrings included).
4. **Do NOT reimplement a method's core.** Use the vendored upstream/adapter code. This was
   learned twice the hard way: a from-scratch RoBERTa wrapper disagreed with the established
   runner by ~0.3 AUC on OOD cells; hand-rolled scoring for RepreGuard changed results by
   ~0.16. Wrap the vendored runner and only convert its output to the uniform score format.
5. **The score convention** is `{"score": float, "label": 0|1}`, higher score = more likely
   AI, label 1 = AI. If a method's native score is "lower = AI", negate it in the wrapper.

## Method contract (see methods/CONTRACT.md)
`python methods/<name>/run.py --task-dir <TASK> --out-dir <OUT> --gpu <G>` must write
`<OUT>/train_scores.jsonl` and `<OUT>/test_scores.jsonl`. Trained methods fit on the task's
train split and score train+test; zero-shot methods just score both (train scores are needed
so the framework can pick a train threshold). Register the method in `configs/methods.json`
(`name`, `kind: zeroshot|pertask`, `calibrated: true|false`, `cmd`). Zero-shot methods are
scored in one pass by `methods/zeroshot/score_all.py` (scores are position-independent).

## Common tasks
- **Run everything:** `bash run_all.sh` (or `python core/run_benchmark.py`).
- **Run/rerun one method:** `bash run_method.sh <name>` — idempotent; delete
  `results/raw_scores/<name>/<cell>/` to force a re-run of a cell.
- **Rebuild tables only (no GPU):** `python core/aggregate.py`.
- **Change a method's config:** edit its wrapper in `methods/<name>/run.py`, delete that
  method's `results/raw_scores/<name>/`, rerun the method, re-aggregate.

## Running jobs (operational gotchas)
- **Launch long jobs with the harness's managed background, NOT `nohup … &`.** Detached `&`
  processes here get reaped when the launching shell exits — orchestrators died repeatedly
  this way. Run `python core/run_benchmark.py …` directly as a backgrounded tool call.
- **`pkill` returns non-zero** when it matches nothing and can surface as a spurious exit
  code; verify with `pgrep` afterwards rather than trusting the exit status.
- **GPUs are shared** with other users. `run_benchmark.py --min-mb N` only launches on GPUs
  with ≥N MB free. RepreGuard/RoBERTa need ~16–24 GB; RepreGuard at `max_length=0` on long
  text can spike higher — if you see CUDA OOM, raise `--min-mb` (e.g. 24000) and the
  idempotent retry will recover the failed cells. Avoid killing other users' PIDs: match
  `guorui/miniconda3/envs/detect` before `kill`.
- **RepreGuard is slow** (batched rep-reading over full-length text): ~15–30 min per cell.
- **Bash tool has a ~2 min wall limit** per call; run training/scoring as background jobs and
  poll, don't block.

## Method implementations (where the real code is)
- `methods/ridr/` — `structural_self_detector.py` is the full RIDR pipeline (rewrite
  generation, dynamics extraction, SEDA head, training). `run.py` recomposes the per-task
  structural cache from `data/caches/splits/` (never stores the 37 GB of per-cell caches),
  runs 3 seeds, ensembles. Train scores come from the `--save_train_scores` flag.
- `methods/repreguard/` — uses `adapter/` (the adapter: batched scoring, `RepreGuard/`
  holds the rep-reading `repe` library). `ntrain=512`, `rep_token=0.1`, `max_length=0`. The
  adapter already saves `repreguard_{,train_}predictions.jsonl`.
- `methods/roberta/` — wraps `established/run_roberta.py` (val split + best-model).
- `methods/l2r/` — trains the vendored Learning to Rewrite pipeline and converts its
  rewrite-comparison features to benchmark scores.
- `methods/hld/` — builds class-conditional statistical and semantic stores on half of the
  task train split, then fits HLD's gradient-boosted classifier on the other half.
- `methods/imbd/` — uses the vendored upstream SPO discrepancy with the official ImBD LoRA.
  Clean texts are scored once through `zeroshot/score_all.py`; `score_attack.py` loads once
  per attack and emits all four attack tasks.
- `methods/{binoculars,fast_detect_gpt,lastde,dna}/` — faithful detector classes, driven by
  `methods/zeroshot/score_all.py`.

## Before you finish a change
1. `python -c "import ast; ast.parse(open(F).read())"` on any edited `.py`.
2. Validate a single cell of the affected method and sanity-check its AUC against the known
   ballpark (see README §7 / `results/tables/`) before launching all 52.
3. Re-run `core/aggregate.py` and confirm the table is sane.
4. Re-check self-containment (invariant #3).

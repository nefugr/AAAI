# Detection Benchmark

A self-contained, extensible benchmark for **machine-generated-text detection under
distribution shift**. It fixes the data, the tasks, the methods, and — crucially — a
**single uniform metric protocol**, so any detector can be plugged in and compared
consistently across many transfer scenarios.

Everything needed to run and reproduce lives inside this folder (`~3.6 GB`): cleaned data,
frozen rewrites, structural caches, and the full code for all ten methods. The only
external dependency is the model *weights* (Llama-3-8B-Instruct, Falcon-7B(-Instruct),
GPT-Neo-2.7B, roberta-base, all-MiniLM-L6-v2, and the ImBD LoRA), which are referenced
from the local HF cache or the gitignored `models/` directory.

---

## 1. What it measures

Given a **task** (a train split and a test split of human/AI text pairs), every method
produces a per-sample AI-likelihood score. The framework then computes three metrics
**identically for every method**:

| Metric | Meaning |
|---|---|
| **AUC** | ranking quality (threshold-free) on the test set |
| **TPR@5%FPR** | operating point (threshold-free) on the test set |
| **F1@τ** | *deployment* F1 — the threshold τ is chosen on **train only**, then applied to test (never peeks at test) |

Two F1 conventions are reported side by side:
- **Protocol A** (headline): calibrated classifiers (RIDR, RoBERTa) use their train-calibrated
  operating point `τ=0.5`; score-based methods (RepreGuard, Binoculars, Fast-DetectGPT,
  LastDE++, DNA-DetectLLM, ImBD, L2R, HLD) use `τ = argmax_t F1(train, score≥t)`.
- **Protocol B**: *everyone* uses `τ = argmax_t F1(train, …)` (fully uniform).

AUC and TPR@5% are threshold-free, so they never depend on this choice.

> **F1 threshold for zero-shot methods** is the **train-best-F1** threshold (not each
> method's official/published threshold). Rationale: the official thresholds are calibrated
> on other data and do not transfer here; letting every score-based method pick its own
> threshold on the task's train split is the fair, no-test-leakage protocol.

---

## 2. Data and tasks

- **16 single-source splits** = 4 domains (`arxiv`, `xsum`, `writing`, `yelp_review`) × 4
  generators (`gpt`, `gemini`, `deepseek`, `qwen`). Each split has 560 train / 140 test
  **pairs**; a pair is `{original = human text, rewritten = AI text, domain, …}`
  (human → label 0, AI → label 1). Human text is from DetectRL; AI text is direct-prompt
  generation by each model. `yelp_review_deepseek` is the **cleaned** version (a 96%
  boilerplate artifact was removed).
- **52 composed tasks** built from the splits (`tasks/<name>/manifest.json` = the train/test
  domain×generator recipe), spanning five scenario types plus two leave-one-out families:

  | scenario type | count | what it stresses |
  |---|---|---|
  | `within_domain` | 4 | in-distribution (same domain, all generators) |
  | `within_model` | 4 | in-distribution (same generator, all domains) |
  | `cross_domain` | 12 | domain shift (train one domain → test another) |
  | `cross_model` | 12 | generator shift (train one generator → test another) |
  | `single_source_ood` | 12 | narrow source + domain + generator shift (hardest) |
  | `leave_one_domain_out` | 4 | multi-source → held-out domain (counts as cross_domain) |
  | `leave_one_gen_out` | 4 | multi-source → held-out generator (counts as cross_model) |

  The headline **balanced** number is the macro-average over the five scenario types
  (leave-one-out folds into cross_domain / cross_model).

---

## 3. Methods

| Method | Kind | Backbone(s) | Key config |
|---|---|---|---|
| **RIDR** (ours) | trained, calibrated | Llama-3-8B-Instruct (rewrite + observer) | CNN encoder, d_model=96, response=128, seda=96, `train_steps=120`, lr=1e-4, wd=1e-3, λ_fisher=0.1, **3-seed ensemble** |
| **RepreGuard** | trained | Llama-3-8B-Instruct (shared observer) | adapter impl, `ntrain=512`, `rep_token=0.1`, `max_length=0` (no truncation) |
| **RoBERTa** | trained, calibrated | roberta-base | 5 epochs, lr=1e-6, max_length=512, val split + load-best-model |
| **L2R** | trained | Llama-3-8B-Instruct | learned rewrite + RAIDAR comparison features + MLP |
| **HLD** | trained | all-MiniLM-L6-v2 | statistical/semantic class stores + gradient-boosted classifier; 50/50 train split |
| **DNA-DetectLLM** | zero-shot | Falcon-7B + Falcon-7B-Instruct | observer/performer distribution discrepancy, `max_token=512` |
| **ImBD** | zero-shot | GPT-Neo-2.7B + official ImBD LoRA | Style Preference Optimization discrepancy, max length 2048 |
| **Fast-DetectGPT** | zero-shot | Falcon-7B + Falcon-7B-Instruct | analytic sampling discrepancy, no truncation |
| **LastDE++** | zero-shot | GPT-Neo-2.7B | upstream `fastMDE` core, no truncation |
| **Binoculars** | zero-shot | Falcon-7B + Falcon-7B-Instruct | perplexity / cross-entropy ratio, `max_token=512` |

RIDR observes the *structural response to paraphrase*: it rewrites each text, runs the
observer LM over original and rewrite, extracts a 3D dynamics tensor
(`[T tokens, 31 layers, 2 channels]`), matches the original-vs-rewrite residual, and scores
with a Fisher/LDA head. The frozen rewrite texts are in `data/rewrites/` and the extracted
tensors in `data/caches/splits/` (per-task caches are recomposed on the fly from these).

---

## 4. Layout

```
detection_benchmark/
├── data/
│   ├── splits/<domain>_<gen>/{train,test}.jsonl     # 16 cleaned single-source splits
│   ├── composed/<task>/{train,test}.jsonl           # 52 task cells (text)
│   ├── rewrites/<split>/{train,test}.rewrites.jsonl # frozen RIDR rewrites
│   └── caches/splits/<split>/{train,test}.npz       # RIDR structural tensors (per split)
├── tasks/<task>/manifest.json                       # task recipe (train/test domain×gen)
├── methods/
│   ├── CONTRACT.md                                  # how a method plugs in
│   ├── ridr/        (structural_self_detector.py + run.py)
│   ├── repreguard/  (adapter/{run_repreguard.py, repreguard_detector.py, RepreGuard/repe} + run.py)
│   ├── roberta/     (established/run_roberta.py + run.py)
│   ├── l2r/ hld/    (vendored implementation + per-task wrapper)
│   ├── imbd/        (vendored SPO core + clean/attack scorers)
│   ├── binoculars/ fast_detect_gpt/ lastde/ dna/    (detector; run via zeroshot/score_all.py)
│   └── zeroshot/score_all.py                        # scores all zero-shot texts once
├── core/
│   ├── metrics.py         # THE uniform metric (AUC, TPR@5%, F1@train-threshold, A & B)
│   ├── run_benchmark.py   # GPU-pool orchestrator -> results/raw_scores
│   └── aggregate.py       # raw scores -> per-cell + balanced tables
├── configs/methods.json   # method registry (name, kind, calibrated, cmd)
├── results/
│   ├── raw_scores/<method>/<task>/{train,test}_scores.jsonl   # per-sample audit trail
│   └── tables/{per_cell_metrics.csv, summary_balanced.md}
├── run_all.sh / run_method.sh
└── README.md / AGENTS.md / methods/CONTRACT.md
```

---

## 5. Run

```bash
# full benchmark (all methods × all tasks) then aggregate:
bash run_all.sh
# or one method:
bash run_method.sh ridr
# rebuild tables from existing raw scores (no GPU):
python core/aggregate.py
```

`core/run_benchmark.py` schedules one (method, task) job per GPU and gates on free memory
(`--min-mb`, default 20000), so it coexists with other users' jobs. It is **idempotent**:
tasks with an existing `results/raw_scores/<method>/<task>/test_scores.jsonl` are skipped, so
a killed run resumes cleanly. Zero-shot methods are scored in one pass (scores are
position-independent). Trained methods run per task.

---

## 6. Add a method or task

**Method:** create `methods/<name>/run.py` implementing the contract in
`methods/CONTRACT.md` (`--task-dir --out-dir --gpu` → writes `train_scores.jsonl` +
`test_scores.jsonl`, each line `{"score": float higher=more-AI, "label": 0|1}`), register it
in `configs/methods.json`, then `bash run_method.sh <name>`. It appears in every table.

**Task:** drop a `tasks/<cell>/manifest.json` (train/test domain×generator lists), rebuild
its `data/composed/<cell>/` from `data/splits/`, and re-run. It joins the per-cell tables
(and the balanced tables if its scenario type matches one of the five).

---

## 7. Current results (44/52-balanced)

| # | Method | AUC | TPR@5% | F1 (A) | F1 (B) |
|---|---|---|---|---|---|
| 1 | **RIDR (ours)** | **0.9789** | **0.9151** | **0.9344** | **0.9359** |
| 2 | L2R | 0.9741 | 0.8919 | 0.9141 | 0.9141 |
| 3 | RepreGuard | 0.9666 | 0.8513 | 0.8669 | 0.8669 |
| 4 | ImBD | 0.9447 | 0.7520 | 0.8485 | 0.8485 |
| 5 | RoBERTa | 0.9233 | 0.8089 | 0.7554 | 0.7733 |
| 6 | HLD | 0.9042 | 0.7578 | 0.8031 | 0.8031 |
| 7 | LastDE++ | 0.8677 | 0.5421 | 0.7795 | 0.7795 |
| 8 | DNA-DetectLLM | 0.8672 | 0.6250 | 0.7610 | 0.7610 |
| 9 | Fast-DetectGPT | 0.8455 | 0.5561 | 0.7399 | 0.7399 |
| 10 | Binoculars | 0.8448 | 0.5772 | 0.7364 | 0.7364 |

RIDR is #1 on all three metrics; its lead is largest on the deployment F1 (train-threshold),
where score-based methods' thresholds transfer poorly under shift. Full detail in
`results/tables/per_cell_metrics.csv`; per-sample scores in `results/raw_scores/`.

---

## 8. Reproducibility notes

- **Frozen rewrites**: RIDR's rewriter samples (stochastic), so the exact rewrite texts are
  frozen in `data/rewrites/` and the structural tensors in `data/caches/splits/`. Metrics
  reproduce from these without re-sampling.
- **Determinism**: extraction and scoring are deterministic; RIDR uses fixed seeds
  {42, 123, 456}; RepreGuard uses seed 2025; RoBERTa uses seed 42.
- **Model weights** (external, not vendored): edit the `DEFAULT_*_MODEL` constants in the
  zero-shot detectors and the `--observer`/`--model` defaults if your model paths differ.
  ImBD reads `IMBD_BASE_MODEL` and `IMBD_ADAPTER`; its official adapter belongs under
  `models/ImBD-inference/` by default.

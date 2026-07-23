# Work log

Chronological record of what was built/changed, so anyone (or a future agent) can see the
state and decisions. Newest first.

## ImBD baseline integration
- Vendored the upstream Style Preference Optimization discrepancy and added a thin wrapper
  around the official `xyzhu1225/ImBD-inference` LoRA on GPT-Neo-2.7B. Model weights stay
  external and are selected through `IMBD_BASE_MODEL` and `IMBD_ADAPTER`.
- Added resumable deterministic clean-text sharding and a registered batch attack scorer
  that loads ImBD once per attack. Completed all 52 clean tasks and 9 attacks x 4
  within-domain tasks on remote GPUs 2-7, with no failed cells or non-finite scores.
- Regenerated clean, attack, detailed, and length-analysis tables. ImBD clean balanced
  result: 0.9447 AUC / 0.7520 TPR@5% / 0.8485 F1.

## HLD baseline integration
- Added the vendored HLD implementation and benchmark wrapper, using half of each task's
  train split to build class-conditional statistical/semantic stores and half to train the
  classifier, following HLD's domain-experiment protocol.
- Completed all 52 clean tasks and the 4 within-domain tasks under all 9 configured attacks.
- Regenerated clean, attack, detailed, and length-analysis tables. HLD's clean balanced
  result is 0.9042 AUC / 0.7578 TPR@5% / 0.8031 F1.

## Attack robustness subsystem (this phase)
- Built `attacks/` — a self-contained attack-evaluation subsystem (see `attacks/README.md`).
- **Attacks implemented**: `paraphrase` and `polish`, applied to the AI text via GPT
  (`gpt-4o-mini`, 云雾/yunwu API; key in gitignored `attacks/.env`). Generated attacked TEST
  data for all 16 splits (`data/attacks/<attack>/<split>/test.jsonl`; `rewritten_clean` keeps
  the pre-attack AI text for audit).
  - Not implemented (missing deps in this env): perturbation (TextAttack not installed),
    DIPPER (model not downloaded), back-translation (needs selenium). Documented as future.
- **Scope decision**: attack tasks = the 4 `within_domain` tasks (in-domain robustness:
  clean train → attacked test). 4 domains × 2 attacks = 8 attack tasks × 6 methods — a
  focused, interpretable set rather than all 52 tasks.
- **Method handling** on attacks: zero-shot reuse clean train scores + score attacked test;
  RepreGuard/RoBERTa run their wrappers on the attack task; RIDR recomposes train from clean
  caches + test from `data/caches_attack/<attack>` (attacked text re-rewritten + extracted).
- **Metrics**: same uniform protocol; F1 threshold from CLEAN train applied to ATTACKED test.
- **Outputs**: `results/attack/<attack>/<method>/<task>/*_scores.jsonl` (per-sample) and
  `results/tables/{attack_robustness.md, attack_per_cell.csv}`.
- Master driver: `bash attacks/run_all_attacks.sh` (tasks → RIDR attack caches → eval →
  aggregate).

## Moved to /ssd/guorui/AAAI (this folder)
- This benchmark is a copy of the original; made it portable and removed EMNLP markers:
  - Fixed the one functional hardcoded path (`methods/zeroshot/score_all.py` BENCH/BL → relative).
  - Renamed `run_repreguard_emnlp.py`→`run_repreguard.py`, `run_roberta_emnlp.py`→`run_roberta.py`
    and updated their callers.
  - Cleaned "EMNLP"/"EMNLP26" text from docstrings, README, AGENTS (left upstream RepreGuard's
    own paper attribution).

## Benchmark state (see README.md / AGENTS.md)
- 10 methods (RIDR, L2R, RepreGuard[adapter], ImBD, RoBERTa, HLD, DNA-DetectLLM,
  Binoculars, Fast-DetectGPT, LastDE++), 52
  clean tasks, uniform metrics from raw per-sample scores.
- Clean headline (44/52-balanced): RIDR 0.9789 / 0.9151 / 0.9344 — #1 on AUC / TPR@5% / F1.
- RepreGuard uses the **adapter** implementation (batched scoring); the pristine upstream repo
  (one-at-a-time scoring) gave higher numbers and was **not** used (per decision).
- Zero-shot F1 uses the **train-best-F1** threshold (not each method's official threshold) —
  fair, no-test-leakage, uniform protocol.

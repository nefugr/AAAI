# Attack robustness subsystem

Evaluates every detector under **adversarial attacks** (attack-generalization: a detector
trained/calibrated on CLEAN data is tested on ATTACKED text). Fully self-contained in the
benchmark; reuses the same 6 methods and the same uniform metric protocol as the main run.

## Design (scope)
- **Attacks** (DetectRL-style, applied to the AI text; human text left unchanged):
  - `paraphrase` — GPT rewrites the AI text (reword + restructure, same meaning/length).
  - `polish` — GPT polishes the AI text to its domain's natural human style (DetectRL
    `paraphrase_polish`).
  - Attack model = `gpt-4o-mini` via the 云雾 (yunwu) OpenAI-compatible API.
  - *(Not run here — need extra deps: perturbation character/word/sent via TextAttack
    DeepWordBug/TextFooler/TextBugger; DIPPER paraphraser; back-translation via selenium.)*
- **Base tasks** = the 4 `within_domain` tasks (in-domain robustness: clean train → attacked
  test, same domain). This is a focused, interpretable set (NOT all 52 tasks): 4 domains × 2
  attacks = 8 attack tasks × 6 methods.
- **Metrics**: identical uniform protocol (AUC / TPR@5% / F1@train-threshold). The F1
  threshold is chosen on the CLEAN train and applied to the ATTACKED test — the realistic
  deployment question ("does a threshold set on clean data survive attacks?").

## Files
```
attacks/
├── .env                       # YUNWU_API_KEY, YUNWU_BASE_URL, ATTACK_MODEL (gitignored)
├── attack_gpt.py              # generate attacked data (paraphrase|polish) via GPT
├── build_attack_tasks.py      # compose attack tasks (clean train + attacked test)
├── build_ridr_attack_caches.py# rebuild RIDR structural caches on attacked text
├── run_attack_eval.py         # run all 6 methods on attack tasks -> results/attack/
├── aggregate_attacks.py       # robustness table (clean vs each attack)
└── run_all_attacks.sh         # master: tasks -> caches -> eval -> aggregate
data/attacks/<attack>/<split>/test.jsonl          # attacked AI text (rewritten_clean keeps original AI)
data/composed_attack/<attack>/<task>/{train,test} # attack tasks
data/caches_attack/<attack>/<split>/test.npz      # RIDR structural tensors on attacked text
results/attack/<attack>/<method>/<task>/*_scores.jsonl
results/tables/{attack_robustness.md, attack_per_cell.csv}
```

## Run
```bash
# 1. generate attacked data (needs attacks/.env with a working key):
python attacks/attack_gpt.py --all --attack paraphrase --part test --workers 20
python attacks/attack_gpt.py --all --attack polish     --part test --workers 20
# 2. everything else (tasks, RIDR caches, eval, aggregate):
bash attacks/run_all_attacks.sh
```

## How each method is evaluated on attacks
- **zero-shot** (Binoculars / Fast-DetectGPT / LastDE++): reuse the clean train scores (same
  texts) and score the attacked test texts. F1 threshold from clean train.
- **RepreGuard / RoBERTa**: run the method wrapper on the attack task (clean train +
  attacked test text) — trains/calibrates on clean, evaluates on attacked.
- **RIDR**: recompose the task cache with train from the clean structural caches and test
  from `data/caches_attack/<attack>` (attacked text re-rewritten + re-extracted).

## Add a new attack
Implement it as a generator writing `data/attacks/<name>/<split>/test.jsonl` in the same
format (keep `original` unchanged; set `rewritten` = attacked AI). Then add `<name>` to the
`ATTACKS` list in `run_all_attacks.sh` and re-run. GPT-based attacks: add a prompt branch in
`attack_gpt.py`. Local attacks (perturbation/DIPPER): add a new generator script.

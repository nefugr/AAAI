# Attack robustness subsystem

Evaluates every detector under attack. **Threat model:** each detector is trained with
surface-perturbation adversarial augmentation, then evaluated on attacked test text. Only the
AI side is attacked — the human `original` is left untouched, so a robust detector must still
flag the attacked AI. Self-contained; reuses the 6 methods and the uniform metric protocol of
the main benchmark.

## Protocol

- **Train**: clean train pairs **+ 10% `character`-perturbation adversarial augmentation**
  (labels unchanged — a typo'd AI pair is still AI). This is the default for all three trainable
  detectors (RIDR, RepreGuard, RoBERTa). Only `character` is ever seen at training time, so
  every other attack column is an **unseen-attack generalization** test.
- **Test**: the AI side is attacked with one of the 9 attacks below; the human side is clean.
- **Base tasks**: the 4 `within_domain` tasks (arxiv / xsum / writing / yelp_review).
  9 attacks × 6 methods × 4 tasks = 216 cells.
- **Metrics**: the uniform protocol (AUC / TPR@5%FPR / F1@train-threshold). The F1 threshold is
  fit on train and applied to the attacked test — the realistic deployment question.
- **Zero-shot detectors** (Binoculars / Fast-DetectGPT / LastDE++) have no training stage, so
  adversarial augmentation does not apply; they are reported as-is.

## Attacks (fidelity documented)

| attack | recipe | fidelity |
|---|---|---|
| `paraphrase` | GPT reword + restructure, meaning/length preserved | faithful |
| `polish` | GPT polish to the domain's natural human style | faithful |
| `data_mixing` | interleave human sentences into the AI text | faithful |
| `prompt_few_shot` / `prompt_ICO` | GPT in-context imitation of human style | faithful |
| `dipper` | DIPPER paraphraser (kalpeshk2011/dipper-paraphraser-xxl), lex=40 / order=40 / prefix=first-sentence / sent_interval=3 | faithful to the original |
| `character` | TextAttack `CharSwapAugmenter` | substitute for DeepWordBug (original needs a TF+USE stack this env can't install) |
| `word` | TextAttack `WordNetAugmenter` | substitute for TextFooler |
| `back_translation` | GPT EN→ZH→EN round-trip | substitute (Google Translate blocked here) |

GPT attacks use `gpt-4o-mini` via the yunwu OpenAI-compatible API (`attacks/.env`, gitignored).

## Reproduce

```bash
# 0. one-time: the adversarial-augmentation train data + its RIDR caches
bash attacks/build_adv_train.sh                 # data/attacks/character/*/train.jsonl (+caches)

# 1. per attack: generate attacked TEST data (examples)
python attacks/attack_gpt.py        --attack paraphrase --all
python attacks/attack_textattack.py --attack character  --all   # base env (textattack)
python attacks/attack_dipper.py     --all --gpu 0
python attacks/attack_datamix.py    --all
python attacks/attack_prompt.py     --attack few_shot   --all

# 2. compose tasks (train = clean + 10% character; test = the attack) and RIDR test caches
T=within_domain_arxiv,within_domain_xsum,within_domain_writing,within_domain_yelp_review
for a in paraphrase polish character word back_translation data_mixing prompt_few_shot prompt_ICO dipper; do
  python attacks/build_attack_tasks.py       --attack $a --tasks $T
  python attacks/build_ridr_attack_caches.py --attack $a
done

# 3. evaluate (adversarial training is the DEFAULT; --adv-ratio 0 disables it)
python attacks/run_attack_eval.py \
  --attacks paraphrase,polish,character,word,back_translation,data_mixing,prompt_few_shot,prompt_ICO,dipper \
  --tasks $T --gpus 0,1,2,3,4,5,6,7 --min-mb 40000

# 4. table -> results/tables/attack_robustness.md
python attacks/aggregate_attacks.py --attacks <same-as-above> --tasks $T
```

## Files

```
attacks/
├── .env                        # YUNWU_API_KEY / YUNWU_BASE_URL / ATTACK_MODEL (gitignored)
├── build_adv_train.sh          # one-time: character-perturbed TRAIN pairs + RIDR caches
├── attack_gpt.py               # paraphrase | polish | back_translation (GPT)
├── attack_textattack.py        # character | word | back_translation (TextAttack, base env)
├── attack_dipper.py            # DIPPER paraphraser (faithful)
├── attack_datamix.py           # data_mixing (pure python)
├── attack_prompt.py            # prompt_few_shot | prompt_ICO (GPT ICL)
├── build_attack_tasks.py       # compose tasks: train = clean + adv aug, test = attacked
├── build_ridr_attack_caches.py # RIDR structural caches on attacked text (--part test|train)
├── run_attack_eval.py          # run 6 methods, adversarial training default -> results/attack/
├── _zeroshot_attack_worker.py  # isolated zero-shot scorer
└── aggregate_attacks.py        # robustness table
```

## Operational notes

- GPU-heavy steps are gated by free memory (`--min-mb`); use 40000 to avoid OOM on the
  RepreGuard/RIDR observer (Llama-3-8B). data_mixing on xsum can produce very long docs —
  RepreGuard supports the `REPREGUARD_MAXLEN` env var to cap sequence length for those cells.
- TextAttack runs in the base conda env (it needs the nltk wordnet/stopwords corpora);
  everything else runs in the `detect` env.
- **Data-provenance audit**: verify a trainable method actually reads the augmented train and
  the attacked test by checking the recorded input paths, not by whether scores change (a
  re-finetuned model perturbs scores by randomness alone). RoBERTa/RepreGuard record
  `train_file`/`test_file` in their `_established`/`_adapter` result JSON.

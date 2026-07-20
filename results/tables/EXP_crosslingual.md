# Cross-lingual experiment: Chinese-train -> English-test (AUROC / TPR@5%FPR / F1 x100)

Detectors trained on a Chinese 百科 corpus (600 pairs, built with the benchmark's construction recipe) and evaluated on each English within_domain test set (100 pairs/domain, subsampled into the same folder). F1 threshold is fixed on the Chinese train scores only. Per-domain then averaged over the 4 English domains. Fast-DetectGPT is zero-shot (no training stage) — a language-agnostic reference.

| Method | AUROC-arxiv | AUROC-xsum | AUROC-writing | AUROC-yelp_review | AUROC | TPR@5% | F1 |
|---|---|---|---|---|---|---|---|
| RIDR | 93.4 | 92.5 | 99.1 | 98.1 | 95.8 | 83.2 | 86.7 |
| RepreGuard | 79.0 | 85.7 | 94.4 | 94.7 | 88.4 | 59.7 | 76.6 |
| RoBERTa | 29.0 | 13.3 | 63.4 | 45.3 | 37.7 | 5.8 | 0.0 |
| L2R | 50.7 | 76.3 | 76.8 | 86.9 | 72.7 | 13.8 | 76.7 |
| Fast-DetectGPT | 71.5 | 83.5 | 84.1 | 97.2 | 84.1 | 58.2 | 75.9 |

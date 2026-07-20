# Component ablation: RIDR modules (in-domain, macro over 4 domains, x100)

Every config reuses the main experiment's frozen faithful@1024 cache (recomposed per domain), so **Full RIDR here is the main-benchmark model** (single seed vs its 3-seed ensemble). AUROC / TPR@5%FPR averaged over the 4 within-domain tasks (arxiv, xsum, writing, yelp_review). Each row removes/alters exactly one component; Δ = change vs Full.

| Component | AUROC | Δ | TPR@5%FPR | Δ |
|---|---|---|---|---|
| Full RIDR | 99.8 |  | 99.5 |  |
| w/o rewrite anchor (single-stream) | 99.8 | -0.0 | 99.1 | -0.4 |
| depth channel only | 99.8 | -0.0 | 99.1 | -0.4 |
| time channel only | 98.7 | -1.1 | 93.3 | -6.2 |
| w/o soft alignment (hard) | 99.6 | -0.2 | 98.5 | -0.9 |
| w/o grid encoder | 97.1 | -2.7 | 87.9 | -11.6 |

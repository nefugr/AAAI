# Ablation: rewrite temperature / sampling (in-domain arxiv subsample, AUROC x100)

RIDR pipeline re-run per config on a 250-train / 200-test arxiv subsample; only the rewrite-sampling strategy changes (observer = rewriter = Llama-3-8B-Instruct).

| Rewrite sampling | AUROC |
|---|---|
| greedy (default) | 99.8 |
| sample T=0.7 | 99.9 |
| sample T=1.0 | 99.3 |

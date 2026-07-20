# Ablation: rewriter / observer model (in-domain arxiv subsample, AUROC x100)

RIDR pipeline re-run per config on a 250-train / 200-test arxiv subsample.

| Config | Rewriter | Observer | AUROC |
|---|---|---|---|
| baseline: Llama3 / Llama3 | Llama-3-8B-Instruct | Llama-3-8B-Instruct | 99.8 |
| rewriter=Llama3.1 | Llama-3.1-8B-Instruct | Llama-3-8B-Instruct | 100.0 |
| rewriter=Falcon-inst | falcon-7b-instruct | Llama-3-8B-Instruct | 99.9 |
| observer=Llama3.1 | Llama-3-8B-Instruct | Llama-3.1-8B-Instruct | 99.4 |
| observer=Falcon | Llama-3-8B-Instruct | falcon-7b | 100.0 |
| observer=Qwen2.5-7B | Llama-3-8B-Instruct | Qwen2.5-7B-Instruct | 99.9 |

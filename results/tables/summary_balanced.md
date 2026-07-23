# Benchmark summary — 44/52-balanced (macro over 5 scenario types)

Metrics computed uniformly from raw scores. F1 protocols: A = calibrated methods@0.5 + others@train-bestF1; B = ALL@train-bestF1.

| Method | AUC | TPR@5% | F1 (A) | F1 (B: all train-bestF1) |
|---|---|---|---|---|
| RIDR | 0.9789 | 0.9151 | 0.9344 | 0.9359 |
| L2R | 0.9741 | 0.8919 | 0.9141 | 0.9141 |
| RepreGuard | 0.9666 | 0.8513 | 0.8669 | 0.8669 |
| ImBD | 0.9447 | 0.7520 | 0.8485 | 0.8485 |
| RoBERTa | 0.9233 | 0.8089 | 0.7554 | 0.7733 |
| HLD | 0.9042 | 0.7578 | 0.8031 | 0.8031 |
| LastDE++ | 0.8677 | 0.5421 | 0.7795 | 0.7795 |
| DNA-DetectLLM | 0.8672 | 0.6250 | 0.7610 | 0.7610 |
| Fast-DetectGPT | 0.8455 | 0.5561 | 0.7399 | 0.7399 |
| Binoculars | 0.8448 | 0.5772 | 0.7364 | 0.7364 |

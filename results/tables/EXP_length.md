# Text-length experiment (within_domain, by word-count bin, x100)

Reuses main-benchmark within_domain scores (RIDR = 3-seed ensemble). TRAIN = each domain's within_domain train (560 pairs, 4 generators); TEST = its within_domain test (140 pairs). Each TEST sample binned by its own word count; per-domain metric then averaged over the 4 domains. F1 uses each domain's train-best-F1 threshold. **bold**=best per bin.


### AUROC

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| RIDR | **99.9** | **99.9** | 99.8 | 99.9 | **99.8** |
| RepreGuard | 97.9 | 99.7 | **100.0** | **100.0** | 99.7 |
| L2R | 95.3 | 98.6 | 98.9 | 98.4 | 98.4 |
| Fast-DetectGPT | 84.7 | 82.2 | 85.6 | 88.9 | 84.8 |
| HLD | 97.3 | 99.4 | 99.9 | 99.9 | 99.7 |
| ImBD | 97.0 | 95.7 | 96.7 | 96.2 | 96.0 |

### TPR@5%FPR

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| RIDR | **99.0** | **99.4** | 99.0 | 99.6 | 99.3 |
| RepreGuard | 95.2 | 99.3 | **100.0** | **100.0** | 99.1 |
| L2R | 66.8 | 94.2 | 95.7 | 94.1 | 93.2 |
| Fast-DetectGPT | 57.3 | 51.7 | 59.2 | 69.0 | 56.1 |
| HLD | 74.4 | 99.0 | 99.9 | 99.9 | **99.6** |
| ImBD | 86.2 | 84.7 | 86.3 | 89.2 | 85.1 |

### F1 (domain train-threshold)

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| RIDR | **99.0** | 98.0 | 98.2 | 99.1 | 98.2 |
| RepreGuard | 90.2 | 97.3 | 97.9 | 99.2 | 97.6 |
| L2R | 92.0 | 92.8 | 94.9 | 94.2 | 94.6 |
| Fast-DetectGPT | 76.1 | 75.8 | 76.5 | 86.7 | 78.0 |
| HLD | 97.9 | **99.2** | **99.2** | **99.8** | **99.4** |
| ImBD | 90.8 | 88.4 | 89.7 | 93.0 | 89.9 |

| _n samples_ | 602 | 1761 | 1549 | 568 | 4480 |

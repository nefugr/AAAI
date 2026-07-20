# Text-length experiment (AUROC x100 by word-count bin, within_domain)

Each sample binned by its own word count; per-domain AUROC then averaged over the 4 within_domain domains (raw scores are not cross-domain calibrated). **bold**=best per bin.

| Method | <150 | 150-225 | 225-325 | >325 | overall |
|---|---|---|---|---|---|
| RIDR | **99.9** | **99.9** | 99.8 | 99.9 | **99.8** |
| RepreGuard | 97.9 | 99.7 | **100.0** | **100.0** | 99.7 |
| L2R | 95.3 | 98.6 | 98.9 | 98.4 | 98.4 |
| Fast-DetectGPT | 84.7 | 82.2 | 85.6 | 88.9 | 84.8 |
| _n samples_ | 602 | 1761 | 1549 | 568 | 4480 |

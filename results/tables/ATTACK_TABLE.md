# Attack robustness (AUROC x100, adversarial-training default)

Trainable detectors trained with +10% character augmentation; only `character` is seen at training time (all other columns unseen). Zero-shot detectors have no training stage. **bold**=best, <u>underline</u>=2nd.

| Method | Clean | Para. | Polish | Char. | Word | BackTr. | DataMix | Pmt-FS | Pmt-ICO | DIPPER |
|---|---|---|---|---|---|---|---|---|---|---|
| RIDR | <u>99.8</u> | <u>99.9</u> | <u>99.9</u> | 98.8 | 96.1 | 99.7 | 85.9 | 99.8 | 99.9 | 99.3 |
| RepreGuard | 99.7 | 99.8 | 99.8 | 96.4 | 98.3 | 99.7 | 95.5 | 95.5 | 97.0 | 98.7 |
| RoBERTa | **100.0** | **100.0** | **100.0** | **99.9** | **100.0** | **100.0** | **96.6** | **100.0** | **100.0** | **100.0** |
| L2R | 98.4 | 94.2 | 99.0 | 96.9 | 95.9 | 98.5 | <u>96.0</u> | 98.5 | 98.3 | 96.8 |
| DNA-DetectLLM | 86.9 | 75.5 | 86.3 | 58.5 | 61.4 | 86.1 | 72.5 | 94.8 | 94.7 | 89.6 |
| Binoculars | 84.6 | 68.2 | 82.5 | 44.2 | 44.0 | 82.3 | 68.7 | 93.4 | 92.9 | 88.9 |
| Fast-DetectGPT | 84.8 | 68.9 | 82.4 | 46.8 | 45.7 | 82.1 | 77.5 | 91.2 | 90.8 | 88.4 |
| LastDE++ | 86.9 | 65.7 | 81.4 | 26.7 | 12.0 | 79.1 | 51.4 | 91.2 | 90.3 | 88.5 |
| HLD | 99.7 | 99.4 | 99.8 | <u>99.2</u> | <u>99.8</u> | <u>99.8</u> | 88.0 | 99.3 | 99.5 | <u>99.7</u> |
| ImBD | 96.0 | 92.8 | 97.0 | 67.7 | 52.7 | 94.0 | 81.1 | <u>99.9</u> | <u>100.0</u> | 95.8 |

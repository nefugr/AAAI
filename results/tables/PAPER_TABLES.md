# Paper-ready result tables

AUC, uniform metric protocol. Bold = best per column (LaTeX).

## Table 1 — Main detection benchmark (AUC by scenario, macro over 5 settings)

### Detection AUC per scenario type

52 composed tasks grouped into 5 scenario types; each cell = mean AUC over that type.

| Method | Within-Dom | Within-Mod | Cross-Mod | Cross-Dom | SS-OOD | Macro |
|---|---|---|---|---|---|---|
| RIDR | 0.998 | 0.995 | 0.988 | 0.970 | 0.943 | 0.979 |
| RepreGuard | 0.997 | 0.971 | 0.963 | 0.959 | 0.942 | 0.967 |
| RoBERTa | 1.000 | 0.998 | 0.997 | 0.957 | 0.665 | 0.923 |
| Binoculars | 0.846 | 0.848 | 0.848 | 0.846 | 0.837 | 0.845 |
| Fast-DetectGPT | 0.848 | 0.847 | 0.847 | 0.848 | 0.837 | 0.845 |
| LastDE++ | 0.869 | 0.869 | 0.869 | 0.869 | 0.863 | 0.868 |

<details><summary>LaTeX</summary>

```latex
\begin{table*}[t]\centering
\caption{Detection performance (AUC) across five generalization settings.}
\label{tab:main}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Method & Within-Dom & Within-Mod & Cross-Mod & Cross-Dom & SS-OOD & Macro \\
\midrule
RIDR & 0.998 & 0.995 & 0.988 & \textbf{0.970} & \textbf{0.943} & \textbf{0.979} \\
RepreGuard & 0.997 & 0.971 & 0.963 & 0.959 & 0.942 & 0.967 \\
RoBERTa & \textbf{1.000} & \textbf{0.998} & \textbf{0.997} & 0.957 & 0.665 & 0.923 \\
Binoculars & 0.846 & 0.848 & 0.848 & 0.846 & 0.837 & 0.845 \\
Fast-DetectGPT & 0.848 & 0.847 & 0.847 & 0.848 & 0.837 & 0.845 \\
LastDE++ & 0.869 & 0.869 & 0.869 & 0.869 & 0.863 & 0.868 \\
\bottomrule
\end{tabular}}
\end{table*}
```
</details>

## Table 2 — Attack robustness (AUC; adversarial training with 10% character)

### Attack robustness AUC

Trainable detectors trained with +10% character augmentation; only `character` is seen at training time (all other columns are unseen attacks). Zero-shot detectors have no training stage. AI side attacked; human side clean.

| Method | Clean | Para. | Polish | Char. | Word | BackTr. | DataMix | Pmt-FS | Pmt-ICO | DIPPER |
|---|---|---|---|---|---|---|---|---|---|---|
| RIDR | 0.998 | 0.999 | 0.999 | 0.988 | 0.961 | 0.997 | 0.859 | 0.998 | 0.999 | 0.993 |
| RepreGuard | 0.997 | 0.998 | 0.998 | 0.964 | 0.983 | 0.997 | 0.955 | 0.955 | 0.970 | 0.987 |
| RoBERTa | 1.000 | 1.000 | 1.000 | 0.999 | 1.000 | 1.000 | 0.966 | 1.000 | 1.000 | 1.000 |
| Binoculars | 0.846 | 0.682 | 0.825 | 0.442 | 0.440 | 0.823 | 0.687 | 0.934 | 0.929 | 0.889 |
| Fast-DetectGPT | 0.848 | 0.689 | 0.824 | 0.468 | 0.457 | 0.821 | 0.775 | 0.912 | 0.908 | 0.884 |
| LastDE++ | 0.869 | 0.657 | 0.814 | 0.267 | 0.120 | 0.791 | 0.514 | 0.912 | 0.903 | 0.885 |

<details><summary>LaTeX</summary>

```latex
\begin{table*}[t]\centering
\caption{Robustness (AUC) under nine attacks with adversarial training.}
\label{tab:attack}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccccccc}
\toprule
Method & Clean & Para. & Polish & Char. & Word & BackTr. & DataMix & Pmt-FS & Pmt-ICO & DIPPER \\
\midrule
RIDR & 0.998 & 0.999 & 0.999 & 0.988 & 0.961 & 0.997 & 0.859 & 0.998 & 0.999 & 0.993 \\
RepreGuard & 0.997 & 0.998 & 0.998 & 0.964 & 0.983 & 0.997 & 0.955 & 0.955 & 0.970 & 0.987 \\
RoBERTa & \textbf{1.000} & \textbf{1.000} & \textbf{1.000} & \textbf{0.999} & \textbf{1.000} & \textbf{1.000} & \textbf{0.966} & \textbf{1.000} & \textbf{1.000} & \textbf{1.000} \\
Binoculars & 0.846 & 0.682 & 0.825 & 0.442 & 0.440 & 0.823 & 0.687 & 0.934 & 0.929 & 0.889 \\
Fast-DetectGPT & 0.848 & 0.689 & 0.824 & 0.468 & 0.457 & 0.821 & 0.775 & 0.912 & 0.908 & 0.884 \\
LastDE++ & 0.869 & 0.657 & 0.814 & 0.267 & 0.120 & 0.791 & 0.514 & 0.912 & 0.903 & 0.885 \\
\bottomrule
\end{tabular}}
\end{table*}
```
</details>


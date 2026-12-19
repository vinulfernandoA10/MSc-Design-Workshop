# RQ3 selective prediction and RQ4 deep ensembles (pneumoniamnist, dermamnist, bloodmnist, organcmnist; checkpoint selected by val NLL)

AURC = area under the risk-coverage curve (lower is better): the average error rate among the cases the
model keeps, over every coverage from 0 to 100%. Severity 5 = mean over the 5 corruption types.

## RQ3: AURC ↓ (mean over 5 seeds)

| Method | pneumoniamnist clean | pneumoniamnist sev5 | dermamnist clean | dermamnist sev5 | bloodmnist clean | bloodmnist sev5 | organcmnist clean | organcmnist sev5 |
|---|---|---|---|---|---|---|---|---|
| Cross-entropy | 0.057 | 0.192 | 0.085 | 0.272 | 0.004 | 0.374 | 0.015 | 0.365 |
| CE + temp. scaling | 0.057 | 0.191 | 0.085 | 0.272 | 0.006 | 0.373 | 0.015 | 0.363 |
| Label smoothing | 0.173 | 0.287 | 0.093 | 0.260 | 0.012 | 0.420 | 0.018 | 0.375 |
| LS + temp. scaling | 0.173 | 0.287 | 0.093 | 0.260 | 0.012 | 0.420 | 0.017 | 0.374 |
| Focal loss | 0.051 | 0.159 | 0.089 | 0.235 | 0.006 | 0.390 | 0.016 | 0.376 |
| Focal + temp. scaling | 0.051 | 0.159 | 0.089 | 0.235 | 0.005 | 0.390 | 0.016 | 0.377 |
| MC Dropout | 0.059 | 0.155 | 0.087 | 0.271 | 0.004 | 0.356 | 0.015 | 0.376 |
| MC Dropout + temp. scaling | 0.059 | 0.155 | 0.087 | 0.271 | 0.005 | 0.356 | 0.015 | 0.375 |
| Deep ensemble (5 × CE) | 0.047 | 0.181 | 0.075 | 0.230 | 0.003 | 0.351 | 0.010 | 0.360 |

## RQ3: AURC, clean: paired Wilcoxon over (dataset, seed), Holm-corrected

| A | vs B | n | Δ (A − B) | A wins | ties | p (Holm) |
|---|---|---|---|---|---|---|
| Label smoothing | Cross-entropy | 20 | +0.0078 | 3/20 | 0 | 0.0007 * |
| Focal loss | Cross-entropy | 20 | +0.0008 | 9/20 | 0 | 0.9273 |
| MC Dropout | Cross-entropy | 20 | +0.0004 | 8/20 | 0 | 0.6344 |
| CE + temp. scaling | Cross-entropy | 20 | +0.0000 | 7/20 | 4 | 0.3937 |
| LS + temp. scaling | Label smoothing | 20 | -0.0002 | 16/20 | 3 | 0.0021 * |
| Focal + temp. scaling | Focal loss | 20 | -0.0000 | 11/20 | 5 | 0.6344 |
| MC Dropout + temp. scaling | MC Dropout | 20 | +0.0000 | 7/20 | 2 | 0.4098 |

## RQ3: AURC, severity 5: paired Wilcoxon over (dataset, seed), Holm-corrected

| A | vs B | n | Δ (A − B) | A wins | ties | p (Holm) |
|---|---|---|---|---|---|---|
| Label smoothing | Cross-entropy | 20 | +0.0299 | 5/20 | 0 | 0.1865 |
| Focal loss | Cross-entropy | 20 | -0.0073 | 12/20 | 0 | 0.6236 |
| MC Dropout | Cross-entropy | 20 | -0.0117 | 13/20 | 0 | 0.4559 |
| CE + temp. scaling | Cross-entropy | 20 | -0.0000 | 12/20 | 0 | 0.3495 |
| LS + temp. scaling | Label smoothing | 20 | -0.0001 | 13/20 | 0 | 0.6073 |
| Focal + temp. scaling | Focal loss | 20 | +0.0000 | 7/20 | 4 | 0.6236 |
| MC Dropout + temp. scaling | MC Dropout | 20 | -0.0004 | 14/20 | 0 | 0.3495 |

## RQ4: single models (mean over 5 seeds) vs the 5-model deep ensemble

Training cost: ensemble 5×, MC Dropout 1× (but 20 forward passes at test time), the others 1×.

| Dataset | Method | ECE clean | ECE sev 5 | AURC clean | AURC sev 5 | Acc clean | Acc sev 5 |
|---|---|---|---|---|---|---|---|
| pneumoniamnist | Cross-entropy | 0.122 | 0.282 | 0.057 | 0.192 | 0.838 | 0.667 |
| pneumoniamnist | CE + temp. scaling | 0.116 | 0.273 | 0.057 | 0.191 | 0.838 | 0.667 |
| pneumoniamnist | Label smoothing | 0.086 | 0.227 | 0.173 | 0.287 | 0.847 | 0.694 |
| pneumoniamnist | Focal loss | 0.094 | 0.216 | 0.051 | 0.159 | 0.847 | 0.710 |
| pneumoniamnist | MC Dropout | 0.121 | 0.246 | 0.059 | 0.155 | 0.843 | 0.707 |
| pneumoniamnist | MC Dropout + temp. scaling | 0.113 | 0.234 | 0.059 | 0.155 | 0.843 | 0.707 |
| pneumoniamnist | **Deep ensemble (5 × CE)** | 0.101 | 0.264 | 0.047 | 0.181 | 0.841 | 0.659 |
| dermamnist | Cross-entropy | 0.035 | 0.110 | 0.085 | 0.272 | 0.736 | 0.596 |
| dermamnist | CE + temp. scaling | 0.021 | 0.097 | 0.085 | 0.272 | 0.736 | 0.596 |
| dermamnist | Label smoothing | 0.053 | 0.090 | 0.093 | 0.260 | 0.738 | 0.619 |
| dermamnist | Focal loss | 0.068 | 0.084 | 0.089 | 0.235 | 0.737 | 0.639 |
| dermamnist | MC Dropout | 0.037 | 0.117 | 0.087 | 0.271 | 0.735 | 0.608 |
| dermamnist | MC Dropout + temp. scaling | 0.026 | 0.108 | 0.087 | 0.271 | 0.735 | 0.608 |
| dermamnist | **Deep ensemble (5 × CE)** | 0.026 | 0.076 | 0.075 | 0.230 | 0.764 | 0.643 |
| bloodmnist | Cross-entropy | 0.029 | 0.413 | 0.004 | 0.374 | 0.954 | 0.517 |
| bloodmnist | CE + temp. scaling | 0.010 | 0.338 | 0.006 | 0.373 | 0.954 | 0.517 |
| bloodmnist | Label smoothing | 0.073 | 0.255 | 0.012 | 0.420 | 0.957 | 0.521 |
| bloodmnist | Focal loss | 0.017 | 0.307 | 0.006 | 0.390 | 0.955 | 0.515 |
| bloodmnist | MC Dropout | 0.024 | 0.368 | 0.004 | 0.356 | 0.956 | 0.535 |
| bloodmnist | MC Dropout + temp. scaling | 0.010 | 0.302 | 0.005 | 0.356 | 0.956 | 0.535 |
| bloodmnist | **Deep ensemble (5 × CE)** | 0.010 | 0.258 | 0.003 | 0.351 | 0.961 | 0.541 |
| organcmnist | Cross-entropy | 0.061 | 0.353 | 0.015 | 0.365 | 0.905 | 0.529 |
| organcmnist | CE + temp. scaling | 0.033 | 0.272 | 0.015 | 0.363 | 0.905 | 0.529 |
| organcmnist | Label smoothing | 0.067 | 0.206 | 0.018 | 0.375 | 0.918 | 0.539 |
| organcmnist | Focal loss | 0.020 | 0.243 | 0.016 | 0.376 | 0.901 | 0.523 |
| organcmnist | MC Dropout | 0.051 | 0.324 | 0.015 | 0.376 | 0.906 | 0.526 |
| organcmnist | MC Dropout + temp. scaling | 0.031 | 0.268 | 0.015 | 0.375 | 0.906 | 0.526 |
| organcmnist | **Deep ensemble (5 × CE)** | 0.024 | 0.268 | 0.010 | 0.360 | 0.919 | 0.541 |

## RQ4: datasets (of 4) where the single method beats the deep ensemble

| Method | ECE clean | ECE sev 5 | AURC clean | AURC sev 5 |
|---|---|---|---|---|
| Cross-entropy | 0 | 0 | 0 | 0 |
| CE + temp. scaling | 2 | 0 | 0 | 0 |
| Label smoothing | 1 | 3 | 0 | 0 |
| Focal loss | 2 | 2 | 0 | 1 |
| MC Dropout | 0 | 1 | 0 | 1 |
| MC Dropout + temp. scaling | 2 | 1 | 0 | 1 |

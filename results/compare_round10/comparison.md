# Cross-dataset comparison

| dataset | accuracy_% | macro_f1_% | det_precision | det_recall | det_f1 | mean_FPR | honest_removed | true_attackers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | 97.04 | 97.03 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0;1;6;11 |
| fashion_mnist | 79.33 | 78.55 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0;1;6;11 |
| cifar10 | 28.32 | 22.53 | 0.714 | 0.250 | 0.370 | 0.033 | 2 | 0;1;6;11 |

Non-IID severity used by the detector is **estimated from the output-layer bias update** (no raw client data). True label distributions are logged only for evaluation.

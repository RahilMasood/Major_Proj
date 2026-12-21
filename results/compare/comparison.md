# Cross-dataset comparison

| dataset | accuracy_% | macro_f1_% | det_precision | det_recall | det_f1 | mean_FPR | honest_removed | true_attackers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| mnist | 97.76 | 97.74 | 1.000 | 0.938 | 0.968 | 0.000 | 0 | 0;1;7;13 |
| fashion_mnist | 83.71 | 83.09 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0;1;7;13 |
| kmnist | 89.68 | 89.70 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0;1;7;13 |

Non-IID severity used by the detector is **estimated from the output-layer bias update** (no raw client data). True label distributions are logged only for evaluation.


# Terminal Output

===== mnist =====
  attackers: [0, 1, 7, 13]
  sybil groups: {'0': [1, 7, 13]}
  heterogeneity: 0.070–0.542 (mean 0.263)
  r 1 acc=71.29% loss=1.1815 flagged=[0] P=1.00 R=0.25 FPR=0.00
  r 2 acc=88.76% loss=0.3781 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 3 acc=93.30% loss=0.2254 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 4 acc=95.14% loss=0.1644 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 5 acc=95.74% loss=0.1400 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 6 acc=96.57% loss=0.1167 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 7 acc=97.00% loss=0.0980 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 8 acc=97.14% loss=0.0922 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 9 acc=97.33% loss=0.0838 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r10 acc=97.57% loss=0.0769 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r11 acc=97.54% loss=0.0744 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r12 acc=97.76% loss=0.0676 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  -> acc 97.76% | pooled F1 0.968 | FPR 0.000 | honest removed 0

===== fashion_mnist =====
  attackers: [0, 1, 7, 13]
  sybil groups: {'0': [1, 7, 13]}
  heterogeneity: 0.062–0.591 (mean 0.268)
  r 1 acc=60.97% loss=1.1232 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 2 acc=74.44% loss=0.7254 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 3 acc=76.19% loss=0.6383 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 4 acc=77.84% loss=0.5895 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 5 acc=79.11% loss=0.5495 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 6 acc=80.15% loss=0.5278 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 7 acc=81.16% loss=0.4967 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 8 acc=81.49% loss=0.4853 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 9 acc=82.70% loss=0.4591 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r10 acc=82.94% loss=0.4515 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r11 acc=83.71% loss=0.4305 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r12 acc=83.71% loss=0.4277 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  -> acc 83.71% | pooled F1 1.000 | FPR 0.000 | honest removed 0

===== kmnist =====
  attackers: [0, 1, 7, 13]
  sybil groups: {'0': [1, 7, 13]}
  heterogeneity: 0.062–0.591 (mean 0.268)
  r 1 acc=55.45% loss=1.5486 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 2 acc=65.36% loss=1.0792 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 3 acc=73.99% loss=0.8038 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 4 acc=77.67% loss=0.6859 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 5 acc=80.12% loss=0.6105 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 6 acc=82.75% loss=0.5368 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 7 acc=84.64% loss=0.4874 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 8 acc=86.44% loss=0.4440 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r 9 acc=87.48% loss=0.4160 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r10 acc=88.20% loss=0.3929 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r11 acc=88.80% loss=0.3769 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  r12 acc=89.68% loss=0.3518 flagged=[0, 1, 7, 13] P=1.00 R=1.00 FPR=0.00
  -> acc 89.68% | pooled F1 1.000 | FPR 0.000 | honest removed 0

Comparison written to results\compare\comparison.md
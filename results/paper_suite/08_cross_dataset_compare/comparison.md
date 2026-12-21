# Cross-dataset comparison

Clients per run: **20**; protocol identical except dataset (and CIFAR train subsample).

| dataset | clients | honest | attackers | accuracy_% | macro_f1_% | det_precision | det_recall | det_f1 | mean_FPR | honest_removed | true_attackers |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MNIST | 20 | 16 | 4 | 97.56 | 97.54 | 1.000 | 1.000 | 1.000 | 0.000 | 0 | 0;1;7;13 |
| Fashion-MNIST | 20 | 16 | 4 | 82.70 | 81.86 | 1.000 | 0.850 | 0.919 | 0.000 | 0 | 0;1;7;13 |
| Kuzushiji-MNIST (KMNIST) | 20 | 16 | 4 | 87.99 | 88.02 | 1.000 | 0.925 | 0.961 | 0.000 | 0 | 0;1;7;13 |
| CIFAR-10 (Sifaton / see-far-ten) | 20 | 16 | 4 | 41.66 | 39.49 | 0.909 | 1.000 | 0.952 | 0.025 | 4 | 0;1;7;13 |

Non-IID severity used by the detector is **estimated from the output-layer bias update** (no raw client data). True label distributions are logged only for evaluation.

Score and Sybil thresholds default to **adaptive** (non-stringent): median + robust σ with documented floor/cap — see each run’s `SUMMARY.md` → Threshold justification.

## Dataset descriptions

### MNIST

Handwritten digit recognition (0–9). 60,000 training and 10,000 test greyscale 28×28 images across 10 classes. Low intra-class variation makes it a strong federated baseline where a shallow CNN readily exceeds 97–99% accuracy under FedAvg.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.

### Fashion-MNIST

Clothing-item classification with the same 28×28 greyscale, 10-class, 60k/10k split as MNIST (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot). Higher intra-class visual variation than digits.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy is typically ~10–15 points below MNIST under the same CNN and FL protocol because clothing classes overlap visually (e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that overlap: a client that rarely sees shirts cannot teach the global model those fine boundaries. Any residual undetected attackers hurt Fashion-MNIST more than MNIST for the same reason.

### Kuzushiji-MNIST (KMNIST)

Cursive Japanese character recognition with MNIST-compatible 28×28 greyscale images, 10 classes, 60k train / 10k test. Within-class stroke variation is much larger than Arabic digits.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.

### CIFAR-10 (Sifaton / see-far-ten)

Natural-image object recognition: 32×32 RGB images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). 50,000 training and 10,000 test images. Often referred to colloquially as “Sifaton” (CIFAR-ten).

- 10 classes; 32×32 RGB; 50,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy is substantially lower than MNIST-family tasks because (1) colour natural images need richer features than a small CNN with one local epoch typically learns, (2) classes are visually confusable (cat/dog, automobile/truck), (3) paper sweeps often subsample training for runtime, and (4) Non-IID silos leave each client with incomplete class coverage. Detection quality can remain high even when absolute classification accuracy is modest—those two metrics measure different things.

## Per-dataset accuracy reduction reasons

### MNIST

- Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.

### Fashion-MNIST

- Vs MNIST under the same protocol: +14.86 percentage points (97.56% → 82.70%).
- Accuracy is typically ~10–15 points below MNIST under the same CNN and FL protocol because clothing classes overlap visually (e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that overlap: a client that rarely sees shirts cannot teach the global model those fine boundaries. Any residual undetected attackers hurt Fashion-MNIST more than MNIST for the same reason.
- 6 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.

### Kuzushiji-MNIST (KMNIST)

- Vs MNIST under the same protocol: +9.57 percentage points (97.56% → 87.99%).
- Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
- 3 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.

### CIFAR-10 (Sifaton / see-far-ten)

- Vs MNIST under the same protocol: +55.90 percentage points (97.56% → 41.66%).
- Accuracy is substantially lower than MNIST-family tasks because (1) colour natural images need richer features than a small CNN with one local epoch typically learns, (2) classes are visually confusable (cat/dog, automobile/truck), (3) paper sweeps often subsample training for runtime, and (4) Non-IID silos leave each client with incomplete class coverage. Detection quality can remain high even when absolute classification accuracy is modest—those two metrics measure different things.
- 4 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- Mean false-positive rate was 0.025, indicating some over-filtering of honest updates.
- Task difficulty dominates absolute accuracy here: detection F1 should be read separately from classification accuracy.


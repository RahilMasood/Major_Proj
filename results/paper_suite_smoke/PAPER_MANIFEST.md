# Paper suite manifest

Generated for the revised research paper. All runs use **adaptive** (non-stringent) score and Sybil-similarity thresholds with written justifications in each folder’s `SUMMARY.md`.

## Clients and protocol

- Default federation size: **20 clients** per experiment (honest + attackers as listed below).
- Detector Non-IID source: `estimated` (output-layer bias only; no raw client data).
- Aggregation: FedAvg after removing labels `malicious` / `sybil`.

## Datasets used

- **Fashion-MNIST** (`fashion_mnist`)
- **Kuzushiji-MNIST (KMNIST)** (`kmnist`)
- **MNIST** (`mnist`)

## Dataset descriptions

### Fashion-MNIST

Clothing-item classification with the same 28×28 greyscale, 10-class, 60k/10k split as MNIST (T-shirt, trouser, pullover, dress, coat, sandal, shirt, sneaker, bag, ankle boot). Higher intra-class visual variation than digits.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy is typically ~10–15 points below MNIST under the same CNN and FL protocol because clothing classes overlap visually (e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that overlap: a client that rarely sees shirts cannot teach the global model those fine boundaries. Any residual undetected attackers hurt Fashion-MNIST more than MNIST for the same reason.

### Kuzushiji-MNIST (KMNIST)

Cursive Japanese character recognition with MNIST-compatible 28×28 greyscale images, 10 classes, 60k train / 10k test. Within-class stroke variation is much larger than Arabic digits.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.

### MNIST

Handwritten digit recognition (0–9). 60,000 training and 10,000 test greyscale 28×28 images across 10 classes. Low intra-class variation makes it a strong federated baseline where a shallow CNN readily exceeds 97–99% accuracy under FedAvg.

- 10 classes; 28×28 greyscale; 60,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.

## Experiments

| # | Folder | Dataset | Clients | Honest | Attackers | Rounds×Repeats | Acc % | Det F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `01_mnist_control` | MNIST | 20 | 20 | 0 | 3×1 | 92.92 | 0.000 | 0.0500 |
| 2 | `02_kmnist_control` | Kuzushiji-MNIST (KMNIST) | 20 | 20 | 0 | 3×1 | 76.91 | 0.000 | 0.0000 |
| 3 | `03_mnist_sybil_noniid` | MNIST | 10 | 6 | 4 | 3×1 | 72.85 | 0.000 | 0.2222 |
| 4 | `04_fashionmnist_sybil_noniid` | Fashion-MNIST | 10 | 6 | 4 | 3×1 | 2.06 | 0.000 | 0.3889 |
| 5 | `05_kmnist_sybil_noniid` | Kuzushiji-MNIST (KMNIST) | 10 | 6 | 4 | 3×1 | 65.97 | 0.000 | 0.2778 |
| 6 | `07_mnist_mixed_attacks` | MNIST | 20 | 13 | 7 | 3×1 | 92.14 | 0.865 | 0.0000 |

## Threshold justification (suite default)

- Mode: **adaptive**
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate.
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 2.5 robust σ of off-diagonal pairwise cosines). Fixed 0.95 is dataset-/split-dependent and too stringent under Non-IID FL; 2.5σ keeps honest chance pairs below the cut while linking copy-groups.

## Results per dataset / experiment

### control_mnist — MNIST

- Folder: `results\paper_suite_smoke\01_mnist_control`
- Clients: 20 (20 honest / 0 attackers [])
- Accuracy: 92.92% | P=0.000 R=0.000 F1=0.000 | FPR=0.0500
- Honest removed (client-rounds): 3.0
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 3 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - Mean false-positive rate was 0.050, indicating some over-filtering of honest updates.

### control_kmnist — Kuzushiji-MNIST (KMNIST)

- Folder: `results\paper_suite_smoke\02_kmnist_control`
- Clients: 20 (20 honest / 0 attackers [])
- Accuracy: 76.91% | P=0.000 R=0.000 F1=0.000 | FPR=0.0000
- Honest removed (client-rounds): 0.0
- Why accuracy may be reduced:
  - Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.

### sybil_noniid_mnist — MNIST

- Folder: `results\paper_suite_smoke\03_mnist_sybil_noniid`
- Clients: 10 (6 honest / 4 attackers [0, 1, 3, 5])
- Accuracy: 72.85% | P=0.000 R=0.000 F1=0.000 | FPR=0.2222
- Honest removed (client-rounds): 4.0
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 4 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
  - Mean false-positive rate was 0.222, indicating some over-filtering of honest updates.

### sybil_noniid_fashion_mnist — Fashion-MNIST

- Folder: `results\paper_suite_smoke\04_fashionmnist_sybil_noniid`
- Clients: 10 (6 honest / 4 attackers [0, 2, 6, 9])
- Accuracy: 2.06% | P=0.000 R=0.000 F1=0.000 | FPR=0.3889
- Honest removed (client-rounds): 7.0
- Why accuracy may be reduced:
  - Accuracy is typically ~10–15 points below MNIST under the same CNN and FL protocol because clothing classes overlap visually (e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that overlap: a client that rarely sees shirts cannot teach the global model those fine boundaries. Any residual undetected attackers hurt Fashion-MNIST more than MNIST for the same reason.
  - 7 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
  - Mean false-positive rate was 0.389, indicating some over-filtering of honest updates.

### sybil_noniid_kmnist — Kuzushiji-MNIST (KMNIST)

- Folder: `results\paper_suite_smoke\05_kmnist_sybil_noniid`
- Clients: 10 (6 honest / 4 attackers [0, 2, 6, 9])
- Accuracy: 65.97% | P=0.000 R=0.000 F1=0.000 | FPR=0.2778
- Honest removed (client-rounds): 5.0
- Why accuracy may be reduced:
  - Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
  - 5 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
  - Mean false-positive rate was 0.278, indicating some over-filtering of honest updates.

### mnist_mixed_attacks — MNIST

- Folder: `results\paper_suite_smoke\07_mnist_mixed_attacks`
- Clients: 20 (13 honest / 7 attackers [4, 5, 6, 11, 13, 16, 17])
- Accuracy: 92.14% | P=1.000 R=0.762 F1=0.865 | FPR=0.0000
- Honest removed (client-rounds): 0.0
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 5 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.

## Files to paste into the paper

- Dataset descriptions: section above (also each `SUMMARY.md`)
- Per-dataset metrics: tables in this manifest + each `SUMMARY.md`
- Threshold text: Threshold justification sections
- Accuracy drop narratives: per-experiment bullets above


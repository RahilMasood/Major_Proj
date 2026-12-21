# Paper suite manifest

Generated for the revised research paper. All runs use **adaptive** (non-stringent) score and Sybil-similarity thresholds with written justifications in each folder’s `SUMMARY.md`.

## Clients and protocol

- Default federation size: **20 clients** per experiment (honest + attackers as listed below).
- Detector Non-IID source: `estimated` (output-layer bias only; no raw client data).
- Aggregation: FedAvg after removing labels `malicious` / `sybil`.

## Datasets used

- **CIFAR-10 (Sifaton / see-far-ten)** (`cifar10`)
- **Fashion-MNIST** (`fashion_mnist`)
- **Kuzushiji-MNIST (KMNIST)** (`kmnist`)
- **MNIST** (`mnist`)
- **mnist,fashion_mnist,kmnist,cifar10** (`mnist,fashion_mnist,kmnist,cifar10`)

## Dataset descriptions

### CIFAR-10 (Sifaton / see-far-ten)

Natural-image object recognition: 32×32 RGB images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). 50,000 training and 10,000 test images. Often referred to colloquially as “Sifaton” (CIFAR-ten).

- 10 classes; 32×32 RGB; 50,000 train / 10,000 test

**Why accuracy may be lower:** Accuracy is substantially lower than MNIST-family tasks because (1) colour natural images need richer features than a small CNN with one local epoch typically learns, (2) classes are visually confusable (cat/dog, automobile/truck), (3) paper sweeps often subsample training for runtime, and (4) Non-IID silos leave each client with incomplete class coverage. Detection quality can remain high even when absolute classification accuracy is modest—those two metrics measure different things.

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

### mnist,fashion_mnist,kmnist,cifar10

Custom / unlisted dataset `mnist,fashion_mnist,kmnist,cifar10`.

**Why accuracy may be lower:** No curated accuracy rationale is stored for this dataset; compare against a no-attack control under the same model.

## Experiments

| # | Folder | Dataset | Clients | Honest | Attackers | Rounds×Repeats | Acc % | Det F1 | FPR |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `01_mnist_control` | MNIST | 20 | 20 | 0 | 20×1 | 98.32 | 0.000 | 0.1075 |
| 2 | `02_kmnist_control` | Kuzushiji-MNIST (KMNIST) | 20 | 20 | 0 | 20×1 | 92.51 | 0.000 | 0.0750 |
| 3 | `03_mnist_sybil_noniid` | MNIST | 20 | 16 | 4 | 20×3 | 98.27 | 0.946 | 0.0052 |
| 4 | `04_fashionmnist_sybil_noniid` | Fashion-MNIST | 20 | 16 | 4 | 20×3 | 83.61 | 0.945 | 0.0250 |
| 5 | `05_kmnist_sybil_noniid` | Kuzushiji-MNIST (KMNIST) | 20 | 16 | 4 | 20×3 | 87.44 | 0.854 | 0.0448 |
| 6 | `06_cifar10_sifaton_sybil_noniid` | CIFAR-10 (Sifaton / see-far-ten) | 20 | 16 | 4 | 12×3 | 38.33 | 0.469 | 0.0399 |
| 7 | `07_mnist_mixed_attacks` | MNIST | 20 | 13 | 7 | 20×3 | 95.31 | 0.957 | 0.0000 |
| 8 | `08_cross_dataset_compare` | Cross-dataset comparison | 20 | None | None | 10×1 | 97.56 | 0.958 | 0.0063 |

## Threshold justification (suite default)

- Mode: **adaptive**
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate.
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 3.0 robust σ of off-diagonal pairwise cosines). A fixed 0.95 is split-dependent and overly stringent under strong Non-IID (honest updates rarely reach 0.95) while under-selective under IID. Adaptive 3σ tracks the round's baseline so copy-groups still link without treating ordinary honest pairs as a Sybil clique.

## Results per dataset / experiment

### control_mnist — MNIST

- Folder: `results\paper_suite\01_mnist_control`
- Clients: 20 (20 honest / 0 attackers [])
- Accuracy: 98.32% | P=0.000 R=0.000 F1=0.000 | FPR=0.1075
- Honest removed (client-rounds): 43.0
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 43 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - Mean false-positive rate was 0.107, indicating some over-filtering of honest updates.

### control_kmnist — Kuzushiji-MNIST (KMNIST)

- Folder: `results\paper_suite\02_kmnist_control`
- Clients: 20 (20 honest / 0 attackers [])
- Accuracy: 92.51% | P=0.000 R=0.000 F1=0.000 | FPR=0.0750
- Honest removed (client-rounds): 30.0
- Why accuracy may be reduced:
  - Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
  - 30 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - Mean false-positive rate was 0.075, indicating some over-filtering of honest updates.

### sybil_noniid_mnist — MNIST

- Folder: `results\paper_suite\03_mnist_sybil_noniid`
- Clients: 20 (16 honest / 4 attackers [4, 7, 10, 17])
- Accuracy: 98.27% | P=0.979 R=0.917 F1=0.946 | FPR=0.0052
- Honest removed (client-rounds): 1.6666666666666667
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 1 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.

### sybil_noniid_fashion_mnist — Fashion-MNIST

- Folder: `results\paper_suite\04_fashionmnist_sybil_noniid`
- Clients: 20 (16 honest / 4 attackers [2, 3, 8, 10])
- Accuracy: 83.61% | P=0.913 R=0.983 F1=0.945 | FPR=0.0250
- Honest removed (client-rounds): 8.0
- Why accuracy may be reduced:
  - Accuracy is typically ~10–15 points below MNIST under the same CNN and FL protocol because clothing classes overlap visually (e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that overlap: a client that rarely sees shirts cannot teach the global model those fine boundaries. Any residual undetected attackers hurt Fashion-MNIST more than MNIST for the same reason.
  - 8 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - Mean false-positive rate was 0.025, indicating some over-filtering of honest updates.

### sybil_noniid_kmnist — Kuzushiji-MNIST (KMNIST)

- Folder: `results\paper_suite\05_kmnist_sybil_noniid`
- Clients: 20 (16 honest / 4 attackers [2, 3, 8, 10])
- Accuracy: 87.44% | P=0.827 R=0.883 F1=0.854 | FPR=0.0448
- Honest removed (client-rounds): 14.333333333333334
- Why accuracy may be reduced:
  - Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
  - 14 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - Mean false-positive rate was 0.045, indicating some over-filtering of honest updates.

### sybil_noniid_cifar10 — CIFAR-10 (Sifaton / see-far-ten)

- Folder: `results\paper_suite\06_cifar10_sifaton_sybil_noniid`
- Clients: 20 (16 honest / 4 attackers [1, 2, 9, 17])
- Accuracy: 38.33% | P=0.517 R=0.451 F1=0.469 | FPR=0.0399
- Honest removed (client-rounds): 7.666666666666667
- Why accuracy may be reduced:
  - Accuracy is substantially lower than MNIST-family tasks because (1) colour natural images need richer features than a small CNN with one local epoch typically learns, (2) classes are visually confusable (cat/dog, automobile/truck), (3) paper sweeps often subsample training for runtime, and (4) Non-IID silos leave each client with incomplete class coverage. Detection quality can remain high even when absolute classification accuracy is modest—those two metrics measure different things.
  - 7 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
  - 4 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
  - Mean false-positive rate was 0.040, indicating some over-filtering of honest updates.
  - Task difficulty dominates absolute accuracy here: detection F1 should be read separately from classification accuracy.

### mnist_mixed_attacks — MNIST

- Folder: `results\paper_suite\07_mnist_mixed_attacks`
- Clients: 20 (13 honest / 7 attackers [4, 5, 6, 11, 13, 16, 17])
- Accuracy: 95.31% | P=1.000 R=0.919 F1=0.957 | FPR=0.0000
- Honest removed (client-rounds): 0.0
- Why accuracy may be reduced:
  - Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
  - 5 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.

### cross_dataset_compare — Cross-dataset comparison

- Folder: `results\paper_suite\08_cross_dataset_compare`
- Clients: 20 (None honest / None attackers None)
- Accuracy: 97.56% | P=0.000 R=0.000 F1=0.958 | FPR=0.0063
- Honest removed (client-rounds): 4
- Why accuracy may be reduced:
  - See comparison.md for per-dataset accuracy reduction reasons.

## Cross-dataset comparison

- See `results\paper_suite\08_cross_dataset_compare\comparison.md` and `comparison.csv`.

## Files to paste into the paper

- Dataset descriptions: section above (also each `SUMMARY.md`)
- Per-dataset metrics: tables in this manifest + each `SUMMARY.md`
- Threshold text: Threshold justification sections
- Accuracy drop narratives: per-experiment bullets above


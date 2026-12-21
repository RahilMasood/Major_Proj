# Experiment summary

## Federation
- Clients: **10** total (6 honest / 4 attackers)
- Participants per round: 10 (client_fraction=1.0)
- Rounds: 3; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **MNIST** (`mnist`, 10 classes)
- Description: Handwritten digit recognition (0–9). 60,000 training and 10,000 test greyscale 28×28 images across 10 classes. Low intra-class variation makes it a strong federated baseline where a shallow CNN readily exceeds 97–99% accuracy under FedAvg.
- Images: 28×28, channels=1; train samples used=59995
- Partition: dirichlet (α∈[0.02, 5.0], size_skew=0.5, train_fraction=1.0)
- True attackers: [0, 1, 3, 5]
- Sybil groups: {'0': [0, 1, 3, 5]}
- True Non-IID spread: min=0.0181 max=0.4186 mean=0.238 sd=0.1229

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.7, suspicious=0.509090909090909, sybil_similarity=0.3570974327127751
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.531, MAD_scale=0.119, raw_cut=0.770, effective_malicious=0.700, effective_suspicious=0.509]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 2.5 robust σ of off-diagonal pairwise cosines). Fixed 0.95 is dataset-/split-dependent and too stringent under Non-IID FL; 2.5σ keeps honest chance pairs below the cut while linking copy-groups.

## Final numbers
- Accuracy: 72.85%
- Macro-F1: 64.80%
- Pooled detection F1: 0.000
- Pooled precision: 0.000
- Pooled recall: 0.000
- Mean FPR: 0.222
- Honest clients removed: 4
- Total FP / FN (client-rounds): 4 / 12

## Why accuracy may be reduced on this dataset
- Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
- 4 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
- Mean false-positive rate was 0.222, indicating some over-filtering of honest updates.


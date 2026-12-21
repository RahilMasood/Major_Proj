# Experiment summary

## Federation
- Clients: **8** total (5 honest / 3 attackers)
- Participants per round: 8 (client_fraction=1.0)
- Rounds: 2; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **MNIST** (`mnist`, 10 classes)
- Description: Handwritten digit recognition (0–9). 60,000 training and 10,000 test greyscale 28×28 images across 10 classes. Low intra-class variation makes it a strong federated baseline where a shallow CNN readily exceeds 97–99% accuracy under FedAvg.
- Images: 28×28, channels=1; train samples used=12000
- Partition: dirichlet (α∈[0.1, 2.0], size_skew=0.0, train_fraction=0.2)
- True attackers: [0, 1, 6]
- Sybil groups: {'0': [0, 1, 6]}
- True Non-IID spread: min=0.1123 max=0.3899 mean=0.2318 sd=0.0983

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.6504287886290308, suspicious=0.4730391190029315, sybil_similarity=0.4873041145800101
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.567, MAD_scale=0.041, raw_cut=0.650, effective_malicious=0.650, effective_suspicious=0.473]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 2.5 robust σ of off-diagonal pairwise cosines). Fixed 0.95 is dataset-/split-dependent and too stringent under Non-IID FL; 2.5σ keeps honest chance pairs below the cut while linking copy-groups.

## Final numbers
- Accuracy: 44.14%
- Macro-F1: 33.75%
- Pooled detection F1: 0.000
- Pooled precision: 0.000
- Pooled recall: 0.000
- Mean FPR: 0.200
- Honest clients removed: 2
- Total FP / FN (client-rounds): 2 / 6

## Why accuracy may be reduced on this dataset
- Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
- 2 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- 6 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
- Mean false-positive rate was 0.200, indicating some over-filtering of honest updates.


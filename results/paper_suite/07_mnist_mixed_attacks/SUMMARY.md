# Experiment summary

## Federation
- Clients: **20** total (13 honest / 7 attackers)
- Participants per round: 20 (client_fraction=1.0)
- Rounds: 20; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **MNIST** (`mnist`, 10 classes)
- Description: Handwritten digit recognition (0–9). 60,000 training and 10,000 test greyscale 28×28 images across 10 classes. Low intra-class variation makes it a strong federated baseline where a shallow CNN readily exceeds 97–99% accuracy under FedAvg.
- Images: 28×28, channels=1; train samples used=59990
- Partition: dirichlet (α∈[0.02, 5.0], size_skew=0.5, train_fraction=1.0)
- True attackers: [4, 5, 6, 11, 13, 16, 17]
- Sybil groups: {'0': [13, 16, 17]}
- True Non-IID spread: min=0.0234 max=0.6958 mean=0.3157 sd=0.2003

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.450, suspicious=0.327, sybil_similarity=0.243
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.092, MAD_scale=0.091, raw_cut=0.274, effective_malicious=0.450, effective_suspicious=0.327]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 3.0 robust σ of off-diagonal pairwise cosines). A fixed 0.95 is split-dependent and overly stringent under strong Non-IID (honest updates rarely reach 0.95) while under-selective under IID. Adaptive 3σ tracks the round's baseline so copy-groups still link without treating ordinary honest pairs as a Sybil clique.

## Final numbers
- Accuracy: 98.41%
- Macro-F1: 98.39%
- Pooled detection F1: 0.982
- Pooled precision: 1.000
- Pooled recall: 0.964
- Mean FPR: 0.000
- Honest clients removed: 0
- Total FP / FN (client-rounds): 0 / 5

## Why accuracy may be reduced on this dataset
- Accuracy stays high because digits are visually simple and well-separated. Small drops usually come from early-round poisoning before Sybil/malicious updates separate, or from Dirichlet Non-IID skew slowing convergence—not from task hardness.
- 5 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.


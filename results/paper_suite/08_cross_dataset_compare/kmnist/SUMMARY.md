# Experiment summary

## Federation
- Clients: **20** total (16 honest / 4 attackers)
- Participants per round: 20 (client_fraction=1.0)
- Rounds: 10; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **Kuzushiji-MNIST (KMNIST)** (`kmnist`, 10 classes)
- Description: Cursive Japanese character recognition with MNIST-compatible 28×28 greyscale images, 10 classes, 60k train / 10k test. Within-class stroke variation is much larger than Arabic digits.
- Images: 28×28, channels=1; train samples used=60000
- Partition: dirichlet (α∈[0.1, 2.0], size_skew=0.0, train_fraction=1.0)
- True attackers: [0, 1, 7, 13]
- Sybil groups: {'0': [1, 7, 13]}
- True Non-IID spread: min=0.0618 max=0.5905 mean=0.2678 sd=0.1464

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.450, suspicious=0.327, sybil_similarity=0.169
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.075, MAD_scale=0.087, raw_cut=0.250, effective_malicious=0.450, effective_suspicious=0.327]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 3.0 robust σ of off-diagonal pairwise cosines). A fixed 0.95 is split-dependent and overly stringent under strong Non-IID (honest updates rarely reach 0.95) while under-selective under IID. Adaptive 3σ tracks the round's baseline so copy-groups still link without treating ordinary honest pairs as a Sybil clique.

## Final numbers
- Accuracy: 87.99%
- Macro-F1: 88.02%
- Pooled detection F1: 0.961
- Pooled precision: 1.000
- Pooled recall: 0.925
- Mean FPR: 0.000
- Honest clients removed: 0
- Total FP / FN (client-rounds): 0 / 3

## Why accuracy may be reduced on this dataset
- Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
- 3 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.


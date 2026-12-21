# Experiment summary

## Federation
- Clients: **20** total (20 honest / 0 attackers)
- Participants per round: 20 (client_fraction=1.0)
- Rounds: 20; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **Kuzushiji-MNIST (KMNIST)** (`kmnist`, 10 classes)
- Description: Cursive Japanese character recognition with MNIST-compatible 28×28 greyscale images, 10 classes, 60k train / 10k test. Within-class stroke variation is much larger than Arabic digits.
- Images: 28×28, channels=1; train samples used=59989
- Partition: dirichlet (α∈[0.02, 5.0], size_skew=0.5, train_fraction=1.0)
- True attackers: []
- Sybil groups: {}
- True Non-IID spread: min=0.0334 max=0.7501 mean=0.2894 sd=0.2087

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.450, suspicious=0.327, sybil_similarity=0.102
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.087, MAD_scale=0.120, raw_cut=0.328, effective_malicious=0.450, effective_suspicious=0.327]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 3.0 robust σ of off-diagonal pairwise cosines). A fixed 0.95 is split-dependent and overly stringent under strong Non-IID (honest updates rarely reach 0.95) while under-selective under IID. Adaptive 3σ tracks the round's baseline so copy-groups still link without treating ordinary honest pairs as a Sybil clique.

## Final numbers
- Accuracy: 92.51%
- Macro-F1: 92.49%
- Pooled detection F1: 0.000
- Pooled precision: 0.000
- Pooled recall: 0.000
- Mean FPR: 0.075
- Honest clients removed: 30
- Total FP / FN (client-rounds): 30 / 0

## Why accuracy may be reduced on this dataset
- Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
- 30 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- Mean false-positive rate was 0.075, indicating some over-filtering of honest updates.


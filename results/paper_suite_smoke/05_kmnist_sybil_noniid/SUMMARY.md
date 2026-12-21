# Experiment summary

## Federation
- Clients: **10** total (6 honest / 4 attackers)
- Participants per round: 10 (client_fraction=1.0)
- Rounds: 3; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **Kuzushiji-MNIST (KMNIST)** (`kmnist`, 10 classes)
- Description: Cursive Japanese character recognition with MNIST-compatible 28×28 greyscale images, 10 classes, 60k train / 10k test. Within-class stroke variation is much larger than Arabic digits.
- Images: 28×28, channels=1; train samples used=59994
- Partition: dirichlet (α∈[0.02, 5.0], size_skew=0.5, train_fraction=1.0)
- True attackers: [0, 2, 6, 9]
- Sybil groups: {'0': [0, 2, 6, 9]}
- True Non-IID spread: min=0.0881 max=0.3681 mean=0.2307 sd=0.0959

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.6867331286037486, suspicious=0.4994422753481808, sybil_similarity=0.34710216462837545
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.597, MAD_scale=0.045, raw_cut=0.687, effective_malicious=0.687, effective_suspicious=0.499]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 2.5 robust σ of off-diagonal pairwise cosines). Fixed 0.95 is dataset-/split-dependent and too stringent under Non-IID FL; 2.5σ keeps honest chance pairs below the cut while linking copy-groups.

## Final numbers
- Accuracy: 65.97%
- Macro-F1: 63.55%
- Pooled detection F1: 0.000
- Pooled precision: 0.000
- Pooled recall: 0.000
- Mean FPR: 0.278
- Honest clients removed: 5
- Total FP / FN (client-rounds): 5 / 12

## Why accuracy may be reduced on this dataset
- Accuracy drops relative to MNIST because Kuzushiji glyphs have high within-class stroke diversity. The same shallow CNN and single local epoch therefore underfit more easily, especially under Dirichlet label skew where some clients never see certain characters.
- 5 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- 12 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
- Mean false-positive rate was 0.278, indicating some over-filtering of honest updates.


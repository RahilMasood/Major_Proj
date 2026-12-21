# Experiment summary

## Federation
- Clients: **20** total (16 honest / 4 attackers)
- Participants per round: 20 (client_fraction=1.0)
- Rounds: 12; local_epochs=1; batch_size=32; lr=0.01

## Dataset
- Name: **CIFAR-10 (Sifaton / see-far-ten)** (`cifar10`, 10 classes)
- Description: Natural-image object recognition: 32×32 RGB images across 10 classes (airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck). 50,000 training and 10,000 test images. Often referred to colloquially as “Sifaton” (CIFAR-ten).
- Images: 32×32, channels=3; train samples used=17487
- Partition: dirichlet (α∈[0.02, 5.0], size_skew=0.5, train_fraction=0.35)
- True attackers: [1, 2, 9, 17]
- Sybil groups: {'0': [1, 2, 9, 17]}
- True Non-IID spread: min=0.0551 max=0.5452 mean=0.2596 sd=0.1529

## Threshold justification
- Score threshold mode: **adaptive**
- Effective (last round): malicious=0.569, suspicious=0.414, sybil_similarity=0.676
- Malicious reason: Adaptive score threshold (median + 2.0 robust σ), clipped to [0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the cut tracks each round's score scale across MNIST / Fashion-MNIST / KMNIST / CIFAR-10, keeps honest Non-IID clients below the malicious line, and still removes coordinated Sybil / high-anomaly attackers. Floor 0.45 avoids flagging everyone in a quiet round; cap 0.70 prevents the rule from becoming lax when scores inflate. [this round: median=0.180, MAD_scale=0.195, raw_cut=0.569, effective_malicious=0.569, effective_suspicious=0.414]
- Suspicious reason: Suspicious band sits at 75% of the effective malicious cut (or the configured suspicious_threshold under fixed mode). These clients are logged but not removed by default, so a softer watch-list does not harm FedAvg accuracy.
- Sybil similarity reason: Sybil edge threshold is adaptive (median + 3.0 robust σ of off-diagonal pairwise cosines). A fixed 0.95 is split-dependent and overly stringent under strong Non-IID (honest updates rarely reach 0.95) while under-selective under IID. Adaptive 3σ tracks the round's baseline so copy-groups still link without treating ordinary honest pairs as a Sybil clique.

## Final numbers
- Accuracy: 40.22%
- Macro-F1: 37.97%
- Pooled detection F1: 0.854
- Pooled precision: 0.800
- Pooled recall: 0.917
- Mean FPR: 0.057
- Honest clients removed: 11
- Total FP / FN (client-rounds): 11 / 4

## Why accuracy may be reduced on this dataset
- Accuracy is substantially lower than MNIST-family tasks because (1) colour natural images need richer features than a small CNN with one local epoch typically learns, (2) classes are visually confusable (cat/dog, automobile/truck), (3) paper sweeps often subsample training for runtime, and (4) Non-IID silos leave each client with incomplete class coverage. Detection quality can remain high even when absolute classification accuracy is modest—those two metrics measure different things.
- 11 honest client-round(s) were removed (false positives), which can shrink useful gradient diversity and slightly hurt global accuracy under Non-IID data.
- 4 attacker client-round(s) were missed (false negatives). Residual poisoned updates that enter FedAvg bias the global model and reduce test accuracy, especially in early rounds before coordination/anomaly signals separate.
- Mean false-positive rate was 0.057, indicating some over-filtering of honest updates.
- Task difficulty dominates absolute accuracy here: detection F1 should be read separately from classification accuracy.


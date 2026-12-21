"""
fedsec/detection.py
-------------------
Non-IID-aware malicious / Sybil client detection.

Principle: DIFFERENT does not automatically mean MALICIOUS.

Every constant below arrives from DetectionConfig. Four changes matter
relative to the earlier version, and each one is a switch so the old
behaviour can still be reproduced for comparison:

1. ABSOLUTE SCORING (`normalization`)
   The old scorer min-max rescaled each signal within the round, so the worst
   client always scored 1.0 even in a round with no attackers, and a single
   extreme outlier (a x10 scaler) compressed every other client toward 0 and
   hid the subtler attackers behind it. `robust_absolute` maps a robust
   z-score through a fixed cap instead, so a threshold means the same thing in
   every round and one loud attacker no longer masks a quiet one.

2. COORDINATION THAT ADDS EVIDENCE (`sybil.mode`)
   The old rule computed final = 0.82*base + 0.18*(g*base) with g <= 1, so the
   final score could never exceed the base score: coordination could only fail
   to discount, never actually accuse. Here evidence is ADDED, and under
   `group_evidence` it is driven by the GROUP's mean anomaly, so several
   individually-mild-but-identical updates accumulate evidence together.

3. K-MEANS IS EITHER USED OR HONESTLY LABELLED DESCRIPTIVE
   (`kmeans.use_in_score`). Previously it was computed, plotted and named in
   the pipeline while contributing nothing to any decision.

4. BOUNDED HETEROGENEITY TOLERANCE (`non_iid.max_tolerance`)
   Tolerance is capped, so a client that claims maximum heterogeneity cannot
   make itself undetectable.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from .config import DetectionConfig

EPS = 1e-12

# Signals where a LOW value is the suspicious direction. Everything else is
# scored two-sided, which is what lets a free-rider (suspiciously small
# update) be caught by the same magnitude signal as a gradient scaler.
LOWER_IS_SUSPICIOUS = {"cosine", "sign_agreement"}

LABELS = ("benign", "non_iid_benign", "suspicious", "malicious", "sybil")


def robust_z(values: np.ndarray, one_sided_low: bool = False) -> np.ndarray:
    """
    Deviation from the median in robust standard deviations. MAD is rescaled by
    1.4826 so that for normally distributed data this matches an ordinary
    z-score.
    """
    values = np.asarray(values, dtype=np.float64)
    median = np.median(values)
    mad = np.median(np.abs(values - median))
    scale = 1.4826 * mad

    if scale < EPS:
        # Degenerate spread: fall back to the standard deviation, and if that
        # is zero too then nothing here deviates from anything.
        scale = float(np.std(values))
        if scale < EPS:
            return np.zeros_like(values)

    if one_sided_low:
        return np.maximum(median - values, 0.0) / scale
    return np.abs(values - median) / scale


def normalize(z: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    if cfg.normalization == "minmax":
        lo, hi = float(np.min(z)), float(np.max(z))
        if hi - lo < EPS:
            return np.zeros_like(z)
        return (z - lo) / (hi - lo)
    if cfg.normalization == "robust_absolute":
        return np.clip(z / cfg.z_cap, 0.0, 1.0)
    return z


def _connected_groups(adjacency: np.ndarray) -> List[List[int]]:
    """Connected components of the high-similarity graph."""
    n = adjacency.shape[0]
    seen = np.zeros(n, dtype=bool)
    groups = []
    for start in range(n):
        if seen[start]:
            continue
        stack, component = [start], []
        seen[start] = True
        while stack:
            node = stack.pop()
            component.append(node)
            for neighbour in np.nonzero(adjacency[node])[0]:
                if not seen[neighbour]:
                    seen[neighbour] = True
                    stack.append(int(neighbour))
        groups.append(sorted(component))
    return groups


def run_detection(
    feature_values: Dict[str, np.ndarray],
    non_iid_scores: np.ndarray,
    pairwise_cosines: np.ndarray,
    cfg: DetectionConfig,
    seed: Optional[int] = None,
    previous_scores: Optional[np.ndarray] = None,
) -> Dict:
    n = len(non_iid_scores)

    if not cfg.enabled:
        return {
            "classifications": ["benign"] * n,
            "flagged": [],
            "final_scores": np.zeros(n),
            "base_scores": np.zeros(n),
            "non_iid_scores": non_iid_scores,
            "signal_scores": {},
            "coordination": np.zeros(n),
            "groups": [],
            "kmeans_labels": np.zeros(n, dtype=int),
            "plot_components": np.zeros((n, 2)),
            "thresholds": {
                "mode": "disabled",
                "malicious": cfg.malicious_threshold,
                "suspicious": cfg.suspicious_threshold,
                "configured_malicious": cfg.malicious_threshold,
                "configured_suspicious": cfg.suspicious_threshold,
                "non_iid_benign": cfg.non_iid.benign_label_threshold,
                "sybil_similarity": cfg.sybil.similarity_threshold,
                "sybil_similarity_mode": cfg.sybil.similarity_mode,
                "malicious_reason": "Detection disabled for this run.",
                "suspicious_reason": cfg.suspicious_threshold_reason,
                "sybil_similarity_reason": cfg.sybil.similarity_threshold_reason,
            },
        }

    # ---------------------------------------------------------------
    # 1. Per-signal anomaly scores
    # ---------------------------------------------------------------
    signal_scores: Dict[str, np.ndarray] = {}
    for name, values in feature_values.items():
        z = robust_z(values, one_sided_low=name in LOWER_IS_SUSPICIOUS)
        signal_scores[name] = normalize(z, cfg)

    # ---------------------------------------------------------------
    # 2. Auxiliary detectors over the standardized feature space
    # ---------------------------------------------------------------
    ordered = [feature_values[k] for k in sorted(feature_values)]
    if ordered:
        raw_matrix = np.column_stack(ordered)
        scaled = StandardScaler().fit_transform(raw_matrix)
    else:
        scaled = np.zeros((n, 1))

    kmeans_labels = np.zeros(n, dtype=int)
    if cfg.kmeans.enabled and n >= cfg.kmeans.n_clusters * 2:
        km = KMeans(
            n_clusters=cfg.kmeans.n_clusters,
            random_state=seed,
            n_init=cfg.kmeans.n_init,
        )
        kmeans_labels = km.fit_predict(scaled)

        if cfg.kmeans.use_in_score:
            # Membership of a SMALL cluster is the signal. A client in a
            # cluster holding 10% of the federation scores 0.9; a client in the
            # majority cluster scores near 0.
            sizes = np.bincount(kmeans_labels, minlength=cfg.kmeans.n_clusters)
            signal_scores["kmeans"] = np.array(
                [1.0 - sizes[label] / n for label in kmeans_labels]
            )

    if cfg.isolation_forest.enabled and n >= 4:
        iso = IsolationForest(
            contamination=cfg.isolation_forest.contamination,
            n_estimators=cfg.isolation_forest.n_estimators,
            max_samples=cfg.isolation_forest.max_samples,
            random_state=seed,
        )
        iso.fit(scaled)
        # score_samples returns -s(x); s(x) > 0.5 is the anomalous side.
        s = -iso.score_samples(scaled)
        if cfg.normalization == "minmax":
            lo, hi = float(s.min()), float(s.max())
            iso_score = (s - lo) / (hi - lo) if hi - lo > EPS else np.zeros(n)
        else:
            iso_score = np.clip(
                (s - 0.5) / cfg.isolation_forest.anomaly_span, 0.0, 1.0
            )
        signal_scores["isolation_forest"] = iso_score

    # ---------------------------------------------------------------
    # 3. Heterogeneity tolerance (bounded)
    # ---------------------------------------------------------------
    severity = np.clip(non_iid_scores, 0.0, 1.0)
    tolerance = np.minimum(
        cfg.non_iid.tolerance_factor * severity, cfg.non_iid.max_tolerance
    )

    adjusted = {}
    for name, score in signal_scores.items():
        if name in cfg.non_iid.tolerance_applies_to:
            adjusted[name] = score * (1.0 - tolerance)
        else:
            adjusted[name] = score

    # ---------------------------------------------------------------
    # 4. Weighted combination over the ACTIVE signals only
    # ---------------------------------------------------------------
    active = {
        name: cfg.weights.get(name, 0.0)
        for name in adjusted
        if cfg.weights.get(name, 0.0) > 0.0
    }
    total_weight = sum(active.values())

    base = np.zeros(n, dtype=np.float64)
    if total_weight > EPS:
        for name, weight in active.items():
            base += (weight / total_weight) * adjusted[name]
    base = np.clip(base, 0.0, 1.0)

    # ---------------------------------------------------------------
    # 5. Sybil coordination evidence (additive)
    # ---------------------------------------------------------------
    coordination = np.zeros(n, dtype=np.float64)
    groups: List[List[int]] = []
    in_group = np.zeros(n, dtype=bool)
    sybil_threshold_used: Optional[float] = None

    if cfg.sybil.enabled and pairwise_cosines is not None and n >= 2:
        similarity = np.asarray(pairwise_cosines, dtype=np.float64)
        off_diagonal = similarity[~np.eye(n, dtype=bool)]

        if cfg.sybil.similarity_mode == "adaptive":
            # The baseline similarity between honest clients depends heavily on
            # the split (measured: ~0.14 mean under Dirichlet, ~0.71 under IID),
            # so a fixed threshold means different things in different
            # experiments. Here it floats with the round's own distribution.
            med = float(np.median(off_diagonal))
            mad = float(np.median(np.abs(off_diagonal - med)))
            scale = 1.4826 * mad
            if scale < EPS:
                scale = float(np.std(off_diagonal))
            threshold = med + cfg.sybil.adaptive_z * scale
        else:
            threshold = cfg.sybil.similarity_threshold

        threshold = float(np.clip(threshold, -1.0, 1.0))
        sybil_threshold_used = threshold
        adjacency = similarity >= threshold
        np.fill_diagonal(adjacency, False)

        span = max(cfg.sybil.saturation_size - cfg.sybil.min_group_size + 1, 1)

        for component in _connected_groups(adjacency):
            size = len(component)
            if size < cfg.sybil.min_group_size:
                continue
            groups.append(component)

            # Size confidence. A single honest pair can reach cosine 0.98 by
            # chance; three mutually parallel honest updates essentially do not
            # happen, so confidence ramps with the size of the group.
            size_term = float(
                np.clip((size - cfg.sybil.min_group_size + 1) / span, 0.0, 1.0)
            )

            # Tightness: what fraction of the group's internal pairs actually
            # clear the threshold. A true copy-group is fully connected (1.0);
            # a chain of coincidental pairs is not.
            block = adjacency[np.ix_(component, component)]
            possible = size * (size - 1)
            tightness = float(block.sum() / possible) if possible else 0.0

            group_mean_base = float(np.mean(base[component]))

            if cfg.sybil.mode == "similarity_only":
                evidence = size_term * tightness
            elif cfg.sybil.mode == "similarity_and_anomaly":
                evidence = size_term * tightness * group_mean_base
            else:  # group_evidence
                w = cfg.sybil.tightness_weight
                evidence = size_term * (w * tightness + (1.0 - w) * group_mean_base)

            for cid in component:
                in_group[cid] = True
                coordination[cid] = evidence

    final = np.clip(base + cfg.sybil.boost * coordination, 0.0, 1.0)

    # ---------------------------------------------------------------
    # 6. Cross-round memory
    # ---------------------------------------------------------------
    # `previous_scores` arrives already aligned to THIS round's participant
    # order, with NaN for a client the detector has not scored before. The
    # caller owns that alignment: participants are re-sampled every round when
    # client_fraction < 1, so a positional carry-over would blend one client's
    # history into a different client. NaN entries take the current score
    # unsmoothed rather than poisoning it.
    if cfg.memory > 0.0 and previous_scores is not None:
        previous = np.asarray(previous_scores, dtype=np.float64)
        if previous.shape != final.shape:
            raise ValueError(
                f"previous_scores has shape {previous.shape} but this round has "
                f"{final.shape[0]} participants; it must be aligned to the "
                "current participant order"
            )
        seen = np.isfinite(previous)
        smoothed = final.copy()
        smoothed[seen] = (
            cfg.memory * previous[seen] + (1.0 - cfg.memory) * final[seen]
        )
        final = smoothed

    # ---------------------------------------------------------------
    # 6b. Effective score thresholds (fixed or adaptive)
    # ---------------------------------------------------------------
    if cfg.threshold_mode == "adaptive":
        med = float(np.median(final))
        mad = float(np.median(np.abs(final - med)))
        scale = 1.4826 * mad
        if scale < EPS:
            scale = float(np.std(final)) if float(np.std(final)) > EPS else 0.0
        raw_cut = med + cfg.adaptive_score_z * scale if scale > EPS else cfg.malicious_threshold
        malicious_th = float(
            np.clip(
                raw_cut,
                cfg.malicious_threshold_floor,
                cfg.malicious_threshold_cap,
            )
        )
        # Keep suspicious below malicious; prefer configured ratio when possible.
        ratio = (
            cfg.suspicious_threshold / cfg.malicious_threshold
            if cfg.malicious_threshold > EPS
            else 0.75
        )
        suspicious_th = float(min(malicious_th * ratio, malicious_th - 0.05))
        suspicious_th = max(suspicious_th, 0.0)
        threshold_reason = (
            f"{cfg.malicious_threshold_reason} "
            f"[this round: median={med:.3f}, MAD_scale={scale:.3f}, "
            f"raw_cut={raw_cut:.3f}, effective_malicious={malicious_th:.3f}, "
            f"effective_suspicious={suspicious_th:.3f}]"
        )
    else:
        malicious_th = float(cfg.malicious_threshold)
        suspicious_th = float(cfg.suspicious_threshold)
        threshold_reason = cfg.malicious_threshold_reason

    # ---------------------------------------------------------------
    # 7. Labels
    # ---------------------------------------------------------------
    classifications: List[str] = []
    flagged: List[int] = []

    for i in range(n):
        if final[i] >= malicious_th:
            label = "sybil" if in_group[i] else "malicious"
            flagged.append(i)
        elif final[i] >= suspicious_th:
            label = "suspicious"
        elif severity[i] >= cfg.non_iid.benign_label_threshold:
            label = "non_iid_benign"
        else:
            label = "benign"
        classifications.append(label)

    plot_components = (
        scaled[:, :2] if scaled.shape[1] >= 2 else np.column_stack([scaled[:, 0]] * 2)
    )

    return {
        "classifications": classifications,
        "flagged": flagged,
        "final_scores": final,
        "base_scores": base,
        "non_iid_scores": severity,
        "tolerance": tolerance,
        "signal_scores": {k: v for k, v in signal_scores.items()},
        "adjusted_scores": adjusted,
        "coordination": coordination,
        "groups": groups,
        "kmeans_labels": kmeans_labels,
        "plot_components": plot_components,
        "thresholds": {
            "mode": cfg.threshold_mode,
            "malicious": malicious_th,
            "suspicious": suspicious_th,
            "configured_malicious": cfg.malicious_threshold,
            "configured_suspicious": cfg.suspicious_threshold,
            "non_iid_benign": cfg.non_iid.benign_label_threshold,
            "sybil_similarity": sybil_threshold_used
            if sybil_threshold_used is not None
            else cfg.sybil.similarity_threshold,
            "sybil_similarity_mode": cfg.sybil.similarity_mode,
            "malicious_reason": threshold_reason,
            "suspicious_reason": cfg.suspicious_threshold_reason,
            "sybil_similarity_reason": cfg.sybil.similarity_threshold_reason,
        },
    }

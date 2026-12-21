"""
research/explain.py
-------------------
Turn one round of detection into human-readable reasons for a paper.

For every client we state:
  - what its four core gradient features looked like vs the round median
  - whether Non-IID severity was estimated (no raw data) and how much
    tolerance that bought
  - whether coordination evidence pushed it over the malicious threshold
  - the final label and whether it was removed from FedAvg
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence


CORE_FEATURES = ("magnitude", "variance", "cosine", "distance")


def _fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def explain_client(
    client: Dict,
    thresholds: Dict,
    non_iid_source: str = "estimated",
    filter_labels: Sequence[str] = ("malicious", "sybil"),
) -> Dict:
    """
    Build a structured explanation for one client in one round.
    """
    cid = client["client_id"]
    label = client["classification"]
    score = float(client["score"])
    base = float(client["base_score"])
    coord = float(client["coordination"])
    non_iid = float(client.get("non_iid_used", client.get("non_iid", 0.0)))
    true_non_iid = client.get("true_non_iid")
    tolerance = float(client.get("tolerance", 0.0))
    signals = client.get("signals", {})
    features = client.get("features", {})
    adjusted = client.get("adjusted_signals", {})

    mal_th = float(thresholds.get("malicious", 0.62))
    sus_th = float(thresholds.get("suspicious", 0.45))
    non_iid_th = float(thresholds.get("non_iid_benign", 0.20))

    parts: List[str] = []

    # --- feature story (the 4 parameters the review asked about) ----
    feature_bits = []
    for name in CORE_FEATURES:
        if name in features:
            raw = features[name]
            sig = signals.get(name)
            adj = adjusted.get(name)
            bit = f"{name}={_fmt(raw, 4)}"
            if sig is not None:
                bit += f" (anomaly={_fmt(sig)}"
                if adj is not None and abs(adj - sig) > 1e-4:
                    bit += f" → {_fmt(adj)} after Non-IID tolerance"
                bit += ")"
            feature_bits.append(bit)
    if feature_bits:
        parts.append("Gradient features: " + "; ".join(feature_bits) + ".")

    # --- Non-IID without raw data -----------------------------------
    source_note = {
        "estimated": (
            "Non-IID severity was ESTIMATED from the output-layer bias update "
            "(no access to local labels or images)"
        ),
        "oracle": "Non-IID severity used the true local label distribution (oracle; for upper-bound comparison only)",
        "self_reported": "Non-IID severity was self-reported by the client",
        "none": "Non-IID awareness was disabled",
    }.get(non_iid_source, f"Non-IID source={non_iid_source}")

    parts.append(
        f"{source_note}: severity={_fmt(non_iid)}"
        + (f" (true JS={_fmt(true_non_iid)} for evaluation only)" if true_non_iid is not None else "")
        + f", tolerance applied to magnitude/distance = {_fmt(tolerance)}."
    )

    if non_iid >= non_iid_th and label in ("benign", "non_iid_benign", "suspicious"):
        parts.append(
            "High heterogeneity alone is NOT treated as malice; the client is "
            "retained unless the combined anomaly score crosses the malicious threshold."
        )

    # --- score composition ------------------------------------------
    parts.append(
        f"Score composition: base={_fmt(base)} + coordination_boost={_fmt(coord)} "
        f"→ final={_fmt(score)} "
        f"(malicious≥{_fmt(mal_th)}, suspicious≥{_fmt(sus_th)})."
    )

    if coord > 0.05:
        parts.append(
            "Sybil coordination: this client sits in a high pairwise-cosine group; "
            "similarity alone is not enough — coordination evidence is added to the base score."
        )

    # --- decision ---------------------------------------------------
    removed = label in filter_labels
    if label == "sybil":
        why = (
            f"REMOVED from FedAvg: final score {_fmt(score)} ≥ {_fmt(mal_th)} "
            "AND membership in a coordinated high-similarity group → classified sybil."
        )
    elif label == "malicious":
        why = (
            f"REMOVED from FedAvg: final score {_fmt(score)} ≥ {_fmt(mal_th)} "
            "without a coordination group → classified malicious."
        )
    elif label == "suspicious":
        why = (
            f"RETAINED in FedAvg: {_fmt(sus_th)} ≤ score {_fmt(score)} < {_fmt(mal_th)} "
            "→ suspicious but not filtered by default."
        )
    elif label == "non_iid_benign":
        why = (
            f"RETAINED in FedAvg: score {_fmt(score)} < {_fmt(sus_th)} but "
            f"estimated Non-IID severity {_fmt(non_iid)} ≥ {_fmt(non_iid_th)} "
            "→ labelled non_iid_benign (heterogeneous but honest-looking)."
        )
    else:
        why = (
            f"RETAINED in FedAvg: score {_fmt(score)} < {_fmt(sus_th)} "
            "and low Non-IID severity → benign."
        )
    parts.append(why)

    # Ground-truth note for the paper (evaluation only)
    if client.get("is_malicious") and not removed:
        parts.append("EVAL: true attacker was MISSED this round (false negative).")
    elif (not client.get("is_malicious")) and removed:
        parts.append("EVAL: honest client was incorrectly removed (false positive).")
    elif client.get("is_malicious") and removed:
        parts.append("EVAL: true attacker correctly removed (true positive).")

    return {
        "client_id": cid,
        "classification": label,
        "removed": removed,
        "is_malicious_truth": bool(client.get("is_malicious", False)),
        "role": client.get("role", "honest"),
        "score": score,
        "base_score": base,
        "coordination": coord,
        "non_iid_used": non_iid,
        "true_non_iid": true_non_iid,
        "tolerance": tolerance,
        "features": {k: features.get(k) for k in CORE_FEATURES if k in features},
        "signals": {k: signals.get(k) for k in CORE_FEATURES if k in signals},
        "reason": " ".join(parts),
    }


def explain_round(round_event: Dict, filter_labels: Sequence[str] = ("malicious", "sybil")) -> Dict:
    """Explain every participating client in one round."""
    clients = round_event.get("clients", [])
    thresholds = round_event.get("thresholds", {})
    source = round_event.get("non_iid_source", "estimated")

    explanations = [
        explain_client(c, thresholds, source, filter_labels) for c in clients
    ]

    removed = [e for e in explanations if e["removed"]]
    non_iid_kept = [
        e for e in explanations
        if e["classification"] == "non_iid_benign" and not e["removed"]
    ]
    flagged_ids = [e["client_id"] for e in removed]

    summary_lines = [
        f"Round {round_event.get('round')}: "
        f"acc={round_event['global']['accuracy']*100:.2f}% "
        f"loss={round_event['global']['loss']:.4f} "
        f"flagged={flagged_ids or 'none'} "
        f"P={round_event['detection']['precision']:.2f} "
        f"R={round_event['detection']['recall']:.2f} "
        f"FPR={round_event['detection']['false_positive_rate']:.2f}",
        f"Non-IID source for decisions: {source} "
        "(true distributions are logged only for evaluation).",
        f"Removed {len(removed)} client(s); "
        f"kept {len(non_iid_kept)} non_iid_benign client(s) that looked unusual but honest.",
    ]

    return {
        "round": round_event.get("round"),
        "summary": "\n".join(summary_lines),
        "explanations": explanations,
        "removed_client_ids": flagged_ids,
        "non_iid_benign_kept": [e["client_id"] for e in non_iid_kept],
    }


def format_explanation_text(explained: Dict) -> str:
    """Plain-text block suitable for a paper appendix / console log."""
    lines = [explained["summary"], ""]
    for e in explained["explanations"]:
        mark = "X" if e["removed"] else " "
        truth = "ATT" if e["is_malicious_truth"] else "hon"
        lines.append(
            f"[{mark}] c{e['client_id']:02d} ({truth}/{e['role']}) "
            f"{e['classification']:<15} score={e['score']:.3f}"
        )
        lines.append(f"    {e['reason']}")
        lines.append("")
    return "\n".join(lines)

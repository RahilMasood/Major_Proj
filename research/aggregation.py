"""
fedsec/aggregation.py
---------------------
Configurable robust aggregation.

Detection and aggregation are independent defences and the frontend controls
both, so you can isolate what is actually doing the work: plain FedAvg with a
good detector, coordinate-wise median with no detector at all, or both.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn

from .config import AggregationConfig


def select_trusted(
    classifications: List[str],
    scores: np.ndarray,
    participants: List[int],
    cfg: AggregationConfig,
) -> List[int]:
    """
    Drop the configured labels, but never more than `max_filter_fraction` of
    the round's participants. If the detector over-fires, the lowest-scoring
    accused clients are re-admitted so aggregation cannot be starved.
    """
    accused = [
        cid for i, cid in enumerate(participants)
        if classifications[i] in cfg.filter_labels
    ]

    max_drop = int(np.floor(len(participants) * cfg.max_filter_fraction))
    if len(accused) > max_drop:
        index_of = {cid: i for i, cid in enumerate(participants)}
        accused = sorted(accused, key=lambda cid: -scores[index_of[cid]])[:max_drop]

    accused_set = set(accused)
    return [cid for cid in participants if cid not in accused_set]


def _stack(updates: Dict[int, Dict[str, torch.Tensor]], ids: List[int], key: str):
    return torch.stack([updates[cid][key] for cid in ids])


def aggregate(
    updates: Dict[int, Dict[str, torch.Tensor]],
    ids: List[int],
    cfg: AggregationConfig,
    sample_counts: Optional[Dict[int, int]] = None,
) -> Dict[str, torch.Tensor]:
    if not ids:
        raise ValueError(
            "No trusted clients left after filtering. Raise "
            "detection.malicious_threshold or lower "
            "aggregation.max_filter_fraction."
        )

    keys = list(updates[ids[0]].keys())

    if cfg.method == "fedavg":
        if cfg.weight_by_samples and sample_counts:
            weights = np.array([sample_counts.get(cid, 1) for cid in ids], dtype=np.float64)
        else:
            weights = np.ones(len(ids), dtype=np.float64)
        weights = weights / weights.sum()

        out = {}
        for key in keys:
            stacked = _stack(updates, ids, key)
            w = torch.tensor(weights, dtype=stacked.dtype).view(
                -1, *([1] * (stacked.dim() - 1))
            )
            out[key] = (stacked * w).sum(dim=0)
        return out

    if cfg.method == "median":
        return {key: _stack(updates, ids, key).median(dim=0).values for key in keys}

    if cfg.method == "trimmed_mean":
        k = int(np.floor(len(ids) * cfg.trim_ratio))
        out = {}
        for key in keys:
            stacked = _stack(updates, ids, key)
            if k == 0 or stacked.shape[0] - 2 * k <= 0:
                out[key] = stacked.mean(dim=0)
            else:
                ordered, _ = torch.sort(stacked, dim=0)
                out[key] = ordered[k:stacked.shape[0] - k].mean(dim=0)
        return out

    if cfg.method == "krum":
        # Pick the single update closest to its n-f-2 nearest neighbours.
        flats = torch.stack([
            torch.cat([updates[cid][key].flatten() for key in keys]) for cid in ids
        ])
        dists = torch.cdist(flats.unsqueeze(0), flats.unsqueeze(0)).squeeze(0) ** 2
        n = len(ids)
        keep = max(1, n - cfg.krum_f - 2)
        scores = []
        for i in range(n):
            neighbours, _ = torch.sort(dists[i])
            scores.append(neighbours[1:keep + 1].sum().item())
        winner = ids[int(np.argmin(scores))]
        return {key: updates[winner][key].clone() for key in keys}

    raise ValueError(f"unknown aggregation method: {cfg.method}")


def apply_update(model: nn.Module, update: Dict[str, torch.Tensor], server_lr: float):
    state = model.state_dict()
    for key in state:
        state[key] = state[key] + server_lr * update[key].to(state[key].dtype).to(
            state[key].device
        )
    model.load_state_dict(state)

"""
fedsec/metrics.py
-----------------
Global-model evaluation and detection scoring.

Detection metrics use the simulated ground truth for EVALUATION ONLY. The
detector never receives these labels.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Set

import numpy as np
import torch
import torch.nn as nn


@torch.no_grad()
def evaluate(model: nn.Module, loader, device: str, num_classes: int) -> Dict:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")

    total_loss, correct, total = 0.0, 0, 0
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item()
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += labels.numel()
        for t, p in zip(labels.cpu().numpy(), preds.cpu().numpy()):
            confusion[t, p] += 1

    per_class_recall = np.divide(
        confusion.diagonal(), confusion.sum(axis=1),
        out=np.zeros(num_classes), where=confusion.sum(axis=1) > 0,
    )
    per_class_precision = np.divide(
        confusion.diagonal(), confusion.sum(axis=0),
        out=np.zeros(num_classes), where=confusion.sum(axis=0) > 0,
    )
    f1 = np.divide(
        2 * per_class_precision * per_class_recall,
        per_class_precision + per_class_recall,
        out=np.zeros(num_classes),
        where=(per_class_precision + per_class_recall) > 0,
    )

    return {
        "accuracy": correct / max(total, 1),
        "loss": total_loss / max(total, 1),
        "macro_precision": float(per_class_precision.mean()),
        "macro_recall": float(per_class_recall.mean()),
        "macro_f1": float(f1.mean()),
        "confusion": confusion.tolist(),
    }


@torch.no_grad()
def backdoor_success_rate(
    model: nn.Module, loader, device: str, target_label: int, trigger_size: int
) -> float:
    """
    Fraction of triggered, non-target-class inputs that the model routes to the
    attacker's target label. Clean accuracy stays high under a backdoor, so
    this is the only number that shows the attack landed.
    """
    model.eval()
    hits, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        keep = labels != target_label
        if keep.sum() == 0:
            continue
        images = images[keep].clone()
        images[:, :, -trigger_size:, -trigger_size:] = images.max()
        preds = model(images).argmax(dim=1)
        hits += (preds == target_label).sum().item()
        total += preds.numel()
    return hits / max(total, 1)


def detection_metrics(
    true_malicious: Set[int], flagged: Set[int], participants: Sequence[int]
) -> Dict[str, float]:
    tp = len([c for c in participants if c in true_malicious and c in flagged])
    fp = len([c for c in participants if c not in true_malicious and c in flagged])
    fn = len([c for c in participants if c in true_malicious and c not in flagged])
    tn = len([c for c in participants if c not in true_malicious and c not in flagged])

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    return {
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if (fp + tn) else 0.0,
        "accuracy": (tp + tn) / max(len(participants), 1),
    }


def aggregate_repeats(runs: List[Dict]) -> Dict:
    """Mean +/- std across seeds for every scalar in a run summary."""
    if not runs:
        return {}
    out = {}
    for key in runs[0]:
        values = [r[key] for r in runs if isinstance(r.get(key), (int, float))]
        if len(values) == len(runs) and values:
            out[key] = {
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "min": float(np.min(values)),
                "max": float(np.max(values)),
                "values": [float(v) for v in values],
            }
    return out

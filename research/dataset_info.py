"""
research/dataset_info.py
------------------------
Dataset catalogue used in paper artefacts: descriptions, client/task metadata,
and reasoned explanations when accuracy is lower on a harder dataset.
"""

from __future__ import annotations

from typing import Dict, List, Optional


# Display name for CIFAR-10 as spoken by reviewers ("see-far-ten" → Sifaton).
CIFAR10_ALIASES = ("cifar10", "cifar-10", "sifaton", "sifat on", "sifat10")


DATASET_CATALOG: Dict[str, Dict] = {
    "mnist": {
        "display_name": "MNIST",
        "description": (
            "Handwritten digit recognition (0–9). 60,000 training and 10,000 "
            "test greyscale 28×28 images across 10 classes. Low intra-class "
            "variation makes it a strong federated baseline where a shallow "
            "CNN readily exceeds 97–99% accuracy under FedAvg."
        ),
        "channels": 1,
        "image_size": 28,
        "num_classes": 10,
        "train_size": 60000,
        "test_size": 10000,
        "difficulty": "easy",
        "accuracy_notes": (
            "Accuracy stays high because digits are visually simple and "
            "well-separated. Small drops usually come from early-round "
            "poisoning before Sybil/malicious updates separate, or from "
            "Dirichlet Non-IID skew slowing convergence—not from task hardness."
        ),
    },
    "fashion_mnist": {
        "display_name": "Fashion-MNIST",
        "description": (
            "Clothing-item classification with the same 28×28 greyscale, "
            "10-class, 60k/10k split as MNIST (T-shirt, trouser, pullover, "
            "dress, coat, sandal, shirt, sneaker, bag, ankle boot). Higher "
            "intra-class visual variation than digits."
        ),
        "channels": 1,
        "image_size": 28,
        "num_classes": 10,
        "train_size": 60000,
        "test_size": 10000,
        "difficulty": "medium",
        "accuracy_notes": (
            "Accuracy is typically ~10–15 points below MNIST under the same "
            "CNN and FL protocol because clothing classes overlap visually "
            "(e.g. shirt vs T-shirt vs coat). Non-IID partitions amplify that "
            "overlap: a client that rarely sees shirts cannot teach the global "
            "model those fine boundaries. Any residual undetected attackers "
            "hurt Fashion-MNIST more than MNIST for the same reason."
        ),
    },
    "kmnist": {
        "display_name": "Kuzushiji-MNIST (KMNIST)",
        "description": (
            "Cursive Japanese character recognition with MNIST-compatible "
            "28×28 greyscale images, 10 classes, 60k train / 10k test. "
            "Within-class stroke variation is much larger than Arabic digits."
        ),
        "channels": 1,
        "image_size": 28,
        "num_classes": 10,
        "train_size": 60000,
        "test_size": 10000,
        "difficulty": "medium",
        "accuracy_notes": (
            "Accuracy drops relative to MNIST because Kuzushiji glyphs have "
            "high within-class stroke diversity. The same shallow CNN and "
            "single local epoch therefore underfit more easily, especially "
            "under Dirichlet label skew where some clients never see certain "
            "characters."
        ),
    },
    "cifar10": {
        "display_name": "CIFAR-10 (Sifaton / see-far-ten)",
        "description": (
            "Natural-image object recognition: 32×32 RGB images across 10 "
            "classes (airplane, automobile, bird, cat, deer, dog, frog, "
            "horse, ship, truck). 50,000 training and 10,000 test images. "
            "Often referred to colloquially as “Sifaton” (CIFAR-ten)."
        ),
        "channels": 3,
        "image_size": 32,
        "num_classes": 10,
        "train_size": 50000,
        "test_size": 10000,
        "difficulty": "hard",
        "accuracy_notes": (
            "Accuracy is substantially lower than MNIST-family tasks because "
            "(1) colour natural images need richer features than a small CNN "
            "with one local epoch typically learns, (2) classes are visually "
            "confusable (cat/dog, automobile/truck), (3) paper sweeps often "
            "subsample training for runtime, and (4) Non-IID silos leave each "
            "client with incomplete class coverage. Detection quality can "
            "remain high even when absolute classification accuracy is modest—"
            "those two metrics measure different things."
        ),
    },
    "cifar100": {
        "display_name": "CIFAR-100",
        "description": (
            "Same 32×32 RGB format as CIFAR-10 but with 100 fine-grained "
            "classes (50k train / 10k test). Much harder than CIFAR-10 under "
            "identical model capacity."
        ),
        "channels": 3,
        "image_size": 32,
        "num_classes": 100,
        "train_size": 50000,
        "test_size": 10000,
        "difficulty": "very_hard",
        "accuracy_notes": (
            "Accuracy falls further than CIFAR-10 because 100 classes share "
            "the same small image budget and model capacity; Non-IID splits "
            "often give clients almost no examples of many classes."
        ),
    },
}


def normalize_dataset_name(name: str) -> str:
    key = (name or "").strip().lower().replace(" ", "").replace("_", "")
    alias_map = {
        "mnist": "mnist",
        "fashionmnist": "fashion_mnist",
        "fashion-mnist": "fashion_mnist",
        "kmnist": "kmnist",
        "kuzushijimnist": "kmnist",
        "cifar10": "cifar10",
        "cifar-10": "cifar10",
        "sifaton": "cifar10",
        "sifat10": "cifar10",
        "cifar100": "cifar100",
        "cifar-100": "cifar100",
    }
    # Also accept already-canonical names.
    if name in DATASET_CATALOG:
        return name
    compact = (name or "").strip().lower().replace(" ", "")
    if compact in ("fashion_mnist", "fashion-mnist"):
        return "fashion_mnist"
    if compact.replace("-", "") in alias_map:
        return alias_map[compact.replace("-", "")]
    if key in alias_map:
        return alias_map[key]
    return (name or "").strip().lower()


def get_dataset_info(name: str) -> Dict:
    canonical = normalize_dataset_name(name)
    info = DATASET_CATALOG.get(canonical)
    if info is None:
        return {
            "display_name": name,
            "description": f"Custom / unlisted dataset `{name}`.",
            "channels": None,
            "image_size": None,
            "num_classes": None,
            "train_size": None,
            "test_size": None,
            "difficulty": "unknown",
            "accuracy_notes": (
                "No curated accuracy rationale is stored for this dataset; "
                "compare against a no-attack control under the same model."
            ),
            "canonical_name": canonical,
        }
    out = dict(info)
    out["canonical_name"] = canonical
    return out


def accuracy_reduction_reasons(
    dataset: str,
    final_accuracy: Optional[float] = None,
    reference_accuracy: Optional[float] = None,
    honest_removed: int = 0,
    total_false_negatives: int = 0,
    mean_fpr: float = 0.0,
) -> List[str]:
    """
    Build paper-ready bullet reasons for why accuracy is lower than an
    ideal / easier baseline. Always includes dataset-intrinsic notes.
    """
    info = get_dataset_info(dataset)
    reasons: List[str] = [info["accuracy_notes"]]

    if reference_accuracy is not None and final_accuracy is not None:
        drop = (reference_accuracy - final_accuracy) * 100.0
        if drop > 1.0:
            reasons.append(
                f"Measured drop vs reference run: {drop:.2f} percentage points "
                f"({reference_accuracy*100:.2f}% → {final_accuracy*100:.2f}%)."
            )

    if honest_removed > 0:
        reasons.append(
            f"{honest_removed} honest client-round(s) were removed (false "
            "positives), which can shrink useful gradient diversity and "
            "slightly hurt global accuracy under Non-IID data."
        )

    if total_false_negatives > 0:
        reasons.append(
            f"{total_false_negatives} attacker client-round(s) were missed "
            "(false negatives). Residual poisoned updates that enter FedAvg "
            "bias the global model and reduce test accuracy, especially in "
            "early rounds before coordination/anomaly signals separate."
        )

    if mean_fpr > 0.02:
        reasons.append(
            f"Mean false-positive rate was {mean_fpr:.3f}, indicating some "
            "over-filtering of honest updates."
        )

    if info.get("difficulty") in ("hard", "very_hard"):
        reasons.append(
            "Task difficulty dominates absolute accuracy here: detection F1 "
            "should be read separately from classification accuracy."
        )

    return reasons


def markdown_dataset_section(names: List[str]) -> str:
    lines = ["## Dataset descriptions", ""]
    seen = set()
    for name in names:
        canonical = normalize_dataset_name(name)
        if canonical in seen:
            continue
        seen.add(canonical)
        info = get_dataset_info(canonical)
        lines.append(f"### {info['display_name']}")
        lines.append("")
        lines.append(info["description"])
        lines.append("")
        meta = []
        if info.get("num_classes"):
            meta.append(f"{info['num_classes']} classes")
        if info.get("image_size") and info.get("channels") is not None:
            ch = "RGB" if info["channels"] == 3 else "greyscale"
            meta.append(f"{info['image_size']}×{info['image_size']} {ch}")
        if info.get("train_size"):
            meta.append(f"{info['train_size']:,} train / {info['test_size']:,} test")
        if meta:
            lines.append("- " + "; ".join(meta))
            lines.append("")
        lines.append(f"**Why accuracy may be lower:** {info['accuracy_notes']}")
        lines.append("")
    return "\n".join(lines)

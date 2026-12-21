"""
fedsec/charts.py
----------------
Publication-style figures rendered from a run's event log.

The set follows what the federated-learning poisoning-defence literature
actually reports — ROC/AUC over the anomaly score, attack success rate,
per-round detection rates — plus three figures specific to the question this
project asks, which is whether heterogeneity gets mistaken for malice:

  heterogeneity_vs_score   the central plot. If the claim holds, benign points
                           stay flat as heterogeneity rises. If honest clients
                           drift up toward the threshold as they get more
                           skewed, the detector is punishing non-IID data.
  score_distribution       how much the benign and malicious score
                           distributions actually overlap.
  threshold_sweep          recall and false-positive rate across every
                           possible threshold, so the chosen one is a visible
                           trade-off rather than a magic number.

Usage:
    python main.py run --preset hidden_sybil --charts ./figures
    # or
    from fedsec.charts import render_all
    render_all(events, "./figures")
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Colourblind-safe. Benign/malicious must stay distinguishable in greyscale
# too, so they also differ in marker and lightness.
BENIGN = "#0173B2"
MALICIOUS = "#D55E00"
SYBIL = "#CC78BC"
ACCENT = "#029E73"
WARN = "#DE8F05"
GREY = "#949494"

plt.rcParams.update({
    "figure.dpi": 140,
    "savefig.dpi": 160,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.fontsize": 8,
})


# ---------------------------------------------------------------------------
# event-log parsing
# ---------------------------------------------------------------------------

class RunData:
    """Flattened view of one experiment's event log."""

    def __init__(self, events: Sequence[Dict]):
        self.events = list(events)
        self.config = next(
            (e["config"] for e in self.events if e["type"] == "run_started"), {}
        )
        self.setups = [e for e in self.events if e["type"] == "setup"]
        self.rounds = [e for e in self.events if e["type"] == "round"]
        self.completed = next(
            (e for e in self.events if e["type"] == "run_completed"), None
        )

        detection_cfg = self.config.get("detection", {})
        self.malicious_threshold = detection_cfg.get("malicious_threshold", 0.62)
        self.suspicious_threshold = detection_cfg.get("suspicious_threshold", 0.45)

        # client_id -> true heterogeneity, per seed
        self.true_severity: Dict[Tuple[int, int], float] = {}
        self.true_role: Dict[Tuple[int, int], str] = {}
        for setup in self.setups:
            seed = setup["seed"]
            for client in setup["clients"]:
                key = (seed, client["client_id"])
                self.true_severity[key] = client["true_non_iid_severity"]
                self.true_role[key] = client["role"]

        # every per-client decision across every round and seed
        self.scores: List[float] = []
        self.labels: List[int] = []
        self.severities: List[float] = []
        self.roles: List[str] = []
        for rnd in self.rounds:
            seed = rnd["seed"]
            for client in rnd.get("clients", []):
                key = (seed, client["client_id"])
                self.scores.append(client["score"])
                self.labels.append(1 if client["is_malicious"] else 0)
                self.severities.append(self.true_severity.get(key, 0.0))
                self.roles.append(self.true_role.get(key, "benign"))

        self.scores_arr = np.asarray(self.scores, dtype=np.float64)
        self.labels_arr = np.asarray(self.labels, dtype=np.int64)
        self.severity_arr = np.asarray(self.severities, dtype=np.float64)

    @property
    def has_clients(self) -> bool:
        return len(self.scores) > 0

    @property
    def has_both_classes(self) -> bool:
        return self.labels_arr.sum() > 0 and (1 - self.labels_arr).sum() > 0

    def rounds_for_seed(self, seed: int) -> List[Dict]:
        return [r for r in self.rounds if r["seed"] == seed]

    @property
    def seeds(self) -> List[int]:
        return sorted({r["seed"] for r in self.rounds})


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------

def _roc_points(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """ROC curve and AUC, computed directly so sklearn is not required here."""
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]

    positives = max(int(labels.sum()), 1)
    negatives = max(int((1 - labels).sum()), 1)

    tpr = np.concatenate([[0.0], np.cumsum(sorted_labels) / positives])
    fpr = np.concatenate([[0.0], np.cumsum(1 - sorted_labels) / negatives])
    return fpr, tpr, float(np.trapezoid(tpr, fpr))


def _pr_points(scores: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    order = np.argsort(-scores, kind="mergesort")
    sorted_labels = labels[order]

    tp = np.cumsum(sorted_labels)
    fp = np.cumsum(1 - sorted_labels)
    positives = max(int(labels.sum()), 1)

    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / positives
    return recall, precision, float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def _mean_by_round(rounds: List[Dict], path: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Average a nested field across seeds, per round index."""
    by_round: Dict[int, List[float]] = {}
    for rnd in rounds:
        value = rnd
        for key in path:
            if value is None:
                break
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            by_round.setdefault(rnd["round"], []).append(float(value))

    if not by_round:
        return np.array([]), np.array([])
    xs = np.array(sorted(by_round))
    ys = np.array([float(np.mean(by_round[x])) for x in xs])
    return xs, ys


def _save(fig, out_dir: Path, name: str, written: List[Path]) -> None:
    path = out_dir / name
    fig.savefig(path)
    plt.close(fig)
    written.append(path)


# ---------------------------------------------------------------------------
# figures
# ---------------------------------------------------------------------------

def chart_accuracy_loss(data: RunData, out_dir: Path, written: List[Path]) -> None:
    rounds, accuracy = _mean_by_round(data.rounds, ("global", "accuracy"))
    _, loss = _mean_by_round(data.rounds, ("global", "loss"))
    if rounds.size == 0:
        return

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(rounds, accuracy, marker="o", ms=3.5, color=ACCENT, label="accuracy")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Global test accuracy")
    ax.set_ylim(0, 1)

    twin = ax.twinx()
    twin.plot(rounds, loss, marker="s", ms=3, color=WARN, ls="--", label="loss")
    twin.set_ylabel("Test loss")
    twin.grid(False)

    handles = ax.get_legend_handles_labels()[0] + twin.get_legend_handles_labels()[0]
    ax.legend(handles, ["accuracy", "loss"], loc="center right")
    ax.set_title(f"Global model over {len(data.seeds)} seed(s)")
    _save(fig, out_dir, "01_accuracy_loss.png", written)


def chart_detection_per_round(data: RunData, out_dir: Path, written: List[Path]) -> None:
    rounds, recall = _mean_by_round(data.rounds, ("detection", "recall"))
    _, precision = _mean_by_round(data.rounds, ("detection", "precision"))
    _, fpr = _mean_by_round(data.rounds, ("detection", "false_positive_rate"))
    if rounds.size == 0:
        return

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(rounds, recall, marker="o", ms=3.5, color=ACCENT, label="recall")
    ax.plot(rounds, precision, marker="s", ms=3.5, color=BENIGN, label="precision")
    ax.plot(rounds, fpr, marker="^", ms=3.5, color=MALICIOUS, label="false positive rate")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="center right")
    ax.set_title("Detection performance per round")
    _save(fig, out_dir, "02_detection_per_round.png", written)


def chart_roc(data: RunData, out_dir: Path, written: List[Path]) -> None:
    if not data.has_both_classes:
        return
    fpr, tpr, auc = _roc_points(data.scores_arr, data.labels_arr)

    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.plot(fpr, tpr, color=BENIGN, lw=1.8, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], ls=":", lw=1, color=GREY, label="chance")

    # Mark where the configured threshold actually lands.
    flagged = data.scores_arr >= data.malicious_threshold
    positives = max(int(data.labels_arr.sum()), 1)
    negatives = max(int((1 - data.labels_arr).sum()), 1)
    op_tpr = float((flagged & (data.labels_arr == 1)).sum()) / positives
    op_fpr = float((flagged & (data.labels_arr == 0)).sum()) / negatives
    ax.plot([op_fpr], [op_tpr], marker="*", ms=13, color=MALICIOUS, ls="none",
            label=f"threshold {data.malicious_threshold:g}")

    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC — anomaly score as a classifier")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower right")
    _save(fig, out_dir, "03_roc_curve.png", written)


def chart_pr(data: RunData, out_dir: Path, written: List[Path]) -> None:
    if not data.has_both_classes:
        return
    recall, precision, ap = _pr_points(data.scores_arr, data.labels_arr)
    baseline = float(data.labels_arr.mean())

    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    ax.plot(recall, precision, color=ACCENT, lw=1.8, label=f"AP = {ap:.3f}")
    ax.axhline(baseline, ls=":", lw=1, color=GREY,
               label=f"chance = {baseline:.3f}")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–recall")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left")
    _save(fig, out_dir, "04_precision_recall.png", written)


def chart_score_distribution(data: RunData, out_dir: Path, written: List[Path]) -> None:
    if not data.has_clients:
        return
    benign = data.scores_arr[data.labels_arr == 0]
    malicious = data.scores_arr[data.labels_arr == 1]

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    bins = np.linspace(0, 1, 41)
    ax.hist(benign, bins=bins, color=BENIGN, alpha=0.75, label=f"benign (n={benign.size})")
    if malicious.size:
        ax.hist(malicious, bins=bins, color=MALICIOUS, alpha=0.75,
                label=f"malicious (n={malicious.size})")

    ax.axvline(data.malicious_threshold, color="black", lw=1.2,
               label=f"malicious ≥ {data.malicious_threshold:g}")
    ax.axvline(data.suspicious_threshold, color=GREY, lw=1, ls="--",
               label=f"suspicious ≥ {data.suspicious_threshold:g}")
    ax.set_xlabel("Final anomaly score")
    ax.set_ylabel("Client-round count")
    ax.set_yscale("symlog")
    ax.legend()
    ax.set_title("Score distribution — overlap is what causes errors")
    _save(fig, out_dir, "05_score_distribution.png", written)


def chart_heterogeneity_vs_score(data: RunData, out_dir: Path, written: List[Path]) -> None:
    """
    The central figure for this project.

    A defence that mistakes heterogeneity for malice shows benign points
    sloping upward toward the threshold as skew increases. A flat benign trend
    is the evidence that unusual-but-honest is not being punished.
    """
    if not data.has_clients:
        return

    benign_mask = data.labels_arr == 0
    fig, ax = plt.subplots(figsize=(5.6, 3.6))

    ax.scatter(data.severity_arr[benign_mask], data.scores_arr[benign_mask],
               s=16, color=BENIGN, alpha=0.55, edgecolors="none", label="benign")
    if (~benign_mask).any():
        ax.scatter(data.severity_arr[~benign_mask], data.scores_arr[~benign_mask],
                   s=26, color=MALICIOUS, alpha=0.8, marker="^",
                   edgecolors="none", label="malicious")

    # Least-squares trend through the benign points only.
    if benign_mask.sum() >= 2:
        xs = data.severity_arr[benign_mask]
        ys = data.scores_arr[benign_mask]
        if xs.std() > 1e-9:
            slope, intercept = np.polyfit(xs, ys, 1)
            grid = np.linspace(xs.min(), xs.max(), 50)
            corr = float(np.corrcoef(xs, ys)[0, 1])
            ax.plot(grid, slope * grid + intercept, color="black", lw=1.4,
                    label=f"benign trend (slope {slope:+.3f}, r {corr:+.2f})")

    ax.axhline(data.malicious_threshold, color=GREY, ls="--", lw=1,
               label=f"malicious threshold {data.malicious_threshold:g}")
    ax.set_xlabel("True non-IID severity (Jensen–Shannon divergence)")
    ax.set_ylabel("Anomaly score")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="upper left", ncol=2)
    ax.set_title("Does heterogeneity get mistaken for malice?")
    _save(fig, out_dir, "06_heterogeneity_vs_score.png", written)


def chart_threshold_sweep(data: RunData, out_dir: Path, written: List[Path]) -> None:
    if not data.has_both_classes:
        return

    grid = np.linspace(0, 1, 201)
    positives = max(int(data.labels_arr.sum()), 1)
    negatives = max(int((1 - data.labels_arr).sum()), 1)

    recall, fpr, f1 = [], [], []
    for threshold in grid:
        flagged = data.scores_arr >= threshold
        tp = float((flagged & (data.labels_arr == 1)).sum())
        fp = float((flagged & (data.labels_arr == 0)).sum())
        recall.append(tp / positives)
        fpr.append(fp / negatives)
        precision = tp / max(tp + fp, 1.0)
        rec = tp / positives
        f1.append(2 * precision * rec / (precision + rec) if (precision + rec) else 0.0)

    best = int(np.argmax(f1))

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.plot(grid, recall, color=ACCENT, lw=1.6, label="recall")
    ax.plot(grid, fpr, color=MALICIOUS, lw=1.6, label="false positive rate")
    ax.plot(grid, f1, color=BENIGN, lw=1.4, ls="--", label="F1")
    ax.axvline(data.malicious_threshold, color="black", lw=1.1,
               label=f"configured {data.malicious_threshold:g}")
    ax.axvline(grid[best], color=GREY, lw=1, ls=":",
               label=f"best F1 at {grid[best]:.2f}")
    ax.set_xlabel("Malicious threshold")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(ncol=2, loc="center right")
    ax.set_title("Threshold is a trade-off, not a constant")
    _save(fig, out_dir, "07_threshold_sweep.png", written)


def chart_client_heatmap(data: RunData, out_dir: Path, written: List[Path]) -> None:
    """Per-client score across rounds. Shows whether verdicts are stable."""
    if not data.seeds:
        return
    seed = data.seeds[0]
    rounds = data.rounds_for_seed(seed)
    if not rounds or not rounds[0].get("clients"):
        return

    client_ids = sorted({c["client_id"] for r in rounds for c in r["clients"]})
    index = {cid: i for i, cid in enumerate(client_ids)}
    grid = np.full((len(client_ids), len(rounds)), np.nan)
    for column, rnd in enumerate(rounds):
        for client in rnd["clients"]:
            grid[index[client["client_id"]], column] = client["score"]

    cmap = LinearSegmentedColormap.from_list(
        "score", ["#f7fbff", "#9ecae1", "#fdae6b", "#d94801"]
    )

    fig, ax = plt.subplots(figsize=(6.2, 0.22 * len(client_ids) + 1.6))
    image = ax.imshow(grid, aspect="auto", cmap=cmap, vmin=0, vmax=1,
                      interpolation="nearest")
    fig.colorbar(image, ax=ax, label="anomaly score", pad=0.02)

    ax.set_xticks(range(len(rounds)))
    ax.set_xticklabels([r["round"] for r in rounds], fontsize=7)
    ax.set_yticks(range(len(client_ids)))
    ax.set_yticklabels(
        [
            f"{cid}  {'✦' if data.true_role.get((seed, cid), 'benign') != 'benign' else ''}"
            for cid in client_ids
        ],
        fontsize=7,
    )
    ax.set_xlabel("Round")
    ax.set_ylabel("Client  (✦ = truly malicious)")
    ax.set_title(f"Per-client anomaly score, seed {seed}")
    ax.grid(False)
    _save(fig, out_dir, "08_client_score_heatmap.png", written)


def chart_similarity(data: RunData, out_dir: Path, written: List[Path]) -> None:
    """Pairwise cosine similarity — a Sybil group shows as a bright block."""
    candidates = [r for r in data.rounds if r.get("similarity")]
    if not candidates:
        return
    rnd = candidates[-1]
    matrix = np.asarray(rnd["similarity"], dtype=np.float64)
    seed = rnd["seed"]
    participants = rnd["participants"]

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    image = ax.imshow(matrix, cmap="viridis", vmin=-1, vmax=1, interpolation="nearest")
    fig.colorbar(image, ax=ax, label="cosine similarity", pad=0.02)

    labels = [
        f"{cid}{'✦' if data.true_role.get((seed, cid), 'benign') != 'benign' else ''}"
        for cid in participants
    ]
    step = max(1, len(labels) // 20)
    ticks = list(range(0, len(labels), step))
    ax.set_xticks(ticks); ax.set_xticklabels([labels[i] for i in ticks], fontsize=6, rotation=90)
    ax.set_yticks(ticks); ax.set_yticklabels([labels[i] for i in ticks], fontsize=6)
    ax.set_title(f"Update similarity, round {rnd['round']} (✦ = malicious)")
    ax.grid(False)
    _save(fig, out_dir, "09_similarity_heatmap.png", written)


def chart_attack_success(data: RunData, out_dir: Path, written: List[Path]) -> None:
    rounds, asr = _mean_by_round(data.rounds, ("backdoor_success_rate",))
    if rounds.size == 0:
        return
    _, accuracy = _mean_by_round(data.rounds, ("global", "accuracy"))

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.plot(rounds, asr, marker="^", ms=4, color=MALICIOUS, label="backdoor success rate")
    ax.plot(rounds, accuracy, marker="o", ms=3.5, color=ACCENT, label="clean accuracy")
    ax.set_xlabel("Federated round")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.03, 1.03)
    ax.legend()
    ax.set_title("Clean accuracy hides a backdoor — this does not")
    _save(fig, out_dir, "10_attack_success_rate.png", written)


def chart_confusion(data: RunData, out_dir: Path, written: List[Path]) -> None:
    candidates = [r for r in data.rounds if r.get("confusion")]
    if not candidates:
        return
    matrix = np.asarray(candidates[-1]["confusion"], dtype=np.float64)
    normalised = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(4.6, 4.0))
    image = ax.imshow(normalised, cmap="Blues", vmin=0, vmax=1)
    fig.colorbar(image, ax=ax, label="row-normalised", pad=0.02)

    classes = matrix.shape[0]
    if classes <= 15:
        for i in range(classes):
            for j in range(classes):
                if matrix[i, j]:
                    ax.text(j, i, int(matrix[i, j]), ha="center", va="center",
                            fontsize=6,
                            color="white" if normalised[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Global model confusion, final round")
    ax.grid(False)
    _save(fig, out_dir, "11_confusion_matrix.png", written)


CHARTS = [
    chart_accuracy_loss,
    chart_detection_per_round,
    chart_roc,
    chart_pr,
    chart_score_distribution,
    chart_heterogeneity_vs_score,
    chart_threshold_sweep,
    chart_client_heatmap,
    chart_similarity,
    chart_attack_success,
    chart_confusion,
]


def render_all(events: Sequence[Dict], out_dir: str) -> List[Path]:
    """Render every applicable figure. Charts that do not apply are skipped."""
    data = RunData(events)
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)

    written: List[Path] = []
    for chart in CHARTS:
        try:
            chart(data, directory, written)
        except Exception as exc:
            print(f"  [charts] {chart.__name__} skipped: {type(exc).__name__}: {exc}")
    return written

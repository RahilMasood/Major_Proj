"""
research/compare.py
-------------------
Run the same attack / detection setup on multiple datasets and write a
comparison table + bar chart for the paper.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import RunConfig
from .report import render_paper_report
from .runner import run_experiment


# Include CIFAR-10 (Sifaton / see-far-ten) so paper sweeps cover all reviewer-
# requested datasets. KMNIST stays as the cheap third greyscale task.
DEFAULT_DATASETS = ("mnist", "fashion_mnist", "kmnist", "cifar10")


def _base_research_config(
    dataset: str,
    seed: int = 42,
    num_clients: int = 20,
    num_rounds: int = 10,
    train_fraction: Optional[float] = None,
) -> RunConfig:
    """
    Shared research protocol across datasets.

    Non-IID source defaults to `estimated` (output-layer bias → no raw data).
    Attack mix: 1 gradient scaler + 1 Sybil group of 3 with label-flip payload.
    Adaptive (non-stringent) score + Sybil similarity thresholds are on by
    default via DetectionConfig.
    """
    from .dataset_info import normalize_dataset_name

    dataset = normalize_dataset_name(dataset)
    # CIFAR is slower; subsample training for a tractable paper sweep unless
    # the caller overrides.
    if train_fraction is None:
        train_fraction = 0.35 if dataset.startswith("cifar") else 1.0

    raw = {
        "name": f"compare_{dataset}",
        "seed": seed,
        "repeats": 1,
        "federation": {
            "num_clients": num_clients,
            "num_rounds": num_rounds,
            "local_epochs": 1,
            "batch_size": 32,
            "lr": 0.01,
        },
        "data": {
            "dataset": dataset,
            "split": "dirichlet",
            "dirichlet_alpha_min": 0.1,
            "dirichlet_alpha_max": 2.0,
            "train_fraction": train_fraction,
            "test_fraction": 1.0 if not dataset.startswith("cifar") else 0.5,
        },
        "model": {"architecture": "cnn"},
        "attacks": {
            "assignment": "spread",
            "attacker_heterogeneity": "any",
            "specs": [
                {"type": "grad_scale", "count": 1, "params": {"factor": 8.0}},
                {
                    "type": "sybil",
                    "params": {
                        "size": 3,
                        "payload": "label_flip",
                        "payload_params": {"mode": "reverse"},
                        "jitter": 0.0,
                    },
                },
            ],
        },
        "detection": {
            "normalization": "robust_absolute",
            "threshold_mode": "adaptive",
            "features": ["magnitude", "variance", "cosine", "distance"],
            "non_iid": {"source": "estimated"},
            "sybil": {
                "mode": "group_evidence",
                "boost": 0.8,
                "similarity_mode": "adaptive",
            },
        },
        "aggregation": {
            "method": "fedavg",
            "filter_labels": ["malicious", "sybil"],
        },
        "output": {"include_client_detail": True},
    }
    return RunConfig.model_validate(raw)


def run_on_dataset(
    dataset: str,
    out_root: Path,
    seed: int = 42,
    num_clients: int = 20,
    num_rounds: int = 10,
    train_fraction: Optional[float] = None,
    verbose: bool = True,
) -> Dict:
    config = _base_research_config(
        dataset, seed, num_clients, num_rounds, train_fraction
    )
    out_dir = out_root / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    events: List[Dict] = []
    if verbose:
        print(f"\n===== {dataset} =====")

    for event in run_experiment(config):
        events.append(event)
        kind = event["type"]
        if kind == "setup" and verbose:
            print(f"  attackers: {event['true_malicious']}")
            print(f"  sybil groups: {event['sybil_groups']}")
            spread = event["non_iid_spread"]
            print(
                f"  heterogeneity: {spread['min']:.3f}–{spread['max']:.3f} "
                f"(mean {spread['mean']:.3f})"
            )
        elif kind == "round" and verbose:
            d = event["detection"]
            print(
                f"  r{event['round']:>2} acc={event['global']['accuracy']*100:5.2f}% "
                f"loss={event['global']['loss']:.4f} "
                f"flagged={event['flagged']} "
                f"P={d['precision']:.2f} R={d['recall']:.2f} FPR={d['false_positive_rate']:.2f}"
            )
        elif kind == "seed_completed" and verbose:
            s = event["summary"]
            print(
                f"  -> acc {s['final_accuracy']*100:.2f}% | "
                f"pooled F1 {s['pooled_f1']:.3f} | "
                f"FPR {s['mean_false_positive_rate']:.3f} | "
                f"honest removed {s['non_iid_clients_removed']}"
            )

    render_paper_report(events, out_dir)

    from .dataset_info import accuracy_reduction_reasons, get_dataset_info

    seed_done = next(e for e in events if e["type"] == "seed_completed")
    setup = next(e for e in events if e["type"] == "setup")
    s = seed_done["summary"]
    info = get_dataset_info(dataset)
    fed = setup.get("federation") or {}
    return {
        "dataset": dataset,
        "display_name": info.get("display_name", dataset),
        "description": info.get("description", ""),
        "num_clients": fed.get("num_clients"),
        "num_rounds": fed.get("num_rounds"),
        "num_attackers": setup.get("num_attackers"),
        "num_honest_clients": setup.get("num_honest_clients"),
        "final_accuracy": s["final_accuracy"],
        "final_macro_f1": s.get("final_macro_f1", 0.0),
        "pooled_precision": s["pooled_precision"],
        "pooled_recall": s["pooled_recall"],
        "pooled_f1": s["pooled_f1"],
        "mean_fpr": s["mean_false_positive_rate"],
        "honest_removed": s["non_iid_clients_removed"],
        "total_false_negatives": s.get("total_false_negatives", 0),
        "true_malicious": setup["true_malicious"],
        "threshold_policy": setup.get("threshold_policy"),
        "accuracy_reasons": accuracy_reduction_reasons(
            dataset,
            final_accuracy=s["final_accuracy"],
            honest_removed=int(s.get("non_iid_clients_removed", 0) or 0),
            total_false_negatives=int(s.get("total_false_negatives", 0) or 0),
            mean_fpr=float(s.get("mean_false_positive_rate", 0) or 0),
        ),
        "out_dir": str(out_dir),
    }


def write_comparison(results: Sequence[Dict], out_root: Path) -> Path:
    from .dataset_info import markdown_dataset_section

    headers = [
        "dataset", "clients", "honest", "attackers", "accuracy_%", "macro_f1_%",
        "det_precision", "det_recall", "det_f1", "mean_FPR", "honest_removed",
        "true_attackers",
    ]
    rows = []
    for r in results:
        rows.append([
            r.get("display_name", r["dataset"]),
            r.get("num_clients", ""),
            r.get("num_honest_clients", ""),
            r.get("num_attackers", ""),
            f"{r['final_accuracy']*100:.2f}",
            f"{r['final_macro_f1']*100:.2f}",
            f"{r['pooled_precision']:.3f}",
            f"{r['pooled_recall']:.3f}",
            f"{r['pooled_f1']:.3f}",
            f"{r['mean_fpr']:.3f}",
            r["honest_removed"],
            ";".join(str(c) for c in r["true_malicious"]),
        ])

    csv_path = out_root / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)

    # MNIST accuracy as soft reference for drop commentary when present.
    ref_acc = None
    for r in results:
        if r["dataset"] == "mnist":
            ref_acc = r["final_accuracy"]
            break

    md_lines = [
        "# Cross-dataset comparison",
        "",
        f"Clients per run: **{results[0].get('num_clients', 20) if results else 20}**; "
        "protocol identical except dataset (and CIFAR train subsample).",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        md_lines.append("| " + " | ".join(str(c) for c in row) + " |")
    md_lines.append("")
    md_lines.append(
        "Non-IID severity used by the detector is **estimated from the "
        "output-layer bias update** (no raw client data). True label "
        "distributions are logged only for evaluation."
    )
    md_lines.append("")
    md_lines.append(
        "Score and Sybil thresholds default to **adaptive** (non-stringent): "
        "median + robust σ with documented floor/cap — see each run’s "
        "`SUMMARY.md` → Threshold justification."
    )
    md_lines.append("")
    md_lines.append(markdown_dataset_section([r["dataset"] for r in results]))
    md_lines.append("## Per-dataset accuracy reduction reasons")
    md_lines.append("")
    for r in results:
        md_lines.append(f"### {r.get('display_name', r['dataset'])}")
        md_lines.append("")
        reasons = list(r.get("accuracy_reasons") or [])
        if ref_acc is not None and r["dataset"] != "mnist":
            drop = (ref_acc - r["final_accuracy"]) * 100.0
            reasons.insert(
                0,
                f"Vs MNIST under the same protocol: "
                f"{drop:+.2f} percentage points "
                f"({ref_acc*100:.2f}% → {r['final_accuracy']*100:.2f}%).",
            )
        for reason in reasons:
            md_lines.append(f"- {reason}")
        md_lines.append("")

    (out_root / "comparison.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Bar chart
    names = [r["dataset"] for r in results]
    acc = [r["final_accuracy"] * 100 for r in results]
    f1 = [r["pooled_f1"] * 100 for r in results]
    fpr = [r["mean_fpr"] * 100 for r in results]

    x = range(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([i - width for i in x], acc, width, label="Accuracy %", color="#0173B2")
    ax.bar(list(x), f1, width, label="Detection F1 %", color="#029E73")
    ax.bar([i + width for i in x], fpr, width, label="FPR %", color="#D55E00")
    ax.set_xticks(list(x))
    ax.set_xticklabels(names)
    ax.set_ylabel("Percent")
    ax.set_title("Same protocol across datasets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_root / "comparison.png")
    plt.close(fig)

    (out_root / "comparison.json").write_text(
        json.dumps(list(results), indent=2), encoding="utf-8"
    )
    return csv_path


def compare_datasets(
    datasets: Sequence[str] = DEFAULT_DATASETS,
    out_dir: str = "./results/compare",
    seed: int = 42,
    num_clients: int = 20,
    num_rounds: int = 10,
    verbose: bool = True,
) -> List[Dict]:
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    results = []
    for name in datasets:
        results.append(
            run_on_dataset(
                name, root, seed=seed,
                num_clients=num_clients, num_rounds=num_rounds,
                verbose=verbose,
            )
        )
    write_comparison(results, root)
    if verbose:
        print(f"\nComparison written to {root / 'comparison.md'}")
    return results

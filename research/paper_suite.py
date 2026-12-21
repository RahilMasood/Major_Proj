"""
research/paper_suite.py
-----------------------
One-shot suite that regenerates every experiment the research paper needs:

  01  MNIST control (no attackers) — false-positive baseline
  02  KMNIST control
  03  MNIST Sybil + Non-IID
  04  Fashion-MNIST Sybil + Non-IID
  05  KMNIST Sybil + Non-IID
  06  CIFAR-10 / Sifaton Sybil + Non-IID
  07  MNIST mixed attacks
  08  Cross-dataset comparison table (same protocol)

Outputs land under ``./results/paper_suite/`` with PAPER_MANIFEST.md that
lists clients, datasets, threshold justifications, per-dataset results, and
accuracy-drop reasons for the write-up.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from .compare import compare_datasets, write_comparison
from .config import RunConfig
from .dataset_info import (
    accuracy_reduction_reasons,
    get_dataset_info,
    markdown_dataset_section,
    normalize_dataset_name,
)
from .report import render_paper_report
from .runner import run_experiment


def _sybil_noniid_config(
    dataset: str,
    *,
    seed: int = 42,
    repeats: int = 3,
    num_clients: int = 20,
    num_rounds: int = 20,
) -> RunConfig:
    dataset = normalize_dataset_name(dataset)
    is_cifar = dataset.startswith("cifar")
    raw = {
        "name": f"sybil_noniid_{dataset}",
        "seed": seed,
        "repeats": repeats,
        "federation": {
            "num_clients": num_clients,
            "num_rounds": num_rounds if not is_cifar else min(num_rounds, 12),
            "local_epochs": 1,
            "batch_size": 32,
            "lr": 0.01,
        },
        "data": {
            "dataset": dataset,
            "split": "dirichlet",
            "dirichlet_alpha_min": 0.02,
            "dirichlet_alpha_max": 5.0,
            "size_skew": 0.5,
            "train_fraction": 0.35 if is_cifar else 1.0,
            "test_fraction": 0.5 if is_cifar else 1.0,
        },
        "attacks": {
            "attacker_heterogeneity": "any",
            "specs": [
                {
                    "type": "sybil",
                    "params": {
                        "size": 4,
                        "payload": "label_flip",
                        "payload_params": {"mode": "reverse"},
                        "jitter": 0.15,
                    },
                }
            ],
        },
        "detection": {
            "normalization": "robust_absolute",
            "threshold_mode": "adaptive",
            "non_iid": {"source": "estimated"},
            "sybil": {
                "mode": "group_evidence",
                "similarity_mode": "adaptive",
            },
        },
        "aggregation": {"method": "fedavg"},
        "output": {"include_client_detail": True},
    }
    return RunConfig.model_validate(raw)


def _control_config(dataset: str, seed: int = 42, num_rounds: int = 20) -> RunConfig:
    dataset = normalize_dataset_name(dataset)
    raw = {
        "name": f"control_{dataset}",
        "seed": seed,
        "repeats": 1,
        "federation": {
            "num_clients": 20,
            "num_rounds": num_rounds,
            "local_epochs": 1,
            "batch_size": 32,
            "lr": 0.01,
        },
        "data": {
            "dataset": dataset,
            "split": "dirichlet",
            "dirichlet_alpha_min": 0.02,
            "dirichlet_alpha_max": 5.0,
            "size_skew": 0.5,
        },
        "attacks": {"specs": []},
        "detection": {
            "normalization": "robust_absolute",
            "threshold_mode": "adaptive",
            "non_iid": {"source": "estimated"},
            "sybil": {"mode": "group_evidence", "similarity_mode": "adaptive"},
        },
        "aggregation": {"method": "fedavg"},
        "output": {"include_client_detail": True},
    }
    return RunConfig.model_validate(raw)


def _mixed_attacks_config(seed: int = 42, repeats: int = 3, num_rounds: int = 20) -> RunConfig:
    raw = {
        "name": "mnist_mixed_attacks",
        "seed": seed,
        "repeats": repeats,
        "federation": {
            "num_clients": 20,
            "num_rounds": num_rounds,
            "local_epochs": 1,
            "batch_size": 32,
            "lr": 0.01,
        },
        "data": {
            "dataset": "mnist",
            "split": "dirichlet",
            "dirichlet_alpha_min": 0.02,
            "dirichlet_alpha_max": 5.0,
            "size_skew": 0.5,
        },
        "attacks": {
            "attacker_heterogeneity": "any",
            "specs": [
                {"type": "grad_scale", "count": 2, "params": {"factor": 10.0}},
                {
                    "type": "label_flip",
                    "count": 2,
                    "params": {"mode": "reverse"},
                },
                {
                    "type": "sybil",
                    "params": {
                        "size": 3,
                        "payload": "grad_scale",
                        "payload_params": {"factor": 8.0},
                        "jitter": 0.1,
                    },
                },
            ],
        },
        "detection": {
            "normalization": "robust_absolute",
            "threshold_mode": "adaptive",
            "non_iid": {"source": "estimated"},
            "sybil": {"mode": "group_evidence", "similarity_mode": "adaptive"},
        },
        "aggregation": {"method": "fedavg"},
        "output": {"include_client_detail": True},
    }
    return RunConfig.model_validate(raw)


def _run_one(config: RunConfig, out_dir: Path, verbose: bool = True) -> Dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    events: List[Dict] = []
    if verbose:
        print(f"\n===== {config.name or config.data.dataset} -> {out_dir} =====")
        print(
            f"  clients={config.federation.num_clients}  rounds={config.federation.num_rounds}  "
            f"repeats={config.repeats}  dataset={config.data.dataset}  "
            f"threshold_mode={config.detection.threshold_mode}"
        )

    for event in run_experiment(config):
        events.append(event)
        kind = event["type"]
        if kind == "setup" and verbose:
            fed = event.get("federation", {})
            print(
                f"  seed={event['seed']} attackers={event['true_malicious']} "
                f"honest={event.get('num_honest_clients')} "
                f"clients={fed.get('num_clients')}"
            )
        elif kind == "round" and verbose:
            d = event["detection"]
            thr = event.get("thresholds") or {}
            print(
                f"  r{event['round']:>2} acc={event['global']['accuracy']*100:5.2f}% "
                f"P={d['precision']:.2f} R={d['recall']:.2f} FPR={d['false_positive_rate']:.2f} "
                f"mal_th={thr.get('malicious', '?')}"
            )
        elif kind == "seed_completed" and verbose:
            s = event["summary"]
            print(
                f"  -> acc {s['final_accuracy']*100:.2f}% | "
                f"pooled F1 {s['pooled_f1']:.3f} | "
                f"FPR {s['mean_false_positive_rate']:.3f}"
            )
        elif kind == "run_completed" and verbose and event.get("aggregate"):
            print("  aggregate:")
            for key in ("final_accuracy", "pooled_f1", "mean_false_positive_rate"):
                stats = event["aggregate"].get(key)
                if stats:
                    print(f"    {key}: {stats['mean']:.4f} ± {stats['std']:.4f}")

    render_paper_report(events, out_dir)

    setup = next(e for e in events if e["type"] == "setup")
    completed = next(e for e in events if e["type"] == "run_completed")
    seed_done = next(e for e in events if e["type"] == "seed_completed")
    s = seed_done["summary"]
    agg = completed.get("aggregate") or {}
    info = get_dataset_info(config.data.dataset)

    def _mean(key: str, fallback):
        if key in agg and isinstance(agg[key], dict):
            return float(agg[key]["mean"])
        return fallback

    result = {
        "name": config.name,
        "folder": str(out_dir),
        "dataset": config.data.dataset,
        "display_name": info.get("display_name", config.data.dataset),
        "description": info.get("description", ""),
        "num_clients": config.federation.num_clients,
        "num_rounds": config.federation.num_rounds,
        "repeats": config.repeats,
        "num_attackers": setup.get("num_attackers"),
        "num_honest_clients": setup.get("num_honest_clients"),
        "true_malicious": setup.get("true_malicious"),
        "threshold_policy": setup.get("threshold_policy"),
        "final_accuracy": _mean("final_accuracy", s["final_accuracy"]),
        "pooled_precision": _mean("pooled_precision", s["pooled_precision"]),
        "pooled_recall": _mean("pooled_recall", s["pooled_recall"]),
        "pooled_f1": _mean("pooled_f1", s["pooled_f1"]),
        "mean_fpr": _mean("mean_false_positive_rate", s["mean_false_positive_rate"]),
        "honest_removed": _mean(
            "non_iid_clients_removed", s.get("non_iid_clients_removed", 0)
        ),
        "total_false_negatives": s.get("total_false_negatives", 0),
        "aggregate": agg,
    }
    result["accuracy_reasons"] = accuracy_reduction_reasons(
        config.data.dataset,
        final_accuracy=result["final_accuracy"],
        honest_removed=int(result["honest_removed"] or 0),
        total_false_negatives=int(result["total_false_negatives"] or 0),
        mean_fpr=float(result["mean_fpr"] or 0),
    )
    (out_dir / "paper_row.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def _write_manifest(results: Sequence[Dict], root: Path, compare_dir: Optional[Path]):
    datasets = sorted({r["dataset"] for r in results})
    lines = [
        "# Paper suite manifest",
        "",
        "Generated for the revised research paper. All runs use **adaptive** "
        "(non-stringent) score and Sybil-similarity thresholds with written "
        "justifications in each folder’s `SUMMARY.md`.",
        "",
        "## Clients and protocol",
        "",
    ]
    if results:
        r0 = results[0]
        lines.append(
            f"- Default federation size: **{r0.get('num_clients', 20)} clients** "
            f"per experiment (honest + attackers as listed below)."
        )
        lines.append(
            "- Detector Non-IID source: `estimated` (output-layer bias only; "
            "no raw client data)."
        )
        lines.append(
            "- Aggregation: FedAvg after removing labels `malicious` / `sybil`."
        )
        lines.append("")

    lines.append("## Datasets used")
    lines.append("")
    for name in datasets:
        info = get_dataset_info(name)
        lines.append(f"- **{info['display_name']}** (`{name}`)")
    lines.append("")
    lines.append(markdown_dataset_section(list(datasets)))

    lines.append("## Experiments")
    lines.append("")
    lines.append(
        "| # | Folder | Dataset | Clients | Honest | Attackers | Rounds×Repeats | Acc % | Det F1 | FPR |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for i, r in enumerate(results, 1):
        folder = Path(r["folder"]).name
        lines.append(
            f"| {i} | `{folder}` | {r.get('display_name', r['dataset'])} | "
            f"{r.get('num_clients')} | {r.get('num_honest_clients')} | "
            f"{r.get('num_attackers')} | "
            f"{r.get('num_rounds')}×{r.get('repeats')} | "
            f"{r['final_accuracy']*100:.2f} | {r['pooled_f1']:.3f} | "
            f"{r['mean_fpr']:.4f} |"
        )
    lines.append("")

    lines.append("## Threshold justification (suite default)")
    lines.append("")
    policy = (results[0].get("threshold_policy") if results else None) or {}
    lines.append(f"- Mode: **{policy.get('mode', 'adaptive')}**")
    lines.append(f"- Malicious reason: {policy.get('malicious_reason', '')}")
    lines.append(f"- Suspicious reason: {policy.get('suspicious_reason', '')}")
    lines.append(
        f"- Sybil similarity reason: {policy.get('sybil_similarity_reason', '')}"
    )
    lines.append("")

    lines.append("## Results per dataset / experiment")
    lines.append("")
    for r in results:
        lines.append(f"### {r.get('name')} — {r.get('display_name')}")
        lines.append("")
        lines.append(f"- Folder: `{r['folder']}`")
        lines.append(
            f"- Clients: {r.get('num_clients')} "
            f"({r.get('num_honest_clients')} honest / {r.get('num_attackers')} attackers "
            f"{r.get('true_malicious')})"
        )
        lines.append(
            f"- Accuracy: {r['final_accuracy']*100:.2f}% | "
            f"P={r['pooled_precision']:.3f} R={r['pooled_recall']:.3f} "
            f"F1={r['pooled_f1']:.3f} | FPR={r['mean_fpr']:.4f}"
        )
        lines.append(f"- Honest removed (client-rounds): {r.get('honest_removed')}")
        lines.append("- Why accuracy may be reduced:")
        for reason in r.get("accuracy_reasons") or []:
            lines.append(f"  - {reason}")
        lines.append("")

    if compare_dir is not None:
        lines.append("## Cross-dataset comparison")
        lines.append("")
        lines.append(f"- See `{compare_dir / 'comparison.md'}` and `comparison.csv`.")
        lines.append("")

    lines.append("## Files to paste into the paper")
    lines.append("")
    lines.append("- Dataset descriptions: section above (also each `SUMMARY.md`)")
    lines.append("- Per-dataset metrics: tables in this manifest + each `SUMMARY.md`")
    lines.append("- Threshold text: Threshold justification sections")
    lines.append("- Accuracy drop narratives: per-experiment bullets above")
    lines.append("")

    (root / "PAPER_MANIFEST.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (root / "paper_suite_results.json").write_text(
        json.dumps(list(results), indent=2), encoding="utf-8"
    )


def run_paper_suite(
    out_dir: str = "./results/paper_suite",
    seed: int = 42,
    num_clients: int = 20,
    num_rounds: int = 20,
    repeats: int = 3,
    include_cifar: bool = True,
    skip_compare: bool = False,
    quick: bool = False,
    verbose: bool = True,
) -> List[Dict]:
    """
    Run the full paper experiment matrix.

    ``quick=True`` shrinks rounds/repeats for a smoke test of the pipeline.
    """
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)

    if quick:
        num_rounds = min(num_rounds, 3)
        repeats = 1

    results: List[Dict] = []

    # Controls
    results.append(
        _run_one(
            _control_config("mnist", seed=seed, num_rounds=num_rounds),
            root / "01_mnist_control",
            verbose=verbose,
        )
    )
    results.append(
        _run_one(
            _control_config("kmnist", seed=seed, num_rounds=num_rounds),
            root / "02_kmnist_control",
            verbose=verbose,
        )
    )

    # Sybil + Non-IID across datasets (incl. CIFAR-10 / Sifaton)
    sybil_datasets = ["mnist", "fashion_mnist", "kmnist"]
    if include_cifar:
        sybil_datasets.append("cifar10")

    folder_ids = {
        "mnist": "03_mnist_sybil_noniid",
        "fashion_mnist": "04_fashionmnist_sybil_noniid",
        "kmnist": "05_kmnist_sybil_noniid",
        "cifar10": "06_cifar10_sifaton_sybil_noniid",
    }
    for ds in sybil_datasets:
        results.append(
            _run_one(
                _sybil_noniid_config(
                    ds,
                    seed=seed,
                    repeats=repeats,
                    num_clients=num_clients,
                    num_rounds=num_rounds,
                ),
                root / folder_ids[ds],
                verbose=verbose,
            )
        )

    results.append(
        _run_one(
            _mixed_attacks_config(seed=seed, repeats=repeats, num_rounds=num_rounds),
            root / "07_mnist_mixed_attacks",
            verbose=verbose,
        )
    )

    compare_path = None
    if not skip_compare:
        compare_path = root / "08_cross_dataset_compare"
        compare_datasets_list = ["mnist", "fashion_mnist", "kmnist"]
        if include_cifar:
            compare_datasets_list.append("cifar10")
        compare_results = compare_datasets(
            datasets=compare_datasets_list,
            out_dir=str(compare_path),
            seed=seed,
            num_clients=num_clients,
            num_rounds=min(num_rounds, 10) if not quick else num_rounds,
            verbose=verbose,
        )
        # Already writes comparison.md; keep a pointer in the suite results.
        write_comparison(compare_results, compare_path)
        results.append(
            {
                "name": "cross_dataset_compare",
                "folder": str(compare_path),
                "dataset": ",".join(compare_datasets_list),
                "display_name": "Cross-dataset comparison",
                "description": "Same attack/detection protocol across datasets.",
                "num_clients": num_clients,
                "num_rounds": min(num_rounds, 10) if not quick else num_rounds,
                "repeats": 1,
                "num_attackers": None,
                "num_honest_clients": None,
                "true_malicious": None,
                "threshold_policy": results[-1].get("threshold_policy"),
                "final_accuracy": compare_results[0]["final_accuracy"]
                if compare_results
                else 0.0,
                "pooled_precision": 0.0,
                "pooled_recall": 0.0,
                "pooled_f1": float(
                    sum(r["pooled_f1"] for r in compare_results) / max(len(compare_results), 1)
                ),
                "mean_fpr": float(
                    sum(r["mean_fpr"] for r in compare_results) / max(len(compare_results), 1)
                ),
                "honest_removed": sum(r["honest_removed"] for r in compare_results),
                "total_false_negatives": sum(
                    int(r.get("total_false_negatives", 0) or 0) for r in compare_results
                ),
                "accuracy_reasons": [
                    "See comparison.md for per-dataset accuracy reduction reasons."
                ],
                "compare_rows": compare_results,
            }
        )

    _write_manifest(results, root, compare_path)
    if verbose:
        print(f"\nPaper suite complete -> {root / 'PAPER_MANIFEST.md'}")
    return results

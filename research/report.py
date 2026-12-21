"""
research/report.py
------------------
Paper-ready artefacts from an experiment event log:

  - CSV / Markdown tables (per-round metrics, per-client decisions)
  - Feature and signal matrices (CSV)
  - Similarity matrices (CSV + heatmap PNG)
  - Simple accuracy / loss / detection graphs
  - Round-by-round explanation text
  - Summary JSON

No UI — files only, under an output directory.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .explain import explain_round, format_explanation_text


def _ensure(dir_path: Path) -> Path:
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def _write_csv(path: Path, headers: Sequence[str], rows: Sequence[Sequence]):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(rows)


def _write_md_table(path: Path, headers: Sequence[str], rows: Sequence[Sequence]):
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _rounds(events: Sequence[Dict]) -> List[Dict]:
    return [e for e in events if e.get("type") == "round"]


def _setup(events: Sequence[Dict]) -> Optional[Dict]:
    return next((e for e in events if e.get("type") == "setup"), None)


def _completed(events: Sequence[Dict]) -> Optional[Dict]:
    return next((e for e in events if e.get("type") == "run_completed"), None)


def write_round_metrics_table(events: Sequence[Dict], out_dir: Path) -> Path:
    rows = []
    for r in _rounds(events):
        rows.append([
            r["round"],
            f"{r['global']['accuracy']*100:.2f}",
            f"{r['global']['loss']:.4f}",
            f"{r['global'].get('macro_f1', 0)*100:.2f}",
            ";".join(str(c) for c in r.get("flagged", [])),
            r["detection"]["true_positives"],
            r["detection"]["false_positives"],
            r["detection"]["false_negatives"],
            f"{r['detection']['precision']:.3f}",
            f"{r['detection']['recall']:.3f}",
            f"{r['detection']['f1']:.3f}",
            f"{r['detection']['false_positive_rate']:.3f}",
            r.get("trusted_count", ""),
        ])
    headers = [
        "round", "accuracy_%", "loss", "macro_f1_%", "flagged",
        "TP", "FP", "FN", "precision", "recall", "f1", "FPR", "trusted",
    ]
    csv_path = out_dir / "round_metrics.csv"
    md_path = out_dir / "round_metrics.md"
    _write_csv(csv_path, headers, rows)
    _write_md_table(md_path, headers, rows)
    return csv_path


def write_client_decisions_table(events: Sequence[Dict], out_dir: Path) -> Path:
    headers = [
        "round", "client_id", "role", "is_malicious", "classification",
        "removed", "score", "base_score", "coordination",
        "non_iid_used", "true_non_iid", "tolerance",
        "magnitude", "variance", "cosine", "distance",
    ]
    rows = []
    for r in _rounds(events):
        for c in r.get("clients", []):
            feats = c.get("features", {})
            rows.append([
                r["round"], c["client_id"], c.get("role", ""),
                int(bool(c.get("is_malicious"))), c["classification"],
                int(c["classification"] in ("malicious", "sybil")),
                c["score"], c["base_score"], c["coordination"],
                c.get("non_iid_used", c.get("non_iid")),
                c.get("true_non_iid", ""),
                c.get("tolerance", ""),
                feats.get("magnitude", ""), feats.get("variance", ""),
                feats.get("cosine", ""), feats.get("distance", ""),
            ])
    path = out_dir / "client_decisions.csv"
    _write_csv(path, headers, rows)
    return path


def write_matrices(events: Sequence[Dict], out_dir: Path) -> List[Path]:
    """Write feature / signal / similarity matrices for every round."""
    matrix_dir = _ensure(out_dir / "matrices")
    written: List[Path] = []

    for r in _rounds(events):
        rnd = r["round"]

        fm = r.get("feature_matrix")
        if fm:
            path = matrix_dir / f"feature_matrix_round_{rnd}.csv"
            headers = ["client_id"] + list(fm["columns"])
            rows = [
                [fm["client_ids"][i]] + fm["rows"][i]
                for i in range(len(fm["client_ids"]))
            ]
            _write_csv(path, headers, rows)
            written.append(path)

        sm = r.get("signal_matrix")
        if sm:
            path = matrix_dir / f"signal_matrix_round_{rnd}.csv"
            headers = ["client_id"] + list(sm["columns"])
            rows = [
                [sm["client_ids"][i]] + sm["rows"][i]
                for i in range(len(sm["client_ids"]))
            ]
            _write_csv(path, headers, rows)
            written.append(path)

        sim = r.get("similarity")
        if sim:
            clients = r.get("participants", list(range(len(sim))))
            path = matrix_dir / f"similarity_round_{rnd}.csv"
            headers = ["client_id"] + [f"c{c}" for c in clients]
            rows = [[clients[i]] + sim[i] for i in range(len(clients))]
            _write_csv(path, headers, rows)
            written.append(path)

            # Heatmap
            fig, ax = plt.subplots(figsize=(6, 5))
            im = ax.imshow(np.array(sim), vmin=-1, vmax=1, cmap="coolwarm")
            ax.set_xticks(range(len(clients)))
            ax.set_yticks(range(len(clients)))
            ax.set_xticklabels([f"c{c}" for c in clients], rotation=90, fontsize=7)
            ax.set_yticklabels([f"c{c}" for c in clients], fontsize=7)
            ax.set_title(f"Pairwise cosine similarity — round {rnd}")
            fig.colorbar(im, ax=ax, fraction=0.046)
            png = matrix_dir / f"similarity_round_{rnd}.png"
            fig.tight_layout()
            fig.savefig(png)
            plt.close(fig)
            written.append(png)

        confusion = r.get("confusion")
        if confusion:
            path = matrix_dir / f"model_confusion_round_{rnd}.csv"
            arr = np.array(confusion)
            headers = ["true\\pred"] + [str(i) for i in range(arr.shape[1])]
            rows = [[i] + arr[i].tolist() for i in range(arr.shape[0])]
            _write_csv(path, headers, rows)
            written.append(path)

    return written


def write_explanations(events: Sequence[Dict], out_dir: Path) -> Path:
    exp_dir = _ensure(out_dir / "explanations")
    all_text: List[str] = []
    for r in _rounds(events):
        explained = explain_round(r)
        text = format_explanation_text(explained)
        (exp_dir / f"round_{r['round']:02d}.txt").write_text(text, encoding="utf-8")
        all_text.append(text)
        all_text.append("\n" + ("=" * 72) + "\n")
    path = out_dir / "explanations_all.txt"
    path.write_text("\n".join(all_text), encoding="utf-8")
    return path


def write_simple_graphs(events: Sequence[Dict], out_dir: Path) -> List[Path]:
    fig_dir = _ensure(out_dir / "figures")
    rounds = _rounds(events)
    if not rounds:
        return []

    xs = [r["round"] for r in rounds]
    acc = [r["global"]["accuracy"] * 100 for r in rounds]
    loss = [r["global"]["loss"] for r in rounds]
    f1 = [r["detection"]["f1"] for r in rounds]
    fpr = [r["detection"]["false_positive_rate"] for r in rounds]
    recall = [r["detection"]["recall"] for r in rounds]

    written: List[Path] = []

    # Accuracy + loss
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(xs, acc, "o-", color="#0173B2", label="Accuracy %")
    ax1.set_xlabel("Round")
    ax1.set_ylabel("Accuracy (%)", color="#0173B2")
    ax2 = ax1.twinx()
    ax2.plot(xs, loss, "s--", color="#D55E00", label="Loss")
    ax2.set_ylabel("Loss", color="#D55E00")
    ax1.set_title("Global model accuracy and loss")
    fig.tight_layout()
    p = fig_dir / "accuracy_loss.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(p)

    # Detection rates
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, recall, "o-", label="Detection recall")
    ax.plot(xs, f1, "s-", label="Detection F1")
    ax.plot(xs, fpr, "^-", label="False positive rate")
    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.05, 1.05)
    ax.legend()
    ax.set_title("Detection performance per round")
    fig.tight_layout()
    p = fig_dir / "detection_rates.png"
    fig.savefig(p)
    plt.close(fig)
    written.append(p)

    # Non-IID vs score scatter (last round with client detail)
    last = next((r for r in reversed(rounds) if r.get("clients")), None)
    if last:
        benign_x, benign_y, mal_x, mal_y = [], [], [], []
        for c in last["clients"]:
            x = c.get("non_iid_used", c.get("non_iid", 0))
            y = c["score"]
            if c.get("is_malicious"):
                mal_x.append(x)
                mal_y.append(y)
            else:
                benign_x.append(x)
                benign_y.append(y)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(benign_x, benign_y, c="#0173B2", label="Honest", alpha=0.8)
        ax.scatter(mal_x, mal_y, c="#D55E00", marker="x", s=80, label="Attacker")
        th = last.get("thresholds", {}).get("malicious", 0.62)
        ax.axhline(th, color="#949494", linestyle="--", label=f"malicious thr={th}")
        ax.set_xlabel("Non-IID severity used by detector")
        ax.set_ylabel("Final anomaly score")
        ax.set_title(f"Heterogeneity vs score (round {last['round']})")
        ax.legend()
        fig.tight_layout()
        p = fig_dir / "heterogeneity_vs_score.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

        # Per-client Non-IID bar
        ids = [c["client_id"] for c in last["clients"]]
        used = [c.get("non_iid_used", c.get("non_iid", 0)) for c in last["clients"]]
        true = [c.get("true_non_iid", 0) for c in last["clients"]]
        fig, ax = plt.subplots(figsize=(8, 4))
        x = np.arange(len(ids))
        ax.bar(x - 0.2, used, width=0.4, label="Estimated (used)", color="#0173B2")
        ax.bar(x + 0.2, true, width=0.4, label="True JS (eval only)", color="#949494")
        ax.set_xticks(x)
        ax.set_xticklabels([f"c{i}" for i in ids], fontsize=7)
        ax.set_ylabel("Non-IID severity")
        ax.set_title("Estimated vs true Non-IID (no raw data used in decisions)")
        ax.legend()
        fig.tight_layout()
        p = fig_dir / "non_iid_estimated_vs_true.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    # Final confusion matrix heatmap if present
    seed_done = next((e for e in events if e.get("type") == "seed_completed"), None)
    if seed_done and seed_done.get("confusion"):
        arr = np.array(seed_done["confusion"])
        fig, ax = plt.subplots(figsize=(5, 4))
        im = ax.imshow(arr, cmap="Blues")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title("Final model confusion matrix")
        fig.colorbar(im, ax=ax, fraction=0.046)
        fig.tight_layout()
        p = fig_dir / "confusion_matrix.png"
        fig.savefig(p)
        plt.close(fig)
        written.append(p)

    return written


def write_summary(events: Sequence[Dict], out_dir: Path) -> Path:
    from .dataset_info import accuracy_reduction_reasons, get_dataset_info

    setup = _setup(events)
    completed = _completed(events)
    seed_done = next((e for e in events if e.get("type") == "seed_completed"), None)
    rounds = _rounds(events)
    last_round = rounds[-1] if rounds else {}
    thr = last_round.get("thresholds") or (setup or {}).get("threshold_policy") or {}

    summary = {
        "dataset": (setup or {}).get("dataset"),
        "federation": (setup or {}).get("federation"),
        "threshold_policy": (setup or {}).get("threshold_policy"),
        "effective_thresholds_last_round": thr,
        "true_malicious": (setup or {}).get("true_malicious"),
        "num_attackers": (setup or {}).get("num_attackers"),
        "num_honest_clients": (setup or {}).get("num_honest_clients"),
        "sybil_groups": (setup or {}).get("sybil_groups"),
        "non_iid_spread": (setup or {}).get("non_iid_spread"),
        "seed_summary": (seed_done or {}).get("summary"),
        "aggregate": (completed or {}).get("aggregate"),
    }
    path = out_dir / "summary.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Human-readable summary for the paper
    lines = ["# Experiment summary", ""]
    if setup:
        ds = setup["dataset"]
        fed = setup.get("federation") or {}
        info = get_dataset_info(ds.get("name", ""))
        lines.append("## Federation")
        lines.append(
            f"- Clients: **{fed.get('num_clients', '?')}** total "
            f"({setup.get('num_honest_clients', '?')} honest / "
            f"{setup.get('num_attackers', '?')} attackers)"
        )
        lines.append(
            f"- Participants per round: {fed.get('participants_per_round', fed.get('num_clients', '?'))} "
            f"(client_fraction={fed.get('client_fraction', 1.0)})"
        )
        lines.append(
            f"- Rounds: {fed.get('num_rounds', '?')}; "
            f"local_epochs={fed.get('local_epochs', '?')}; "
            f"batch_size={fed.get('batch_size', '?')}; lr={fed.get('lr', '?')}"
        )
        lines.append("")
        lines.append("## Dataset")
        lines.append(
            f"- Name: **{ds.get('display_name') or info.get('display_name') or ds.get('name')}** "
            f"(`{ds.get('name')}`, {ds.get('num_classes')} classes)"
        )
        if ds.get("description") or info.get("description"):
            lines.append(f"- Description: {ds.get('description') or info.get('description')}")
        lines.append(
            f"- Images: {ds.get('image_size')}×{ds.get('image_size')}, "
            f"channels={ds.get('channels')}; train samples used={ds.get('train_samples')}"
        )
        lines.append(
            f"- Partition: {ds.get('split')} "
            f"(α∈[{ds.get('dirichlet_alpha_min')}, {ds.get('dirichlet_alpha_max')}], "
            f"size_skew={ds.get('size_skew')}, train_fraction={ds.get('train_fraction')})"
        )
        lines.append(f"- True attackers: {setup.get('true_malicious')}")
        lines.append(f"- Sybil groups: {setup.get('sybil_groups')}")
        spread = setup.get("non_iid_spread", {})
        lines.append(
            f"- True Non-IID spread: min={spread.get('min')} max={spread.get('max')} "
            f"mean={spread.get('mean')} sd={spread.get('std')}"
        )
        lines.append("")

        policy = setup.get("threshold_policy") or {}
        lines.append("## Threshold justification")
        lines.append(f"- Score threshold mode: **{policy.get('mode') or thr.get('mode', 'fixed')}**")
        if thr:
            def _fmt(v):
                try:
                    return f"{float(v):.3f}"
                except (TypeError, ValueError):
                    return str(v)

            lines.append(
                f"- Effective (last round): malicious={_fmt(thr.get('malicious'))}, "
                f"suspicious={_fmt(thr.get('suspicious'))}, "
                f"sybil_similarity={_fmt(thr.get('sybil_similarity'))}"
            )
        lines.append(
            f"- Malicious reason: {thr.get('malicious_reason') or policy.get('malicious_reason', '')}"
        )
        lines.append(
            f"- Suspicious reason: {thr.get('suspicious_reason') or policy.get('suspicious_reason', '')}"
        )
        lines.append(
            f"- Sybil similarity reason: "
            f"{thr.get('sybil_similarity_reason') or policy.get('sybil_similarity_reason', '')}"
        )
        lines.append("")

    if seed_done:
        s = seed_done["summary"]
        lines.append("## Final numbers")
        lines.append(f"- Accuracy: {s['final_accuracy']*100:.2f}%")
        lines.append(f"- Macro-F1: {s.get('final_macro_f1', 0)*100:.2f}%")
        lines.append(f"- Pooled detection F1: {s.get('pooled_f1', 0):.3f}")
        lines.append(f"- Pooled precision: {s.get('pooled_precision', 0):.3f}")
        lines.append(f"- Pooled recall: {s.get('pooled_recall', 0):.3f}")
        lines.append(f"- Mean FPR: {s.get('mean_false_positive_rate', 0):.3f}")
        lines.append(f"- Honest clients removed: {s.get('non_iid_clients_removed', 0)}")
        lines.append(
            f"- Total FP / FN (client-rounds): "
            f"{s.get('total_false_positives', 0)} / {s.get('total_false_negatives', 0)}"
        )
        lines.append("")

        ds_name = ((setup or {}).get("dataset") or {}).get("name", "")
        reasons = accuracy_reduction_reasons(
            ds_name,
            final_accuracy=s.get("final_accuracy"),
            honest_removed=int(s.get("non_iid_clients_removed", 0) or 0),
            total_false_negatives=int(s.get("total_false_negatives", 0) or 0),
            mean_fpr=float(s.get("mean_false_positive_rate", 0) or 0),
        )
        lines.append("## Why accuracy may be reduced on this dataset")
        for reason in reasons:
            lines.append(f"- {reason}")
        lines.append("")

    (out_dir / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def render_paper_report(events: Sequence[Dict], out_dir: str | Path) -> Dict[str, List[str]]:
    """
    Write every paper artefact for one run.
    Returns a dict of category → list of file paths.
    """
    out = _ensure(Path(out_dir))
    # Persist raw events for reproducibility
    (out / "events.json").write_text(json.dumps(list(events), indent=2), encoding="utf-8")

    artefacts = {
        "tables": [
            str(write_round_metrics_table(events, out)),
            str(write_client_decisions_table(events, out)),
        ],
        "matrices": [str(p) for p in write_matrices(events, out)],
        "explanations": [str(write_explanations(events, out))],
        "figures": [str(p) for p in write_simple_graphs(events, out)],
        "summary": [str(write_summary(events, out)), str(out / "SUMMARY.md")],
    }

    # Also reuse publication charts if available
    try:
        from .charts import render_all
        extra = render_all(list(events), str(out / "figures" / "extra"))
        artefacts["figures"].extend(str(p) for p in extra)
    except Exception:
        pass

    index_lines = ["# Output index", ""]
    for category, paths in artefacts.items():
        index_lines.append(f"## {category}")
        for p in paths:
            index_lines.append(f"- `{p}`")
        index_lines.append("")
    (out / "INDEX.md").write_text("\n".join(index_lines), encoding="utf-8")
    return artefacts

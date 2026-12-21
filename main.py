#!/usr/bin/env python
"""
Current Code — research CLI (no UI)

    python main.py run --preset hidden_sybil --out ./results/hidden_sybil
    python main.py run --dataset fashion_mnist --out ./results/fmnist
    python main.py run --dataset sifaton --out ./results/cifar10   # alias for cifar10
    python main.py compare --datasets mnist,fashion_mnist,kmnist,cifar10 --out ./results/compare
    python main.py paper_suite --out ./results/paper_suite
    python main.py presets
    python main.py explain --events ./results/hidden_sybil/events.json

Default Non-IID source is `estimated`: the server infers class skew from the
output-layer bias update only — no access to client images or labels.

Default score / Sybil thresholds are **adaptive** (non-stringent) with a
written justification string emitted into SUMMARY.md for the paper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Allow `python main.py` from this folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from research.compare import DEFAULT_DATASETS, compare_datasets
from research.config import RunConfig, default_config
from research.dataset_info import normalize_dataset_name
from research.explain import explain_round, format_explanation_text
from research.paper_suite import run_paper_suite
from research.presets import PRESETS
from research.report import render_paper_report
from research.runner import run_experiment


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _build_config(args) -> RunConfig:
    raw: dict = {}
    if args.preset:
        if args.preset not in PRESETS:
            sys.exit(f"unknown preset: {args.preset}\navailable: {', '.join(PRESETS)}")
        raw = json.loads(json.dumps(PRESETS[args.preset]["config"]))

    if args.config:
        raw = _deep_merge(raw, json.loads(Path(args.config).read_text(encoding="utf-8")))

    # Research convenience flags
    if args.dataset:
        raw = _deep_merge(
            raw, {"data": {"dataset": normalize_dataset_name(args.dataset)}}
        )
    if args.seed is not None:
        raw["seed"] = args.seed
    if args.num_clients is not None:
        raw = _deep_merge(raw, {"federation": {"num_clients": args.num_clients}})
    if args.num_rounds is not None:
        raw = _deep_merge(raw, {"federation": {"num_rounds": args.num_rounds}})
    if args.non_iid_source:
        raw = _deep_merge(raw, {"detection": {"non_iid": {"source": args.non_iid_source}}})

    if args.set:
        for assignment in args.set:
            path, _, value = assignment.partition("=")
            node = raw
            keys = path.split(".")
            for key in keys[:-1]:
                node = node.setdefault(key, {})
            try:
                node[keys[-1]] = json.loads(value)
            except json.JSONDecodeError:
                node[keys[-1]] = value

    # Paper default: always keep per-client detail for explanations/matrices.
    raw = _deep_merge(raw, {"output": {"include_client_detail": True}})

    # If nothing was specified, give a sensible research default with attacks.
    if not raw:
        raw = {
            "seed": 42,
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"dataset": "mnist", "split": "dirichlet"},
            "attacks": {
                "specs": [
                    {"type": "grad_scale", "count": 1, "params": {"factor": 8.0}},
                    {
                        "type": "sybil",
                        "params": {
                            "size": 3,
                            "payload": "label_flip",
                            "payload_params": {"mode": "reverse"},
                        },
                    },
                ]
            },
            "detection": {"non_iid": {"source": "estimated"}},
        }

    return RunConfig.model_validate(raw)


def cmd_run(args):
    config = _build_config(args)
    out_dir = Path(args.out or "./results/run")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"dataset={config.data.dataset}  non_iid_source={config.detection.non_iid.source}")
    print(f"clients={config.federation.num_clients}  rounds={config.federation.num_rounds}")
    print(f"writing paper artefacts to {out_dir.resolve()}\n")

    events = []
    for event in run_experiment(config):
        events.append(event)
        kind = event["type"]

        if kind == "run_started":
            print(f"seeds: {event['seeds']}")
        elif kind == "setup":
            spread = event["non_iid_spread"]
            print(f"\nseed {event['seed']}")
            print(f"  attackers      : {event['true_malicious']}")
            print(f"  sybil groups   : {event['sybil_groups'] or 'none'}")
            print(
                f"  heterogeneity  : {spread['min']:.3f}–{spread['max']:.3f} "
                f"(mean {spread['mean']:.3f})"
            )
        elif kind == "round":
            d = event["detection"]
            print(
                f"  r{event['round']:>3} acc={event['global']['accuracy']*100:5.2f}% "
                f"loss={event['global']['loss']:.4f} "
                f"flagged={str(event['flagged']):<18} "
                f"P={d['precision']:.2f} R={d['recall']:.2f} FPR={d['false_positive_rate']:.2f}"
            )
            if args.verbose and event.get("clients"):
                explained = explain_round(event)
                for e in explained["explanations"]:
                    if e["removed"] or e["classification"] == "non_iid_benign" or args.verbose == 2:
                        mark = "X" if e["removed"] else " "
                        print(
                            f"      [{mark}] c{e['client_id']:02d} {e['classification']:<15} "
                            f"score={e['score']:.3f} non_iid={e['non_iid_used']:.3f}"
                        )
                        if args.verbose >= 2:
                            print(f"          {e['reason'][:200]}...")
        elif kind == "seed_completed":
            s = event["summary"]
            print(
                f"  -> acc {s['final_accuracy']*100:.2f}% | "
                f"pooled F1 {s['pooled_f1']:.3f} | "
                f"FPR {s['mean_false_positive_rate']:.3f} | "
                f"honest removed {s['non_iid_clients_removed']} | "
                f"{s['duration_seconds']}s"
            )
        elif kind == "run_completed":
            print("\n=========== AGGREGATE ===========")
            for key, stats in event["aggregate"].items():
                if key == "seed":
                    continue
                print(f"  {key:<32} {stats['mean']:.4f} ± {stats['std']:.4f}")

    artefacts = render_paper_report(events, out_dir)
    print(f"\nDone. See {out_dir / 'INDEX.md'} and {out_dir / 'SUMMARY.md'}")
    print(f"Explanations: {out_dir / 'explanations_all.txt'}")
    print(f"Matrices:     {out_dir / 'matrices'}")
    print(f"Figures:      {out_dir / 'figures'}")
    return artefacts


def cmd_compare(args):
    datasets = [
        normalize_dataset_name(d.strip())
        for d in args.datasets.split(",")
        if d.strip()
    ]
    compare_datasets(
        datasets=datasets or list(DEFAULT_DATASETS),
        out_dir=args.out or "./results/compare",
        seed=args.seed if args.seed is not None else 42,
        num_clients=args.num_clients or 20,
        num_rounds=args.num_rounds or 8,
        verbose=True,
    )


def cmd_paper_suite(args):
    run_paper_suite(
        out_dir=args.out or "./results/paper_suite",
        seed=args.seed if args.seed is not None else 42,
        num_clients=args.num_clients or 20,
        num_rounds=args.num_rounds or 20,
        repeats=args.repeats or 3,
        include_cifar=not args.skip_cifar,
        skip_compare=args.skip_compare,
        quick=args.quick,
        verbose=True,
    )


def cmd_presets(_args):
    for key, preset in PRESETS.items():
        print(f"{key}\n    {preset['name']}\n    {preset['description']}\n")


def cmd_schema(_args):
    print(json.dumps(RunConfig.model_json_schema(), indent=2))


def cmd_defaults(_args):
    print(json.dumps(default_config().model_dump(mode="json"), indent=2))


def cmd_explain(args):
    events = json.loads(Path(args.events).read_text(encoding="utf-8"))
    rounds = [e for e in events if e.get("type") == "round"]
    if args.round is not None:
        rounds = [r for r in rounds if r.get("round") == args.round]
    for r in rounds:
        print(format_explanation_text(explain_round(r)))
        print("=" * 72)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run one experiment and write paper artefacts")
    run.add_argument("--config", help="JSON config file")
    run.add_argument("--preset", help="named scenario from research.presets")
    run.add_argument(
        "--dataset",
        help="mnist | fashion_mnist | kmnist | cifar10 | sifaton | cifar100",
    )
    run.add_argument("--non-iid-source", dest="non_iid_source",
                     choices=["estimated", "oracle", "self_reported", "none"],
                     help="how Non-IID severity is obtained (default in config: estimated)")
    run.add_argument("--seed", type=int, default=None)
    run.add_argument("--num-clients", type=int, default=None)
    run.add_argument("--num-rounds", type=int, default=None)
    run.add_argument(
        "--set",
        action="append",
        help="override field, e.g. detection.threshold_mode=fixed",
    )
    run.add_argument("--out", default="./results/run", help="output directory for tables/graphs/explanations")
    run.add_argument("-v", "--verbose", action="count", default=0, help="-v brief reasons, -vv full reasons")
    run.set_defaults(func=cmd_run)

    cmp_ = sub.add_parser("compare", help="same protocol on multiple datasets")
    cmp_.add_argument(
        "--datasets",
        default="mnist,fashion_mnist,kmnist,cifar10",
        help="comma-separated; sifaton is an alias for cifar10",
    )
    cmp_.add_argument("--seed", type=int, default=42)
    cmp_.add_argument("--num-clients", type=int, default=20)
    cmp_.add_argument("--num-rounds", type=int, default=8)
    cmp_.add_argument("--out", default="./results/compare")
    cmp_.set_defaults(func=cmd_compare)

    suite = sub.add_parser(
        "paper_suite",
        help="regenerate all paper experiments (controls, Sybil/Non-IID on "
             "MNIST/Fashion/KMNIST/CIFAR-10-Sifaton, mixed attacks, compare)",
    )
    suite.add_argument("--out", default="./results/paper_suite")
    suite.add_argument("--seed", type=int, default=42)
    suite.add_argument("--num-clients", type=int, default=20)
    suite.add_argument("--num-rounds", type=int, default=20)
    suite.add_argument("--repeats", type=int, default=3)
    suite.add_argument(
        "--skip-cifar",
        action="store_true",
        help="omit CIFAR-10 / Sifaton runs (faster)",
    )
    suite.add_argument("--skip-compare", action="store_true")
    suite.add_argument(
        "--quick",
        action="store_true",
        help="smoke test: 3 rounds, 1 repeat (do not use for paper numbers)",
    )
    suite.set_defaults(func=cmd_paper_suite)

    sub.add_parser("presets", help="list scenarios").set_defaults(func=cmd_presets)
    sub.add_parser("schema", help="dump config JSON schema").set_defaults(func=cmd_schema)
    sub.add_parser("defaults", help="dump default config").set_defaults(func=cmd_defaults)

    exp = sub.add_parser("explain", help="re-print round explanations from events.json")
    exp.add_argument("--events", required=True, help="path to events.json")
    exp.add_argument("--round", type=int, default=None)
    exp.set_defaults(func=cmd_explain)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

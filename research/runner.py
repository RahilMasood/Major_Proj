"""
fedsec/runner.py
----------------
Executes a RunConfig and yields events as it goes.

The runner is a generator, not a function that returns at the end, so the API
can stream per-round results to the frontend while a run is still going and a
long experiment never looks frozen.

Seeding contract:
  config.seed = None -> a fresh random seed is drawn per repeat and REPORTED,
                        so an interesting run can be replayed exactly by
                        sending that seed back.
  config.seed = k    -> repeat i uses seed k + i.
"""

from __future__ import annotations

import secrets
import threading
import time
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch

from . import data as data_mod
from . import datasets as datasets_mod
from .aggregation import aggregate, apply_update, select_trusted
from .attacks import assign_roles, share_sybil_update, sybil_groups
from .client import Client
from .config import RunConfig
from .detection import run_detection
from .features import (
    compute_non_iid_scores,
    extract_features,
    js_divergence,
    pairwise_cosine,
)
from .metrics import (
    aggregate_repeats,
    backdoor_success_rate,
    detection_metrics,
    evaluate,
)
from .model import build_model, output_bias_key


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _seed_everything(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _last_layer_keys(model) -> List[str]:
    return [k for k in model.state_dict() if k.startswith("fc2.")]


def _pooled(rounds: List[Dict], metric: str) -> float:
    """Precision/recall/F1 computed from summed counts across all rounds."""
    tp = sum(r["true_positives"] for r in rounds)
    fp = sum(r["false_positives"] for r in rounds)
    fn = sum(r["false_negatives"] for r in rounds)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0

    if metric == "precision":
        return precision
    if metric == "recall":
        return recall
    return (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )


def run_single(
    config: RunConfig, seed: int, cancel: Optional[threading.Event] = None
) -> Iterator[Dict]:
    """One seed. Yields event dicts."""
    started = time.time()
    _seed_everything(seed)

    rng = np.random.default_rng(seed)
    torch_gen = torch.Generator().manual_seed(seed)
    device = resolve_device(config.device)

    yield {"type": "seed_started", "seed": seed, "device": device}

    # --- data -------------------------------------------------------
    train_set, test_set, spec = datasets_mod.load(config.data)
    num_classes = spec.num_classes

    client_indices, true_dists, global_dist = data_mod.partition(
        train_set, config.federation.num_clients, config.data, rng, num_classes
    )
    loaders = data_mod.make_loaders(
        train_set, client_indices, config.data,
        config.federation.batch_size, torch_gen,
    )
    test_loader = data_mod.make_test_loader(test_set, config.data, rng)

    # True heterogeneity per client. Used for reporting, and to honour
    # attacks.attacker_heterogeneity. It is NOT given to the detector unless
    # detection.non_iid.source is explicitly set to "oracle".
    true_severity = np.array([
        js_divergence(true_dists[cid], global_dist)
        for cid in range(config.federation.num_clients)
    ])

    # --- roles ------------------------------------------------------
    # Placed after the split so attacker identities can be drawn from a chosen
    # end of the heterogeneity range.
    roles = assign_roles(
        config.federation.num_clients, config.attacks, rng, true_severity
    )
    groups = sybil_groups(roles)
    true_malicious = {r.client_id for r in roles if r.is_malicious}
    declared = {
        r.client_id: r.fake_non_iid for r in roles if r.fake_non_iid is not None
    }

    clients = [
        Client(roles[cid], loaders[cid], device, num_classes)
        for cid in range(config.federation.num_clients)
    ]

    from .dataset_info import get_dataset_info

    ds_info = get_dataset_info(spec.name)
    yield {
        "type": "setup",
        "seed": seed,
        "federation": {
            "num_clients": config.federation.num_clients,
            "num_rounds": config.federation.num_rounds,
            "client_fraction": config.federation.client_fraction,
            "participants_per_round": max(
                1,
                int(
                    round(
                        config.federation.num_clients
                        * config.federation.client_fraction
                    )
                ),
            ),
            "local_epochs": config.federation.local_epochs,
            "batch_size": config.federation.batch_size,
            "lr": config.federation.lr,
        },
        "dataset": {
            "name": spec.name,
            "display_name": ds_info.get("display_name", spec.name),
            "description": ds_info.get("description", ""),
            "channels": spec.channels,
            "image_size": spec.image_size,
            "num_classes": spec.num_classes,
            "train_samples": int(sum(len(i) for i in client_indices)),
            "difficulty": ds_info.get("difficulty"),
            "accuracy_notes": ds_info.get("accuracy_notes", ""),
            "split": config.data.split,
            "dirichlet_alpha_min": config.data.dirichlet_alpha_min,
            "dirichlet_alpha_max": config.data.dirichlet_alpha_max,
            "size_skew": config.data.size_skew,
            "train_fraction": config.data.train_fraction,
        },
        "threshold_policy": {
            "mode": config.detection.threshold_mode,
            "configured_malicious": config.detection.malicious_threshold,
            "configured_suspicious": config.detection.suspicious_threshold,
            "adaptive_score_z": config.detection.adaptive_score_z,
            "malicious_floor": config.detection.malicious_threshold_floor,
            "malicious_cap": config.detection.malicious_threshold_cap,
            "malicious_reason": config.detection.malicious_threshold_reason,
            "suspicious_reason": config.detection.suspicious_threshold_reason,
            "sybil_similarity_mode": config.detection.sybil.similarity_mode,
            "sybil_adaptive_z": config.detection.sybil.adaptive_z,
            "sybil_similarity_reason": config.detection.sybil.similarity_threshold_reason,
        },
        "clients": [
            {
                "client_id": cid,
                "role": roles[cid].label(),
                "is_malicious": roles[cid].is_malicious,
                "sybil_group": roles[cid].sybil_group,
                "num_samples": int(len(client_indices[cid])),
                "true_non_iid_severity": round(true_severity[cid], 4),
                "label_distribution": [round(float(v), 4) for v in true_dists[cid]],
                "active_rounds": [
                    roles[cid].start_round,
                    roles[cid].end_round or config.federation.num_rounds,
                ],
            }
            for cid in range(config.federation.num_clients)
        ],
        "true_malicious": sorted(int(c) for c in true_malicious),
        "num_attackers": len(true_malicious),
        "num_honest_clients": config.federation.num_clients - len(true_malicious),
        "sybil_groups": {str(k): [int(c) for c in v] for k, v in groups.items()},
        "global_label_distribution": [round(float(v), 4) for v in global_dist],
        "non_iid_spread": {
            "min": round(float(np.min(true_severity)), 4),
            "max": round(float(np.max(true_severity)), 4),
            "mean": round(float(np.mean(true_severity)), 4),
            "std": round(float(np.std(true_severity)), 4),
        },
    }

    # --- federated rounds -------------------------------------------
    model = build_model(config.model, spec).to(device)
    bias_key = output_bias_key(model)
    last_keys = _last_layer_keys(model)

    history: List[Dict] = []

    # Keyed by client id, never by position. Participants are re-sampled every
    # round when client_fraction < 1, so a positional array would carry one
    # client's score onto whoever happens to occupy that slot next round.
    score_memory: Dict[int, float] = {}
    num_participants = max(
        1, int(round(config.federation.num_clients * config.federation.client_fraction))
    )

    backdoor_spec = next(
        (s for s in config.attacks.specs
         if s.type == "backdoor"
         or (s.type == "sybil" and s.params.get("payload") == "backdoor")),
        None,
    )

    for round_num in range(1, config.federation.num_rounds + 1):
        if cancel is not None and cancel.is_set():
            yield {"type": "cancelled", "seed": seed, "round": round_num}
            return

        participants = sorted(
            rng.choice(
                config.federation.num_clients,
                size=num_participants,
                replace=False,
            ).tolist()
        ) if num_participants < config.federation.num_clients else list(
            range(config.federation.num_clients)
        )

        updates = {
            cid: clients[cid].local_train(model, config.federation, round_num, rng)
            for cid in participants
        }

        # Sybil groups share the leader's poisoned update.
        for group_id, members in groups.items():
            present = [c for c in members if c in participants]
            if len(present) >= 2 and roles[present[0]].active(round_num):
                jitter = float(roles[present[0]].params.get("_sybil_jitter", 0.0))
                as_list = [updates[c] for c in present]
                share_sybil_update(as_list, list(range(len(present))), jitter, rng)
                for i, cid in enumerate(present):
                    updates[cid] = as_list[i]

        ordered_updates = [updates[cid] for cid in participants]

        # --- detection ---------------------------------------------
        feature_values = extract_features(ordered_updates, config.detection, last_keys)
        similarity = pairwise_cosine(ordered_updates, config.detection)
        non_iid = compute_non_iid_scores(
            config.detection.non_iid,
            len(participants),
            ordered_updates,
            bias_key,
            true_dists[participants],
            global_dist,
            {participants.index(c): v for c, v in declared.items() if c in participants},
            num_classes,
        )

        # Gather each participant's own last score, NaN where it has none.
        previous_scores = np.array(
            [score_memory.get(cid, np.nan) for cid in participants],
            dtype=np.float64,
        )

        result = run_detection(
            feature_values, non_iid, similarity, config.detection,
            seed=seed, previous_scores=previous_scores,
        )

        for index, cid in enumerate(participants):
            score_memory[cid] = float(result["final_scores"][index])

        flagged_global = {participants[i] for i in result["flagged"]}
        d_metrics = detection_metrics(true_malicious, flagged_global, participants)

        trusted_local = select_trusted(
            result["classifications"], result["final_scores"],
            participants, config.aggregation,
        )

        aggregated = aggregate(
            updates, trusted_local, config.aggregation,
            {cid: clients[cid].num_samples for cid in participants},
        )
        apply_update(model, aggregated, config.aggregation.server_lr)

        # --- evaluation --------------------------------------------
        eval_result = evaluate(model, test_loader, device, num_classes)

        asr = None
        if backdoor_spec is not None:
            params = (
                backdoor_spec.params.get("payload_params", {})
                if backdoor_spec.type == "sybil"
                else backdoor_spec.params
            )
            asr = backdoor_success_rate(
                model, test_loader, device,
                int(params.get("target_label", 0)),
                int(params.get("trigger_size", 4)),
            )

        round_event = {
            "type": "round",
            "seed": seed,
            "round": round_num,
            "participants": participants,
            "flagged": sorted(flagged_global),
            "trusted_count": len(trusted_local),
            "detection": d_metrics,
            "global": {
                "accuracy": eval_result["accuracy"],
                "loss": eval_result["loss"],
                "macro_f1": eval_result["macro_f1"],
            },
            "backdoor_success_rate": asr,
            "sybil_groups_found": [[int(participants[i]) for i in g] for g in result["groups"]],
            "elapsed": round(time.time() - started, 2),
        }

        if config.output.include_client_detail:
            adjusted = result.get("adjusted_scores", {})
            round_event["clients"] = [
                {
                    "client_id": cid,
                    "classification": result["classifications"][i],
                    "score": round(float(result["final_scores"][i]), 4),
                    "base_score": round(float(result["base_scores"][i]), 4),
                    "non_iid_used": round(float(result["non_iid_scores"][i]), 4),
                    "non_iid": round(float(result["non_iid_scores"][i]), 4),
                    "true_non_iid": round(float(true_severity[cid]), 4),
                    "tolerance": round(float(result.get("tolerance", np.zeros(1))[i]), 4),
                    "coordination": round(float(result["coordination"][i]), 4),
                    "is_malicious": roles[cid].is_malicious,
                    "attacking_now": roles[cid].active(round_num),
                    "role": roles[cid].label(),
                    "features": {
                        k: round(float(v[i]), 6)
                        for k, v in feature_values.items()
                    },
                    "signals": {
                        k: round(float(v[i]), 4)
                        for k, v in result["signal_scores"].items()
                    },
                    "adjusted_signals": {
                        k: round(float(v[i]), 4)
                        for k, v in adjusted.items()
                    },
                    "kmeans_cluster": int(result["kmeans_labels"][i]),
                }
                for i, cid in enumerate(participants)
            ]
            round_event["confusion"] = eval_result["confusion"]
            # Feature matrix for the paper (clients x named features).
            round_event["feature_matrix"] = {
                "client_ids": participants,
                "columns": sorted(feature_values.keys()),
                "rows": [
                    [round(float(feature_values[col][i]), 6)
                     for col in sorted(feature_values.keys())]
                    for i in range(len(participants))
                ],
            }
            round_event["signal_matrix"] = {
                "client_ids": participants,
                "columns": sorted(result["signal_scores"].keys()),
                "rows": [
                    [round(float(result["signal_scores"][col][i]), 4)
                     for col in sorted(result["signal_scores"].keys())]
                    for i in range(len(participants))
                ],
            }
            # Needed to draw the Sybil coordination heatmap after the fact.
            round_event["similarity"] = [
                [round(float(v), 4) for v in row] for row in similarity
            ]
            round_event["non_iid_source"] = config.detection.non_iid.source
            round_event["thresholds"] = result.get(
                "thresholds",
                {
                    "mode": config.detection.threshold_mode,
                    "malicious": config.detection.malicious_threshold,
                    "suspicious": config.detection.suspicious_threshold,
                    "non_iid_benign": config.detection.non_iid.benign_label_threshold,
                    "sybil_similarity": config.detection.sybil.similarity_threshold,
                    "malicious_reason": config.detection.malicious_threshold_reason,
                },
            )

        history.append(round_event)
        yield round_event

    # --- summary ----------------------------------------------------
    final_eval = evaluate(model, test_loader, device, num_classes)
    det = [h["detection"] for h in history]

    summary = {
        "seed": seed,
        "final_accuracy": final_eval["accuracy"],
        "final_loss": final_eval["loss"],
        "final_macro_f1": final_eval["macro_f1"],
        "best_accuracy": max(h["global"]["accuracy"] for h in history),
        "mean_detection_precision": float(np.mean([d["precision"] for d in det])),
        "mean_detection_recall": float(np.mean([d["recall"] for d in det])),
        "mean_detection_f1": float(np.mean([d["f1"] for d in det])),
        # Pooled over every client-decision in the run rather than averaged
        # per round. Per-round precision is undefined in a round where nothing
        # was flagged; scoring those rounds as 0 drags the mean down and makes
        # a conservative detector look far worse than it is. Report the pooled
        # figures when comparing configurations.
        "pooled_precision": _pooled(det, "precision"),
        "pooled_recall": _pooled(det, "recall"),
        "pooled_f1": _pooled(det, "f1"),
        "mean_false_positive_rate": float(
            np.mean([d["false_positive_rate"] for d in det])
        ),
        "total_false_positives": int(sum(d["false_positives"] for d in det)),
        "total_false_negatives": int(sum(d["false_negatives"] for d in det)),
        "non_iid_clients_removed": int(
            sum(
                1
                for h in history
                for c in h.get("clients", [])
                if not c["is_malicious"] and c["classification"] in ("malicious", "sybil")
            )
        ),
        "final_backdoor_success_rate": history[-1]["backdoor_success_rate"],
        "duration_seconds": round(time.time() - started, 2),
    }

    yield {"type": "seed_completed", "seed": seed, "summary": summary,
           "confusion": final_eval["confusion"]}


def run_experiment(
    config: RunConfig, cancel: Optional[threading.Event] = None
) -> Iterator[Dict]:
    """Full experiment: `repeats` seeds, then the aggregate."""
    base_seed = config.seed
    seeds = [
        (base_seed + i) if base_seed is not None else secrets.randbelow(2 ** 31)
        for i in range(config.repeats)
    ]

    yield {
        "type": "run_started",
        "seeds": seeds,
        "config": config.model_dump(mode="json"),
    }

    summaries: List[Dict] = []
    for index, seed in enumerate(seeds):
        for event in run_single(config, seed, cancel):
            event["repeat"] = index
            if event["type"] == "seed_completed":
                summaries.append(event["summary"])
            if event["type"] == "cancelled":
                yield event
                return
            yield event

    yield {
        "type": "run_completed",
        "seeds": seeds,
        "per_seed": summaries,
        "aggregate": aggregate_repeats(summaries),
    }

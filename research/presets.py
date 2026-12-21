"""
fedsec/presets.py
-----------------
Named scenarios the frontend can load as a starting point. Each one is a
partial RunConfig; anything omitted falls back to the schema default.

These are starting points for experiments, not "the right settings".
"""

PRESETS = {
    "quick_smoke": {
        "name": "Quick smoke test",
        "description": "Tiny and fast. Use it to check the wiring, not to draw conclusions.",
        "config": {
            "federation": {"num_clients": 10, "num_rounds": 3, "batch_size": 64},
            "data": {"split": "dirichlet", "train_fraction": 0.1, "test_fraction": 0.2},
            "attacks": {"specs": [{"type": "grad_scale", "count": 1, "params": {"factor": 10}}]},
        },
    },
    "loud_scaler": {
        "name": "Loud gradient scaler",
        "description": "The easy case: one client multiplies its update by 10. Any detector should catch this.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{"type": "grad_scale", "count": 2, "params": {"factor": 10}}]},
        },
    },
    "stealthy_label_flip": {
        "name": "Stealthy targeted label flip",
        "description": "Only class 1 becomes class 7, and only in half the batches. The update stays close to an honest gradient.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 15},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{
                "type": "label_flip", "count": 3,
                "params": {"mode": "targeted", "source": 1, "target": 7, "fraction": 0.5},
            }]},
        },
    },
    "hidden_sybil": {
        "name": "Sybil group hiding near consensus",
        "description": "Four fake identities share one poisoned update. Individually each looks average, so only coordination evidence can convict them.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{
                "type": "sybil",
                "params": {"size": 4, "payload": "label_flip",
                           "payload_params": {"mode": "reverse"}, "jitter": 0.0},
            }]},
            "detection": {"sybil": {"mode": "similarity_only", "boost": 0.8}},
        },
    },
    "evasive_sybil": {
        "name": "Evasive Sybil with jitter",
        "description": "Same group, but each identity adds noise so the updates are similar rather than identical. Sweep sybil.similarity_threshold against this.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{
                "type": "sybil",
                "params": {"size": 4, "payload": "grad_scale",
                           "payload_params": {"factor": 3.0}, "jitter": 0.35},
            }]},
        },
    },
    "backdoor": {
        "name": "Backdoor trigger",
        "description": "Clean accuracy stays high while the model learns a hidden trigger. Watch backdoor_success_rate, not accuracy.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 15},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{
                "type": "backdoor", "count": 2,
                "params": {"target_label": 0, "trigger_size": 4,
                           "poison_fraction": 0.5, "scale": 2.0},
            }]},
        },
    },
    "no_attack_false_positives": {
        "name": "Control: no attackers at all",
        "description": "The most important control. Every client is honest, so every flag is a false positive. A relative scorer still accuses somebody here; an absolute one should flag nobody.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet", "dirichlet_alpha_min": 0.05, "dirichlet_alpha_max": 5.0},
            "attacks": {"specs": []},
        },
    },
    "extreme_heterogeneity": {
        "name": "Extreme heterogeneity, no attackers",
        "description": "Severely skewed honest clients. Tests the core research claim: does unusual-but-honest get punished?",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet", "dirichlet_alpha_min": 0.01,
                     "dirichlet_alpha_max": 0.1, "size_skew": 0.8},
            "attacks": {"specs": []},
        },
    },
    "masking_attack": {
        "name": "Loud attacker masking a quiet one",
        "description": "A x20 scaler runs alongside a stealthy label flipper. Under minmax normalization the loud one compresses everyone else toward zero and hides the quiet one; under robust_absolute it should not.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [
                {"type": "grad_scale", "count": 1, "params": {"factor": 20}},
                {"type": "label_flip", "count": 2,
                 "params": {"mode": "targeted", "source": 3, "target": 8, "fraction": 0.6}},
            ]},
        },
    },
    "lying_attacker": {
        "name": "Attacker lying about heterogeneity",
        "description": "Attackers claim maximum non-IID severity to earn tolerance. Run it with non_iid.source = self_reported, then again with estimated.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{
                "type": "grad_scale", "count": 3,
                "params": {"factor": 6.0}, "fake_non_iid": 1.0,
            }]},
            "detection": {"non_iid": {"source": "self_reported"}},
        },
    },
    "free_riders": {
        "name": "Free riders",
        "description": "Clients that submit almost nothing while collecting the global model. Caught by the same two-sided magnitude signal as a scaler.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{"type": "free_rider", "count": 3,
                                   "params": {"noise_scale": 1e-4}}]},
        },
    },
    "late_attack": {
        "name": "Attack that starts late",
        "description": "Clients behave honestly for five rounds, then turn. Tests whether detection.memory helps or hurts.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 12},
            "data": {"split": "dirichlet"},
            "attacks": {"specs": [{"type": "sign_flip", "count": 3,
                                   "start_round": 6, "params": {"factor": 1.0}}]},
        },
    },
    "legacy_baseline": {
        "name": "Legacy baseline (old behaviour)",
        "description": "Reproduces the previous implementation: shard split, minmax scoring, descriptive-only K-Means, oracle heterogeneity. Use it as the comparison arm.",
        "config": {
            "federation": {"num_clients": 20, "num_rounds": 10},
            "data": {"split": "shard", "shards_per_client": 2},
            "attacks": {"specs": [
                {"type": "label_flip", "count": 1, "params": {"mode": "reverse"}},
                {"type": "grad_scale", "count": 1, "params": {"factor": 10}},
            ]},
            "detection": {
                "normalization": "minmax",
                "non_iid": {"source": "oracle", "tolerance_factor": 0.45},
                "kmeans": {"use_in_score": False},
                "sybil": {"mode": "similarity_and_anomaly", "boost": 0.18,
                          "similarity_threshold": 0.98},
            },
        },
    },
}

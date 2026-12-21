"""
fedsec/config.py
----------------
THE single source of truth for every tunable value in the system.

Design rule enforced by this module:
    No algorithm module may contain a magic number. Every threshold, weight,
    factor, count and flag is declared here with a default, validated here,
    and passed into the algorithms as a config object.

The frontend sends one JSON document matching `RunConfig`. Anything the
frontend omits falls back to the default declared here, so a run can be
described by a single field ("num_clients": 50) or by the full document.
"""

from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Federation
# ---------------------------------------------------------------------------

class FederationConfig(BaseModel):
    num_clients: int = Field(20, ge=4, le=100_000)
    num_rounds: int = Field(10, ge=1, le=500)
    local_epochs: int = Field(1, ge=1, le=20)
    batch_size: int = Field(32, ge=1, le=1024)
    lr: float = Field(0.01, gt=0, le=10.0)
    momentum: float = Field(0.9, ge=0.0, lt=1.0)
    weight_decay: float = Field(0.0, ge=0.0, le=1.0)

    # Fraction of clients sampled per round (classic FedAvg C parameter).
    # 1.0 reproduces the old "everyone participates every round" behaviour.
    client_fraction: float = Field(1.0, gt=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Data / heterogeneity
# ---------------------------------------------------------------------------

class DataConfig(BaseModel):
    # Any name in fedsec.datasets.REGISTRY (mnist, fashion_mnist, kmnist,
    # cifar10, cifar100, ...), or "npz" / "image_folder" to supply your own.
    # Image shape and class count are read from the data, not assumed.
    dataset: str = "mnist"
    data_dir: str = "./data"

    # Required for dataset = "npz" (a .npz holding x_train/y_train/x_test/
    # y_test) or "image_folder" (a directory with train/ and test/ subdirs).
    custom_path: Optional[str] = None

    # Override the class count. Normally inferred from the data.
    num_classes: Optional[int] = Field(None, ge=2, le=1000)

    # Per-channel normalisation. Computed from the training split when null.
    mean: Optional[List[float]] = None
    std: Optional[List[float]] = None

    # iid       - every client sees the global distribution
    # shard     - classic label-sorted shards (the original behaviour)
    # dirichlet - per-client Dirichlet class distribution
    split: Literal["iid", "shard", "dirichlet"] = "dirichlet"

    shards_per_client: int = Field(2, ge=1, le=20)

    # Lower alpha = more label skew. When alpha_max is set, every client draws
    # its OWN alpha log-uniformly from [alpha_min, alpha_max], which is what
    # makes non-IID severity genuinely vary between clients instead of being
    # an almost-constant value for everyone.
    dirichlet_alpha: float = Field(0.5, gt=0.0, le=1000.0)
    dirichlet_alpha_min: Optional[float] = Field(0.05, gt=0.0, le=1000.0)
    dirichlet_alpha_max: Optional[float] = Field(5.0, gt=0.0, le=1000.0)

    # Unequal dataset sizes are a second, independent axis of non-IID-ness.
    # 0.0 = every client gets the same number of samples.
    size_skew: float = Field(0.0, ge=0.0, le=2.0)
    min_samples_per_client: int = Field(32, ge=1)

    # Subsample the training set to make sweeps fast.
    train_fraction: float = Field(1.0, gt=0.0, le=1.0)
    test_fraction: float = Field(1.0, gt=0.0, le=1.0)
    test_batch_size: int = Field(512, ge=1)

    @model_validator(mode="after")
    def _check_alpha_range(self):
        lo, hi = self.dirichlet_alpha_min, self.dirichlet_alpha_max
        if lo is not None and hi is not None and lo > hi:
            raise ValueError("dirichlet_alpha_min must be <= dirichlet_alpha_max")
        return self


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

class ModelConfig(BaseModel):
    architecture: Literal["cnn", "mlp", "logreg"] = "cnn"
    hidden: int = Field(128, ge=8, le=4096)
    conv_channels: List[int] = Field(default_factory=lambda: [16, 32])
    dropout: float = Field(0.25, ge=0.0, lt=1.0)


# ---------------------------------------------------------------------------
# Attacks
# ---------------------------------------------------------------------------

class AttackSpec(BaseModel):
    """
    One attack group. `count` clients (or the explicit `clients` list) carry
    out this attack with these parameters.

    `params` keys per type:
      label_flip     : mode ("reverse"|"targeted"|"random"), source, target, fraction
      grad_scale     : factor
      sign_flip      : factor
      gaussian_noise : sigma (relative to the update's own norm)
      backdoor       : target_label, trigger_size, poison_fraction, scale
      sybil          : size, payload, payload_params, jitter
      free_rider     : noise_scale
    """
    type: Literal[
        "label_flip",
        "grad_scale",
        "sign_flip",
        "gaussian_noise",
        "backdoor",
        "sybil",
        "free_rider",
    ]
    count: int = Field(1, ge=0, le=100_000)
    clients: Optional[List[int]] = None
    params: Dict[str, object] = Field(default_factory=dict)

    # Attacks can switch on and off mid-experiment, which is how you test
    # whether a detector recovers or keeps punishing a reformed client.
    start_round: int = Field(1, ge=1)
    end_round: Optional[int] = Field(None, ge=1)

    # What this group reports as its own label distribution when the detector
    # is running with non_iid.source = "self_reported". Lets you test whether
    # an attacker can hide by claiming extreme heterogeneity.
    fake_non_iid: Optional[float] = Field(None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_window(self):
        if self.end_round is not None and self.end_round < self.start_round:
            raise ValueError("end_round must be >= start_round")
        return self


class AttackConfig(BaseModel):
    specs: List[AttackSpec] = Field(default_factory=list)

    # How attacker identities are chosen when `clients` is not given.
    assignment: Literal["random", "first", "last", "spread"] = "random"

    # Which clients attackers are placed on, relative to how heterogeneous
    # those clients' data is. This is a BIAS CONTROL: if attackers always land
    # on near-IID clients they are trivially easy to spot, and if they always
    # land on the most skewed clients the task is unfairly hard. Neither is a
    # fair test on its own.
    #   any  - independent of heterogeneity (default, unbiased)
    #   high - attackers occupy the MOST skewed clients (hardest case: their
    #          data genuinely gives them cover)
    #   low  - attackers occupy the LEAST skewed clients (easiest case)
    #   mixed- half high, half low
    attacker_heterogeneity: Literal["any", "high", "low", "mixed"] = "any"


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

class NonIIDConfig(BaseModel):
    """
    Where the detector's knowledge of client heterogeneity comes from.

      oracle        - server reads true local label distributions.
                      Unrealistic (the server cannot see client labels) but
                      it is the upper bound and reproduces the old behaviour.
      self_reported - clients declare their distribution and attackers may lie.
      estimated     - server infers skew from the output-layer bias update,
                      using no private data at all.
      none          - no heterogeneity awareness (ablation).
    """
    source: Literal["oracle", "self_reported", "estimated", "none"] = "estimated"

    # Tolerance granted to a heterogeneous client, as a fraction of its
    # severity. 0.0 disables the non-IID adjustment entirely.
    tolerance_factor: float = Field(0.45, ge=0.0, le=1.0)

    # Which anomaly signals heterogeneity is allowed to excuse. Direction-based
    # evidence (cosine) is usually NOT excused because skew changes magnitude
    # more than it changes sign agreement.
    tolerance_applies_to: List[str] = Field(
        default_factory=lambda: ["distance", "magnitude"]
    )

    # A client above this severity is reported as `non_iid_benign` rather than
    # plain `benign`. Purely a reporting label; it filters nothing.
    benign_label_threshold: float = Field(0.20, ge=0.0, le=1.0)

    # Cap on how much tolerance any single client can receive, which stops an
    # attacker from claiming severity 1.0 and becoming undetectable.
    max_tolerance: float = Field(0.45, ge=0.0, le=1.0)


class KMeansConfig(BaseModel):
    enabled: bool = True
    n_clusters: int = Field(2, ge=2, le=10)
    n_init: int = Field(20, ge=1, le=100)

    # False = descriptive only (plots), contributes nothing to the score.
    # True  = the minority cluster contributes a weighted anomaly signal.
    use_in_score: bool = False


class IsolationForestConfig(BaseModel):
    enabled: bool = True
    contamination: float = Field(0.15, gt=0.0, le=0.49)
    n_estimators: int = Field(300, ge=10, le=2000)
    max_samples: Literal["auto"] | int = "auto"

    # Width of the anomaly band above 0.5 used to map Isolation Forest's
    # s(x) score into [0,1] when normalization is absolute. Smaller = the
    # forest saturates to 1.0 sooner.
    anomaly_span: float = Field(0.20, gt=0.0, le=1.0)


class SybilConfig(BaseModel):
    enabled: bool = True
    similarity_threshold: float = Field(0.95, ge=-1.0, le=1.0)
    min_group_size: int = Field(2, ge=2, le=100)

    # similarity_only        - group size and tightness alone. Highest recall
    #                          against a Sybil group that hides near the
    #                          consensus, but it can accuse an honest pair
    #                          that happens to train in the same direction.
    # similarity_and_anomaly - the strict rule: coordination only counts when
    #                          the group is ALSO individually abnormal. Safest
    #                          against false positives, blind to a group that
    #                          successfully mimics the majority.
    # group_evidence         - blend of the two, controlled by
    #                          `tightness_weight`. The group is judged
    #                          together, so one mild member is not exempt.
    mode: Literal["similarity_only", "similarity_and_anomaly", "group_evidence"] = (
        "group_evidence"
    )

    # In group_evidence mode: how much of the evidence comes from pure
    # coordination (1.0) versus the group's mean anomaly (0.0).
    tightness_weight: float = Field(0.6, ge=0.0, le=1.0)

    # How much coordination evidence can ADD to the final score. This is the
    # single most important Sybil knob: a group that hides near the median has
    # a near-zero individual anomaly, so only this term can convict it.
    boost: float = Field(0.80, ge=0.0, le=1.0)

    # Group size at which the size term reaches 1.0. Measured honest pairs can
    # reach cosine 0.98 by chance, but honest TRIPLES that are all mutually
    # parallel are far rarer, so size carries most of the confidence.
    saturation_size: int = Field(3, ge=2, le=100)

    # absolute - `similarity_threshold` is used as given.
    # adaptive - the threshold becomes median + `adaptive_z` robust sigmas of
    #            this round's own pairwise similarities, which matters because
    #            the baseline similarity is ~0.14 under a Dirichlet split but
    #            ~0.71 under an IID split.
    # Default is adaptive: a fixed 0.95 is overly stringent under IID (honest
    # pairs already sit near 0.7–0.9) and under-selective under strong
    # Dirichlet skew. Adaptive tracks the round's own similarity baseline.
    similarity_mode: Literal["absolute", "adaptive"] = "adaptive"
    # 3.0σ on the round's own similarity distribution. Adaptive (not a fixed
    # 0.95 cut): under Dirichlet the baseline cosine is low, under IID it is
    # high, so one absolute number is either too stringent or too weak.
    adaptive_z: float = Field(3.0, gt=0.0, le=20.0)
    similarity_threshold_reason: str = Field(
        default=(
            "Sybil edge threshold is adaptive (median + 3.0 robust σ of "
            "off-diagonal pairwise cosines). A fixed 0.95 is split-dependent "
            "and overly stringent under strong Non-IID (honest updates rarely "
            "reach 0.95) while under-selective under IID. Adaptive 3σ tracks "
            "the round's baseline so copy-groups still link without treating "
            "ordinary honest pairs as a Sybil clique."
        )
    )


class ProjectionConfig(BaseModel):
    """
    Random projection of each update before features are computed.

    Without it, detection holds an n x P matrix of float64 (P = parameter
    count), which is ~5 MB per client for the default CNN and becomes the
    binding constraint well before any interesting client count. Projecting
    each update to `dim` coordinates as it is flattened makes that n x dim
    instead, and Johnson-Lindenstrauss guarantees pairwise distances and
    cosines survive the squeeze.

    auto  - project only when the client count crosses `auto_threshold`
    true  - always project
    false - never project (exact, and fine for small federations)
    """
    mode: Literal["auto", "always", "never"] = "auto"
    dim: int = Field(2048, ge=64, le=16384)
    auto_threshold: int = Field(150, ge=4)

    # Fixed so the projection is identical across rounds, otherwise scores
    # would not be comparable from one round to the next.
    seed: int = 12345


class DetectionConfig(BaseModel):
    enabled: bool = True

    # Reference update that every client is compared against.
    reference: Literal["median", "mean", "trimmed_mean"] = "median"
    trim_ratio: float = Field(0.2, ge=0.0, lt=0.5)

    # Which gradient features are computed and scored. Removing one is a
    # one-line ablation from the frontend.
    features: List[
        Literal["magnitude", "variance", "cosine", "distance", "sign_agreement", "layer_ratio"]
    ] = Field(default_factory=lambda: ["magnitude", "variance", "cosine", "distance"])

    # minmax          - rescale this round's scores to [0,1]. Relative: the
    #                   worst client is always 1.0 even with no attackers, and
    #                   one extreme outlier squashes everyone else toward 0.
    # robust_absolute - map the robust z-score through a saturating curve so a
    #                   threshold has a fixed, round-independent meaning.
    # none            - use the raw robust z-scores.
    normalization: Literal["minmax", "robust_absolute", "none"] = "robust_absolute"

    # z at which robust_absolute saturates to ~1.0.
    z_cap: float = Field(6.0, gt=0.0, le=100.0)

    # Per-signal weights. Any signal not listed gets 0. Weights are normalised
    # to sum to 1 over the signals that are actually active.
    weights: Dict[str, float] = Field(
        default_factory=lambda: {
            "magnitude": 0.22,
            "variance": 0.12,
            "cosine": 0.16,
            "distance": 0.32,
            "sign_agreement": 0.0,
            "layer_ratio": 0.0,
            "isolation_forest": 0.18,
            "kmeans": 0.0,
        }
    )

    # Soft default (was 0.62). 0.55 sits below the old stringent cut so mild
    # but consistent anomalies still surface; see threshold_mode / reasons.
    malicious_threshold: float = Field(0.55, ge=0.0, le=1.0)
    suspicious_threshold: float = Field(0.40, ge=0.0, le=1.0)

    # fixed    - use malicious_threshold / suspicious_threshold as given.
    # adaptive - per-round cut = median(score) + adaptive_score_z * MAD, then
    #            clipped into [malicious_threshold_floor, malicious_threshold_cap].
    #            The configured malicious_threshold is only a documentation
    #            anchor / floor reference, not a hard universal constant.
    threshold_mode: Literal["fixed", "adaptive"] = "adaptive"
    adaptive_score_z: float = Field(2.0, gt=0.0, le=20.0)
    malicious_threshold_floor: float = Field(0.45, ge=0.0, le=1.0)
    malicious_threshold_cap: float = Field(0.70, ge=0.0, le=1.0)

    # Required narrative for the paper / SUMMARY artefacts. If you force a
    # stringent fixed cut, rewrite this string so the report explains why.
    malicious_threshold_reason: str = Field(
        default=(
            "Adaptive score threshold (median + 2.0 robust σ), clipped to "
            "[0.45, 0.70]. Chosen instead of a stringent fixed 0.62 so the "
            "cut tracks each round's score scale across MNIST / Fashion-MNIST "
            "/ KMNIST / CIFAR-10, keeps honest Non-IID clients below the "
            "malicious line, and still removes coordinated Sybil / high-"
            "anomaly attackers. Floor 0.45 avoids flagging everyone in a "
            "quiet round; cap 0.70 prevents the rule from becoming lax when "
            "scores inflate."
        )
    )
    suspicious_threshold_reason: str = Field(
        default=(
            "Suspicious band sits at 75% of the effective malicious cut "
            "(or the configured suspicious_threshold under fixed mode). "
            "These clients are logged but not removed by default, so a "
            "softer watch-list does not harm FedAvg accuracy."
        )
    )

    # Smooth scores across rounds. A one-round anomaly is weak evidence; a
    # client that is abnormal every round is not. 0.0 = no memory (per-round
    # decisions only, the original behaviour).
    memory: float = Field(0.0, ge=0.0, lt=1.0)

    projection: ProjectionConfig = Field(default_factory=ProjectionConfig)
    non_iid: NonIIDConfig = Field(default_factory=NonIIDConfig)
    kmeans: KMeansConfig = Field(default_factory=KMeansConfig)
    isolation_forest: IsolationForestConfig = Field(default_factory=IsolationForestConfig)
    sybil: SybilConfig = Field(default_factory=SybilConfig)

    @model_validator(mode="after")
    def _check_thresholds(self):
        if self.suspicious_threshold > self.malicious_threshold:
            raise ValueError(
                "suspicious_threshold must be <= malicious_threshold"
            )
        if self.malicious_threshold_floor > self.malicious_threshold_cap:
            raise ValueError(
                "malicious_threshold_floor must be <= malicious_threshold_cap"
            )
        return self


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

class AggregationConfig(BaseModel):
    method: Literal["fedavg", "median", "trimmed_mean", "krum"] = "fedavg"
    trim_ratio: float = Field(0.2, ge=0.0, lt=0.5)

    # krum: number of assumed attackers.
    krum_f: int = Field(2, ge=0, le=100)

    server_lr: float = Field(1.0, gt=0.0, le=10.0)

    # Weight each client's update by its local dataset size (true FedAvg) or
    # weight every client equally (the original behaviour).
    weight_by_samples: bool = True

    # Which detector labels get excluded from aggregation. Making this a
    # parameter means "drop suspicious too" is a frontend toggle, not a patch.
    filter_labels: List[
        Literal["malicious", "sybil", "suspicious", "non_iid_benign", "benign"]
    ] = Field(default_factory=lambda: ["malicious", "sybil"])

    # Safety valve: never drop more than this fraction of participants in one
    # round, keeping the lowest-scoring ones if the detector over-fires.
    max_filter_fraction: float = Field(0.5, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

class OutputConfig(BaseModel):
    # Per-client per-round detail in the event stream. Off for huge sweeps.
    include_client_detail: bool = True


# ---------------------------------------------------------------------------
# Top level
# ---------------------------------------------------------------------------

class RunConfig(BaseModel):
    """The complete description of one experiment."""

    name: Optional[str] = None

    # None = fresh randomness every run (data split, attacker placement, model
    # init, batch order). An integer reproduces a run exactly.
    seed: Optional[int] = None

    # Run the same config across this many seeds and report mean +/- std.
    repeats: int = Field(1, ge=1, le=50)

    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"

    federation: FederationConfig = Field(default_factory=FederationConfig)
    data: DataConfig = Field(default_factory=DataConfig)
    model: ModelConfig = Field(default_factory=ModelConfig)
    attacks: AttackConfig = Field(default_factory=AttackConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    aggregation: AggregationConfig = Field(default_factory=AggregationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)

    @model_validator(mode="after")
    def _check_attacker_count(self):
        total = 0
        for spec in self.attacks.specs:
            if spec.clients is not None:
                total += len(spec.clients)
            elif spec.type == "sybil":
                total += int(spec.params.get("size", spec.count) or 0)
            else:
                total += spec.count
        if total > self.federation.num_clients:
            raise ValueError(
                f"attacks request {total} clients but the federation only has "
                f"{self.federation.num_clients}"
            )
        return self


def default_config() -> RunConfig:
    return RunConfig()

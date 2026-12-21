"""
fedsec/features.py
------------------
Gradient feature extraction plus heterogeneity estimation.

Gradient features (which ones are active is configurable):
  magnitude      L2 norm of the update
  variance       element-wise variance
  cosine         cosine similarity to a robust reference update
  distance       L2 distance from the robust reference
  sign_agreement fraction of coordinates whose sign matches the reference
  layer_ratio    norm of the last layer / norm of the whole update, which
                 separates "learned something different" from "rescaled"

Heterogeneity is a separate quantity with a configurable SOURCE, because where
the number comes from decides whether the method is deployable:

  oracle        the server reads true local label distributions. No real
                federated server can do this; it is the upper bound.
  self_reported clients declare their own distribution and attackers may lie.
  estimated     the server infers class skew from the output-layer bias update
                alone, using no private data.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .config import DetectionConfig, NonIIDConfig

EPS = 1e-12


def flatten_update(update: Dict[str, torch.Tensor]) -> np.ndarray:
    return np.concatenate(
        [t.detach().cpu().flatten().numpy().astype(np.float64) for t in update.values()]
    )


class _Projector:
    """
    Sparse Johnson-Lindenstrauss projection, applied one client at a time.

    The point is that the full P-dimensional vector never has to exist for
    more than one client at once: flatten a client, project it down, discard
    it. Peak memory becomes O(P + n*dim) instead of O(n*P).

    The projection matrix is built from a fixed seed so the same subspace is
    used in every round, which is what keeps scores comparable across rounds.
    Density follows Achlioptas / Li et al.: 1/sqrt(P) nonzeros per column.
    """

    def __init__(self, n_features: int, dim: int, seed: int):
        self.n_features = n_features
        self.dim = min(dim, n_features)

        rng = np.random.default_rng(seed)
        density = max(1.0 / np.sqrt(n_features), 1.0 / n_features)
        nnz_per_row = max(1, int(round(density * n_features)))

        # For each output coordinate, a handful of input coordinates with
        # random signs. Stored as indices + signs, never as a dense matrix.
        self.indices = rng.integers(0, n_features, size=(self.dim, nnz_per_row))
        self.signs = rng.choice(
            np.array([-1.0, 1.0]), size=(self.dim, nnz_per_row)
        )
        self.scale = np.sqrt(1.0 / (density * self.dim))

    def transform(self, vector: np.ndarray) -> np.ndarray:
        return self.scale * np.einsum(
            "ij,ij->i", vector[self.indices], self.signs
        )


_PROJECTOR_CACHE: Dict[Tuple[int, int, int], "_Projector"] = {}


def get_projector(n_features: int, dim: int, seed: int) -> "_Projector":
    key = (n_features, dim, seed)
    if key not in _PROJECTOR_CACHE:
        _PROJECTOR_CACHE[key] = _Projector(n_features, dim, seed)
    return _PROJECTOR_CACHE[key]


def build_matrix(
    updates: List[Dict[str, torch.Tensor]], cfg: "DetectionConfig"
) -> Tuple[np.ndarray, bool]:
    """
    Stack every client's update into one matrix, projecting down first when
    the federation is large enough to make the exact matrix impractical.

    Returns (matrix, projected).
    """
    n = len(updates)
    n_features = sum(t.numel() for t in updates[0].values())

    projection = cfg.projection
    use = (
        projection.mode == "always"
        or (projection.mode == "auto" and n >= projection.auto_threshold)
    )
    if not use or projection.dim >= n_features:
        return np.stack([flatten_update(u) for u in updates]), False

    projector = get_projector(n_features, projection.dim, projection.seed)
    matrix = np.empty((n, projector.dim), dtype=np.float64)
    for i, update in enumerate(updates):
        matrix[i] = projector.transform(flatten_update(update))
    return matrix, True


def js_divergence(p: Sequence[float], q: Sequence[float]) -> float:
    """Jensen-Shannon divergence in bits, so the result lies in [0, 1]."""
    p = np.asarray(p, dtype=np.float64) + EPS
    q = np.asarray(q, dtype=np.float64) + EPS
    p = p / p.sum()
    q = q / q.sum()
    m = 0.5 * (p + q)
    kl_pm = np.sum(p * np.log2(p / m))
    kl_qm = np.sum(q * np.log2(q / m))
    return float(np.clip(0.5 * (kl_pm + kl_qm), 0.0, 1.0))


def robust_reference(matrix: np.ndarray, cfg: DetectionConfig) -> np.ndarray:
    """
    Reference update that each client is compared against. A median (or trimmed
    mean) cannot be dragged by a minority of attackers the way a plain mean can.
    """
    if cfg.reference == "mean":
        return matrix.mean(axis=0)
    if cfg.reference == "trimmed_mean":
        n = matrix.shape[0]
        k = int(np.floor(n * cfg.trim_ratio))
        if k == 0:
            return matrix.mean(axis=0)
        ordered = np.sort(matrix, axis=0)
        return ordered[k:n - k].mean(axis=0)
    return np.median(matrix, axis=0)


# ---------------------------------------------------------------------------
# Heterogeneity estimation
# ---------------------------------------------------------------------------

def estimate_class_distribution(
    update: Dict[str, torch.Tensor], bias_key: str, num_classes: int
) -> Optional[np.ndarray]:
    """
    Estimate a client's local class distribution from the output-layer bias
    update, without touching any private data.

    Why this works: for cross-entropy, the gradient of the output bias for
    class c is (predicted_prob_c - actual_frequency_c) averaged over the local
    batch. SGD moves the bias in the negative gradient direction, so a class
    the client holds a lot of gets its bias pushed UP and a class it never sees
    gets pushed DOWN. Rescaling the bias update through a softmax therefore
    recovers the shape of the local label distribution.

    This is an approximation - momentum, multiple epochs and the moving
    classifier head all blur it - but it needs nothing the server is not
    already given.
    """
    if bias_key not in update:
        return None

    bias_delta = update[bias_key].detach().cpu().numpy().astype(np.float64)
    if bias_delta.shape[0] != num_classes:
        return None

    spread = np.std(bias_delta)
    if spread < EPS:
        return np.full(num_classes, 1.0 / num_classes)

    logits = bias_delta / spread
    logits = logits - logits.max()
    weights = np.exp(logits)
    return weights / weights.sum()


def compute_non_iid_scores(
    cfg: NonIIDConfig,
    num_clients: int,
    updates: List[Dict[str, torch.Tensor]],
    bias_key: str,
    true_distributions: np.ndarray,
    global_distribution: np.ndarray,
    declared_overrides: Dict[int, float],
    num_classes: int,
) -> np.ndarray:
    """One heterogeneity score per client, in [0, 1]."""
    if cfg.source == "none":
        return np.zeros(num_clients, dtype=np.float64)

    if cfg.source == "oracle":
        return np.array(
            [js_divergence(true_distributions[i], global_distribution)
             for i in range(num_clients)]
        )

    if cfg.source == "self_reported":
        scores = np.array(
            [js_divergence(true_distributions[i], global_distribution)
             for i in range(num_clients)]
        )
        # An attacker reports whatever severity it likes.
        for cid, claimed in declared_overrides.items():
            if 0 <= cid < num_clients:
                scores[cid] = claimed
        return scores

    # estimated
    scores = np.zeros(num_clients, dtype=np.float64)
    for i in range(num_clients):
        est = estimate_class_distribution(updates[i], bias_key, num_classes)
        scores[i] = (
            js_divergence(est, global_distribution) if est is not None else 0.0
        )
    return scores


# ---------------------------------------------------------------------------
# Gradient features
# ---------------------------------------------------------------------------

def extract_features(
    updates: List[Dict[str, torch.Tensor]],
    cfg: DetectionConfig,
    last_layer_keys: Sequence[str],
) -> Dict[str, np.ndarray]:
    """
    Returns one named vector per ACTIVE feature. Naming them (rather than
    returning an anonymous matrix with a column convention) is what lets the
    frontend switch features on and off without any index bookkeeping.
    """
    matrix, projected = build_matrix(updates, cfg)
    reference = robust_reference(matrix, cfg)
    ref_norm = np.linalg.norm(reference) + EPS
    ref_sign = np.sign(reference)

    n = matrix.shape[0]
    out: Dict[str, np.ndarray] = {}

    norms = np.linalg.norm(matrix, axis=1)

    if "magnitude" in cfg.features:
        out["magnitude"] = norms
    if "variance" in cfg.features:
        out["variance"] = np.var(matrix, axis=1)
    if "cosine" in cfg.features:
        out["cosine"] = (matrix @ reference) / ((norms + EPS) * ref_norm)
    if "distance" in cfg.features:
        out["distance"] = np.linalg.norm(matrix - reference, axis=1)
    if "sign_agreement" in cfg.features:
        out["sign_agreement"] = np.mean(np.sign(matrix) == ref_sign, axis=1)
    if "layer_ratio" in cfg.features and not projected:
        # Undefined once the coordinates are mixed by a projection.
        ratios = np.zeros(n)
        for i, u in enumerate(updates):
            last_norm = np.sqrt(
                sum(float((u[k].double() ** 2).sum()) for k in last_layer_keys)
            )
            ratios[i] = last_norm / (norms[i] + EPS)
        out["layer_ratio"] = ratios

    return out


def pairwise_cosine(
    updates: List[Dict[str, torch.Tensor]], cfg: "DetectionConfig" = None
) -> np.ndarray:
    if cfg is None:
        vectors = np.stack([flatten_update(u) for u in updates])
    else:
        vectors, _ = build_matrix(updates, cfg)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True) + EPS
    normalized = vectors / norms
    return np.clip(normalized @ normalized.T, -1.0, 1.0)

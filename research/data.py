"""
fedsec/data.py
--------------
Dataset loading and configurable client partitioning.

Three split strategies, all driven by DataConfig:

  iid       - each client's class distribution matches the global one.
  shard     - label-sorted contiguous shards (the classic McMahan split).
              With 2 shards/client every client holds ~2 classes, so EVERY
              client ends up with almost the same heterogeneity score. That
              uniformity is why a "non-IID aware" detector has nothing to
              discriminate on under this split.
  dirichlet - each client draws its own class distribution from a Dirichlet.
              When alpha_min/alpha_max are set, each client also draws its own
              alpha, producing a genuine spread of heterogeneity across
              clients: some near-IID, some extremely skewed.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
from torch.utils.data import DataLoader, Dataset, Subset

from .config import DataConfig
from .datasets import load as load_dataset  # re-exported for convenience


def _subsample(n: int, fraction: float, rng: np.random.Generator) -> np.ndarray:
    idx = np.arange(n)
    if fraction >= 1.0:
        return idx
    keep = max(1, int(round(n * fraction)))
    return rng.choice(idx, size=keep, replace=False)


def _client_sizes(
    pool_size: int, num_clients: int, cfg: DataConfig, rng: np.random.Generator
) -> np.ndarray:
    """Target sample count per client, optionally lognormally skewed."""
    if cfg.size_skew <= 0.0:
        sizes = np.full(num_clients, pool_size // num_clients, dtype=np.int64)
    else:
        raw = rng.lognormal(mean=0.0, sigma=cfg.size_skew, size=num_clients)
        raw = raw / raw.sum()
        sizes = np.floor(raw * pool_size).astype(np.int64)

    sizes = np.maximum(sizes, cfg.min_samples_per_client)

    # Never promise more samples than the pool holds.
    while sizes.sum() > pool_size:
        biggest = int(np.argmax(sizes))
        if sizes[biggest] <= cfg.min_samples_per_client:
            break
        sizes[biggest] -= 1
    return sizes


def _split_iid(
    labels: np.ndarray, pool: np.ndarray, num_clients: int,
    cfg: DataConfig, rng: np.random.Generator, num_classes: int,
) -> List[np.ndarray]:
    shuffled = rng.permutation(pool)
    sizes = _client_sizes(len(pool), num_clients, cfg, rng)
    out, start = [], 0
    for size in sizes:
        out.append(shuffled[start:start + size])
        start += size
    return out


def _split_shard(
    labels: np.ndarray, pool: np.ndarray, num_clients: int,
    cfg: DataConfig, rng: np.random.Generator, num_classes: int,
) -> List[np.ndarray]:
    sorted_pool = pool[np.argsort(labels[pool], kind="stable")]
    num_shards = num_clients * cfg.shards_per_client
    shards = np.array_split(sorted_pool, num_shards)
    order = rng.permutation(num_shards)

    out, ptr = [], 0
    for _ in range(num_clients):
        picked = []
        for _ in range(cfg.shards_per_client):
            picked.append(shards[order[ptr]])
            ptr += 1
        out.append(np.concatenate(picked))
    return out


def _split_dirichlet(
    labels: np.ndarray, pool: np.ndarray, num_clients: int,
    cfg: DataConfig, rng: np.random.Generator, num_classes: int,
) -> List[np.ndarray]:
    """
    Client-centric Dirichlet split.

    Each client i draws its own alpha_i (log-uniform in the configured range),
    then its own class distribution q_i ~ Dir(alpha_i * 1). Small alpha means a
    near one-hot distribution (severe skew); large alpha means near-uniform
    (near-IID). Drawing alpha per client is what creates a real SPREAD of
    heterogeneity instead of giving every client the same score.
    """
    class_pools = {
        c: list(rng.permutation(pool[labels[pool] == c]))
        for c in range(num_classes)
    }
    remaining = {c: len(v) for c, v in class_pools.items()}

    lo = cfg.dirichlet_alpha_min
    hi = cfg.dirichlet_alpha_max
    if lo is not None and hi is not None and hi > lo:
        alphas = np.exp(rng.uniform(np.log(lo), np.log(hi), size=num_clients))
    else:
        alphas = np.full(num_clients, cfg.dirichlet_alpha, dtype=np.float64)

    sizes = _client_sizes(len(pool), num_clients, cfg, rng)

    out = []
    for i in range(num_clients):
        q = rng.dirichlet(np.full(num_classes, alphas[i]))
        counts = rng.multinomial(int(sizes[i]), q)

        picked = []
        for c in range(num_classes):
            take = min(int(counts[c]), remaining[c])
            if take > 0:
                picked.extend(class_pools[c][remaining[c] - take:remaining[c]])
                remaining[c] -= take

        # If some classes ran dry, top up from whatever is left so the client
        # still reaches its minimum size.
        shortfall = int(sizes[i]) - len(picked)
        if shortfall > 0:
            for c in sorted(range(num_classes), key=lambda k: -remaining[k]):
                if shortfall <= 0:
                    break
                take = min(shortfall, remaining[c])
                if take > 0:
                    picked.extend(class_pools[c][remaining[c] - take:remaining[c]])
                    remaining[c] -= take
                    shortfall -= take

        out.append(np.asarray(picked, dtype=np.int64))
    return out


_SPLITTERS = {
    "iid": _split_iid,
    "shard": _split_shard,
    "dirichlet": _split_dirichlet,
}


def partition(
    train_set: Dataset,
    num_clients: int,
    cfg: DataConfig,
    rng: np.random.Generator,
    num_classes: int,
) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    """
    Returns
    -------
    client_indices            : list of index arrays, one per client
    client_label_distributions: (num_clients, 10) true local class proportions
    global_label_distribution : (10,) class proportions over the pool
    """
    labels = np.asarray(train_set.targets, dtype=np.int64)
    pool = _subsample(len(labels), cfg.train_fraction, rng)

    client_indices = _SPLITTERS[cfg.split](
        labels, pool, num_clients, cfg, rng, num_classes
    )

    # Guarantee every client is trainable.
    for i, idx in enumerate(client_indices):
        if len(idx) < cfg.min_samples_per_client:
            extra = rng.choice(pool, size=cfg.min_samples_per_client - len(idx))
            client_indices[i] = np.concatenate([idx, extra]).astype(np.int64)

    global_counts = np.bincount(labels[pool], minlength=num_classes).astype(np.float64)
    global_dist = global_counts / max(global_counts.sum(), 1.0)

    local_dists = np.zeros((num_clients, num_classes), dtype=np.float64)
    for i, idx in enumerate(client_indices):
        counts = np.bincount(labels[idx], minlength=num_classes).astype(np.float64)
        local_dists[i] = counts / max(counts.sum(), 1.0)

    return client_indices, local_dists, global_dist


def make_loaders(train_set, client_indices, cfg, batch_size: int, generator=None):
    return [
        DataLoader(
            Subset(train_set, idx.tolist()),
            batch_size=batch_size,
            shuffle=True,
            generator=generator,
            drop_last=False,
        )
        for idx in client_indices
    ]


def make_test_loader(test_set, cfg: DataConfig, rng: np.random.Generator):
    if cfg.test_fraction < 1.0:
        idx = _subsample(len(test_set), cfg.test_fraction, rng)
        test_set = Subset(test_set, idx.tolist())
    return DataLoader(test_set, batch_size=cfg.test_batch_size, shuffle=False)

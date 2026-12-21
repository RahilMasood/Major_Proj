"""
fedsec/attacks.py
-----------------
Attack registry.

Two kinds of attack, kept deliberately separate:

  DATA attacks   act during local training (label_flip, backdoor). They
                 produce an update that is a genuine gradient of a corrupted
                 objective, which is what makes them hard to spot.

  UPDATE attacks act on the finished update (grad_scale, sign_flip,
                 gaussian_noise, free_rider). They are cheap and loud.

  sybil          is a GROUP wrapper, not an attack in itself. A Sybil group
                 shares one identity's poisoned update across several fake
                 clients. The payload is configurable: the group leader runs a
                 real attack and the others copy it.

The previous implementation had a bug worth calling out: a `sybil` client was
never given any payload, so the whole group trained honestly and then
submitted copies of an honest update. The group was counted as malicious in
the ground truth while doing nothing malicious, which made detection recall
unmeasurable. Here a Sybil group always carries a real payload.
"""

from __future__ import annotations

import copy
from typing import Dict, List, Optional

import numpy as np
import torch

from .config import AttackConfig, AttackSpec

# Attacks whose effect happens inside the training loop.
DATA_ATTACKS = {"label_flip", "backdoor"}
# Attacks applied to the finished update.
UPDATE_ATTACKS = {"grad_scale", "sign_flip", "gaussian_noise", "free_rider"}


# ---------------------------------------------------------------------------
# Data-level attacks
# ---------------------------------------------------------------------------

def poison_labels(
    labels: torch.Tensor, params: Dict, num_classes: int, rng: np.random.Generator
) -> torch.Tensor:
    """
    mode:
      reverse  - y -> (num_classes - 1 - y). Loud and easy to detect.
      targeted - only `source` becomes `target`. Quiet: most of the update
                 still looks like an honest gradient.
      random   - y -> uniformly random wrong label.
    fraction: proportion of the batch actually flipped (stealth control).
    """
    mode = str(params.get("mode", "reverse"))
    fraction = float(params.get("fraction", 1.0))

    out = labels.clone()
    n = labels.numel()
    if n == 0:
        return out

    if fraction >= 1.0:
        mask = torch.ones(n, dtype=torch.bool, device=labels.device)
    else:
        k = int(round(n * fraction))
        sel = torch.from_numpy(
            rng.choice(n, size=min(k, n), replace=False)
        ).to(labels.device)
        mask = torch.zeros(n, dtype=torch.bool, device=labels.device)
        mask[sel] = True

    if mode == "reverse":
        out[mask] = num_classes - 1 - out[mask]
    elif mode == "targeted":
        source = int(params.get("source", 1))
        target = int(params.get("target", 7))
        hit = mask & (out == source)
        out[hit] = target
    elif mode == "random":
        idx = torch.nonzero(mask, as_tuple=True)[0]
        for i in idx.tolist():
            choices = [c for c in range(num_classes) if c != int(out[i])]
            out[i] = int(rng.choice(choices))
    else:
        raise ValueError(f"unknown label_flip mode: {mode}")

    return out


def apply_backdoor(
    images: torch.Tensor, labels: torch.Tensor, params: Dict, rng: np.random.Generator
):
    """
    Stamp a bright square in the corner and relabel those samples to
    `target_label`. The model keeps its clean accuracy, so global accuracy
    hides the attack entirely - which is exactly why the detector has to look
    at the update rather than at the score.
    """
    target_label = int(params.get("target_label", 0))
    trigger = int(params.get("trigger_size", 4))
    fraction = float(params.get("poison_fraction", 0.5))

    n = images.shape[0]
    if n == 0:
        return images, labels

    k = max(1, int(round(n * fraction)))
    sel = torch.from_numpy(rng.choice(n, size=min(k, n), replace=False)).to(images.device)

    images = images.clone()
    labels = labels.clone()
    images[sel, :, -trigger:, -trigger:] = images.max()
    labels[sel] = target_label
    return images, labels


# ---------------------------------------------------------------------------
# Update-level attacks
# ---------------------------------------------------------------------------

def apply_update_attack(
    update: Dict[str, torch.Tensor],
    attack_type: str,
    params: Dict,
    rng: np.random.Generator,
) -> Dict[str, torch.Tensor]:
    if attack_type == "grad_scale":
        factor = float(params.get("factor", 10.0))
        return {k: v * factor for k, v in update.items()}

    if attack_type == "sign_flip":
        factor = float(params.get("factor", 1.0))
        return {k: -v * factor for k, v in update.items()}

    if attack_type == "gaussian_noise":
        # sigma is relative to the update's own norm, so the attack strength
        # is comparable across models and rounds.
        sigma = float(params.get("sigma", 1.0))
        flat_norm = torch.sqrt(
            sum((v.double() ** 2).sum() for v in update.values())
        ).item()
        total = sum(v.numel() for v in update.values())
        scale = sigma * flat_norm / max(np.sqrt(total), 1e-12)
        out = {}
        for k, v in update.items():
            noise = torch.from_numpy(
                rng.normal(0.0, scale, size=tuple(v.shape))
            ).to(v.dtype)
            out[k] = v + noise
        return out

    if attack_type == "free_rider":
        # Submit near-nothing while still collecting the global model. Tiny
        # noise disguises an exactly-zero update.
        noise_scale = float(params.get("noise_scale", 1e-3))
        out = {}
        for k, v in update.items():
            noise = torch.from_numpy(
                rng.normal(0.0, noise_scale, size=tuple(v.shape))
            ).to(v.dtype)
            out[k] = noise
        return out

    raise ValueError(f"unknown update attack: {attack_type}")


def share_sybil_update(
    updates: List[Dict[str, torch.Tensor]],
    group: List[int],
    jitter: float,
    rng: np.random.Generator,
) -> None:
    """
    Every member of a Sybil group submits the leader's (already poisoned)
    update. `jitter` adds a small relative perturbation so the copies are not
    bit-identical - otherwise a cosine similarity of exactly 1.0 makes the
    group trivially detectable and the experiment proves nothing.
    """
    if len(group) < 2:
        return

    leader = copy.deepcopy(updates[group[0]])
    for cid in group:
        if jitter <= 0.0:
            updates[cid] = copy.deepcopy(leader)
            continue
        noisy = {}
        for k, v in leader.items():
            scale = jitter * v.abs().mean().item()
            noise = torch.from_numpy(
                rng.normal(0.0, max(scale, 1e-12), size=tuple(v.shape))
            ).to(v.dtype)
            noisy[k] = v + noise
        updates[cid] = noisy


# ---------------------------------------------------------------------------
# Assignment
# ---------------------------------------------------------------------------

class ClientRole:
    """What one client does, resolved from the attack specs."""

    def __init__(
        self,
        client_id: int,
        attack_type: Optional[str] = None,
        params: Optional[Dict] = None,
        start_round: int = 1,
        end_round: Optional[int] = None,
        sybil_group: Optional[int] = None,
        fake_non_iid: Optional[float] = None,
    ):
        self.client_id = client_id
        self.attack_type = attack_type
        self.params = params or {}
        self.start_round = start_round
        self.end_round = end_round
        self.sybil_group = sybil_group
        self.fake_non_iid = fake_non_iid

    @property
    def is_malicious(self) -> bool:
        return self.attack_type is not None

    def active(self, round_num: int) -> bool:
        if self.attack_type is None:
            return False
        if round_num < self.start_round:
            return False
        if self.end_round is not None and round_num > self.end_round:
            return False
        return True

    def label(self) -> str:
        if self.attack_type is None:
            return "benign"
        if self.sybil_group is not None:
            return f"sybil[{self.attack_type}]"
        return self.attack_type


def _pick_clients(
    available: List[int],
    count: int,
    strategy: str,
    rng: np.random.Generator,
    ordered: bool = False,
) -> List[int]:
    """
    `ordered` means the pool has already been sorted into priority order by
    heterogeneity, and that ordering must win. Otherwise a "random" assignment
    strategy would shuffle the preference straight back out again.
    """
    count = min(count, len(available))
    if count <= 0:
        return []
    if ordered:
        return [int(c) for c in available[:count]]
    if strategy == "first":
        return [int(c) for c in available[:count]]
    if strategy == "last":
        return [int(c) for c in available[-count:]]
    if strategy == "spread":
        step = max(1, len(available) // count)
        return [int(available[i * step]) for i in range(count)]
    return [int(c) for c in rng.choice(available, size=count, replace=False)]


def _order_by_heterogeneity(
    available: List[int], severity: Optional[np.ndarray], preference: str
) -> List[int]:
    """
    Reorder the candidate pool so `_pick_clients` draws attackers from the
    requested end of the heterogeneity range.

    This exists as a bias control. If attackers always sit on near-IID clients
    the detection task is unrealistically easy, because their skew gives them
    no cover. If they always sit on the most skewed clients it is unfairly
    hard. "any" leaves the pool alone and is the unbiased default.
    """
    if severity is None or preference == "any":
        return available

    ranked = sorted(available, key=lambda cid: severity[cid])  # ascending skew

    if preference == "low":
        return ranked
    if preference == "high":
        return ranked[::-1]
    if preference == "mixed":
        # Interleave the extremes: most skewed, least skewed, next most, ...
        high, low, out = ranked[::-1], ranked, []
        for i in range(len(ranked)):
            out.append(high[i // 2] if i % 2 == 0 else low[i // 2])
        seen, unique = set(), []
        for cid in out:
            if cid not in seen:
                seen.add(cid)
                unique.append(cid)
        return unique
    return available


def assign_roles(
    num_clients: int,
    cfg: AttackConfig,
    rng: np.random.Generator,
    severity: Optional[np.ndarray] = None,
) -> List[ClientRole]:
    """
    Turn the declarative attack specs into one role per client.

    Attacker identities are drawn fresh from the run's RNG, so with no seed the
    attackers land on different clients every run. That is deliberate: a
    detector that only works when the attacker is client 3 is not a detector.

    `severity` is each client's true heterogeneity, used only to honour
    cfg.attacker_heterogeneity. It never reaches the detector.
    """
    roles = [ClientRole(cid) for cid in range(num_clients)]
    available = list(range(num_clients))
    group_counter = 0

    for spec in cfg.specs:
        if spec.type == "sybil":
            size = int(spec.params.get("size", spec.count) or 0)
            payload = str(spec.params.get("payload", "grad_scale"))
            payload_params = dict(spec.params.get("payload_params", {}) or {})
            jitter = float(spec.params.get("jitter", 0.0))

            if payload == "sybil":
                raise ValueError("a sybil group cannot have a sybil payload")

            chosen = (
                list(spec.clients)
                if spec.clients is not None
                else _pick_clients(
                    _order_by_heterogeneity(
                        available, severity, cfg.attacker_heterogeneity
                    ),
                    size, cfg.assignment, rng,
                    ordered=cfg.attacker_heterogeneity != "any",
                )
            )
            if len(chosen) < 2:
                raise ValueError(
                    "a sybil group needs at least 2 clients "
                    f"(got {len(chosen)}); set params.size >= 2"
                )

            for cid in chosen:
                roles[cid] = ClientRole(
                    cid,
                    attack_type=payload,
                    params={**payload_params, "_sybil_jitter": jitter},
                    start_round=spec.start_round,
                    end_round=spec.end_round,
                    sybil_group=group_counter,
                    fake_non_iid=spec.fake_non_iid,
                )
            group_counter += 1
        else:
            chosen = (
                list(spec.clients)
                if spec.clients is not None
                else _pick_clients(
                    _order_by_heterogeneity(
                        available, severity, cfg.attacker_heterogeneity
                    ),
                    spec.count, cfg.assignment, rng,
                    ordered=cfg.attacker_heterogeneity != "any",
                )
            )
            for cid in chosen:
                roles[cid] = ClientRole(
                    cid,
                    attack_type=spec.type,
                    params=dict(spec.params),
                    start_round=spec.start_round,
                    end_round=spec.end_round,
                    fake_non_iid=spec.fake_non_iid,
                )

        available = [c for c in available if c not in chosen]

    return roles


def sybil_groups(roles: List[ClientRole]) -> Dict[int, List[int]]:
    groups: Dict[int, List[int]] = {}
    for role in roles:
        if role.sybil_group is not None:
            groups.setdefault(role.sybil_group, []).append(role.client_id)
    return groups

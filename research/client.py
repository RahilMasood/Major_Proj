"""
fedsec/client.py
----------------
Local training. Every hyperparameter comes from FederationConfig; the attack
behaviour comes from the client's ClientRole.
"""

from __future__ import annotations

import copy
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .attacks import (
    DATA_ATTACKS,
    UPDATE_ATTACKS,
    apply_backdoor,
    apply_update_attack,
    poison_labels,
)
from .config import FederationConfig
from .attacks import ClientRole


class Client:
    def __init__(self, role: ClientRole, data_loader, device: str, num_classes: int):
        self.role = role
        self.num_classes = num_classes
        self.client_id = role.client_id
        self.data_loader = data_loader
        self.device = device
        self.num_samples = len(data_loader.dataset)

    def local_train(
        self,
        global_model: nn.Module,
        cfg: FederationConfig,
        round_num: int,
        rng: np.random.Generator,
    ) -> Dict[str, torch.Tensor]:
        attacking = self.role.active(round_num)
        attack_type = self.role.attack_type if attacking else None
        params = self.role.params

        local_model = copy.deepcopy(global_model).to(self.device)
        local_model.train()

        optimizer = optim.SGD(
            local_model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
        criterion = nn.CrossEntropyLoss()

        for _ in range(cfg.local_epochs):
            for images, labels in self.data_loader:
                images = images.to(self.device)
                labels = labels.to(self.device)

                if attack_type == "label_flip":
                    labels = poison_labels(labels, params, self.num_classes, rng)
                elif attack_type == "backdoor":
                    images, labels = apply_backdoor(images, labels, params, rng)

                optimizer.zero_grad()
                loss = criterion(local_model(images), labels)
                loss.backward()
                optimizer.step()

        global_state = global_model.state_dict()
        local_state = local_model.state_dict()
        update = {
            key: (local_state[key] - global_state[key]).detach().cpu().float()
            for key in global_state
        }

        if attack_type in UPDATE_ATTACKS:
            update = apply_update_attack(update, attack_type, params, rng)
        elif attack_type == "backdoor":
            # Backdoor attackers commonly boost their update so the trigger
            # survives averaging. scale defaults to 1.0 (no boost).
            scale = float(params.get("scale", 1.0))
            if scale != 1.0:
                update = {k: v * scale for k, v in update.items()}

        return update

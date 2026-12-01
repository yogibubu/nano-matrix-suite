"""Task-independent supervised training engine for nano-MATRIX models.

The task supplies its batch iterator, differentiable loss, and validation
metric.  The engine owns reproducibility, optimization, early stopping, and
restoration of the best checkpoint; no chemistry assumptions live here.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass
from typing import Callable, Iterable

import numpy as np
import torch


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int = 100
    patience: int = 20
    learning_rate: float = 4.0e-4
    weight_decay: float = 1.0e-4
    gradient_clip: float = 2.0
    min_improvement: float = 1.0e-5
    scheduler_patience: int = 12
    scheduler_factor: float = 0.6

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.patience < 1:
            raise ValueError("epochs and patience must be positive")
        if self.learning_rate <= 0 or self.gradient_clip <= 0:
            raise ValueError("learning rate and gradient clip must be positive")


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fit_supervised(
    model: torch.nn.Module,
    *,
    batches: Callable[[int], Iterable[dict]],
    loss: Callable[[torch.nn.Module, dict], torch.Tensor],
    validation: Callable[[torch.nn.Module], float],
    config: TrainingConfig,
) -> dict:
    """Minimize a task loss and select only on a task-provided validation score.

    The supplied validation callback must not inspect the held-out test set.
    A smaller validation score is better. The returned model is restored to
    the best validation epoch, including all normalization buffers.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=config.scheduler_factor,
        patience=config.scheduler_patience,
    )
    best_score = float("inf")
    best_epoch = 0
    best_state = None
    for epoch in range(1, config.epochs + 1):
        model.train()
        for batch in batches(epoch):
            optimizer.zero_grad(set_to_none=True)
            value = loss(model, batch)
            if not torch.isfinite(value):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
        score = float(validation(model))
        if not np.isfinite(score):
            raise FloatingPointError(f"non-finite validation score at epoch {epoch}")
        scheduler.step(score)
        if score < best_score - config.min_improvement:
            best_score, best_epoch = score, epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= config.patience:
            break
    if best_state is None:
        raise RuntimeError("no valid checkpoint was produced")
    model.load_state_dict(best_state)
    return {"best_epoch": best_epoch, "epochs_run": epoch, "best_validation_score": best_score}

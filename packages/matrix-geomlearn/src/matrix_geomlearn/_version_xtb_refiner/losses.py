"""Objectives for direct bond-length and valence-angle refinement."""

from __future__ import annotations

import math

import torch
from torch.nn import functional as F


def safe_smooth_l1(predicted: torch.Tensor, target: torch.Tensor, beta: float) -> torch.Tensor:
    if predicted.numel() == 0:
        return predicted.new_zeros(())
    return F.smooth_l1_loss(predicted, target, beta=beta)


def safe_square_mean(values: torch.Tensor) -> torch.Tensor:
    return values.square().mean() if values.numel() else values.new_zeros(())


def pair_distances(coordinates: torch.Tensor, pairs: torch.Tensor) -> torch.Tensor:
    if pairs.numel() == 0:
        return coordinates.new_empty(0)
    return torch.linalg.vector_norm(coordinates[pairs[:, 0]] - coordinates[pairs[:, 1]], dim=-1)


def angle_values(coordinates: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Angles in radians using atan2, with a useful gradient near 180 degrees."""
    if angles.numel() == 0:
        return coordinates.new_empty(0)
    left = coordinates[angles[:, 0]] - coordinates[angles[:, 1]]
    right = coordinates[angles[:, 2]] - coordinates[angles[:, 1]]
    cross_norm = torch.linalg.vector_norm(torch.linalg.cross(left, right, dim=-1), dim=-1)
    dot = (left * right).sum(dim=-1)
    return torch.atan2(cross_norm, dot)


def angle_cosines(coordinates: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    return torch.cos(angle_values(coordinates, angles))


def internal_coordinate_targets(
    sample: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    bond_target = pair_distances(sample["target"], sample["bonds"]) - pair_distances(
        sample["source"], sample["bonds"]
    )
    angle_target = angle_values(sample["target"], sample["angles"]) - angle_values(
        sample["source"], sample["angles"]
    )
    return bond_target, angle_target


def internal_coordinate_loss(
    output: dict[str, torch.Tensor],
    sample: dict[str, torch.Tensor],
    bond_scale: float = 0.01,
    angle_scale_degrees: float = 0.5,
    bond_weight: float = 1.0,
    angle_weight: float = 1.0,
    regularization_weight: float = 1e-4,
    regularization_bond_scale: float | None = None,
    regularization_angle_scale_degrees: float | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Learn bond and angle residuals directly on comparable physical scales."""
    bond_target, angle_target = internal_coordinate_targets(sample)
    angle_scale = math.radians(angle_scale_degrees)
    bond = safe_smooth_l1(output["bond_correction"] / bond_scale, bond_target / bond_scale, beta=1.0)
    angle = safe_smooth_l1(
        output["angle_correction"] / angle_scale, angle_target / angle_scale, beta=1.0
    )
    reg_bond_scale = regularization_bond_scale or bond_scale
    reg_angle_scale = math.radians(regularization_angle_scale_degrees) if regularization_angle_scale_degrees is not None else angle_scale
    regularization = safe_square_mean(output["bond_correction"] / reg_bond_scale) + safe_square_mean(
        output["angle_correction"] / reg_angle_scale
    )
    total = bond_weight * bond + angle_weight * angle + regularization_weight * regularization
    return total, {"bond": bond.detach(), "angle": angle.detach(), "regularization": regularization.detach()}

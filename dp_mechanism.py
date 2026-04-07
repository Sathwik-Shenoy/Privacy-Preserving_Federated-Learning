"""Differential privacy mechanisms and Renyi accountant."""

import math
from typing import Dict, List

import torch


TensorDict = Dict[str, torch.Tensor]


def l2_clip_update(update: TensorDict, clip_norm: float) -> TensorDict:
    """Clip a model update by global L2 norm."""
    total_sq = 0.0
    for tensor in update.values():
        total_sq += torch.sum(tensor * tensor).item()
    norm = math.sqrt(total_sq)
    if norm <= clip_norm or norm == 0.0:
        return {k: v.clone() for k, v in update.items()}

    scale = clip_norm / (norm + 1e-12)
    return {k: v * scale for k, v in update.items()}


def gaussian_dp_mechanism(update: TensorDict, sigma: float, clip_norm: float) -> TensorDict:
    """Apply classical Gaussian DP: clip then add i.i.d. Gaussian noise."""
    clipped = l2_clip_update(update, clip_norm)
    noised: TensorDict = {}
    std = sigma * clip_norm
    for name, tensor in clipped.items():
        noised[name] = tensor + torch.randn_like(tensor) * std
    return noised


def bayesian_dp_mechanism(
    update: TensorDict,
    sigma: float,
    clip_norm: float,
    stats: List[Dict[str, float]],
) -> TensorDict:
    """Apply Bayesian-scaled Gaussian noise using local mean/variance estimates."""
    clipped = l2_clip_update(update, clip_norm)
    if not stats:
        scale_factor = 1.0
    else:
        mean_abs = sum(abs(s["mean"]) for s in stats) / len(stats)
        var_avg = sum(s["variance"] for s in stats) / len(stats)
        # Distribution-aware scaling to emulate Bayesian calibration.
        scale_factor = 1.0 + mean_abs + math.sqrt(max(var_avg, 1e-12))

    noised: TensorDict = {}
    std = sigma * clip_norm * scale_factor
    for name, tensor in clipped.items():
        noised[name] = tensor + torch.randn_like(tensor) * std
    return noised


class RDPAccountant:
    """Simple Renyi DP accountant with fixed Renyi order."""

    def __init__(self, alpha: float = 10.0, delta: float = 1e-5) -> None:
        self.alpha = alpha
        self.delta = delta
        self.cumulative_rdp = 0.0

    def step(self, sigma: float, sensitivity: float = 1.0) -> float:
        """Accumulate privacy cost for one Gaussian mechanism invocation."""
        if sigma <= 0:
            return float("inf")
        rdp = self.alpha * (sensitivity**2) / (2.0 * (sigma**2))
        self.cumulative_rdp += rdp
        epsilon = self.cumulative_rdp + math.log(1.0 / self.delta) / (self.alpha - 1.0)
        return epsilon

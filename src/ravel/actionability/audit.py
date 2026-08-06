"""Independent scalar recomputation for the public measurement path.

This module intentionally does not import :mod:`ravel.actionability.measurement`.
It shares only the scalar parent primitives, then replays joint updates in loops.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import KAPPA, kappa_update, target_loss


@dataclass(frozen=True)
class AuditResult:
    independent_utility: float
    production_utility: float
    max_abs_update_difference: float
    utility_difference: float
    passes: bool


def independent_joint_update(base_weight: np.ndarray, selected_d: np.ndarray, selected_labels: np.ndarray, *, kappa: float = KAPPA) -> np.ndarray:
    """Scalar-loop reconstruction of the declared one joint mean update."""
    weight = np.asarray(base_weight, dtype=np.float64)
    differences = np.asarray(selected_d, dtype=np.float64)
    labels = np.asarray(selected_labels, dtype=np.float64)
    if differences.ndim != 2 or labels.shape != (len(differences),):
        raise ValueError("independent update inputs have incompatible shapes")
    singleton_updates = [kappa_update(weight, differences[index], labels[index], kappa=kappa) for index in range(len(differences))]
    return weight + np.mean(np.stack(singleton_updates), axis=0)


def independent_mc_utility(
    base_weight: np.ndarray,
    selected_d: np.ndarray,
    selected_q: np.ndarray,
    eval_d: np.ndarray,
    eval_labels: np.ndarray,
    uniforms: np.ndarray,
    *,
    kappa: float = KAPPA,
) -> tuple[float, np.ndarray]:
    """Recompute Jq with scalar per-draw updates and no production-module import."""
    before = target_loss(base_weight, eval_d, eval_labels)
    labels = (np.asarray(uniforms, dtype=np.float64) < np.asarray(selected_q, dtype=np.float64)[None, :]).astype(np.float64)
    losses = np.array(
        [target_loss(independent_joint_update(base_weight, selected_d, draw, kappa=kappa), eval_d, eval_labels) for draw in labels],
        dtype=np.float64,
    )
    return float(before - losses.mean()), losses


def audit_mc_result(
    production_result: object,
    base_weight: np.ndarray,
    selected_d: np.ndarray,
    selected_q: np.ndarray,
    eval_d: np.ndarray,
    eval_labels: np.ndarray,
    uniforms: np.ndarray,
    *,
    tolerance: float = 1e-12,
) -> AuditResult:
    """Compare a production MC result against the independent scalar replay."""
    independent_utility, independent_losses = independent_mc_utility(base_weight, selected_d, selected_q, eval_d, eval_labels, uniforms)
    production_utility = float(getattr(production_result, "J_q"))
    production_losses = np.asarray(getattr(production_result, "draw_losses"), dtype=np.float64)
    update_difference = float(np.max(np.abs(independent_losses - production_losses)))
    utility_difference = abs(independent_utility - production_utility)
    return AuditResult(independent_utility, production_utility, update_difference, utility_difference, update_difference <= tolerance and utility_difference <= tolerance)

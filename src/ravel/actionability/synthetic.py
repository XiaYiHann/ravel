"""Synthetic replay fixtures for the public measurement package."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .core import KAPPA, target_loss
from .measurement import (
    MatchedContrast,
    SealedPanel,
    frozen_random_sets,
    global_candidate_uniforms,
    joint_batch_update,
    joint_expected_utility_mc,
    matched_contrast,
    pointwise_vq_score,
    seal_panel,
    select_top_b,
)


@dataclass(frozen=True)
class SyntheticWorld:
    """A controlled logistic-BT world with a sealed panel and no external data."""

    panel: SealedPanel
    base_weight: np.ndarray
    candidate_d: np.ndarray
    candidate_q: np.ndarray
    candidate_u0: np.ndarray
    candidate_u1: np.ndarray
    eval_d: np.ndarray
    eval_labels: np.ndarray


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -100, 100)))


def _counterfactual_utilities(weight: np.ndarray, candidate_d: np.ndarray, eval_d: np.ndarray, eval_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    before = target_loss(weight, eval_d, eval_labels)
    u0 = np.empty(len(candidate_d), dtype=np.float64)
    u1 = np.empty(len(candidate_d), dtype=np.float64)
    for index, difference in enumerate(candidate_d):
        for label, destination in ((0.0, u0), (1.0, u1)):
            updated = joint_batch_update(weight, difference[None, :], np.array([label]), kappa=KAPPA)
            destination[index] = before - target_loss(updated, eval_d, eval_labels)
    return u0, u1


def make_synthetic_world(
    seed: int,
    *,
    dimension: int = 8,
    n_calib: int = 8,
    n_candidates: int = 48,
    n_eval: int = 24,
    budget: int = 6,
) -> SyntheticWorld:
    """Generate a reproducible world while maintaining an explicit C/A/E split."""
    if budget > n_candidates:
        raise ValueError("budget exceeds synthetic candidate count")
    total = n_calib + n_candidates + n_eval
    panel = seal_panel(f"synthetic-{seed}", total, budget=budget, n_calib=n_calib, n_eval=n_eval, world_seed=seed)
    generator = np.random.Generator(np.random.PCG64(seed))
    all_d = generator.normal(size=(total, dimension))
    base_weight = generator.normal(scale=0.45, size=dimension)
    shift = generator.normal(scale=0.25, size=dimension)
    all_q = _sigmoid(all_d @ (base_weight + shift))
    all_labels = (generator.random(total) < all_q).astype(np.float64)
    candidate_d = all_d[panel.candidate_ids]
    eval_d = all_d[panel.eval_ids]
    eval_labels = all_labels[panel.eval_ids]
    u0, u1 = _counterfactual_utilities(base_weight, candidate_d, eval_d, eval_labels)
    return SyntheticWorld(panel, base_weight, candidate_d, all_q[panel.candidate_ids], u0, u1, eval_d, eval_labels)


def run_replay(seed: int, *, budget: int = 6, n_draws: int = 512, random_set_count: int = 16) -> dict[str, float | int | str | MatchedContrast]:
    """Replay pointwise versus frozen random selection under aligned CRN draws."""
    world = make_synthetic_world(seed, budget=budget)
    scores = pointwise_vq_score(world.candidate_q, world.candidate_u0, world.candidate_u1)
    pointwise_indices = select_top_b(scores, budget)
    uniforms = global_candidate_uniforms(len(world.candidate_q), n_draws, world_seed=seed)
    pointwise_result = joint_expected_utility_mc(
        world.base_weight, world.candidate_d[pointwise_indices], world.candidate_q[pointwise_indices], world.eval_d, world.eval_labels,
        uniforms=uniforms[:, pointwise_indices],
    )
    baselines = frozen_random_sets(len(world.candidate_q), budget, seeds=tuple(21000 + index for index in range(random_set_count)))
    random_results = [
        joint_expected_utility_mc(
            world.base_weight, world.candidate_d[item.selected_indices], world.candidate_q[item.selected_indices], world.eval_d, world.eval_labels,
            uniforms=uniforms[:, item.selected_indices],
        )
        for item in baselines
    ]
    contrast = matched_contrast(pointwise_result, random_results)
    return {
        "selector_condition": "true_q_plus_oracle_U_from_heldout_E",
        "world_id": world.panel.world_id,
        "panel_hash": world.panel.panel_hash,
        "budget": budget,
        "n_draws": n_draws,
        "random_set_count": random_set_count,
        "pointwise_J_q": pointwise_result.J_q,
        "mean_random_J_q": float(np.mean([result.J_q for result in random_results])),
        "paired_contrast": contrast,
    }

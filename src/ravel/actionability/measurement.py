"""Selector, joint evaluator, CRN protocol, and matched-comparator measurement."""

from __future__ import annotations

import hashlib
import itertools
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .core import DEGENERATE_SQ_NORM, EPSILON, KAPPA, kappa_update, target_loss

PRIMARY_B = 128
N_RANDOM_SETS = 100
RANDOM_SET_SEEDS = tuple(21000 + index for index in range(N_RANDOM_SETS))
PANEL_PARTITION_SALT = 20260713
GLOBAL_UNIFORM_SALT = 20260714


@dataclass(frozen=True)
class SealedPanel:
    """Frozen pairwise-disjoint calibration, acquisition, and evaluation IDs."""

    world_id: str
    calib_ids: np.ndarray
    candidate_ids: np.ndarray
    eval_ids: np.ndarray
    n_calib: int
    n_cand: int
    n_eval: int
    budget: int
    partition_seed: int
    panel_hash: str


@dataclass(frozen=True)
class JointUtilityResult:
    """A joint target-loss utility estimate for one selected batch."""

    J_q: float
    L_E_before: float
    E_L_E_after: float
    method: str
    n_draws: int
    mc_se: float
    label_draw_hash: str
    draw_losses: np.ndarray | None = None


@dataclass(frozen=True)
class RandomBaseline:
    set_index: int
    seed: int
    selected_indices: np.ndarray


@dataclass(frozen=True)
class MatchedContrast:
    """Per-draw pointwise-minus-comparator utility under shared CRN draws."""

    mean_difference: float
    mc_se: float
    n_draws: int
    draw_differences: np.ndarray


def panel_hash(world_id: str, calib_ids: np.ndarray, candidate_ids: np.ndarray, eval_ids: np.ndarray, budget: int) -> str:
    """Hash the canonical sorted C/A/E partition and budget."""
    digest = hashlib.sha256()
    digest.update(world_id.encode("utf-8"))
    for ids in (calib_ids, candidate_ids, eval_ids):
        digest.update(np.ascontiguousarray(np.sort(ids).astype(np.int64)).tobytes())
    digest.update(np.int64(budget).tobytes())
    return f"sha256:{digest.hexdigest()}"


def seal_panel(
    world_id: str,
    n_total: int,
    *,
    budget: int = PRIMARY_B,
    n_calib: int = 128,
    n_eval: int = 512,
    world_seed: int,
    partition_salt: int = PANEL_PARTITION_SALT,
) -> SealedPanel:
    """Create a deterministic C/A/E split without exposing acquisition labels."""
    if min(n_total, budget, n_calib, n_eval) < 0 or budget <= 0:
        raise ValueError("panel sizes and budget must be positive")
    if n_calib + n_eval + budget > n_total:
        raise ValueError("calibration, evaluation, and budget do not fit in the pool")
    partition_seed = int(world_seed ^ partition_salt)
    permutation = np.random.Generator(np.random.PCG64(partition_seed)).permutation(n_total)
    calib_ids = np.sort(permutation[:n_calib]).astype(np.int64)
    eval_ids = np.sort(permutation[n_calib : n_calib + n_eval]).astype(np.int64)
    candidate_ids = np.sort(permutation[n_calib + n_eval :]).astype(np.int64)
    c, a, e = set(calib_ids.tolist()), set(candidate_ids.tolist()), set(eval_ids.tolist())
    if c & a or c & e or a & e or len(candidate_ids) < budget:
        raise RuntimeError("sealed-panel disjointness invariant failed")
    return SealedPanel(
        world_id=world_id,
        calib_ids=calib_ids,
        candidate_ids=candidate_ids,
        eval_ids=eval_ids,
        n_calib=int(n_calib),
        n_cand=int(len(candidate_ids)),
        n_eval=int(n_eval),
        budget=int(budget),
        partition_seed=partition_seed,
        panel_hash=panel_hash(world_id, calib_ids, candidate_ids, eval_ids, budget),
    )


def pointwise_vq_score(q: np.ndarray, u0: np.ndarray, u1: np.ndarray) -> np.ndarray:
    """Return the selector-only score q*U1 + (1-q)*U0 under declared inputs."""
    q_array = np.asarray(q, dtype=np.float64)
    u0_array = np.asarray(u0, dtype=np.float64)
    u1_array = np.asarray(u1, dtype=np.float64)
    if q_array.shape != u0_array.shape or q_array.shape != u1_array.shape:
        raise ValueError("q, u0, and u1 must share a shape")
    if not np.all(np.isfinite(q_array)) or not np.all(np.isfinite(u0_array)) or not np.all(np.isfinite(u1_array)):
        raise ValueError("selector inputs must be finite")
    if np.any((q_array < 0.0) | (q_array > 1.0)):
        raise ValueError("q must lie in [0, 1]")
    return q_array * u1_array + (1.0 - q_array) * u0_array


def select_top_b(scores: np.ndarray, budget: int) -> np.ndarray:
    """Stable descending selector with the original index as the tie breaker."""
    score_array = np.asarray(scores, dtype=np.float64)
    if score_array.ndim != 1 or budget <= 0 or budget > len(score_array):
        raise ValueError("budget must be positive and no larger than the score vector")
    if not np.all(np.isfinite(score_array)):
        raise ValueError("scores have non-finite entries")
    return np.argsort(-score_array, kind="stable")[:budget]


def _validate_batch_inputs(base_weight: np.ndarray, selected_d: np.ndarray, selected_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    weight = np.asarray(base_weight, dtype=np.float64)
    differences = np.asarray(selected_d, dtype=np.float64)
    labels = np.asarray(selected_labels, dtype=np.float64)
    if weight.ndim != 1 or differences.ndim != 2 or differences.shape[1] != weight.shape[0]:
        raise ValueError("selected differences must have shape (B, D) matching base weight")
    if labels.shape != (differences.shape[0],) or np.any((labels != 0.0) & (labels != 1.0)):
        raise ValueError("selected labels must be a binary vector of length B")
    return weight, differences, labels


def joint_batch_update_scalar(base_weight: np.ndarray, selected_d: np.ndarray, selected_labels: np.ndarray, *, kappa: float = KAPPA) -> np.ndarray:
    """Reference update: every singleton displacement is computed at the base head."""
    weight, differences, labels = _validate_batch_inputs(base_weight, selected_d, selected_labels)
    updates = np.stack([kappa_update(weight, differences[index], labels[index], kappa=kappa) for index in range(len(differences))])
    return weight + updates.mean(axis=0)


def joint_batch_update(base_weight: np.ndarray, selected_d: np.ndarray, selected_labels: np.ndarray, *, kappa: float = KAPPA) -> np.ndarray:
    """Vectorized one joint mean update; sequential updates are intentionally absent."""
    weight, differences, labels = _validate_batch_inputs(base_weight, selected_d, selected_labels)
    squared_norms = np.einsum("ij,ij->i", differences, differences)
    if np.any(squared_norms < DEGENERATE_SQ_NORM):
        raise ValueError("a candidate squared norm is below the declared threshold")
    logits = differences @ weight
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -100, 100)))
    coefficients = float(kappa) * (labels - probabilities) / (squared_norms + EPSILON)
    return weight + (coefficients[:, None] * differences).mean(axis=0)


def cancellation_index(base_weight: np.ndarray, selected_d: np.ndarray, selected_labels: np.ndarray) -> float:
    """Directional cancellation diagnostic in [0, 1] for a realised batch."""
    weight, differences, labels = _validate_batch_inputs(base_weight, selected_d, selected_labels)
    squared_norms = np.einsum("ij,ij->i", differences, differences)
    if np.any(squared_norms < DEGENERATE_SQ_NORM):
        raise ValueError("a candidate squared norm is below the declared threshold")
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(differences @ weight, -100, 100)))
    deltas = (KAPPA * (labels - probabilities) / (squared_norms + EPSILON))[:, None] * differences
    return float(1.0 - np.linalg.norm(deltas.mean(axis=0)) / (np.linalg.norm(deltas, axis=1).mean() + EPSILON))


def _label_hash(labels: np.ndarray) -> str:
    digest = hashlib.sha256(np.ascontiguousarray(labels.astype(np.float64)).tobytes()).hexdigest()
    return f"sha256:{digest}"


def joint_expected_utility_exact(
    base_weight: np.ndarray,
    selected_d: np.ndarray,
    selected_q: np.ndarray,
    eval_d: np.ndarray,
    eval_labels: np.ndarray,
    *,
    kappa: float = KAPPA,
) -> JointUtilityResult:
    """Enumerate the Bernoulli expectation exactly for B no larger than 12."""
    weight = np.asarray(base_weight, dtype=np.float64)
    differences = np.asarray(selected_d, dtype=np.float64)
    q_array = np.asarray(selected_q, dtype=np.float64)
    if differences.ndim != 2 or differences.shape[1] != weight.shape[0] or q_array.shape != (len(differences),):
        raise ValueError("exact-evaluator inputs have incompatible shapes")
    if len(differences) > 12 or np.any((q_array < 0.0) | (q_array > 1.0)):
        raise ValueError("exact evaluation requires B<=12 and q in [0, 1]")
    before = target_loss(weight, eval_d, eval_labels)
    expected_after = 0.0
    observed_rows: list[np.ndarray] = []
    for combination in itertools.product([0, 1], repeat=len(differences)):
        labels = np.asarray(combination, dtype=np.float64)
        probability = float(np.prod(q_array * labels + (1.0 - q_array) * (1.0 - labels)))
        if probability > 0.0:
            expected_after += probability * target_loss(joint_batch_update(weight, differences, labels, kappa=kappa), eval_d, eval_labels)
            observed_rows.append(labels)
    label_matrix = np.asarray(observed_rows, dtype=np.float64) if observed_rows else np.zeros((0, len(differences)))
    return JointUtilityResult(float(before - expected_after), float(before), float(expected_after), "exact", 2 ** len(differences), 0.0, _label_hash(label_matrix))


def joint_expected_utility_mc(
    base_weight: np.ndarray,
    selected_d: np.ndarray,
    selected_q: np.ndarray,
    eval_d: np.ndarray,
    eval_labels: np.ndarray,
    *,
    uniforms: np.ndarray,
    kappa: float = KAPPA,
) -> JointUtilityResult:
    """Evaluate Jq with frozen candidate-level common random number draws."""
    weight = np.asarray(base_weight, dtype=np.float64)
    differences = np.asarray(selected_d, dtype=np.float64)
    q_array = np.asarray(selected_q, dtype=np.float64)
    uniform_array = np.asarray(uniforms, dtype=np.float64)
    if differences.ndim != 2 or differences.shape[1] != weight.shape[0] or q_array.shape != (len(differences),):
        raise ValueError("Monte-Carlo evaluator inputs have incompatible shapes")
    if uniform_array.ndim != 2 or uniform_array.shape[1] != len(differences) or uniform_array.shape[0] == 0:
        raise ValueError("uniforms must have shape (draws, B)")
    if np.any((q_array < 0.0) | (q_array > 1.0)) or np.any((uniform_array < 0.0) | (uniform_array >= 1.0)):
        raise ValueError("q and uniforms are outside their declared ranges")
    squared_norms = np.einsum("ij,ij->i", differences, differences)
    if np.any(squared_norms < DEGENERATE_SQ_NORM):
        raise ValueError("a candidate squared norm is below the declared threshold")
    labels = (uniform_array < q_array[None, :]).astype(np.float64)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(differences @ weight, -100, 100)))
    directions = (float(kappa) / (squared_norms + EPSILON))[:, None] * differences
    updates = ((labels - probabilities[None, :]) / float(len(differences))) @ directions
    updated_weights = weight[None, :] + updates
    eval_array = np.asarray(eval_d, dtype=np.float64)
    y = np.asarray(eval_labels, dtype=np.float64)
    logits = updated_weights @ eval_array.T
    draw_losses = np.mean(np.logaddexp(0.0, logits) - y[None, :] * logits, axis=1)
    before = target_loss(weight, eval_array, y)
    after = float(np.mean(draw_losses))
    standard_error = float(np.std(draw_losses, ddof=1) / np.sqrt(len(draw_losses))) if len(draw_losses) > 1 else 0.0
    return JointUtilityResult(float(before - after), float(before), after, "mc", int(len(draw_losses)), standard_error, _label_hash(labels), draw_losses.copy())


def interaction_residual(joint_utility: float, selected_q: np.ndarray, selected_u0: np.ndarray, selected_u1: np.ndarray) -> float:
    """Return Jq minus mean pointwise Vq; this is diagnostic, not an evaluator."""
    return float(joint_utility - np.mean(pointwise_vq_score(selected_q, selected_u0, selected_u1)))


def frozen_random_sets(n_candidates: int, budget: int, *, seeds: Sequence[int] = RANDOM_SET_SEEDS) -> list[RandomBaseline]:
    """Freeze matched random subsets before any evaluator result is observed."""
    if budget <= 0 or budget > n_candidates:
        raise ValueError("budget must be positive and no larger than the candidate pool")
    return [
        RandomBaseline(index, int(seed), np.random.Generator(np.random.PCG64(seed)).permutation(n_candidates)[:budget].astype(np.int64))
        for index, seed in enumerate(seeds)
    ]


def global_candidate_uniforms(n_candidates: int, n_draws: int, *, world_seed: int, salt: int = GLOBAL_UNIFORM_SALT) -> np.ndarray:
    """Generate a frozen draw-by-candidate matrix that every policy slices."""
    if n_candidates <= 0 or n_draws <= 0:
        raise ValueError("candidate and draw counts must be positive")
    generator = np.random.Generator(np.random.PCG64([world_seed, salt, n_draws, n_candidates]))
    return generator.random((n_draws, n_candidates), dtype=np.float64)


def labels_from_uniforms(uniforms: np.ndarray, q: np.ndarray) -> np.ndarray:
    uniform_array = np.asarray(uniforms, dtype=np.float64)
    q_array = np.asarray(q, dtype=np.float64)
    if uniform_array.ndim != 2 or q_array.shape != (uniform_array.shape[1],):
        raise ValueError("q must match uniform columns")
    return (uniform_array < q_array[None, :]).astype(np.float64)


def matched_contrast(pointwise_result: JointUtilityResult, comparator_results: Sequence[JointUtilityResult]) -> MatchedContrast:
    """Compute paired MC uncertainty from per-draw contrasts, never policy-level SEs."""
    if pointwise_result.draw_losses is None or not comparator_results:
        raise ValueError("paired contrast requires pointwise and comparator draw losses")
    comparator_losses = []
    for result in comparator_results:
        if result.draw_losses is None or result.draw_losses.shape != pointwise_result.draw_losses.shape:
            raise ValueError("all policies must share an aligned draw axis")
        comparator_losses.append(result.draw_losses)
    differences = np.mean(np.stack(comparator_losses), axis=0) - pointwise_result.draw_losses
    standard_error = float(np.std(differences, ddof=1) / np.sqrt(len(differences))) if len(differences) > 1 else 0.0
    return MatchedContrast(float(np.mean(differences)), standard_error, int(len(differences)), differences)

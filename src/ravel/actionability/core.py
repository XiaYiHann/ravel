"""Shared scalar primitives for the declared one-step linear-head setting."""

from __future__ import annotations

import numpy as np

KAPPA = 0.1
EPSILON = 1e-12
DEGENERATE_SQ_NORM = 1e-12


class MetricDegenerateError(ValueError):
    """Raised when a measurement is undefined under the declared protocol."""


def _sigmoid_scalar(logit: float) -> float:
    if logit >= 0.0:
        return float(1.0 / (1.0 + np.exp(-logit)))
    exp_logit = float(np.exp(logit))
    return exp_logit / (1.0 + exp_logit)


def target_loss(weight: np.ndarray, eval_differences: np.ndarray, eval_labels: np.ndarray) -> float:
    """Mean BCE-with-logits on the held-out target panel, in nats."""
    w = np.asarray(weight, dtype=np.float64)
    d = np.asarray(eval_differences, dtype=np.float64)
    y = np.asarray(eval_labels, dtype=np.float64)
    if w.ndim != 1 or d.ndim != 2 or d.shape[1] != w.shape[0] or y.shape != (d.shape[0],):
        raise MetricDegenerateError("target-loss inputs have incompatible shapes")
    if not np.all(np.isfinite(w)) or not np.all(np.isfinite(d)) or not np.all(np.isfinite(y)):
        raise MetricDegenerateError("target-loss inputs must be finite")
    logits = d @ w
    loss = float(np.mean(np.logaddexp(0.0, logits) - y * logits))
    if not np.isfinite(loss):
        raise MetricDegenerateError("target loss is non-finite")
    return loss


def kappa_update(weight: np.ndarray, difference: np.ndarray, label: int | float, *, kappa: float = KAPPA) -> np.ndarray:
    """Return one function-space-normalized singleton update at a frozen base head."""
    w = np.asarray(weight, dtype=np.float64)
    d = np.asarray(difference, dtype=np.float64)
    if w.ndim != 1 or d.shape != w.shape or not np.all(np.isfinite(w)) or not np.all(np.isfinite(d)):
        raise MetricDegenerateError("weight and candidate difference must be finite matching vectors")
    if label not in (0, 1, 0.0, 1.0):
        raise MetricDegenerateError("candidate label must be binary")
    sq_norm = float(np.dot(d, d))
    if sq_norm < DEGENERATE_SQ_NORM:
        raise MetricDegenerateError("candidate squared norm is below the declared threshold")
    probability = _sigmoid_scalar(float(np.dot(w, d)))
    return float(kappa) * (float(label) - probability) * d / (sq_norm + EPSILON)

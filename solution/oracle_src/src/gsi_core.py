"""Pure Guided Speculative Inference math.

These functions are intentionally model-free. They make the paper's equations easy
to test without loading GPU weights.
"""
from __future__ import annotations

import numpy as np


def softmax_probs(scores) -> np.ndarray:
    """Return a numerically stable softmax over one-dimensional scores."""
    values = np.asarray(scores, dtype=np.float64)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("scores must be a non-empty one-dimensional array")
    shifted = values - np.max(values)
    weights = np.exp(shifted)
    total = float(weights.sum())
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("softmax received non-finite scores")
    return weights / total


def tilted_rewards(rewards, target_logprobs, draft_logprobs, beta: float) -> np.ndarray:
    """Compute r_tilde = r + (log p_B - log p_S) / beta from Algorithm 1."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    r = np.asarray(rewards, dtype=np.float64)
    log_b = np.asarray(target_logprobs, dtype=np.float64)
    log_s = np.asarray(draft_logprobs, dtype=np.float64)
    if r.shape != log_b.shape or r.shape != log_s.shape:
        raise ValueError("reward and log-probability arrays must have identical shapes")
    return r + (log_b - log_s) / float(beta)


def soft_bon_probabilities(rewards, beta: float) -> np.ndarray:
    """Return soft best-of-n selection probabilities proportional to exp(beta * r)."""
    if beta <= 0:
        raise ValueError("beta must be positive")
    return softmax_probs(float(beta) * np.asarray(rewards, dtype=np.float64))


def gsi_accepts(tilted_reward: float, threshold: float = 0.5) -> bool:
    """Apply Algorithm 1's threshold to the unscaled tilted reward."""
    return float(tilted_reward) >= float(threshold)

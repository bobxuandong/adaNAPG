"""Adaptive batch sizing and Nesterov updates for matrix completion."""

import math
from typing import Dict, Tuple

import numpy as np

from .data import MatrixCompletionDataset
from .problem import EPS, batch_gradient_and_adaptive_stats, sample_batch_stats


def adaptive_sample(
    Y: np.ndarray,
    K_start: int,
    theta: float,
    nu: float,
    dataset: MatrixCompletionDataset,
    mu: float,
    alpha: float,
    lambda_value: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    m = len(dataset.train_vals)
    K = int(max(2, min(K_start, m)))
    gradient_evaluations = 0
    for prox_evaluations in range(1, 31):
        stats = sample_batch_stats(
            Y,
            K,
            dataset,
            mu,
            alpha,
            lambda_value,
            rng,
            theta=theta,
            nu=nu,
        )
        gradient_evaluations += K
        stats.update(gradient_evaluations=gradient_evaluations, prox_evaluations=prox_evaluations)
        G_norm_sq = max(float(stats["Ghat_norm_sq"]), EPS)
        if stats["parallel_test_value"] <= theta * theta * G_norm_sq and stats["perp_test_value"] <= nu * nu * G_norm_sq:
            return stats
        if K >= m:
            stats["K"] = m
            return stats
        required_parallel = int(math.ceil(float(stats["V_parallel_hat"]) / (theta * theta * G_norm_sq + EPS)))
        required_perp = int(math.ceil(float(stats["V_perp_hat"]) / (nu * nu * G_norm_sq + EPS)))
        K = int(max(K + 1, min(m, max(required_parallel, required_perp, 2))))
    stats = batch_gradient_and_adaptive_stats(
        Y,
        np.arange(m, dtype=np.int64),
        dataset.train_rows,
        dataset.train_cols,
        dataset.train_vals,
        m,
        mu,
        alpha,
        lambda_value,
        theta=theta,
        nu=nu,
    )
    stats.update(gradient_evaluations=gradient_evaluations + m, prox_evaluations=31)
    return stats


def nesterov_next(Y: np.ndarray, X: np.ndarray, X_next: np.ndarray, t: float, alpha: float, mu: float) -> Tuple[np.ndarray, float]:
    if mu <= 0.0:
        t_next = (1.0 + math.sqrt(1.0 + 4.0 * t * t)) / 2.0
        beta = (t - 1.0) / t_next
        return X_next + beta * (X_next - X), t_next
    beta = (1.0 - math.sqrt(alpha * mu)) / (1.0 + math.sqrt(alpha * mu))
    return X_next + beta * (X_next - X), t

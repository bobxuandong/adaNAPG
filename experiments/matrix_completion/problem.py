"""Objective, singular-value thresholding, and sampled gradients."""

from __future__ import annotations

from typing import Dict, Tuple, TYPE_CHECKING

import numpy as np
from scipy import linalg as scipy_linalg

if TYPE_CHECKING:
    from .data import MatrixCompletionDataset


EPS = 1e-12


def _safe_svd(Z: np.ndarray, compute_uv: bool = True):
    Z = np.asarray(Z, dtype=float)
    try:
        return np.linalg.svd(Z, full_matrices=False, compute_uv=compute_uv)
    except np.linalg.LinAlgError:
        if scipy_linalg is not None:
            return scipy_linalg.svd(
                Z,
                full_matrices=False,
                compute_uv=compute_uv,
                lapack_driver="gesvd",
            )
        jitter = 1e-10 * max(1.0, float(np.linalg.norm(Z, ord="fro")))
        Z_jitter = Z.copy()
        diag = np.arange(min(Z_jitter.shape))
        Z_jitter[diag, diag] += jitter
        return np.linalg.svd(Z_jitter, full_matrices=False, compute_uv=compute_uv)


def svt(Z: np.ndarray, tau: float, rank_tol: float = 1e-8) -> Tuple[np.ndarray, np.ndarray, int]:
    U, singular_values, Vt = _safe_svd(Z, compute_uv=True)
    thresholded = np.maximum(singular_values - tau, 0.0)
    keep = thresholded > rank_tol
    if np.any(keep):
        prox = (U[:, keep] * thresholded[keep]) @ Vt[keep, :]
    else:
        prox = np.zeros_like(Z)
    return prox, thresholded[keep], int(np.count_nonzero(keep))


def objective(
    X: np.ndarray,
    obs_rows: np.ndarray,
    obs_cols: np.ndarray,
    obs_vals: np.ndarray,
    lambda_value: float,
    mu: float,
) -> Tuple[float, float, float]:
    residual = X[obs_rows, obs_cols] - obs_vals
    smooth = 0.5 * float(np.dot(residual, residual))
    if mu > 0.0:
        smooth += 0.5 * mu * float(np.sum(X * X))
    nuclear_norm = float(np.sum(_safe_svd(X, compute_uv=False)))
    return smooth + lambda_value * nuclear_norm, smooth, nuclear_norm


def rmse_on_entries(X: np.ndarray, rows: np.ndarray, cols: np.ndarray, vals: np.ndarray) -> float:
    if len(vals) == 0:
        return 0.0
    residual = X[rows, cols] - vals
    return float(np.sqrt(np.mean(residual * residual)))


def rel_error(X: np.ndarray, M_star: np.ndarray) -> float:
    return float(np.linalg.norm(X - M_star, ord="fro") / (np.linalg.norm(M_star, ord="fro") + EPS))


def full_gradient(
    X: np.ndarray,
    rows: np.ndarray,
    cols: np.ndarray,
    vals: np.ndarray,
    mu: float,
) -> np.ndarray:
    grad = mu * X.copy()
    np.add.at(grad, (rows, cols), X[rows, cols] - vals)
    return grad


def sample_batch_indices(rng: np.random.Generator, m: int, K: int) -> np.ndarray:
    K = int(max(1, min(K, m)))
    if K >= m:
        return np.arange(m, dtype=np.int64)
    return rng.choice(m, size=K, replace=False).astype(np.int64)


def batch_gradient_and_adaptive_stats(
    Y: np.ndarray,
    batch_indices: np.ndarray,
    train_rows: np.ndarray,
    train_cols: np.ndarray,
    train_vals: np.ndarray,
    m: int,
    mu: float,
    alpha: float,
    lambda_value: float,
    theta: float = 1.0,
    nu: float = 1.0,
) -> Dict[str, object]:
    K = int(len(batch_indices))
    rows = train_rows[batch_indices]
    cols = train_cols[batch_indices]
    vals = train_vals[batch_indices]
    scalar = m * (Y[rows, cols] - vals)

    S = np.zeros_like(Y)
    np.add.at(S, (rows, cols), scalar / K)
    hgrad = S + mu * Y
    X_candidate, _, rank_estimate = svt(Y - alpha * hgrad, alpha * lambda_value)
    Ghat = (Y - X_candidate) / alpha
    Ghat_norm_sq = float(np.sum(Ghat * Ghat))

    qmat = hgrad / (float(np.linalg.norm(hgrad, ord="fro")) + EPS)
    inner_S_q = float(np.sum(S * qmat))
    S_norm_sq = float(np.sum(S * S))
    parallel = scalar * qmat[rows, cols] - inner_S_q
    d_norm_sq = scalar * scalar - 2.0 * scalar * S[rows, cols] + S_norm_sq
    perp_sq = np.maximum(d_norm_sq - parallel * parallel, 0.0)
    K_eff = max(K, 2)
    V_parallel_hat = float(np.sum(parallel * parallel) / (K_eff - 1))
    V_perp_hat = float(np.sum(perp_sq) / (K_eff - 1))
    variance_trace = float(np.sum(d_norm_sq) / (K_eff * (K_eff - 1)))
    parallel_test_value = V_parallel_hat / K_eff
    perp_test_value = V_perp_hat / K_eff
    parallel_threshold = theta * theta * max(Ghat_norm_sq, EPS)
    perp_threshold = nu * nu * max(Ghat_norm_sq, EPS)
    return {
        "hgrad": hgrad,
        "X_candidate": X_candidate,
        "Ghat": Ghat,
        "Ghat_norm_sq": Ghat_norm_sq,
        "V_parallel_hat": V_parallel_hat,
        "V_perp_hat": V_perp_hat,
        "variance_trace": variance_trace,
        "parallel_test_value": parallel_test_value,
        "perp_test_value": perp_test_value,
        "accepted_parallel_ratio": float(parallel_test_value / (parallel_threshold + EPS)),
        "accepted_perp_ratio": float(perp_test_value / (perp_threshold + EPS)),
        "rank": int(rank_estimate),
        "K": K,
        "S": S,
        "batch_rows": rows,
        "batch_cols": cols,
        "scalar": scalar,
    }


def sample_batch_stats(
    Y: np.ndarray,
    K: int,
    dataset: MatrixCompletionDataset,
    mu: float,
    alpha: float,
    lambda_value: float,
    rng: np.random.Generator,
    theta: float = 1.0,
    nu: float = 1.0,
) -> Dict[str, object]:
    m = len(dataset.train_vals)
    return batch_gradient_and_adaptive_stats(
        Y,
        sample_batch_indices(rng, m, K),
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

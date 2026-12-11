"""Full-gradient FISTA reference for matrix completion."""

import math
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from .data import MatrixCompletionDataset
from .problem import full_gradient, objective, svt


def fista_oracle(
    dataset: MatrixCompletionDataset,
    lambda_value: float,
    mu: float,
    max_iter: int = 1000,
    tol: float = 1e-8,
    check_interval: int = 50,
    verbose_interval: int = 0,
) -> Tuple[np.ndarray, Dict[str, object], pd.DataFrame]:
    """Estimate the deterministic optimum with full-gradient proximal FISTA."""
    L = 1.0 + float(mu)
    alpha = 1.0 / L
    X = np.zeros((dataset.d1, dataset.d2), dtype=float)
    Y = X.copy()
    t = 1.0
    best_X = X.copy()
    initial_obj, _, _ = objective(
        X,
        dataset.train_rows,
        dataset.train_cols,
        dataset.train_vals,
        lambda_value,
        mu,
    )
    best_obj = float(initial_obj)
    rows: List[Dict[str, object]] = [
        {
            "iteration": 0,
            "objective": float(initial_obj),
            "best_objective": float(initial_obj),
            "grad_map_norm": np.nan,
            "rank_estimate": 0,
            "wall_time": 0.0,
        }
    ]
    start_time = time.perf_counter()
    grad_map_norm = float("nan")
    rank_estimate = 0

    for iteration in range(1, int(max_iter) + 1):
        grad = full_gradient(
            Y,
            dataset.train_rows,
            dataset.train_cols,
            dataset.train_vals,
            mu,
        )
        X_next, _, rank_estimate = svt(Y - alpha * grad, alpha * lambda_value)
        current_obj, _, _ = objective(
            X_next,
            dataset.train_rows,
            dataset.train_cols,
            dataset.train_vals,
            lambda_value,
            mu,
        )
        if current_obj < best_obj:
            best_obj = float(current_obj)
            best_X = X_next.copy()

        if iteration == 1 or iteration % max(1, int(check_interval)) == 0 or iteration == int(max_iter):
            grad_at_x = full_gradient(
                X_next,
                dataset.train_rows,
                dataset.train_cols,
                dataset.train_vals,
                mu,
            )
            prox_at_x, _, _ = svt(X_next - alpha * grad_at_x, alpha * lambda_value)
            grad_map_norm = float(np.linalg.norm(X_next - prox_at_x, ord="fro") / alpha)
        rows.append(
            {
                "iteration": int(iteration),
                "objective": float(current_obj),
                "best_objective": float(best_obj),
                "grad_map_norm": float(grad_map_norm),
                "rank_estimate": int(rank_estimate),
                "wall_time": float(time.perf_counter() - start_time),
            }
        )
        if verbose_interval and iteration % int(verbose_interval) == 0:
            print(
                f"FISTA dataset={dataset.dataset_id} iter={iteration} "
                f"obj={current_obj:.9g} best={best_obj:.9g} "
                f"grad_map={grad_map_norm:.3e}",
                flush=True,
            )
        if iteration % max(1, int(check_interval)) == 0 and grad_map_norm <= tol:
            break

        t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
        Y = X_next + ((t - 1.0) / t_next) * (X_next - X)
        X = X_next
        t = t_next

    history = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    final_row = history.iloc[-1]
    metadata = {
        "method": "full_gradient_fista",
        "dataset_id": dataset.dataset_id,
        "dataset_hash": dataset.dataset_hash,
        "dataset_seed": int(dataset.dataset_seed),
        "mu": float(mu),
        "lambda_value": float(lambda_value),
        "L": float(L),
        "alpha": float(alpha),
        "max_iter": int(max_iter),
        "tol": float(tol),
        "check_interval": int(check_interval),
        "best_objective": float(best_obj),
        "last_objective": float(final_row["objective"]),
        "grad_map_norm": float(final_row["grad_map_norm"]),
        "iters_run": int(final_row["iteration"]),
        "rank_estimate": int(final_row["rank_estimate"]),
        "wall_time": float(final_row["wall_time"]),
    }
    return best_X, metadata, history

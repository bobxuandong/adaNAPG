"""Matrix iteration loop and evaluation used by the experiment runner."""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from baselines import ip, lisa, proximal_gradient
from .adanapg import adaptive_sample, nesterov_next
from .data import MatrixCompletionDataset
from .problem import EPS, full_gradient, objective, rel_error, rmse_on_entries, sample_batch_stats, svt


UNACCELERATED_BASELINE_METHODS = {"FIX", "POLY", "GEOM", "IP", "LISA", "NORM"}


def theory_eta(alpha: float, L: float, theta: float, nu: float) -> Dict[str, object]:
    r = theta * theta + nu * nu
    if r >= 1.0:
        eta = float("nan")
        eta_alt = float("nan")
    else:
        denom = 1.0 - math.sqrt(r)
        eta = alpha * (1.0 - L * alpha / 2.0) - alpha * r / denom
        eta_alt = alpha * (1.0 - L * alpha / 2.0) - alpha * r / (denom * denom)
    return {
        "r": float(r),
        "eta": float(eta),
        "eta_alt": float(eta_alt),
        "theory_valid_eta": bool(np.isfinite(eta) and eta > 0.0),
        "theory_valid_eta_alt": bool(np.isfinite(eta_alt) and eta_alt > 0.0),
    }


def evaluate_solution(
    X: np.ndarray,
    dataset: MatrixCompletionDataset,
    lambda_value: float,
    mu: float,
    iteration: int,
    K: int,
    cumulative_samples: int,
    gmap_norm_sq: float,
    rank_estimate: int,
    wall_time: float,
    run_config: Dict[str, object],
    accepted_parallel_ratio: float = 0.0,
    accepted_perp_ratio: float = 0.0,
    step_alpha: Optional[float] = None,
    monotone_restart: bool = False,
    backtrack_count: int = 0,
    monotone_candidate_objective: float = float("nan"),
) -> Dict[str, object]:
    total, smooth, nuclear = objective(
        X,
        dataset.train_rows,
        dataset.train_cols,
        dataset.train_vals,
        lambda_value,
        mu,
    )
    f_star_value = run_config.get("f_star", float("nan"))
    try:
        f_star = float(f_star_value)
    except (TypeError, ValueError):
        f_star = float("nan")
    if np.isfinite(f_star):
        relative_gap_to_f_star = max((float(total) - f_star) / max(abs(f_star), EPS), 0.0)
    else:
        relative_gap_to_f_star = float("nan")
    relative_gap_stop_value = run_config.get("relative_gap_stop", float("nan"))
    try:
        relative_gap_stop = float(relative_gap_stop_value)
    except (TypeError, ValueError):
        relative_gap_stop = float("nan")
    return {
        "run_id": run_config["run_id"],
        "setting_id": run_config["setting_id"],
        "dataset_id": dataset.dataset_id,
        "dataset_seed": dataset.dataset_seed,
        "algo_seed": int(run_config["algo_seed"]),
        "method": run_config["method"],
        "case": run_config["case"],
        "iteration": int(iteration),
        "K": int(K),
        "cumulative_samples": int(cumulative_samples),
        "objective": float(total),
        "f_star": float(f_star),
        "relative_gap_to_f_star": float(relative_gap_to_f_star),
        "relative_gap_stop": float(relative_gap_stop),
        "smooth_loss": float(smooth),
        "nuclear_norm": float(nuclear),
        "train_rmse": rmse_on_entries(X, dataset.train_rows, dataset.train_cols, dataset.train_vals),
        "val_rmse": rmse_on_entries(X, dataset.val_rows, dataset.val_cols, dataset.val_vals),
        "test_rmse": rmse_on_entries(X, dataset.test_rows, dataset.test_cols, dataset.test_vals),
        "rel_error_to_M_star": rel_error(X, dataset.M_star),
        "rank_estimate": int(rank_estimate),
        "gmap_norm_sq": float(gmap_norm_sq),
        "wall_time": float(wall_time),
        "accepted_parallel_ratio": float(accepted_parallel_ratio),
        "accepted_perp_ratio": float(accepted_perp_ratio),
        "step_alpha": float(step_alpha) if step_alpha is not None else float("nan"),
        "monotone_restart": bool(monotone_restart),
        "backtrack_count": int(backtrack_count),
        "monotone_candidate_objective": float(monotone_candidate_objective),
        "theta": float(run_config.get("theta", 0.0) or 0.0),
        "nu": float(run_config.get("nu", 0.0) or 0.0),
        "K_min": int(run_config.get("K_min", 0) or 0),
        "eta": float(run_config.get("eta", float("nan"))),
        "eta_alt": float(run_config.get("eta_alt", float("nan"))),
        "theory_valid_eta": bool(run_config.get("theory_valid_eta", False)),
        "theory_valid_eta_alt": bool(run_config.get("theory_valid_eta_alt", False)),
        "update_rule": str(
            run_config.get(
                "update_rule",
                default_update_rule(str(run_config.get("method_family", ""))),
            )
        ),
    }


def default_update_rule(method_family: str) -> str:
    if method_family in UNACCELERATED_BASELINE_METHODS:
        return "proximal_gradient"
    return "accelerated"


def uses_nesterov_acceleration(method_family: str, run_config: Dict[str, object]) -> bool:
    update_rule = str(run_config.get("update_rule", default_update_rule(method_family))).lower()
    if update_rule in {"proximal_gradient", "pg", "unaccelerated", "none"}:
        return False
    if update_rule in {"accelerated", "napg", "fista", "nesterov"}:
        return True
    raise ValueError(f"Unknown update_rule {update_rule!r} for method family {method_family}")


def bool_config_value(params: Dict[str, object], run_config: Dict[str, object], name: str, default: bool = False) -> bool:
    value = params.get(name, run_config.get(name, default))
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def float_config_value(params: Dict[str, object], run_config: Dict[str, object], name: str, default: float) -> float:
    return float(params.get(name, run_config.get(name, default)))


def int_config_value(params: Dict[str, object], run_config: Dict[str, object], name: str, default: int) -> int:
    return int(params.get(name, run_config.get(name, default)))


def norm_adaptive_step(
    Y: np.ndarray,
    K_start: int,
    gamma: float,
    dataset: MatrixCompletionDataset,
    mu: float,
    alpha: float,
    lambda_value: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    m = len(dataset.train_vals)
    K = int(max(2, min(K_start, m)))
    for _ in range(30):
        stats = sample_batch_stats(
            Y,
            K,
            dataset,
            mu,
            alpha,
            lambda_value,
            rng,
        )
        denom = max(float(gamma) * max(float(stats["Ghat_norm_sq"]), EPS) / 2.0, EPS)
        required = int(math.ceil(float(stats["variance_trace"]) / denom))
        if required <= K or K >= m:
            stats["K"] = K
            return stats
        K = int(max(K + 1, min(required, m)))
    stats["K"] = K
    return stats


def run_matrix_completion_method(dataset: MatrixCompletionDataset, run_config: Dict[str, object]) -> Tuple[pd.DataFrame, Dict[str, object]]:
    rng = np.random.default_rng(int(run_config["algo_seed"]))
    method_family = str(run_config["method_family"])
    params = dict(run_config.get("method_parameters", {}))
    max_iter = int(run_config["max_iter"])
    mu = float(run_config["mu"])
    alpha = float(run_config["alpha"])
    lambda_value = float(run_config["lambda_value"])
    m = len(dataset.train_vals)
    X = np.zeros((dataset.d1, dataset.d2), dtype=float)
    Y = X.copy()
    t = 1.0
    K_current = int(run_config.get("K_min", params.get("K0", params.get("K", 1))) or 1)
    cumulative_samples = 0
    gradient_budget = run_config.get("gradient_budget")
    track_work = method_family == "adaNAPG" and gradient_budget is not None
    gradient_evaluations = prox_evaluations = 0
    start_time = time.perf_counter()
    rows: List[Dict[str, object]] = [
        evaluate_solution(
            X,
            dataset,
            lambda_value,
            mu,
            iteration=0,
            K=0,
            cumulative_samples=0,
            gmap_norm_sq=0.0,
            rank_estimate=0,
            wall_time=0.0,
            run_config=run_config,
        )
    ]
    if track_work:
        rows[0].update(gradient_evaluations=0, prox_evaluations=0, pilot_size=0,
                       step_gradient_evaluations=0, step_prox_evaluations=0)

    for iteration in range(1, max_iter + 1):
        pilot_size = K_current
        step_alpha = alpha
        monotone_restart = False
        backtrack_count = 0
        monotone_candidate_objective = float("nan")
        if method_family == "adaNAPG":
            stats = adaptive_sample(
                Y,
                K_current,
                float(run_config["theta"]),
                float(run_config["nu"]),
                dataset,
                mu,
                alpha,
                lambda_value,
                rng,
            )
            step_gradient_evaluations = int(stats["gradient_evaluations"])
            step_prox_evaluations = int(stats["prox_evaluations"])
            X_next = stats["X_candidate"]
            K_current = int(stats["K"])
            monotone_candidate_objective, _, _ = objective(
                X_next,
                dataset.train_rows,
                dataset.train_cols,
                dataset.train_vals,
                lambda_value,
                mu,
            )
            if bool_config_value(params, run_config, "stabilize", False):
                previous_objective = float(rows[-1]["objective"])
                monotone_tol = float_config_value(params, run_config, "monotone_tol", 0.0)
                if (
                    not np.isfinite(monotone_candidate_objective)
                    or monotone_candidate_objective > previous_objective * (1.0 + monotone_tol)
                ):
                    monotone_restart = True
                    step_alpha = alpha
                    stats = adaptive_sample(
                        X,
                        K_current,
                        float(run_config["theta"]),
                        float(run_config["nu"]),
                        dataset,
                        mu,
                        alpha,
                        lambda_value,
                        rng,
                    )
                    step_gradient_evaluations += int(stats["gradient_evaluations"])
                    step_prox_evaluations += int(stats["prox_evaluations"])
                    K_current = int(stats["K"])
                    backtrack_beta = float_config_value(params, run_config, "backtrack_beta", 0.5)
                    max_backtracks = int_config_value(params, run_config, "max_backtracks", 12)
                    accepted = False
                    for _ in range(max_backtracks + 1):
                        candidate, _, rank_estimate = svt(X - step_alpha * stats["hgrad"], step_alpha * lambda_value)
                        step_prox_evaluations += 1
                        candidate_objective, _, _ = objective(
                            candidate,
                            dataset.train_rows,
                            dataset.train_cols,
                            dataset.train_vals,
                            lambda_value,
                            mu,
                        )
                        monotone_candidate_objective = float(candidate_objective)
                        if (
                            np.isfinite(candidate_objective)
                            and candidate_objective <= previous_objective * (1.0 + monotone_tol)
                        ):
                            Ghat = (X - candidate) / max(step_alpha, EPS)
                            stats["X_candidate"] = candidate
                            stats["Ghat"] = Ghat
                            stats["Ghat_norm_sq"] = float(np.sum(Ghat * Ghat))
                            stats["rank"] = int(rank_estimate)
                            X_next = candidate
                            accepted = True
                            break
                        backtrack_count += 1
                        step_alpha *= backtrack_beta
                    if not accepted:
                        X_next = X.copy()
                        stats["X_candidate"] = X_next
                        stats["Ghat"] = np.zeros_like(X)
                        stats["Ghat_norm_sq"] = 0.0
                        stats["rank"] = int(rows[-1]["rank_estimate"])
                        monotone_candidate_objective = previous_objective
                        step_alpha = 0.0
        elif method_family == "NORM":
            stats = norm_adaptive_step(
                Y,
                K_current,
                float(params.get("gamma", 0.5)),
                dataset,
                mu,
                alpha,
                lambda_value,
                rng,
            )
            X_next = stats["X_candidate"]
            K_current = int(stats["K"])
        elif method_family == "IP":
            stats = ip.matrix_step(
                Y,
                K_current,
                float(params.get("beta", 0.5)),
                dataset,
                mu,
                alpha,
                lambda_value,
                rng,
            )
            X_next = stats["X_candidate"]
            K_current = int(stats["K"])
        elif method_family == "LISA":
            epsilon0 = float(params.get("epsilon0", 1.0))
            decay = float(params.get("decay", 0.99))
            epsilon = epsilon0 * (decay ** max(iteration - 1, 0))
            stats = lisa.matrix_step(
                Y,
                K_current,
                epsilon,
                dataset,
                mu,
                alpha,
                lambda_value,
                rng,
            )
            X_next = stats["X_candidate"]
            K_current = int(stats["K"])
        elif method_family == "FULL":
            grad = full_gradient(Y, dataset.train_rows, dataset.train_cols, dataset.train_vals, mu)
            X_next, _, rank_estimate = svt(Y - alpha * grad, alpha * lambda_value)
            Ghat = (Y - X_next) / alpha
            stats = {
                "X_candidate": X_next,
                "Ghat_norm_sq": float(np.sum(Ghat * Ghat)),
                "rank": rank_estimate,
                "K": m,
                "accepted_parallel_ratio": 0.0,
                "accepted_perp_ratio": 0.0,
            }
            K_current = m
        else:
            stats = proximal_gradient.matrix_step(
                Y, dataset, method_family, iteration, params, mu, alpha, lambda_value, rng,
                theta=float(run_config.get("theta", 1.0) or 1.0),
                nu=float(run_config.get("nu", 1.0) or 1.0),
            )
            X_next = stats["X_candidate"]
            K_current = int(stats["K"])

        if uses_nesterov_acceleration(method_family, run_config):
            if monotone_restart:
                Y = X_next.copy()
                t = 1.0
            else:
                Y, t = nesterov_next(Y, X, X_next, t, alpha, mu)
        else:
            Y = X_next.copy()
            t = 1.0
        X = X_next
        cumulative_samples += K_current
        record = evaluate_solution(
            X,
            dataset,
            lambda_value,
            mu,
            iteration=iteration,
            K=K_current,
            cumulative_samples=cumulative_samples,
            gmap_norm_sq=float(stats["Ghat_norm_sq"]),
            rank_estimate=int(stats["rank"]),
            wall_time=time.perf_counter() - start_time,
            run_config=run_config,
            accepted_parallel_ratio=float(stats.get("accepted_parallel_ratio", 0.0)),
            accepted_perp_ratio=float(stats.get("accepted_perp_ratio", 0.0)),
            step_alpha=step_alpha,
            monotone_restart=monotone_restart,
            backtrack_count=backtrack_count,
            monotone_candidate_objective=monotone_candidate_objective,
        )
        if track_work:
            gradient_evaluations += step_gradient_evaluations
            prox_evaluations += step_prox_evaluations
            record.update(gradient_evaluations=gradient_evaluations, prox_evaluations=prox_evaluations,
                          pilot_size=pilot_size, step_gradient_evaluations=step_gradient_evaluations,
                          step_prox_evaluations=step_prox_evaluations)
        rows.append(record)
        if track_work and gradient_evaluations >= gradient_budget:
            break
        relative_gap_stop = run_config.get("relative_gap_stop")
        if relative_gap_stop is not None:
            try:
                stop_value = float(relative_gap_stop)
            except (TypeError, ValueError):
                stop_value = float("nan")
            current_gap = float(record.get("relative_gap_to_f_star", float("nan")))
            if np.isfinite(stop_value) and np.isfinite(current_gap) and current_gap <= stop_value:
                break

    iter_log = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    final_metrics = compute_final_metrics(iter_log, m=m, K_min=int(run_config.get("K_min", 0) or 0))
    return iter_log, final_metrics


def compute_final_metrics(iter_log: pd.DataFrame, m: int, K_min: int) -> Dict[str, object]:
    usable = iter_log[iter_log["iteration"] > 0].copy()
    final = iter_log.iloc[-1]
    if usable.empty:
        usable = iter_log.copy()
    K = usable["K"].to_numpy(dtype=float)
    window = max(1, int(math.ceil(0.1 * len(K))))
    K_start_median = float(np.median(K[:window])) if len(K) else 0.0
    K_end_median = float(np.median(K[-window:])) if len(K) else 0.0
    K_growth_ratio = float(K_end_median / max(K_start_median, 1.0))
    K_unique_count = int(len(np.unique(K))) if len(K) else 0
    K_change_rate = float(np.mean(K[1:] != K[:-1])) if len(K) > 1 else 0.0
    K_min_fraction = float(np.mean(K == K_min)) if len(K) and K_min else 0.0
    K_max_fraction = float(np.mean(K == m)) if len(K) else 0.0
    restarts = (
        usable["monotone_restart"].astype(bool).to_numpy()
        if "monotone_restart" in usable.columns
        else np.zeros(len(usable), dtype=bool)
    )
    backtracks = (
        usable["backtrack_count"].to_numpy(dtype=float)
        if "backtrack_count" in usable.columns
        else np.zeros(len(usable), dtype=float)
    )
    step_alpha = (
        usable["step_alpha"].to_numpy(dtype=float)
        if "step_alpha" in usable.columns
        else np.asarray([], dtype=float)
    )
    finite_step_alpha = step_alpha[np.isfinite(step_alpha) & (step_alpha > 0.0)]
    unstable = bool(
        not np.isfinite(float(final["objective"]))
        or not np.isfinite(float(final["test_rmse"]))
        or float(final["objective"]) > 1e20
    )
    reason = "" if not unstable else "nonfinite_or_extreme_metric"
    relative_gap_to_f_star = (
        usable["relative_gap_to_f_star"].to_numpy(dtype=float)
        if "relative_gap_to_f_star" in usable.columns
        else np.asarray([], dtype=float)
    )
    finite_relative_gaps = relative_gap_to_f_star[np.isfinite(relative_gap_to_f_star)]
    relative_gap_stop = float("nan")
    hit_relative_gap_stop = False
    iterations_to_relative_gap_stop = -1
    samples_to_relative_gap_stop = -1
    if "relative_gap_stop" in usable.columns:
        stop_values = usable["relative_gap_stop"].to_numpy(dtype=float)
        finite_stops = stop_values[np.isfinite(stop_values)]
        if len(finite_stops):
            relative_gap_stop = float(finite_stops[-1])
            hit_rows = usable[
                np.isfinite(usable["relative_gap_to_f_star"].to_numpy(dtype=float))
                & (usable["relative_gap_to_f_star"].to_numpy(dtype=float) <= relative_gap_stop)
            ]
            if not hit_rows.empty:
                first_hit = hit_rows.iloc[0]
                hit_relative_gap_stop = True
                iterations_to_relative_gap_stop = int(first_hit["iteration"])
                samples_to_relative_gap_stop = int(first_hit["cumulative_samples"])
    return {
        "final_objective": float(final["objective"]),
        "best_objective": float(iter_log["objective"].min()),
        "final_train_rmse": float(final["train_rmse"]),
        "final_val_rmse": float(final["val_rmse"]),
        "final_test_rmse": float(final["test_rmse"]),
        "best_test_rmse": float(iter_log["test_rmse"].min()),
        "final_rel_error": float(final["rel_error_to_M_star"]),
        "best_rel_error": float(iter_log["rel_error_to_M_star"].min()),
        "final_rank": int(final["rank_estimate"]),
        "total_samples": int(final["cumulative_samples"]),
        "total_iterations": int(final["iteration"]),
        "wall_time": float(final["wall_time"]),
        "f_star": float(final["f_star"]) if "f_star" in final.index and np.isfinite(float(final["f_star"])) else float("nan"),
        "final_relative_gap_to_f_star": (
            float(final["relative_gap_to_f_star"])
            if "relative_gap_to_f_star" in final.index and np.isfinite(float(final["relative_gap_to_f_star"]))
            else float("nan")
        ),
        "best_relative_gap_to_f_star": float(np.min(finite_relative_gaps)) if len(finite_relative_gaps) else float("nan"),
        "relative_gap_stop": float(relative_gap_stop),
        "hit_relative_gap_stop": bool(hit_relative_gap_stop),
        "iterations_to_relative_gap_stop": int(iterations_to_relative_gap_stop),
        "samples_to_relative_gap_stop": int(samples_to_relative_gap_stop),
        "unstable_flag": unstable,
        "instability_reason": reason,
        "K_start_median": K_start_median,
        "K_end_median": K_end_median,
        "K_growth_ratio": K_growth_ratio,
        "K_unique_count": K_unique_count,
        "K_change_rate": K_change_rate,
        "K_min_fraction": K_min_fraction,
        "K_max_fraction": K_max_fraction,
        "monotone_restart_count": int(np.sum(restarts)),
        "monotone_restart_fraction": float(np.mean(restarts)) if len(restarts) else 0.0,
        "total_backtracks": int(np.sum(backtracks)) if len(backtracks) else 0,
        "max_backtracks": int(np.max(backtracks)) if len(backtracks) else 0,
        "min_step_alpha": float(np.min(finite_step_alpha)) if len(finite_step_alpha) else 0.0,
        "mean_step_alpha": float(np.mean(finite_step_alpha)) if len(finite_step_alpha) else 0.0,
    }

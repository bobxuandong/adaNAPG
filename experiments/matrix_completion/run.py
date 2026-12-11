"""Generate the paper instance and run its six comparison methods."""

import numpy as np

from baselines.bg_apg import AdaptiveStep, trajectory
from ..common import make_trace, write_results
from . import problem
from .data import DATA, DATASET_ID, load_dataset
from .fista import fista_oracle
from .solver import run_matrix_completion_method


ALGORITHM_SEED = 0
STEP_SIZE = 0.03
LAMBDA_SCALE = 0.05
INITIAL_BATCH = 256
METHODS = {
    "adaNAPG": {"theta": 0.3, "nu": 2.0, "stabilize": True, "backtrack_beta": 0.5, "max_backtracks": 12},
    "FIX": {"K": 256},
    "IP": {"K0": INITIAL_BATCH, "beta": 0.2},
    "LISA": {"K0": INITIAL_BATCH, "epsilon0": 3000.0, "decay": 0.95},
    "POLY": {"K0": INITIAL_BATCH, "gamma2": 0.1},
}
BG = {"eta": 0.1, "alpha": 0.0005, "seed": ALGORITHM_SEED}



def bg_trace(data, penalty, iterations):
    rows, cols, values = data.train_rows, data.train_cols, data.train_vals
    n = len(values)
    alpha = BG["alpha"]

    def gradient(y, indices, estimate_variance):
        if indices is None:
            return problem.full_gradient(y, rows, cols, values, mu=0), 0.0
        rr, cc = rows[indices], cols[indices]
        residual = n * (y[rr, cc] - values[indices])
        mean = np.zeros_like(y)
        np.add.at(mean, (rr, cc), residual / len(indices))
        variance = 0.0
        if estimate_variance:
            variance = max(0.0, float(residual @ residual - len(indices) * np.sum(mean**2))) / (len(indices) - 1)
        return mean, variance

    def objective(x):
        return problem.objective(x, rows, cols, values, penalty, mu=0)[0]

    def prox(x):
        return problem.svt(x, alpha * penalty)[0]

    sampler = AdaptiveStep(n, INITIAL_BATCH, BG["eta"], np.random.default_rng(BG["seed"]))
    objectives, batches, work = trajectory(
        np.zeros_like(data.M_star), sampler, gradient, prox, objective,
        alpha=alpha, mu=0, iterations=iterations,
    )
    return make_trace(objectives, batches).assign(gradient_evaluations=work)


def run(path, output, args):
    dataset = load_dataset(path)
    iterations = 5 if args.smoke else 500
    oracle_iterations = 12 if args.smoke else 1000
    penalty = LAMBDA_SCALE * dataset.lambda_max
    _, reference, history = fista_oracle(dataset, penalty, mu=0, max_iter=oracle_iterations, verbose_interval=200)
    output.mkdir(parents=True, exist_ok=True)
    history.to_csv(output / "fista.csv", index=False)
    f_star = reference["best_objective"]
    traces = {}
    settings = {}
    for method, parameters in METHODS.items():
        update = "nesterov" if method == "adaNAPG" else "proximal_gradient"
        print(f"Matrix completion: {method}", flush=True)
        config = {
            "run_id": method,
            "setting_id": "auto_0f21975bda",
            "case": "convex",
            "method": method,
            "method_family": method,
            "method_parameters": parameters,
            "update_rule": update,
            "K_min": INITIAL_BATCH,
            "algo_seed": ALGORITHM_SEED,
            "max_iter": iterations,
            "alpha": STEP_SIZE,
            "mu": 0.0,
            "L": 1.0,
            "lambda_value": penalty,
            "f_star_fista": f_star,
            "theta": parameters.get("theta", 0.0),
            "nu": parameters.get("nu", 0.0),
        }
        log, _ = run_matrix_completion_method(dataset, config)
        traces[method] = log[["iteration", "objective", "K", "cumulative_samples", "val_rmse", "test_rmse"]].rename(columns={"K": "batch_size"})
        settings[method] = config
    print("Matrix completion: BG-APG", flush=True)
    traces["BG-APG"] = bg_trace(dataset, penalty, iterations)
    settings["BG-APG"] = {**BG, "K0": INITIAL_BATCH, "mu": 0.0}
    write_results(output, "matrix_completion_cvx_relative_gap_paired", traces, {
        "data": {**DATA, "id": DATASET_ID},
        "lambda_scale": LAMBDA_SCALE,
        "lambda_value": penalty,
        "iterations": iterations,
        "fista_iterations": reference["iters_run"],
        "reference_objective": f_star,
        "methods": settings,
    }, reference=f_star)

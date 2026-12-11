"""Regularized inventory optimization on the Wang–Hong supply network."""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np

from baselines.proximal_gradient import inventory_step
from ..common import make_trace, write_results
from .adanapg import adaptive_step, nesterov_next
from .problem import Simulator


STEP_SIZE = 5e-7
PENALTY = 7e6
THETA = 0.01
NU = 0.1
SEED = 0



def run_method(simulate, x0, iterations, initial_batch, batch_cap, evaluation_paths, *, adaptive):
    point = extrapolated = x0
    momentum = 0.1
    batch = initial_batch
    next_seed = SEED
    evaluation_seeds = range(1_000_000, 1_000_000 + evaluation_paths)

    def objective(x):
        evaluations = simulate(x, evaluation_seeds, gradient=False)
        return np.mean(evaluations, dtype=float) + PENALTY * np.abs(x).sum(dtype=float)

    objectives = [objective(point)]
    batches = [0]
    for iteration in range(1, iterations + 1):
        if adaptive:
            new_point, batch = adaptive_step(
                extrapolated, simulate, next_seed, batch, batch_cap, STEP_SIZE, PENALTY, THETA, NU,
            )
            extrapolated, momentum = nesterov_next(point, new_point, momentum)
        else:
            new_point = inventory_step(point, simulate, range(next_seed, next_seed + batch), STEP_SIZE, PENALTY)
        next_seed += batch
        point = new_point
        objectives.append(objective(point))
        batches.append(batch)
        if iteration % 20 == 0:
            print(f"  iteration={iteration} batch={batch} objective={objectives[-1]:.6g}", flush=True)
    return make_trace(objectives, batches)


def init_worker(path, periods):
    global simulator
    simulator = Simulator(path, periods)


def simulate_one(stock, gradient, seed):
    return simulator.simulate(stock, seed, gradient=gradient)


def run(path, output, args):
    periods = 8 if args.smoke else 50
    iterations = 2 if args.smoke else 200
    evaluation_paths = 4 if args.smoke else 30
    adaptive_batch = 4 if args.smoke else 50
    batch_cap = 16 if args.smoke else 1000
    batches = {"adaNAPG": adaptive_batch, "FIX50": 50, "FIX100": 100}
    x0 = np.random.default_rng(SEED).normal(0, 10, size=1000).astype(np.float32)

    def run_all(simulate):
        traces = {}
        for method, batch in batches.items():
            print(f"Inventory: {method}", flush=True)
            traces[method] = run_method(
                simulate, x0, iterations, batch, batch_cap, evaluation_paths,
                adaptive=(method == "adaNAPG"),
            )
        return traces

    if args.workers == 1:
        local_simulator = Simulator(path, periods)

        def simulate(stock, seeds, *, gradient):
            return [local_simulator.simulate(stock, seed, gradient=gradient) for seed in seeds]

        traces = run_all(simulate)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker,
                                 initargs=(path, periods)) as pool:
            def simulate(stock, seeds, *, gradient):
                return list(pool.map(partial(simulate_one, stock, gradient), seeds, chunksize=4))

            traces = run_all(simulate)
    write_results(output, "inventory_objective_paired", traces, {
        "seed": SEED,
        "periods": periods,
        "iterations": iterations,
        "step_size": STEP_SIZE,
        "lambda_l1": PENALTY,
        "evaluation_paths_per_iteration": evaluation_paths,
        "initial_batch_by_method": batches,
        "adaptive_batch_cap": batch_cap,
        "theta": THETA,
        "nu": NU,
    })

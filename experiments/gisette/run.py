"""Run the convex and strongly convex GISETTE comparisons."""

from functools import partial

import numpy as np
import pandas as pd
import torch

from baselines import ip, lisa, proximal_gradient
from baselines.bg_apg import AdaptiveStep, trajectory
from ..common import make_trace, write_results
from .adanapg import adaNAPG
from .data import ASSETS, load_data
from .fista import fista, objective
from .problem import SoftThresholding, logistic, sampled_gradient, sampled_gradient_mean


INITIAL_POINT = ASSETS / "initial_point.npy"
SEED = 20260612
INITIAL_BATCH = 2
METHODS = {
    "cvx": {
        "adaNAPG": (adaNAPG, {"lr": 0.003, "theta": 0.5, "nv": 3.0, "q": 0.0,
                             "pi": (5**0.5 - 1) / 2, "lr_warmup_samples": 512, "min_lr_factor": 0.05}),
        "FIX": (partial(proximal_gradient.run_gisette, method="FIX"), {"lr": 0.01, "K": 256}),
        "IP": (ip.run_gisette, {"lr": 0.01, "beta": 1.5}),
        "LISA": (lisa.run_gisette, {"alpha": 1.0, "beta": 0.5, "epsilon0": 100}),
        "POLY": (partial(proximal_gradient.run_gisette, method="POLY"), {"lr": 0.01, "gamma": 0.01}),
    },
    "sc": {
        "adaNAPG": (adaNAPG, {"lr": 0.04, "theta": 0.5, "nv": 3.0, "q": 1.0, "pi": 1.0,
                             "stabilize": True, "lr_warmup_samples": 5600, "min_lr_factor": 0.01}),
        "FIX": (partial(proximal_gradient.run_gisette, method="FIX"), {"lr": 0.002, "K": 256}),
        "IP": (ip.run_gisette, {"lr": 0.002, "beta": 1.5}),
        "LISA": (lisa.run_gisette, {"alpha": 1.0, "beta": 0.5, "epsilon0": 10000}),
        "GEOM": (partial(proximal_gradient.run_gisette, method="GEOM"), {"lr": 0.002, "gamma": 0.05}),
    },
}
BG = {
    "cvx": {"eta": 0.1, "alpha_times_L": 0.9, "seed": 20260617},
    "sc": {"eta": 0.1, "alpha_times_L": 0.55, "seed": SEED},
}


def bg_trace(data, x0, ridge, penalty, alpha, settings, iterations):
    features, labels = data["full_train_feature"], data["full_train_label"]

    def gradient(y, indices, estimate_variance):
        if indices is None:
            return sampled_gradient_mean(y, features, labels, ridge), 0.0
        indices = torch.as_tensor(indices, device=features.device)
        x, z = features[indices], labels[indices]
        if not estimate_variance:
            return sampled_gradient_mean(y, x, z, ridge), 0.0
        components = sampled_gradient(y, x, z, ridge)
        mean = components.mean(dim=0)
        return mean, float((components - mean).square().sum()) / (len(indices) - 1)

    def value(x):
        return logistic(x, features, labels) + penalty * x.abs().sum() + ridge * x.square().sum()

    def prox(x):
        return SoftThresholding(x, alpha * penalty)

    sampler = AdaptiveStep(len(labels), INITIAL_BATCH, settings["eta"], np.random.default_rng(settings["seed"]))
    objectives, batches, work = trajectory(
        x0, sampler, gradient, prox, value,
        alpha=alpha, mu=2 * ridge, iterations=iterations,
    )
    return make_trace(objectives, batches).assign(gradient_evaluations=work)


def run(path, output, args):
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable. Use --device cpu.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Use --device cpu.")
    torch.set_num_threads(args.threads)
    data = load_data(path, args.device)
    features, labels = data["full_train_feature"], data["full_train_label"]
    x0 = torch.from_numpy(np.load(INITIAL_POINT, allow_pickle=False)).to(args.device)
    n = len(labels)
    iterations = 5 if args.smoke else 5000
    oracle_iterations = 12 if args.smoke else 20000

    for regime, methods in METHODS.items():
        torch.manual_seed(SEED)
        penalty = 1.0 / n
        ridge = penalty if regime == "sc" else 0.0
        directory = output / regime
        directory.mkdir(parents=True, exist_ok=True)
        print(f"GISETTE {regime}: FISTA reference", flush=True)
        reference = fista(
            data, ridge, penalty, x0, max_iter=oracle_iterations, tol=1e-7,
            verbose_interval=2000, check_interval=250,
        )
        pd.DataFrame({
            "iteration": reference["Step"],
            "objective": reference["Obj"],
            "best_objective": reference["Best_obj"],
        }).to_csv(directory / "fista.csv", index=False)
        initial = float(objective(x0, features, labels, ridge, penalty))
        traces, settings = {}, {}
        for method, (solver, params) in methods.items():
            print(f"GISETTE {regime}: {method}", flush=True)
            torch.manual_seed(SEED)
            # The original seed was set before the Gaussian initial point was drawn.
            torch.randn_like(x0)
            options = params if method == "FIX" else {**params, "K0": INITIAL_BATCH, "K_max": n}
            result = solver(
                **data, X0=x0, lam1=ridge, lam2=penalty, max_iter=iterations,
                verbose=True, verbose_interval=1000, **options,
            )
            traces[method] = make_trace([initial, *result["Obj"]], [0, *result["Sample_size"]])
            settings[method] = options
        print(f"GISETTE {regime}: BG-APG", flush=True)
        bg = BG[regime]
        alpha = bg["alpha_times_L"] / reference["L"]
        traces["BG-APG"] = bg_trace(data, x0, ridge, penalty, alpha, bg, iterations)
        settings["BG-APG"] = {**bg, "alpha": alpha, "K0": INITIAL_BATCH}
        write_results(directory, f"gisette_{regime}_relative_gap_paired", traces, {
            "seed": SEED,
            "device": args.device,
            "training_size": n,
            "ridge": ridge,
            "lambda_l1": penalty,
            "iterations": iterations,
            "fista_iterations": reference["iters_run"],
            "reference_objective": reference["best_obj"],
            "methods": settings,
        }, reference=reference["best_obj"])

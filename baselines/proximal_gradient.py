"""FIX, POLY, and GEOM batch schedules and proximal-gradient updates."""

import math

import numpy as np


def polynomial_batch(epoch, initial_batch, growth, cap):
    return min(math.ceil(initial_batch * max(epoch, 1) ** (1.0 + growth)), cap)


def geometric_batch(epoch, initial_batch, growth, cap):
    if math.log(initial_batch) + epoch * math.log1p(growth) >= math.log(cap):
        return cap
    return min(math.ceil(initial_batch * (1.0 + growth) ** epoch), cap)


def run_gisette(
    full_train_feature, full_train_label, full_test_feature, full_test_label,
    lam1, lam2, X0, lr, max_iter, *, method, K=None, K0=None, K_max=None,
    gamma=0.0, verbose=False, verbose_interval=10,
):
    import torch

    from experiments.gisette.problem import (
        SoftThresholding, evaluate, random_sample, sampled_gradient_mean,
    )

    metrics = {
        "Obj": "obj",
        "Train_loss": "train_loss",
        "Train_acc": "train_acc",
        "Test_loss": "test_loss",
        "Test_acc": "test_acc",
        "Sparsity": "sparsity",
    }
    result = {name: [] for name in metrics}
    result.update(Sample_size=[], G_Norm=[])
    point = X0.clone()
    schedule = {"POLY": polynomial_batch, "GEOM": geometric_batch}.get(method)
    if method != "FIX" and schedule is None:
        raise ValueError(f"Unknown batch schedule {method!r}")
    for epoch in range(int(max_iter)):
        batch = K if method == "FIX" else schedule(epoch, K0, gamma, K_max)
        features, labels = random_sample(full_train_feature, full_train_label, batch)
        gradient = sampled_gradient_mean(point, features, labels, lam1)
        mapping = (point - SoftThresholding(point - lr * gradient, lam2 * lr)) / lr
        point = point - lr * mapping
        values = evaluate(
            point, full_train_feature, full_train_label, full_test_feature, full_test_label, lam1, lam2,
        )
        for name, key in metrics.items():
            result[name].append(values[key])
        result["Sample_size"].append(batch)
        result["G_Norm"].append(torch.norm(mapping, p=2).item())
        if verbose and epoch % verbose_interval == 0:
            print(f"epoch:{epoch}, K={batch}, objective value:{values['obj']}")

    return {"X": point.detach().cpu().numpy(), **result}


def matrix_step(point, dataset, method, iteration, params, mu, alpha, penalty, rng, *, theta, nu):
    from experiments.matrix_completion.problem import batch_gradient_and_adaptive_stats, sample_batch_indices

    size = len(dataset.train_vals)
    epoch = max(iteration - 1, 0)
    if method == "FIX":
        batch = min(int(params["K"]), size)
    elif method == "POLY":
        batch = polynomial_batch(epoch, int(params["K0"]), float(params["gamma2"]), size)
    elif method == "GEOM":
        batch = geometric_batch(epoch, int(params["K0"]), float(params["gamma1"]), size)
    else:
        raise ValueError(f"Unknown batch schedule {method!r}")
    indices = sample_batch_indices(rng, size, max(1, batch))
    return batch_gradient_and_adaptive_stats(
        point, indices, dataset.train_rows, dataset.train_cols, dataset.train_vals,
        size, mu, alpha, penalty, theta=theta, nu=nu,
    )


def inventory_step(point, simulate, seeds, step_size, penalty):
    from experiments.inventory_control.problem import proximal_update

    gradients = np.asarray(simulate(point, seeds, gradient=True))
    return proximal_update(point, gradients.mean(axis=0), step_size, penalty)

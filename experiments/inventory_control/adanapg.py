"""Adaptive batch sizing and Nesterov updates for inventory control."""

import numpy as np

from .problem import proximal_update


def requested_batch(gradients, mean, mapping, theta, nu):
    centered = gradients.astype(np.float64) - mean.astype(np.float64)
    mean_norm = np.linalg.norm(mean.astype(np.float64))
    projection = centered @ (mean / mean_norm) if mean_norm else np.zeros(len(centered))
    parallel = np.dot(projection, projection) / (len(gradients) - 1)
    total = np.sum(centered**2) / (len(gradients) - 1)
    target = max(parallel / theta**2, max(0.0, total - parallel) / nu**2)
    mapping_norm_sq = np.dot(mapping.astype(np.float64), mapping)
    if mapping_norm_sq == 0:
        return np.inf if target > 0 else len(gradients)
    return np.ceil(target / mapping_norm_sq)


def adaptive_step(point, simulate, first_seed, batch, batch_cap, step_size, penalty, theta, nu):
    gradients = np.asarray(simulate(point, range(first_seed, first_seed + batch), gradient=True))
    while True:
        mean = gradients.mean(axis=0)
        next_point = proximal_update(point, mean, step_size, penalty)
        if batch >= batch_cap:
            return next_point, batch
        mapping = (point - next_point) / step_size
        required = requested_batch(gradients, mean, mapping, theta, nu)
        if required <= batch:
            return next_point, batch
        grown = int(min(required, batch_cap))
        extra = simulate(point, range(first_seed + batch, first_seed + grown), gradient=True)
        gradients = np.concatenate((gradients, extra), axis=0)
        batch = grown


def nesterov_next(point, next_point, momentum):
    next_momentum = (np.sqrt(momentum**4 + 4 * momentum**2) - momentum**2) / 2
    beta = momentum * (1 - momentum) / (momentum**2 + next_momentum)
    return next_point + beta * (next_point - point), next_momentum

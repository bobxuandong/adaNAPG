"""Bollapragada and Gupta (2025), Algorithm 2.1 and Section 4 sampling."""

from dataclasses import dataclass
from math import ceil


@dataclass(frozen=True)
class Step:
    point: object
    batch_size: int
    pilot_size: int
    gradient_evaluations: int
    prox_evaluations: int


def convex_momentum(iteration):
    """Equation (3.11), evaluated after computing x_iteration."""
    return (iteration - 1) / (iteration + 2)


def required_batch_size(variance, mapping_norm_sq, eta, n_samples):
    """Sampled approximation to (2.6) with zero additive tolerance."""
    if variance <= 0.0:
        return 1
    threshold = (eta / 2.0) ** 2 * mapping_norm_sq
    if variance >= n_samples * threshold:
        return n_samples
    return ceil(variance / threshold)


class AdaptiveStep:
    """Choose a batch using the sample variance and a trial proximal step.

    ``gradient(y, indices, estimate_variance)`` returns the batch mean and
    the trace of the component-gradient sample covariance when requested.
    ``indices=None`` requests the exact finite-sum gradient.
    """

    def __init__(self, n_samples, initial_batch, eta, rng, *, nested=False):
        if n_samples < 2 or initial_batch < 2:
            raise ValueError("At least two observations are required to estimate variance")
        if not 0.0 < eta < 1.0:
            raise ValueError("eta must be in (0, 1)")
        self.n_samples = n_samples
        self.batch_size = min(initial_batch, n_samples)
        self.eta = eta
        self.rng = rng
        self.permutation = rng.permutation(n_samples) if nested else None

    def __call__(self, y, gradient, prox, alpha):
        n = self.n_samples
        pilot_size = self.batch_size
        if pilot_size == n:
            grad, _ = gradient(y, None, False)
            return Step(prox(y - alpha * grad), n, 0, n, 1)

        if self.permutation is None:
            pilot_indices = self.rng.integers(n, size=pilot_size)
        else:
            pilot_indices = self.permutation[:pilot_size]
        pilot_gradient, variance = gradient(y, pilot_indices, True)
        trial = prox(y - alpha * pilot_gradient)
        mapping = (y - trial) / alpha
        mapping_norm_sq = float((mapping * mapping).sum())
        required = required_batch_size(variance, mapping_norm_sq, self.eta, n)
        self.batch_size = max(pilot_size, required)

        if self.permutation is not None and self.batch_size == pilot_size:
            return Step(trial, self.batch_size, pilot_size, pilot_size, 1)

        if self.permutation is None:
            # A fresh update batch keeps the mean unbiased conditional on
            # both the iterate and the pilot-dependent batch size.
            indices = (None if self.batch_size == n
                       else self.rng.integers(n, size=self.batch_size))
            grad, _ = gradient(y, indices, False)
            evaluations = pilot_size + self.batch_size
        else:
            # Reuse component gradients on the fixed permutation's prefix.
            extra = self.permutation[pilot_size:self.batch_size]
            extra_gradient, _ = gradient(y, extra, False)
            grad = (pilot_size * pilot_gradient + len(extra) * extra_gradient) / self.batch_size
            evaluations = self.batch_size
        return Step(prox(y - alpha * grad), self.batch_size, pilot_size, evaluations, 2)


def trajectory(x0, sampler, gradient, prox, objective, *, alpha, mu, iterations):
    """Run Adaptive-II with the finite-sum oracle supplied by the experiment."""
    x = y = x0
    objectives = [float(objective(x))]
    batches = [0]
    work = [0]
    if mu > 0:
        root = (mu * alpha) ** 0.5
        beta_sc = (1 - root) / (1 + root)
    for iteration in range(1, iterations + 1):
        step = sampler(y, gradient, prox, alpha)
        beta = beta_sc if mu > 0 else convex_momentum(iteration)
        y = step.point + beta * (step.point - x)
        x = step.point
        objectives.append(float(objective(x)))
        batches.append(step.batch_size)
        work.append(step.gradient_evaluations)
    return objectives, batches, work

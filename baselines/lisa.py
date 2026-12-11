"""Variance-based LISA baselines for GISETTE and matrix completion."""

from __future__ import annotations

import math
from typing import Dict, TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from experiments.gisette.problem import OptResDict
    from experiments.matrix_completion.data import MatrixCompletionDataset


def gradient_variance_trace(grad, grad_mean, k):
    centered = grad - grad_mean
    return (centered * centered).sum() / (k * (k - 1))


def run_gisette(
    full_train_feature,
    full_train_label,
    full_test_feature,
    full_test_label,
    lam1,
    lam2,
    X0,
    max_iter,
    epsilon0,
    alpha,
    beta,
    K0,
    K_max,
    verbose = False,
    verbose_interval = 10,
):
    import torch

    from experiments.gisette.problem import SoftThresholding, logistic, random_sample, sampled_gradient


    Sample_size = [] # number of samples for each epoch
    Train_loss = [] # train loss for each epoch
    Train_acc = [] # train accuracy for each epoch
    Test_loss = [] # test loss for each epoch
    Test_acc = [] # test accuracy for each epoch
    Sparsity = []
    Obj = []
    G_Norm = []


    X = X0.clone()
    K = K0

    for epoch in range(int(max_iter)):
        epsilon = epsilon0 * (0.99**epoch)

        if verbose and epoch % verbose_interval == 0:

            print('Now run epoch {}, initial K={}\n'.format(epoch, K))
        sampled_feature, sampled_label = random_sample(full_train_feature, full_train_label, K)
        Grad = sampled_gradient(X, sampled_feature, sampled_label, lam1)
        estimated_grad = Grad.mean(dim=0) # 梯度估计
        V = gradient_variance_trace(Grad, estimated_grad, K)

        while (V > epsilon) and (K < K_max):
            target_K = min(K_max, max(K * V.item() / epsilon, K + 1))
            target_K = math.ceil(target_K)
            dK = target_K - K
            if dK <= 0:
                K = target_K
                break
            extra_feature, extra_label = random_sample(full_train_feature, full_train_label, dK)
            extra_grad = sampled_gradient(X, extra_feature, extra_label, lam1)
            sampled_feature = torch.cat([sampled_feature, extra_feature], 0)
            sampled_label = torch.cat([sampled_label, extra_label], 0)
            Grad = torch.cat([Grad, extra_grad], 0)
            K = target_K
            estimated_grad = Grad.mean(dim=0)
            V = gradient_variance_trace(Grad, estimated_grad, K)

        alpha_ = min(alpha / beta, 1.)
        smooth_obj = lambda W: logistic(W, sampled_feature, sampled_label) + lam1 * torch.norm(W, p=2) ** 2
        X_ = SoftThresholding(X - alpha_ * estimated_grad, lam2*alpha_)
        while smooth_obj(X_) > smooth_obj(X) + \
                torch.dot(estimated_grad, X_-X) + torch.dot(X_-X, X_-X) / (2*alpha_):
            alpha_ = alpha_ * beta
            X_ = SoftThresholding(X - alpha_ * estimated_grad, lam2 * alpha_)

        alpha = alpha_
        G = (X - SoftThresholding(X - alpha * estimated_grad, lam2 * alpha)) / alpha
        X = X_.clone()
        G_norm = torch.norm(G, p=2)
        train_loss = logistic(X, full_train_feature, full_train_label)
        obj = train_loss + lam2 * torch.norm(X, p=1) + lam1 * torch.norm(X, p=2)**2
        prob = 1 / (1 + torch.exp(torch.matmul(-full_train_feature, X)))  # prob of label=1
        Z = (prob > 0.5).to(torch.int)  # label = 1 if prob > 0.5  else 0
        Z = 2 * Z - 1  # label=0,1 to label=-1,1
        train_acc = torch.sum(Z == full_train_label.reshape(len(full_train_label))) / len(full_train_label)
        sparsity = 1 - torch.count_nonzero(X) / len(X)

        Sample_size.append(K)
        Train_acc.append(train_acc.item())
        Train_loss.append(train_loss.item())
        Obj.append(obj.item())
        Sparsity.append(sparsity.item())
        G_Norm.append(G_norm.item())

        test_loss = logistic(X, full_test_feature, full_test_label)
        prob = 1 / (1 + torch.exp(torch.matmul(-full_test_feature, X)))  # prob of label=1
        Z = (prob > 0.5).to(torch.int)  # label = 1 if prob > 0.5  else 0
        Z = 2 * Z - 1  # label=0,1 to label=-1,1
        test_acc = torch.sum(Z == full_test_label.reshape(len(full_test_label))) / len(full_test_label)
        Test_acc.append(test_acc.item())
        Test_loss.append(test_loss.item())
        # print('epoch:{}, train loss:{}, train accuracy:{}'.format(epoch, train_loss, acc))

        if verbose and epoch % verbose_interval == 0:
            print('epoch:{}, objective value:{}'.format(epoch, obj))

    res: OptResDict = {'X': X.to('cpu').detach().numpy(),
                       'Sample_size': Sample_size,
                       'Obj': Obj,
                       'G_Norm': G_Norm,
                       'Sparsity': Sparsity,
                        'Train_acc': Train_acc,
                        'Train_loss': Train_loss,
                        'Test_acc': Test_acc,
                        'Test_loss': Test_loss,
                        }
    return res


def matrix_step(
    Y: np.ndarray,
    K_start: int,
    epsilon: float,
    dataset: MatrixCompletionDataset,
    mu: float,
    alpha: float,
    lambda_value: float,
    rng: np.random.Generator,
) -> Dict[str, object]:
    from experiments.matrix_completion.problem import EPS, sample_batch_stats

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
        if stats["variance_trace"] <= epsilon or K >= m:
            stats["K"] = K
            stats["accepted_parallel_ratio"] = float(stats["variance_trace"] / (epsilon + EPS))
            stats["accepted_perp_ratio"] = 0.0
            return stats
        required = int(math.ceil(K * float(stats["variance_trace"]) / (epsilon + EPS)))
        K = int(max(K + 1, min(required, m)))
    stats["K"] = K
    return stats

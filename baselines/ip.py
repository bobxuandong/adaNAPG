"""Inner-product sampling baselines for GISETTE and matrix completion."""

from __future__ import annotations

import math
from typing import Dict, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from experiments.gisette.problem import OptResDict
    from experiments.matrix_completion.data import MatrixCompletionDataset


def run_gisette(
    full_train_feature,
    full_train_label,
    full_test_feature,
    full_test_label,
    X0,
    max_iter,
    lr,
    lam1,
    lam2,
    beta,
    K0,
    K_max,
    verbose = False,
    verbose_interval = 10,
):
    import torch

    from experiments.gisette.problem import SoftThresholding, evaluate, random_sample, sampled_gradient


    Sample_size = []  # number of samples for each epoch
    Train_loss = []  # train loss for each epoch
    Train_acc = []  # train accuracy for each epoch
    Test_loss = []  # test loss for each epoch
    Test_acc = []  # test accuracy for each epoch
    Sparsity = []
    Obj = []
    G_Norm = []



    X = X0.clone()
    K = K0

    for epoch in range(int(max_iter)):
        sampled_train_feature, sampled_train_label = random_sample(full_train_feature, full_train_label, K)
        Grad = sampled_gradient(X, sampled_train_feature, sampled_train_label, lam1)
        estimated_grad = Grad.mean(dim=0)
        G = (X - SoftThresholding(X - lr * estimated_grad, lam2 * lr)) / lr  # sampled gradient mapping
        X_trail = X - lr * G

        d = (X_trail-X) / lr
        # compute sampled variance of Grad
        a2 = (1-beta)**2 * (torch.dot(estimated_grad, d) + lam2*torch.norm(X+d, p=1) - lam2*torch.norm(X, p=1)  )**2

        a1 = (Grad - estimated_grad) @ d
        # breakpoint()
        a1 = a1**2
        a1 = a1.sum() / float(K-1)
        a = a1/ a2
        try:
            a = int(a.ceil())
        except:
            a = K_max + 1

        if a > K:
            dK = min(a-K, K_max-K)
            if dK > 0:
                K = K + dK
                sampled_train_feature, sampled_train_label = random_sample(full_train_feature, full_train_label, dK)
                _grad = sampled_gradient(X, sampled_train_feature, sampled_train_label, lam1)
                Grad = torch.cat([Grad, _grad], 0)
                estimated_grad = Grad.mean(dim=0)
                G = (X - SoftThresholding(X - lr * estimated_grad,
                                                    lam2 * lr)) / lr  # new sampled gradient mapping
            X = X - lr * G
        else:
            X = X_trail.clone()


        G_norm = torch.norm(G, p=2)
        Sample_size.append(K)
        G_Norm.append(G_norm.item())


        # evaluate the performance of the current solution
        eval_res = evaluate(X, full_train_feature, full_train_label, full_test_feature, full_test_label, lam1, lam2)
        Train_acc.append(eval_res['train_acc'])
        Train_loss.append(eval_res['train_loss'])
        Obj.append(eval_res['obj'])
        Sparsity.append(eval_res['sparsity'])
        Test_acc.append(eval_res['test_acc'])
        Test_loss.append(eval_res['test_loss'])


        if verbose and epoch % verbose_interval == 0:
            # print('epoch:{}, objective value:{}'.format(epoch, eval_res['obj']))
            print(f"Epoch: {epoch}, Sample Size: {K}, Obj: {eval_res['obj']:.4f}, G Norm: {G_norm:.4f}")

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
    beta: float,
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
        direction = (stats["X_candidate"] - Y) / alpha
        inner_S_d = float(np.sum(stats["S"] * direction))
        inner_samples = stats["scalar"] * direction[stats["batch_rows"], stats["batch_cols"]] - inner_S_d
        numerator = float(np.sum(inner_samples * inner_samples) / max(K - 1, 1))
        hgrad_inner_direction = float(np.sum(stats["hgrad"] * direction))
        denom = max((1.0 - float(beta)) ** 2 * hgrad_inner_direction * hgrad_inner_direction, EPS)
        required = int(math.ceil(numerator / denom))
        stats["accepted_parallel_ratio"] = float(numerator / (K * denom + EPS))
        stats["accepted_perp_ratio"] = 0.0
        if required <= K or K >= m:
            stats["K"] = K
            return stats
        K = int(max(K + 1, min(required, m)))
    stats["K"] = K
    return stats

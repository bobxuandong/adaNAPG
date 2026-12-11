from typing import Any, TypedDict

import torch


def SoftThresholding(x, lam):
    """
    soft thresholding operator，l1范数的proximal mapping
    :param x:
    :param lam
    :return: max(abs(x)-lam2,0) * sgn(x)
    """
    return torch.clamp(torch.abs(x) - lam, min=0.0) * torch.sgn(x)


def random_sample(train_feature, train_label, K):
    """
    select K samples for gradient estimation
    :param train_feature: feature matrix
    :param train_label: label vector
    :param K: sample size
    :return: selected feature, selected label
    """
    num_samples = train_feature.shape[0]
    # random sample with replacement
    idx = torch.randint(0, num_samples, (K,), device=train_feature.device)
    idx, _ = torch.sort(idx)  # sort the index for better memory access
    return train_feature[idx], train_label[idx]


def logistic(X, Y, Z):
    """
    logistic loss with label {-1,+1}
    :param X: coefficient vector
    :param Y: feature vector
    :param Z: label vector
    :return:
    """
    margin = Z * (Y @ X)
    loss = torch.nn.functional.softplus(-margin).mean()
    return loss


class EvalResDict(TypedDict):
    # evaluate 函数返回的结果
    obj: Any
    train_loss: Any
    train_acc: Any
    sparsity: Any
    test_loss: Any
    test_acc: Any


def evaluate(X, full_train_feature, full_train_label, full_test_feature, full_test_label, lam1, lam2) -> EvalResDict:
    train_loss = logistic(X, full_train_feature, full_train_label)
    obj = train_loss + lam2 * torch.norm(X, p=1) + lam1 * torch.norm(X, p=2) ** 2
    prob = 1 / (1 + torch.exp(torch.matmul(-full_train_feature, X)))  # prob of label=1
    Z = (prob > 0.5).to(torch.int)  # label = 1 if prob > 0.5  else 0
    Z = 2 * Z - 1  # label=0,1 to label=-1,1
    train_acc = torch.sum(Z == full_train_label.reshape(len(full_train_label))) / len(full_train_label)
    sparsity = 1 - torch.count_nonzero(X) / len(X)

    test_loss = logistic(X, full_test_feature, full_test_label)
    prob = 1 / (1 + torch.exp(torch.matmul(-full_test_feature, X)))  # prob of label=1
    Z = (prob > 0.5).to(torch.int)  # label = 1 if prob > 0.5  else 0
    Z = 2 * Z - 1  # label=0,1 to label=-1,1
    test_acc = torch.sum(Z == full_test_label.reshape(len(full_test_label))) / len(full_test_label)

    res: EvalResDict = {
        'obj': obj.item(),
        'train_loss': train_loss.item(),
        'train_acc': train_acc.item(),
        'sparsity': sparsity.item(),
        'test_loss': test_loss.item(),
        'test_acc': test_acc.item(),
    }
    return res


def sampled_gradient(X, Y, Z, lam1):
    """
    Estimate the gradient at X
    :param X: iterator (d,)
    :param Y: feature (N, d)
    :param Z: label (N,)
    :return: gradient at X (N, d)
    """
    margin = Z * (Y @ X)                      # (N,)
    coeff = -Z * torch.sigmoid(-margin)      # (N,)
    G = coeff[:, None] * Y                 # (N, d)
    G = G + 2 * lam1 * X.unsqueeze(0)       # gradient of lam1 * ||X||_2^2
    return G


def sampled_gradient_mean(X, Y, Z, lam1):
    margin = Z * (Y @ X)
    coeff = -Z * torch.sigmoid(-margin)
    return (Y.T @ coeff) / Y.shape[0] + 2 * lam1 * X


class OptResDict(TypedDict):
    # 优化算法adaPG/adaAPG返回的结果
    X: Any
    Sample_size: list
    Obj: list
    G_Norm: list
    Sparsity: list
    Train_acc: list
    Train_loss: list
    Test_acc: list
    Test_loss: list

import numpy as np
import torch

from .problem import OptResDict, SoftThresholding, evaluate, logistic, random_sample, sampled_gradient


def test1(grad, grad_mean, G, K, theta):
    grad_norm2 = torch.dot(grad_mean, grad_mean)
    LHS = (torch.matmul(grad, grad_mean) - grad_norm2) ** 2  # (K)
    LHS = LHS.sum() / (K - 1)
    RHS = (theta ** 2) * grad_norm2 * torch.dot(G, G)
    return (LHS / K) <= RHS, int((LHS / RHS).ceil())


def test2(grad, grad_mean, G, K, nv):
    grad_norm2 = torch.dot(grad_mean, grad_mean)
    grad_mean = grad_mean.reshape(len(grad_mean), -1)  # (784*1)
    RHS = (nv ** 2) * torch.dot(G, G)
    LHS = torch.matmul(grad, grad_mean) / grad_norm2  # (K)
    LHS = (LHS * grad_mean.t()) - grad
    LHS = (torch.linalg.norm(LHS, ord=2, dim=0) ** 2).sum() / (K - 1)
    return (LHS / K) <= RHS, int((LHS / RHS).ceil())


def adaptive_sample(X, K, theta, nv, K_max, train_feature, train_label, lam1, lam2, lr, *, work=None):
    """ 自适应采样策略
    :param X: 采样点
    :param K: 初始样本数
    :param theta: test parameter 1
    :param nv: test parameter 2
    :param K_max: 最大采样数
    :param train_dataset: 数据集
    :param lam1: l2 正则化参数
    :param lam2: l1 正则化参数
    :param lr: 步长
    :return: gradient, gradient_mapping, sample_size
    """
    assert K <= K_max, "K > K_max"
    sampled_feature, sampled_label = random_sample(train_feature, train_label, K)
    Grad = sampled_gradient(X, sampled_feature, sampled_label, lam1)  # 记录所有的梯度样本 （K * dim）
    estimated_grad = Grad.mean(dim=0)  # 梯度估计=
    G = (X - SoftThresholding(X - lr * estimated_grad, lam2 * lr)) / lr  # sampled gradient mapping
    prox_evaluations = 1
    T1, k1 = test1(grad=Grad, grad_mean=estimated_grad, G=G, K=K, theta=theta)
    T2, k2 = test2(grad=Grad, grad_mean=estimated_grad, G=G, K=K, nv=nv)
    # T2 = True # only consider Test1
    is_success = T1 and T2  # 代表梯度估计是否成功,False则进入循环
    K_new = max(k1, k2)

    if K <= K_max:
        while not is_success:
            target_K = min(K_new, K_max)
            dK = target_K - K
            if dK <= 0:
                K = target_K
                break
            K = target_K
            # print('Increase the sample size to {}\n'.format(K))
            sampled_train_feature, sampled_train_label = random_sample(train_feature, train_label, dK)
            _grad = sampled_gradient(X, sampled_train_feature, sampled_train_label, lam1)
            # _grad_mean = _grad.mean(dim=0)
            Grad = torch.cat([Grad, _grad], 0)
            # estimated_grad = update_mean(estimated_grad, _grad_mean, K - dK, dK)  # new estimated gradient
            estimated_grad = Grad.mean(dim=0)  # 直接计算均值，避免数值不稳定
            # calculated_sample = calculated_sample + dK
            G = (X - SoftThresholding(X - lr * estimated_grad,
                                            lam2 * lr)) / lr  # new sampled gradient mapping
            prox_evaluations += 1
            T1, k1 = test1(grad=Grad, grad_mean=estimated_grad, G=G, K=K, theta=theta)
            T2, k2 = test2(grad=Grad, grad_mean=estimated_grad, G=G, K=K, nv=nv)
            # T2 = True  # only consider Test1
            is_success = T1 and T2
            K_new = max(k1, k2)
            if K >= K_max:
                break
            # if not is_success: # 失败，增加样本轨道
            #     print('Test1 is {}, Test2 is {}\n'.format(T1, T2))
    if work is not None:
        work.update(gradient_evaluations=len(Grad), prox_evaluations=prox_evaluations)
    return estimated_grad, G, K


def nesterov_next(x, previous, q, pi):
    next_pi = ((q - pi**2) + np.sqrt((q - pi**2)**2 + 4 * pi**2)) / 2
    return x + pi * (1 - pi) / (pi**2 + next_pi) * (x - previous), next_pi


def objective_value(X, full_train_feature, full_train_label, lam1, lam2):
    return (
        logistic(X, full_train_feature, full_train_label)
        + lam1 * torch.norm(X, p=2) ** 2
        + lam2 * torch.norm(X, p=1)
    )


def adaNAPG(
    full_train_feature,
    full_train_label,
    full_test_feature,
    full_test_label,
    X0,
    max_iter,
    lr,
    q,
    pi,
    lam1,
    lam2,
    theta,
    nv,
    K0,
    K_max,
    verbose = False,
    verbose_interval = 10,
    stabilize = False,
    monotone_tol = 0.0,
    backtrack_beta = 0.5,
    max_backtracks = 12,
    lr_warmup_samples = 0,
    min_lr_factor = 0.0,
    gradient_budget = None,
):


    Sample_size = []  # number of samples for each epoch
    Train_loss = []  # train loss for each epoch
    Train_acc = []  # train accuracy for each epoch
    Test_loss = []  # test loss for each epoch
    Test_acc = []  # test accuracy for each epoch
    Sparsity = []
    Obj = []
    G_Norm = []



    X = X0.clone()  # current solution
    Y = X0.clone() # initial extrapolation point
    initial_pi = pi
    previous_obj = float(objective_value(X, full_train_feature, full_train_label, lam1, lam2).item())
    Step_lr = []
    Rejected = []
    gradient_evaluations = []
    spent = 0
    sample_work = {} if gradient_budget is not None else None
    K = K0

    for epoch in range(int(max_iter)):
        epoch_lr = lr
        if lr_warmup_samples and lr_warmup_samples > 0:
            lr_factor = min(1.0, max(min_lr_factor, K / lr_warmup_samples))
            epoch_lr = lr * lr_factor
        sample_lr = lr if lr_warmup_samples and lr_warmup_samples > 0 else epoch_lr
        estimated_grad, G, K = adaptive_sample(Y, K, theta, nv, K_max, full_train_feature, full_train_label, lam1, lam2, sample_lr, work=sample_work)
        if sample_work is not None:
            iteration_work = sample_work["gradient_evaluations"]
        if sample_lr != epoch_lr:
            G = (Y - SoftThresholding(Y - epoch_lr * estimated_grad, lam2 * epoch_lr)) / epoch_lr
        _X = X
        step_lr = epoch_lr
        rejected = 0
        restart = False
        X_candidate = Y - epoch_lr * G
        candidate_obj = float(objective_value(X_candidate, full_train_feature, full_train_label, lam1, lam2).item())

        if stabilize and (not np.isfinite(candidate_obj) or candidate_obj > previous_obj * (1.0 + monotone_tol)):
            restart = True
            Y = _X.clone()
            estimated_grad, G, K = adaptive_sample(Y, K, theta, nv, K_max, full_train_feature, full_train_label, lam1, lam2, sample_lr, work=sample_work)
            if sample_work is not None:
                iteration_work += sample_work["gradient_evaluations"]
            for _ in range(max_backtracks + 1):
                X_candidate = SoftThresholding(Y - step_lr * estimated_grad, lam2 * step_lr)
                candidate_obj = float(objective_value(X_candidate, full_train_feature, full_train_label, lam1, lam2).item())
                if np.isfinite(candidate_obj) and candidate_obj <= previous_obj * (1.0 + monotone_tol):
                    G = (Y - X_candidate) / step_lr
                    break
                rejected += 1
                step_lr *= backtrack_beta
            else:
                X_candidate = _X.clone()
                candidate_obj = previous_obj
                G = torch.zeros_like(_X)
                step_lr = 0.0

        X = X_candidate
        if restart:
            pi = initial_pi
            Y = X.clone()
        else:
            Y, pi = nesterov_next(X, _X, q, pi)

        G_norm = torch.norm(G, p=2)
        Sample_size.append(K)
        G_Norm.append(G_norm.item())
        Step_lr.append(step_lr)
        Rejected.append(rejected)


        # evaluate the performance of the current solution
        eval_res = evaluate(X, full_train_feature, full_train_label, full_test_feature, full_test_label, lam1, lam2)
        Train_acc.append(eval_res['train_acc'])
        Train_loss.append(eval_res['train_loss'])
        Obj.append(eval_res['obj'])
        previous_obj = eval_res['obj']
        Sparsity.append(eval_res['sparsity'])
        Test_acc.append(eval_res['test_acc'])
        Test_loss.append(eval_res['test_loss'])


        if verbose and epoch % verbose_interval == 0:
            # print('epoch:{}, objective value:{}'.format(epoch, eval_res['obj']))
            print(f"Epoch: {epoch}, Sample Size: {K}, Obj: {eval_res['obj']:.4f}, G Norm: {G_norm:.4f}")

        if sample_work is not None:
            gradient_evaluations.append(iteration_work)
            spent += iteration_work
            if spent >= gradient_budget:
                break

    res: OptResDict = {'X': X.to('cpu').detach().numpy(),
                       'Sample_size': Sample_size,
                       'Obj': Obj,
	                       'G_Norm': G_Norm,
	                       'Step_lr': Step_lr,
	                       'Rejected': Rejected,
	                       'Sparsity': Sparsity,
                        'Train_acc': Train_acc,
                        'Train_loss': Train_loss,
                        'Test_acc': Test_acc,
                        'Test_loss': Test_loss,
                        }
    if sample_work is not None:
        res["Gradient_evaluations"] = gradient_evaluations
    return res

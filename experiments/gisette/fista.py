import time

import numpy as np
import torch

from .problem import SoftThresholding, logistic, sampled_gradient_mean


def objective(x, y, z, lam1, lam2):
    return (
        logistic(x, y, z)
        + lam1 * torch.norm(x, p=2) ** 2
        + lam2 * torch.norm(x, p=1)
    )


def estimate_lipschitz(y, lam1, iters=80):
    d = y.shape[1]
    v = torch.randn(d, device=y.device, dtype=y.dtype)
    v = v / torch.linalg.norm(v)
    for _ in range(iters):
        u = y @ v
        u_norm = torch.linalg.norm(u)
        if u_norm == 0:
            return float(2 * lam1)
        u = u / u_norm
        v = y.t() @ u
        v_norm = torch.linalg.norm(v)
        if v_norm == 0:
            return float(2 * lam1)
        v = v / v_norm
    sigma = torch.linalg.norm(y @ v).item()
    return sigma * sigma / (4 * y.shape[0]) + 2 * lam1


def fista(data, lam1, lam2, x0, max_iter, tol, verbose_interval, check_interval):
    y = data["full_train_feature"]
    z = data["full_train_label"]
    L = estimate_lipschitz(y, lam1)
    lr = 1.0 / L

    x = x0.clone()
    yk = x0.clone()
    t = 1.0
    best_x = x.clone()
    best_obj = float(objective(x, y, z, lam1, lam2).item())

    obj_hist = [best_obj]
    best_obj_hist = [best_obj]
    grad_map_hist = []
    step_hist = [0.0]
    elapsed_hist = [0.0]
    start = time.time()

    for k in range(1, max_iter + 1):
        grad = sampled_gradient_mean(yk, y, z, lam1)
        x_next = SoftThresholding(yk - lr * grad, lr * lam2)
        t_next = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * t * t))
        y_next = x_next + ((t - 1.0) / t_next) * (x_next - x)

        obj = float(objective(x_next, y, z, lam1, lam2).item())
        if k == 1 or k % check_interval == 0 or k == max_iter:
            grad_at_x = sampled_gradient_mean(x_next, y, z, lam1)
            prox_at_x = SoftThresholding(x_next - lr * grad_at_x, lr * lam2)
            grad_map = float((torch.linalg.norm(x_next - prox_at_x) / lr).item())
        elif grad_map_hist:
            grad_map = grad_map_hist[-1]
        else:
            grad_map = float("nan")

        if obj < best_obj:
            best_obj = obj
            best_x = x_next.clone()

        obj_hist.append(obj)
        best_obj_hist.append(best_obj)
        grad_map_hist.append(grad_map)
        step_hist.append(k)
        elapsed_hist.append(time.time() - start)

        if verbose_interval and k % verbose_interval == 0:
            print(
                f"iter={k} obj={obj:.9g} best={best_obj:.9g} "
                f"grad_map={grad_map:.3e} elapsed={elapsed_hist[-1]:.1f}s",
                flush=True,
            )

        if k % check_interval == 0 and grad_map <= tol:
            break

        x = x_next
        yk = y_next
        t = t_next

    return {
        "X": best_x.detach().cpu().numpy(),
        "Obj": obj_hist,
        "Best_obj": best_obj_hist,
        "Grad_map": grad_map_hist,
        "Step": step_hist,
        "Elapsed_sec": elapsed_hist,
        "L": L,
        "lr": lr,
        "best_obj": best_obj,
        "iters_run": len(obj_hist) - 1,
    }

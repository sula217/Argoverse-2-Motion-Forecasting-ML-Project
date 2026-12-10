"""Motion-forecasting metrics (numpy), following the AV2 single-agent definitions.

preds : [N, K, T, 2]  K candidate trajectories per sample
probs : [N, K]        confidence of each candidate (sums to 1)
gt    : [N, T, 2]     ground-truth future

* ADE  - average L2 error over the horizon
* FDE  - L2 error at the final step (6 s)
* minADE_K / minFDE_K - the candidate with the lowest FDE among the top-K
  (by probability) is selected; its ADE and FDE are reported (AV2 convention)
* MR_K - miss rate: fraction of samples whose minFDE_K > 2 m
* brier-minFDE_K - minFDE_K + (1 - p_best)^2, which also rewards calibrated probabilities
"""
import numpy as np

from .config import MISS_THRESHOLD, DT


def _topk(preds, probs, k):
    order = np.argsort(-probs, axis=1)[:, :k]
    p = np.take_along_axis(preds, order[:, :, None, None], axis=1)
    pr = np.take_along_axis(probs, order, axis=1)
    pr = pr / np.clip(pr.sum(axis=1, keepdims=True), 1e-9, None)
    return p, pr


def per_sample_errors(preds, probs, gt, k):
    """Returns per-sample (ADE, FDE, p_best, step-wise L2 [N, T]) of the selected mode."""
    p, pr = _topk(preds, probs, k)
    err = np.linalg.norm(p - gt[:, None], axis=-1)        # [N, k, T]
    fde_all = err[:, :, -1]
    best = fde_all.argmin(axis=1)
    rows = np.arange(len(gt))
    step_err = err[rows, best]                              # [N, T]
    return step_err.mean(axis=1), step_err[:, -1], pr[rows, best], step_err


def compute_metrics(preds, probs, gt, ks=(1, 6)):
    out = {}
    for k in ks:
        k_eff = min(k, preds.shape[1])
        ade, fde, pbest, _ = per_sample_errors(preds, probs, gt, k_eff)
        out[f"minADE_{k}"] = float(ade.mean())
        out[f"minFDE_{k}"] = float(fde.mean())
        out[f"MR_{k}"] = float((fde > MISS_THRESHOLD).mean())
        out[f"brier-minFDE_{k}"] = float((fde + (1.0 - pbest) ** 2).mean())
    return out


def error_vs_horizon(preds, probs, gt, k):
    """Mean displacement error at each future second (1 s ... 6 s)."""
    _, _, _, step_err = per_sample_errors(preds, probs, gt, min(k, preds.shape[1]))
    steps_per_s = int(round(1.0 / DT))
    idx = np.arange(steps_per_s - 1, gt.shape[1], steps_per_s)
    return (idx + 1) * DT, step_err[:, idx].mean(axis=0)

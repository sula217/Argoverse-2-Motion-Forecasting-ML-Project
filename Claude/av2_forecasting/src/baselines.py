"""Non-neural baselines: constant velocity, ridge regression, k-nearest neighbours.

Each baseline's single hyper-parameter is chosen on our *val* split (never on
test). Predictions for val and test are saved to results/preds/<name>_<split>.npz
with arrays preds [N, K, 60, 2] and probs [N, K], the same format used by the
neural models, so evaluate.py treats every method identically.

Usage
-----
python -m src.baselines --data_dir data/processed --out_dir results
"""
import argparse
import json
import os
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from .config import PRED_LEN, DT, NUM_TYPES, K_MODES
from .metrics import compute_metrics

FUT_T = (np.arange(1, PRED_LEN + 1) * DT)  # 0.1 ... 6.0 s


def load(path):
    return dict(np.load(path, allow_pickle=False))


# ------------------------------------------------------------ constant velocity
def constant_velocity(d, window=10):
    """Velocity = mean displacement over the last `window` steps; extrapolate linearly."""
    xy = d["hist"][:, :, 0:2]
    v = (xy[:, -1] - xy[:, -1 - window]) / (window * DT)          # [N, 2]
    preds = xy[:, -1][:, None] + v[:, None] * FUT_T[None, :, None]  # [N, T, 2]
    return preds[:, None].astype(np.float32), np.ones((len(xy), 1), np.float32)


# ------------------------------------------------------------- feature vectors
def flat_features(d, hist_len=50):
    h = d["hist"][:, -hist_len:, :4]                       # x, y, vx, vy
    onehot = np.eye(NUM_TYPES, dtype=np.float32)[d["agent_type"]]
    return np.concatenate([h.reshape(len(h), -1), onehot], axis=1)


# ------------------------------------------------------------ ridge regression
def fit_ridge(train, alpha, hist_len):
    sc = StandardScaler().fit(flat_features(train, hist_len))
    m = Ridge(alpha=alpha).fit(sc.transform(flat_features(train, hist_len)),
                               train["fut"].reshape(len(train["fut"]), -1))
    return sc, m


def predict_ridge(model, d, hist_len):
    sc, m = model
    p = m.predict(sc.transform(flat_features(d, hist_len))).reshape(-1, PRED_LEN, 2)
    return p[:, None].astype(np.float32), np.ones((len(p), 1), np.float32)


# --------------------------------------------------------- k-nearest neighbours
def knn_features(d, hist_len):
    h = d["hist"][:, -hist_len:, 0:2][:, ::2]              # positions, every 0.2 s
    v = d["hist"][:, -1, 2:4]                              # current velocity
    return np.concatenate([h.reshape(len(h), -1), 3.0 * v], axis=1)


def fit_knn(train, hist_len):
    sc = StandardScaler().fit(knn_features(train, hist_len))
    nn = NearestNeighbors(n_neighbors=K_MODES).fit(sc.transform(knn_features(train, hist_len)))
    return sc, nn, train["fut"]


def predict_knn(model, d, hist_len):
    """The K nearest training futures are the K modes; confidence ~ 1 / distance."""
    sc, nn, fut = model
    dist, idx = nn.kneighbors(sc.transform(knn_features(d, hist_len)))
    w = 1.0 / (dist + 1e-3)
    probs = w / w.sum(axis=1, keepdims=True)
    return fut[idx].astype(np.float32), probs.astype(np.float32)


# ----------------------------------------------------------------------- main
def save_preds(out_dir, name, split, preds, probs):
    os.makedirs(os.path.join(out_dir, "preds"), exist_ok=True)
    np.savez(os.path.join(out_dir, "preds", f"{name}_{split}.npz"), preds=preds, probs=probs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="results")
    args = ap.parse_args()

    tr, va, te = (load(os.path.join(args.data_dir, f"{s}.npz")) for s in ("train", "val", "test"))
    summary = {}

    def tune(name, grid, run):
        """run(param, split_dict) -> (preds, probs). Picks param with best val minFDE_K."""
        best = None
        for p in grid:
            preds, probs = run(p, va)
            m = compute_metrics(preds, probs, va["fut"])
            key = m["minFDE_6"] if preds.shape[1] > 1 else m["minFDE_1"]
            print(f"  {name} param={p}: val minADE_1={m['minADE_1']:.3f} minFDE_1={m['minFDE_1']:.3f} "
                  f"minFDE_6={m['minFDE_6']:.3f}")
            if best is None or key < best[0]:
                best = (key, p, preds, probs)
        _, p, vp, vpr = best
        t0 = time.time()
        tp, tpr = run(p, te)
        save_preds(args.out_dir, name, "val", vp, vpr)
        save_preds(args.out_dir, name, "test", tp, tpr)
        summary[name] = {"best_param": p, "test_inference_s": round(time.time() - t0, 2)}
        print(f"-> {name}: selected {p}")

    print("Constant velocity (param = velocity window in steps)")
    tune("const_vel", [1, 5, 10, 20], lambda w, d: constant_velocity(d, w))

    print("Ridge regression (param = (alpha, history length))")
    cache = {}

    def ridge_run(p, d):
        if p not in cache:
            cache[p] = fit_ridge(tr, *p)
        return predict_ridge(cache[p], d, p[1])
    tune("ridge", [(a, h) for a in (0.1, 10.0, 1000.0) for h in (10, 20, 50)], ridge_run)

    print("k-NN (param = history length used for matching)")
    kcache = {}

    def knn_run(h, d):
        if h not in kcache:
            kcache[h] = fit_knn(tr, h)
        return predict_knn(kcache[h], d, h)
    tune("knn", [10, 20, 50], knn_run)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "baselines_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)


if __name__ == "__main__":
    main()

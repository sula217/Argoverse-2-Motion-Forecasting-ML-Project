"""Create train / val / test files.

AV2 test-set ground truth is hidden, so we use:
  * a subset of the official AV2 *train* split -> our train (90%) and val (10%),
    split at scenario level with a fixed seed (val is used for model selection
    and hyper-parameter tuning only);
  * a subset of the official AV2 *val* split  -> our held-out test set, touched
    once at the very end. The two official splits come from different logs, so
    there is no scenario overlap / leakage between our train and test data.

Usage
-----
python -m src.split --train_raw data/processed/train_raw.npz --val_raw data/processed/val_raw.npz --out_dir data/processed
"""
import argparse
import os

import numpy as np


def _subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_raw", required=True)
    ap.add_argument("--val_raw", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--val_frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    tr = dict(np.load(args.train_raw, allow_pickle=False))
    te = dict(np.load(args.val_raw, allow_pickle=False))

    # drop samples whose 6 s future is incomplete (cannot be scored)
    tr = _subset(tr, tr["fut_mask"].all(axis=1))
    te = _subset(te, te["fut_mask"].all(axis=1))

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(tr["hist"]))
    n_val = int(round(args.val_frac * len(perm)))
    val_idx, train_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])

    os.makedirs(args.out_dir, exist_ok=True)
    for name, d in [("train", _subset(tr, train_idx)), ("val", _subset(tr, val_idx)), ("test", te)]:
        path = os.path.join(args.out_dir, f"{name}.npz")
        np.savez(path, **d)
        print(f"{name:5s}: {len(d['hist']):6d} scenarios -> {path}")


if __name__ == "__main__":
    main()

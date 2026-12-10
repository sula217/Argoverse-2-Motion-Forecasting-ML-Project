"""Figures for the report and slides (saved to results/figures/).

  fig_dataset.png          object-type distribution and focal-agent speed
  fig_training_curves.png  train loss and val minFDE_6 per epoch for each run
  fig_metrics_bar.png      minADE / minFDE (K=1 and K=6) on test per model
  fig_error_horizon.png    top-1 displacement error vs prediction time
  fig_examples_<model>.png qualitative test scenes (map, neighbours, history, GT, K predictions)

Usage
-----
python -m src.visualize --data_dir data/processed --out_dir results --models knn context_k6
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import OBJECT_TYPES, DT

plt.rcParams.update({"figure.dpi": 130, "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})


def fig_dataset(data_dir, fig_dir):
    d = np.load(os.path.join(data_dir, "train.npz"), allow_pickle=False)
    types = pd.Series([OBJECT_TYPES[t] for t in d["agent_type"]]).value_counts()
    speed = np.linalg.norm(d["hist"][:, -1, 2:4], axis=1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(types.index, types.values, color="#4C72B0")
    ax[0].set_title("Focal agent type (train)")
    ax[0].set_ylabel("scenarios")
    ax[0].set_yscale("log")
    ax[0].tick_params(axis="x", rotation=30)
    ax[1].hist(speed, bins=60, color="#4C72B0")
    ax[1].set_title("Focal speed at t = 5 s (train)")
    ax[1].set_xlabel("speed [m/s]")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_dataset.png"))
    plt.close(fig)


def fig_training(out_dir, fig_dir):
    runs = sorted(glob.glob(os.path.join(out_dir, "runs", "*", "history.csv")))
    if not runs:
        return
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for r in runs:
        h = pd.read_csv(r)
        name = os.path.basename(os.path.dirname(r))
        ax[0].plot(h["epoch"], h["train_loss"], label=name)
        ax[1].plot(h["epoch"], h["val_minFDE_6"], label=name)
    ax[0].set_title("Training loss")
    ax[1].set_title("Validation minFDE$_6$ [m]")
    for a in ax:
        a.set_xlabel("epoch")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_training_curves.png"))
    plt.close(fig)


def fig_metrics(out_dir, fig_dir):
    path = os.path.join(out_dir, "metrics_test.csv")
    if not os.path.exists(path):
        return
    df = pd.read_csv(path, index_col=0)
    cols = ["minADE_1", "minFDE_1", "minADE_6", "minFDE_6"]
    x = np.arange(len(df))
    w = 0.2
    fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(df)), 3.8))
    for i, c in enumerate(cols):
        ax.bar(x + (i - 1.5) * w, df[c], w, label=c.replace("_", "$_{") + "}$")
    ax.set_xticks(x)
    ax.set_xticklabels(df.index, rotation=25, ha="right")
    ax.set_ylabel("error [m]")
    ax.set_title("Test-set displacement errors (lower is better)")
    ax.legend(ncol=4, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_metrics_bar.png"))
    plt.close(fig)

    hz = os.path.join(out_dir, "error_vs_horizon.csv")
    if os.path.exists(hz):
        h = pd.read_csv(hz)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for n, g in h.groupby("model", sort=False):
            ax.plot(g["t_s"], g["err_top1"], marker="o", label=n)
        ax.set_xlabel("prediction time [s]")
        ax.set_ylabel("top-1 displacement error [m]")
        ax.set_title("Error grows with horizon")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, "fig_error_horizon.png"))
        plt.close(fig)


def fig_examples(data_dir, out_dir, fig_dir, model, n=6, seed=1):
    pf = os.path.join(out_dir, "preds", f"{model}_test.npz")
    if not os.path.exists(pf):
        print(f"[viz] no predictions for {model}")
        return
    d = np.load(os.path.join(data_dir, "test.npz"), allow_pickle=False)
    p = np.load(pf)
    preds, probs = p["preds"], p["probs"]
    rng = np.random.default_rng(seed)
    # pick a mix: half curving futures (more interesting), half random
    lat = np.abs(d["fut"][:, -1, 1])
    curvy = np.argsort(-lat)[:200]
    ids = np.concatenate([rng.choice(curvy, n // 2, replace=False),
                          rng.choice(len(lat), n - n // 2, replace=False)])
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.2 * rows))
    for ax, i in zip(np.atleast_1d(axes).ravel(), ids):
        for l, m in zip(d["lane"][i], d["lane_mask"][i]):
            if m:
                ax.plot(l[:, 0], l[:, 1], color="0.8", lw=1, zorder=0)
        for nb, nm in zip(d["nbr"][i], d["nbr_mask"][i]):
            if nm.any():
                ax.plot(nb[nm, 0], nb[nm, 1], color="#999999", lw=1)
                ax.scatter(nb[nm][-1, 0], nb[nm][-1, 1], s=8, color="#777777")
        h = d["hist"][i]
        ax.plot(h[:, 0], h[:, 1], color="#1f77b4", lw=2, label="history")
        ax.plot(d["fut"][i][:, 0], d["fut"][i][:, 1], color="#2ca02c", lw=2, label="ground truth")
        order = np.argsort(-probs[i])
        for r, k in enumerate(order):
            ax.plot(preds[i, k, :, 0], preds[i, k, :, 1], color="#d62728",
                    lw=2 if r == 0 else 1, alpha=0.9 if r == 0 else 0.45,
                    label="prediction (top-1)" if r == 0 else None)
        pts = np.concatenate([h[:, :2], d["fut"][i], preds[i].reshape(-1, 2)])
        c = pts.mean(0)
        half = max(15.0, 0.6 * np.ptp(pts, axis=0).max())
        ax.set_xlim(c[0] - half, c[0] + half)
        ax.set_ylim(c[1] - half, c[1] + half)
        ax.set_aspect("equal")
        ax.set_title(f"{OBJECT_TYPES[d['agent_type'][i]]}  ({str(d['scenario_id'][i])[:8]})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    np.atleast_1d(axes).ravel()[0].legend(fontsize=7, loc="upper left")
    fig.suptitle(f"{model}: test scenarios (agent frame, focal agent heading +x)")
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"fig_examples_{model}.png"))
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--models", nargs="*", default=["const_vel", "knn", "context_k6"])
    args = ap.parse_args()
    fig_dir = os.path.join(args.out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fig_dataset(args.data_dir, fig_dir)
    fig_training(args.out_dir, fig_dir)
    fig_metrics(args.out_dir, fig_dir)
    for m in args.models:
        fig_examples(args.data_dir, args.out_dir, fig_dir, m)
    print(f"Figures saved to {fig_dir}")


if __name__ == "__main__":
    main()

"""Evaluate every saved prediction file on the held-out test split.

Reads results/preds/<name>_test.npz for all methods and writes
  results/metrics_test.csv / .md      - overall K=1 and K=6 metrics
  results/metrics_by_type.csv / .md   - minADE_6 / minFDE_6 / MR_6 per object type
  results/error_vs_horizon.csv        - top-1 error at 1 s ... 6 s

Usage
-----
python -m src.evaluate --data_dir data/processed --out_dir results [--split test]
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from .config import OBJECT_TYPES
from .metrics import compute_metrics, error_vs_horizon

# fixed display order; unknown names are appended alphabetically
ORDER = ["const_vel", "ridge", "knn", "mlp_k6", "lstm_k1", "lstm_k6",
         "context_nosocial", "context_nomap", "context_k6"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    args = ap.parse_args()

    d = np.load(os.path.join(args.data_dir, f"{args.split}.npz"), allow_pickle=False)
    gt, types = d["fut"], d["agent_type"]
    files = glob.glob(os.path.join(args.out_dir, "preds", f"*_{args.split}.npz"))
    names = sorted((os.path.basename(f)[: -len(f"_{args.split}.npz")] for f in files),
                   key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))
    if not names:
        raise SystemExit("No prediction files found - run baselines.py / train.py first.")

    rows, type_rows, hz_rows = [], [], []
    for n in names:
        p = np.load(os.path.join(args.out_dir, "preds", f"{n}_{args.split}.npz"))
        preds, probs = p["preds"], p["probs"]
        rows.append({"model": n, "K_out": preds.shape[1], **compute_metrics(preds, probs, gt)})
        for t in np.unique(types):
            m = types == t
            mt = compute_metrics(preds[m], probs[m], gt[m], ks=(6,))
            type_rows.append({"model": n, "type": OBJECT_TYPES[t], "n": int(m.sum()),
                              "minADE_6": mt["minADE_6"], "minFDE_6": mt["minFDE_6"], "MR_6": mt["MR_6"]})
        secs, err = error_vs_horizon(preds, probs, gt, 1)
        hz_rows += [{"model": n, "t_s": float(s), "err_top1": float(e)} for s, e in zip(secs, err)]

    df = pd.DataFrame(rows).set_index("model")
    dt = pd.DataFrame(type_rows)
    os.makedirs(args.out_dir, exist_ok=True)
    df.to_csv(os.path.join(args.out_dir, f"metrics_{args.split}.csv"), float_format="%.4f")
    dt.to_csv(os.path.join(args.out_dir, "metrics_by_type.csv"), index=False, float_format="%.4f")
    pd.DataFrame(hz_rows).to_csv(os.path.join(args.out_dir, "error_vs_horizon.csv"), index=False)

    cols = ["minADE_1", "minFDE_1", "MR_1", "minADE_6", "minFDE_6", "MR_6", "brier-minFDE_6"]
    table = df[cols].round(3)
    by_type = dt.pivot_table(index="model", columns="type", values="minFDE_6", sort=False).round(3)
    counts = dt.drop_duplicates("type").set_index("type")["n"]
    with open(os.path.join(args.out_dir, f"metrics_{args.split}.md"), "w") as f:
        f.write(f"## Overall metrics on {args.split} ({len(gt)} scenarios)\n\n")
        f.write(table.to_markdown() + "\n\n")
        f.write("## minFDE_6 by focal object type (n = " +
                ", ".join(f"{k}: {v}" for k, v in counts.items()) + ")\n\n")
        f.write(by_type.to_markdown() + "\n")
    print(table.to_string())
    print("\nminFDE_6 by object type:\n" + by_type.to_string())


if __name__ == "__main__":
    main()

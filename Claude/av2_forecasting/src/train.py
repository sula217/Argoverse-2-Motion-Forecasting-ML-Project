"""Train a neural forecaster, select the best epoch on val, predict val + test.

Usage examples
--------------
python -m src.train --model mlp      --name mlp_k6
python -m src.train --model lstm     --name lstm_k6
python -m src.train --model context  --name context_k6                 # full model
python -m src.train --model context  --name context_nomap  --no_map    # ablation
python -m src.train --model context  --name context_nosocial --no_social
python -m src.train --model lstm     --name lstm_k1 --k 1              # uni-modal

Outputs (results/):
  runs/<name>/best.pt, history.csv, config.json
  preds/<name>_val.npz, preds/<name>_test.npz   (preds [N,K,60,2], probs [N,K])
"""
import argparse
import csv
import json
import os
import random
import time

import numpy as np
import torch

from .metrics import compute_metrics
from .models import MODELS, wta_loss

TENSOR_KEYS = {"hist": torch.float32, "hist_mask": torch.bool, "agent_type": torch.long,
               "nbr": torch.float32, "nbr_mask": torch.bool, "nbr_type": torch.long,
               "lane": torch.float32, "lane_mask": torch.bool, "lane_inter": torch.float32,
               "fut": torch.float32}


def load_split(path):
    d = np.load(path, allow_pickle=False)
    return {k: torch.as_tensor(d[k]).to(dt) for k, dt in TENSOR_KEYS.items()}


def batches(data, bs, shuffle, device, rng=None):
    n = len(data["hist"])
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        j = torch.as_tensor(idx[i:i + bs])
        yield {k: v[j].to(device, non_blocking=True) for k, v in data.items()}


def augment(b):
    """Random mirror about the agent's heading axis (y -> -y). The scene stays
    physically plausible (left turn <-> right turn), doubling manoeuvre variety."""
    flip = torch.rand(len(b["hist"]), device=b["hist"].device) < 0.5
    if not flip.any():
        return b
    b = dict(b)
    s = 1.0 - 2.0 * flip.float()                      # -1 for flipped samples, +1 otherwise
    # hist/nbr features: x, y, vx, vy, cos h, sin h -> negate y, vy, sin h
    sign6 = torch.tensor([1, -1, 1, -1, 1, -1], device=s.device, dtype=torch.float32)
    f6 = torch.where(flip[:, None], sign6, torch.ones_like(sign6))
    b["hist"] = b["hist"] * f6[:, None, :]
    b["nbr"] = b["nbr"] * f6[:, None, None, :]
    b["lane"] = b["lane"] * torch.stack([torch.ones_like(s), s], -1)[:, None, None, :]
    b["fut"] = b["fut"] * torch.stack([torch.ones_like(s), s], -1)[:, None, :]
    return b


@torch.no_grad()
def predict(model, data, bs, device):
    model.eval()
    P, S = [], []
    for b in batches(data, bs, False, device):
        traj, logits = model(b)
        P.append(traj.float().cpu())
        S.append(torch.softmax(logits.float(), -1).cpu())
    return torch.cat(P).numpy(), torch.cat(S).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", default="results")
    ap.add_argument("--k", type=int, default=6, help="number of predicted modes")
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8, help="early stopping on val minFDE")
    ap.add_argument("--no_social", action="store_true")
    ap.add_argument("--no_map", action="store_true")
    ap.add_argument("--no_aug", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run_dir = os.path.join(args.out_dir, "runs", args.name)
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, "preds"), exist_ok=True)

    tr, va, te = (load_split(os.path.join(args.data_dir, f"{s}.npz")) for s in ("train", "val", "test"))
    print(f"train {len(tr['hist'])}  val {len(va['hist'])}  test {len(te['hist'])}  device {device}")

    model = MODELS[args.model](k=args.k, hidden=args.hidden,
                               use_social=not args.no_social, use_map=not args.no_map).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{args.model}: {n_params / 1e6:.2f} M parameters")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs,
        steps_per_epoch=(len(tr["hist"]) + args.bs - 1) // args.bs)
    rng = np.random.default_rng(args.seed)
    sel_key = f"minFDE_{args.k}"
    best, bad_epochs, history = float("inf"), 0, []
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        tot, reg_s, cls_s, nb = 0.0, 0.0, 0.0, 0
        for b in batches(tr, args.bs, True, device, rng):
            if not args.no_aug:
                b = augment(b)
            traj, logits = model(b)
            loss, reg, cls = wta_loss(traj, logits, b["fut"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item(); reg_s += reg.item(); cls_s += cls.item(); nb += 1

        vp, vs = predict(model, va, 512, device)
        m = compute_metrics(vp, vs, va["fut"].numpy())
        row = {"epoch": epoch, "train_loss": tot / nb, "train_reg": reg_s / nb, "train_cls": cls_s / nb,
               **{f"val_{k}": v for k, v in m.items()}, "time_s": round(time.time() - t_start, 1)}
        history.append(row)
        print(f"ep {epoch:3d} loss {row['train_loss']:.3f} | val minADE_1 {m['minADE_1']:.3f} "
              f"minFDE_1 {m['minFDE_1']:.3f} minADE_6 {m['minADE_6']:.3f} minFDE_6 {m['minFDE_6']:.3f} "
              f"MR_6 {m['MR_6']:.3f}")

        if m[sel_key] < best:
            best, bad_epochs = m[sel_key], 0
            torch.save(model.state_dict(), os.path.join(run_dir, "best.pt"))
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}")
                break

    with open(os.path.join(run_dir, "history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0]))
        w.writeheader()
        w.writerows(history)

    # ---- final predictions with the best checkpoint (test is used only here)
    model.load_state_dict(torch.load(os.path.join(run_dir, "best.pt"), map_location=device))
    for split, data in [("val", va), ("test", te)]:
        p, s = predict(model, data, 512, device)
        np.savez(os.path.join(args.out_dir, "preds", f"{args.name}_{split}.npz"), preds=p, probs=s)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "n_params": n_params, "best_val_" + sel_key: best,
                   "train_time_s": round(time.time() - t_start, 1), "device": device}, f, indent=2)
    print(f"Done. best val {sel_key} = {best:.3f}")


if __name__ == "__main__":
    main()

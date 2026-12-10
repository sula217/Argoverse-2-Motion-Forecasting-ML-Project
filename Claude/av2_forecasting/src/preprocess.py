"""Convert raw Argoverse 2 scenarios into fixed-size, agent-centric numpy arrays.

For every scenario we take the focal agent and build
  * its 5 s history (50 steps) and 6 s future (60 steps),
  * the histories of up to MAX_NEIGHBORS surrounding agents (social context),
  * up to MAX_LANES nearby lane centerlines from the local HD map (map context).

All coordinates are transformed into the focal agent's frame at the last
observed step (t = 49): the agent sits at (0, 0) and faces the +x axis. This
removes the dependence on absolute city coordinates and heading, which makes
learning much easier. Euclidean distances are unchanged by this rigid
transform, so ADE/FDE computed in this frame equal those in the map frame.

Usage
-----
python -m src.preprocess --raw_dir data/av2/train --out data/processed/train_raw.npz --workers 4
"""
import argparse
import glob
import json
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

try:
    from tqdm import tqdm
except ImportError:  # progress bar is optional
    def tqdm(x, **_):
        return x

from .config import (OBS_LEN, PRED_LEN, TOTAL_LEN, MAX_NEIGHBORS, NEIGHBOR_RADIUS,
                     MAX_LANES, LANE_RADIUS, LANE_POINTS, AGENT_FEAT_DIM, TYPE_TO_ID)

REQUIRED_COLUMNS = ["track_id", "object_type", "timestep", "position_x", "position_y",
                    "heading", "velocity_x", "velocity_y", "focal_track_id"]


# ----------------------------------------------------------------------------- map
def _as_xy(points):
    """Map-JSON polylines are lists of {"x":..,"y":..,"z":..} (or lists)."""
    if len(points) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    if isinstance(points[0], dict):
        return np.array([[p["x"], p["y"]] for p in points], dtype=np.float64)
    return np.asarray(points, dtype=np.float64)[:, :2]


def resample_polyline(pts, n):
    """Resample a polyline to n points equally spaced by arc length."""
    if len(pts) == 1:
        return np.repeat(pts, n, axis=0)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] < 1e-6:
        return np.repeat(pts[:1], n, axis=0)
    t = np.linspace(0.0, s[-1], n)
    return np.stack([np.interp(t, s, pts[:, 0]), np.interp(t, s, pts[:, 1])], axis=1)


def extract_lanes(map_json):
    """Return a list of (centerline[LANE_POINTS, 2], is_intersection) in city coords."""
    lanes = []
    for seg in map_json.get("lane_segments", {}).values():
        if "centerline" in seg:
            cl = resample_polyline(_as_xy(seg["centerline"]), LANE_POINTS)
        else:  # centerline = mean of the two (equally resampled) boundaries
            left = _as_xy(seg.get("left_lane_boundary", []))
            right = _as_xy(seg.get("right_lane_boundary", []))
            if len(left) == 0 or len(right) == 0:
                continue
            cl = 0.5 * (resample_polyline(left, LANE_POINTS) + resample_polyline(right, LANE_POINTS))
        lanes.append((cl, float(bool(seg.get("is_intersection", False)))))
    return lanes


# ------------------------------------------------------------------------ tracks
def _track_arrays(g):
    """Dense [TOTAL_LEN, 5] array (x, y, heading, vx, vy) with NaN for missing steps."""
    arr = np.full((TOTAL_LEN, 5), np.nan, dtype=np.float64)
    ts = g["timestep"].to_numpy().astype(int)
    keep = (ts >= 0) & (ts < TOTAL_LEN)
    arr[ts[keep]] = g[["position_x", "position_y", "heading", "velocity_x", "velocity_y"]].to_numpy()[keep]
    return arr


def _to_agent_frame(arr, origin, rot, theta):
    """arr [..., 5] (x,y,h,vx,vy) -> [..., 6] (x,y,vx,vy,cos h,sin h) in agent frame."""
    pos = (arr[..., 0:2] - origin) @ rot.T
    vel = arr[..., 3:5] @ rot.T
    h = arr[..., 2] - theta
    return np.concatenate([pos, vel, np.cos(h)[..., None], np.sin(h)[..., None]], axis=-1)


def _fill_gaps(x, mask):
    """Forward/backward fill missing steps of a [T, D] array (focal history only)."""
    if mask.all() or not mask.any():
        return x
    idx = np.where(mask, np.arange(len(mask)), -1)
    idx = np.maximum.accumulate(idx)
    first = np.argmax(mask)
    idx[idx < 0] = first
    return x[idx]


def process_scenario(df, lanes):
    """Build the sample dict for one scenario. Returns None if the focal agent is unusable."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Parquet file is missing columns {missing}; found {list(df.columns)}")

    focal_id = str(df["focal_track_id"].iloc[0])
    df = df.assign(track_id=df["track_id"].astype(str))
    groups = {tid: g for tid, g in df.groupby("track_id", sort=False)}
    if focal_id not in groups:
        return None

    focal = _track_arrays(groups[focal_id])
    t0 = OBS_LEN - 1
    if np.isnan(focal[t0, 0]):
        return None
    origin = focal[t0, 0:2].copy()
    theta = float(focal[t0, 2])
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, s], [-s, c]])  # rotates world -> agent frame (heading -> +x)

    feats = _to_agent_frame(focal, origin, rot, theta)
    valid = ~np.isnan(focal[:, 0])
    hist_mask = valid[:OBS_LEN]
    hist = _fill_gaps(feats[:OBS_LEN], hist_mask)
    fut = feats[OBS_LEN:, 0:2]
    fut_mask = valid[OBS_LEN:]
    fut = np.nan_to_num(fut)

    # ---- neighbours: agents visible at t0, sorted by distance
    nbr = np.zeros((MAX_NEIGHBORS, OBS_LEN, AGENT_FEAT_DIM), np.float32)
    nbr_mask = np.zeros((MAX_NEIGHBORS, OBS_LEN), bool)
    nbr_type = np.zeros((MAX_NEIGHBORS,), np.int64)
    cands = []
    for tid, g in groups.items():
        if tid == focal_id:
            continue
        a = _track_arrays(g)
        if np.isnan(a[t0, 0]):
            continue
        d = float(np.linalg.norm(a[t0, 0:2] - origin))
        if d <= NEIGHBOR_RADIUS:
            cands.append((d, a, str(g["object_type"].iloc[0]).lower()))
    cands.sort(key=lambda x: x[0])
    for i, (_, a, otype) in enumerate(cands[:MAX_NEIGHBORS]):
        f = _to_agent_frame(a[:OBS_LEN], origin, rot, theta)
        m = ~np.isnan(a[:OBS_LEN, 0])
        nbr[i] = np.nan_to_num(f)
        nbr_mask[i] = m
        nbr_type[i] = TYPE_TO_ID.get(otype, TYPE_TO_ID["unknown"])

    # ---- lanes: nearest centerlines to the agent
    lane = np.zeros((MAX_LANES, LANE_POINTS, 2), np.float32)
    lane_mask = np.zeros((MAX_LANES,), bool)
    lane_inter = np.zeros((MAX_LANES,), np.float32)
    if lanes:
        cls = np.stack([l[0] for l in lanes])                         # [L, P, 2]
        dists = np.linalg.norm(cls - origin, axis=-1).min(axis=1)     # [L]
        order = [i for i in np.argsort(dists) if dists[i] <= LANE_RADIUS][:MAX_LANES]
        for j, i in enumerate(order):
            lane[j] = (cls[i] - origin) @ rot.T
            lane_mask[j] = True
            lane_inter[j] = lanes[i][1]

    focal_type = str(groups[focal_id]["object_type"].iloc[0]).lower()
    return dict(
        hist=hist.astype(np.float32), hist_mask=hist_mask,
        fut=fut.astype(np.float32), fut_mask=fut_mask,
        agent_type=np.int64(TYPE_TO_ID.get(focal_type, TYPE_TO_ID["unknown"])),
        nbr=nbr, nbr_mask=nbr_mask, nbr_type=nbr_type,
        lane=lane, lane_mask=lane_mask, lane_inter=lane_inter,
        origin=origin.astype(np.float64), theta=np.float64(theta),
        scenario_id=str(df["scenario_id"].iloc[0]) if "scenario_id" in df.columns else "",
        city=str(df["city"].iloc[0]) if "city" in df.columns else "",
    )


def load_and_process(scenario_dir):
    try:
        pq = glob.glob(os.path.join(scenario_dir, "scenario_*.parquet"))
        mp = glob.glob(os.path.join(scenario_dir, "log_map_archive_*.json"))
        if not pq:
            return None
        df = pd.read_parquet(pq[0])
        lanes = []
        if mp:
            with open(mp[0]) as f:
                lanes = extract_lanes(json.load(f))
        return process_scenario(df, lanes)
    except KeyError:
        raise
    except Exception as e:  # corrupted file etc. -> skip, but report
        print(f"[skip] {scenario_dir}: {e}")
        return None


def stack_samples(samples):
    keys = samples[0].keys()
    return {k: np.stack([s[k] for s in samples]) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True, help="folder containing one sub-folder per scenario")
    ap.add_argument("--out", required=True, help="output .npz file")
    ap.add_argument("--max_scenarios", type=int, default=None)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    args = ap.parse_args()

    dirs = sorted(d for d in glob.glob(os.path.join(args.raw_dir, "*")) if os.path.isdir(d))
    if args.max_scenarios:
        dirs = dirs[: args.max_scenarios]
    print(f"Processing {len(dirs)} scenarios from {args.raw_dir} with {args.workers} workers")

    with Pool(args.workers) as pool:
        out = list(tqdm(pool.imap(load_and_process, dirs, chunksize=16), total=len(dirs)))
    samples = [s for s in out if s is not None]
    print(f"Kept {len(samples)} / {len(dirs)} scenarios")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **stack_samples(samples))
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()

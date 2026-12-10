"""End-to-end pipeline check on small *synthetic* scenarios (no download needed).

Synthetic scenes mimic the AV2 parquet/map format: agents drive along straight
or curved lanes with noise. The numbers it produces are meaningless; it only
checks that preprocessing -> split -> baselines -> (training) -> evaluation ->
figures run without errors.

python tests/smoke_test.py            # from the project root
"""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.preprocess import process_scenario, extract_lanes, stack_samples  # noqa: E402
from src.config import TOTAL_LEN, DT  # noqa: E402

TMP = os.path.join(ROOT, "smoke_tmp")


def arc(start, heading, curvature, speed, n):
    pts, h, p = [], heading, np.array(start, float)
    for _ in range(n):
        pts.append((p[0], p[1], h))
        p = p + speed * DT * np.array([np.cos(h), np.sin(h)])
        h = h + curvature * speed * DT
    return np.array(pts)


def make_scene(rng, sid):
    origin = rng.uniform(-2000, 2000, 2)
    head = rng.uniform(-np.pi, np.pi)
    curv = rng.choice([0.0, 0.0, 0.03, -0.03])
    lanes = {}
    for j, (c, off) in enumerate([(curv, 0.0), (0.0, 3.5), (-curv, -3.5)]):
        base = origin + off * np.array([-np.sin(head), np.cos(head)]) - 40 * np.array([np.cos(head), np.sin(head)])
        cl = arc(base, head, c, 100.0, 15)[:, :2]  # 15 points, 10 m apart
        n = np.array([-np.sin(head), np.cos(head)]) * 1.75
        lanes[str(j)] = {"id": j, "is_intersection": bool(c != 0),
                         "left_lane_boundary": [{"x": x, "y": y, "z": 0} for x, y in cl + n],
                         "right_lane_boundary": [{"x": x, "y": y, "z": 0} for x, y in cl - n]}
    rows = []
    n_agents = rng.integers(2, 10)
    for a in range(n_agents):
        speed = rng.uniform(1, 15)
        start = origin + rng.normal(0, 15, 2) - 30 * np.array([np.cos(head), np.sin(head)])
        tr = arc(start, head + rng.normal(0, 0.1), curv if a == 0 else rng.choice([0, curv]), speed, TOTAL_LEN)
        tr[:, :2] += rng.normal(0, 0.05, (TOTAL_LEN, 2))
        first = 0 if a == 0 else rng.integers(0, 40)
        otype = "vehicle" if a == 0 or rng.random() < 0.7 else "pedestrian"
        for t in range(first, TOTAL_LEN):
            v = speed * np.array([np.cos(tr[t, 2]), np.sin(tr[t, 2])])
            rows.append(dict(observed=t < 50, track_id=str(a), object_type=otype, object_category=3 if a == 0 else 1,
                             timestep=t, position_x=tr[t, 0], position_y=tr[t, 1], heading=tr[t, 2],
                             velocity_x=v[0], velocity_y=v[1], scenario_id=sid, focal_track_id="0", city="synth"))
    return pd.DataFrame(rows), {"lane_segments": lanes}


def build(n, seed, path):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        df, mp = make_scene(rng, f"synthetic-{seed}-{i:05d}")
        samples.append(process_scenario(df, extract_lanes(mp)))
    np.savez(path, **stack_samples(samples))


def run(*cmd):
    print("$", " ".join(cmd))
    subprocess.run([sys.executable, "-m", *cmd], cwd=ROOT, check=True)


if __name__ == "__main__":
    shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP)
    build(600, 0, os.path.join(TMP, "train_raw.npz"))
    build(150, 1, os.path.join(TMP, "val_raw.npz"))

    # sanity: the focal agent is at the origin facing +x at t = 49
    d = np.load(os.path.join(TMP, "train_raw.npz"))
    assert np.allclose(d["hist"][:, -1, :2], 0, atol=1e-5)
    assert np.allclose(d["hist"][:, -1, 4], 1, atol=1e-5)  # cos(relative heading) = 1
    print("preprocessing OK:", {k: v.shape for k, v in d.items()})

    data, res = os.path.join(TMP, "processed"), os.path.join(TMP, "results")
    run("src.split", "--train_raw", f"{TMP}/train_raw.npz", "--val_raw", f"{TMP}/val_raw.npz", "--out_dir", data)
    run("src.baselines", "--data_dir", data, "--out_dir", res)
    try:
        import torch  # noqa: F401
        for m, extra in [("mlp", []), ("lstm", []), ("context", []), ("context", ["--no_map"])]:
            run("src.train", "--model", m, "--name", f"{m}{'_nomap' if extra else ''}_smoke",
                "--epochs", "2", "--data_dir", data, "--out_dir", res, *extra)
    except ImportError:
        print("PyTorch not installed - skipping neural-model smoke test")
    run("src.evaluate", "--data_dir", data, "--out_dir", res)
    run("src.visualize", "--data_dir", data, "--out_dir", res, "--models", "const_vel", "knn")
    print("\nSMOKE TEST PASSED")

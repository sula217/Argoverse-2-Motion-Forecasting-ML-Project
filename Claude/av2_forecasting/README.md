# Machine Learning-Based Motion Forecasting for Autonomous Driving

ELCE 455 – Machine Learning with Python, Fall 2026
Team: Sultan Zhetpissov, Rauan Sabyr, Aiym Kosdauletova

Given 5 s of observed motion of a focal road user (vehicle, pedestrian, cyclist, bus, …) and its surroundings
(nearby agents + HD-map lanes), predict its 2-D position for the next 6 s (60 steps at 10 Hz) on the
[Argoverse 2 Motion Forecasting Dataset](https://www.argoverse.org/av2.html).

## Project structure

```
src/
  config.py       constants (horizons, context sizes, object types, K=6, 2 m miss threshold)
  preprocess.py   raw AV2 scenario (.parquet + map .json) -> agent-centric numpy arrays
  split.py        train / val / test files (see "Data split")
  metrics.py      minADE, minFDE, miss rate, brier-minFDE, error vs horizon
  baselines.py    constant velocity, ridge regression, k-nearest neighbours
  models.py       MLP, LSTM and Context (LSTM + lane encoder + Transformer fusion) networks, WTA loss
  train.py        training loop, early stopping on val, saves predictions
  evaluate.py     test-set tables (overall + per object type)
  visualize.py    figures for the report / slides
scripts/
  download_subset.sh   download N scenarios of a split with s5cmd
  run_all.sh           whole pipeline in one command
notebooks/
  colab_pipeline.ipynb same pipeline step by step on Google Colab (GPU)
tests/
  smoke_test.py   end-to-end check on synthetic scenes (no download needed)
```

## 1. Requirements

Python ≥ 3.9 and the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

A GPU is recommended for the neural models (Google Colab T4 is enough). Data download uses
[s5cmd](https://github.com/peak/s5cmd); the notebook installs it automatically. The official `av2` API is **not**
required – the parquet files and map JSON are read directly with pandas/json.

## 2. Data

The full dataset has 250k scenarios (tens of GB), so we use a subset:

```bash
bash scripts/download_subset.sh train 20000 data/av2   # -> data/av2/train/<scenario_id>/
bash scripts/download_subset.sh val    4000 data/av2   # -> data/av2/val/<scenario_id>/
```

Each scenario folder contains `scenario_<id>.parquet` (all tracks, 110 timesteps) and
`log_map_archive_<id>.json` (local vector map). Scenario IDs are random UUIDs, so the first *N* in sorted order
form a random but reproducible subset.

### Preprocessing (`src/preprocess.py`)

For every scenario:

* **Focal agent**: history = steps 0–49 (5 s), target = steps 50–109 (6 s).
* **Agent-centric normalisation**: all coordinates are translated so the focal agent is at (0, 0) at t = 49 and
  rotated so it faces +x. Rigid transforms preserve distances, so metrics are unaffected.
* **Per-step features** (6): x, y, vx, vy, cos(heading), sin(heading) + a validity mask; object type as an ID.
* **Social context**: up to 16 nearest agents (≤ 50 m) visible at t = 49, same 6 features over their history.
* **Map context**: up to 32 nearest lane segments (≤ 60 m); each centerline (mean of left/right boundaries)
  resampled to 20 points, plus an `is_intersection` flag.

```bash
python -m src.preprocess --raw_dir data/av2/train --out data/processed/train_raw.npz
python -m src.preprocess --raw_dir data/av2/val   --out data/processed/val_raw.npz
```

### Data split (`src/split.py`)

AV2 hides test-set ground truth, so:

| our split | source | use |
|---|---|---|
| train (90 %) | subset of official AV2 *train* | fitting |
| val (10 %)   | subset of official AV2 *train*, scenario-level random split, seed 42 | model selection, hyper-parameters, early stopping |
| test         | subset of official AV2 *val* | final evaluation only, used once |

```bash
python -m src.split --train_raw data/processed/train_raw.npz --val_raw data/processed/val_raw.npz --out_dir data/processed
```

## 3. Methods

| name | type | context | modes |
|---|---|---|---|
| `const_vel` | physics baseline: average velocity over last *w* steps, linear extrapolation (*w* tuned on val) | – | 1 |
| `ridge` | linear regression on flattened history + type one-hot (α, history length tuned on val) | – | 1 |
| `knn` | the 6 most similar training histories; their futures are the 6 predictions, confidence ∝ 1/distance | – | 6 |
| `mlp_k6` | MLP on flattened history | – | 6 |
| `lstm_k1`, `lstm_k6` | 2-layer LSTM encoder + MLP decoder | – | 1 / 6 |
| `context_k6` | LSTM encoders for focal + neighbours, PointNet lane encoder, 2-layer Transformer fusing all tokens, MLP head | social + map | 6 |
| `context_nomap`, `context_nosocial` | ablations of `context_k6` | one of them | 6 |

**Multi-modal training.** Neural models output K = 6 trajectories + confidence scores and use a
*winner-takes-all* loss: only the trajectory closest to the ground truth is regressed (smooth-L1), and a
cross-entropy term teaches the scores to rank it first. This avoids averaging distinct manoeuvres (e.g. turn vs
straight) into one implausible path.

**Training details.** AdamW (lr 1e-3, weight decay 1e-4), one-cycle LR schedule, batch 128, up to 40 epochs,
gradient clipping at 5, early stopping (patience 8) on **val** minFDE₆, random left/right mirroring as data
augmentation (`--no_aug` disables it), seed 0.

## 4. Evaluation metrics (`src/metrics.py`)

Following the AV2 single-agent challenge:

* **minADE_K / minFDE_K** – among the K most confident predictions, take the one with the smallest final error;
  report its average (ADE) and final (FDE) displacement error in metres. K = 1 measures the single best guess,
  K = 6 measures whether *any* of the 6 hypotheses was right.
* **MR_K** – miss rate, fraction of scenarios with minFDE_K > 2 m.
* **brier-minFDE_6** – minFDE₆ + (1 − p)², where p is the confidence of the chosen trajectory (rewards calibrated
  scores).

## 5. Running everything

```bash
bash scripts/run_all.sh 20000 4000          # download, preprocess, train, evaluate, plot
```

or step by step:

```bash
python -m src.baselines
python -m src.train --model mlp     --name mlp_k6
python -m src.train --model lstm    --name lstm_k1 --k 1
python -m src.train --model lstm    --name lstm_k6
python -m src.train --model context --name context_k6
python -m src.train --model context --name context_nomap    --no_map
python -m src.train --model context --name context_nosocial --no_social
python -m src.evaluate
python -m src.visualize --models const_vel knn lstm_k6 context_k6
```

On Google Colab, open `notebooks/colab_pipeline.ipynb` and run all cells.

Quick check without downloading data (synthetic scenes, numbers meaningless):

```bash
python tests/smoke_test.py
```

## 6. Outputs (reproducing the reported results)

```
results/
  metrics_test.csv / .md     main results table (Results section of the report)
  metrics_by_type.csv        minADE6 / minFDE6 / MR6 per focal object type
  error_vs_horizon.csv       top-1 error at 1…6 s
  baselines_summary.json     hyper-parameters selected on val
  runs/<name>/history.csv    per-epoch train loss and val metrics
  runs/<name>/config.json    all hyper-parameters, #parameters, training time, best val score
  runs/<name>/best.pt        model weights
  preds/<name>_{val,test}.npz  predictions [N, K, 60, 2] and probabilities [N, K]
  figures/*.png              dataset stats, training curves, metric bars, error vs horizon, example scenes
```

With the fixed subset sizes, seeds and split, rerunning the commands above reproduces the tables (small
run-to-run differences on GPU are possible because of non-deterministic CUDA kernels).

## 7. Acknowledgements and external resources

* Dataset: Argoverse 2 Motion Forecasting (Wilson et al., *Argoverse 2: Next Generation Datasets for Self-Driving
  Perception and Forecasting*, NeurIPS Datasets & Benchmarks 2021). Data is downloaded from the official public
  bucket and is **not** redistributed in this repository.
* Baseline choice (constant velocity, nearest neighbours, LSTM) follows the Argoverse 1 forecasting baselines
  (Chang et al., CVPR 2019; https://github.com/jagjeet-singh/argoverse-forecasting). Our code is a
  re-implementation for AV2; no code was copied from that repository.
* The context model draws on ideas from VectorNet (Gao et al., CVPR 2020: polyline encoders with max-pooling) and
  Transformer-based forecasters; the winner-takes-all multi-modal loss is standard in this literature
  (e.g. Cui et al., ICRA 2019, *Multimodal trajectory predictions…*).
* Libraries: NumPy, pandas, PyArrow, scikit-learn, PyTorch, Matplotlib.

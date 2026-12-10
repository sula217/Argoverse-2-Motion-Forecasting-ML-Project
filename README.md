# Machine Learning-Based Motion Forecasting for Autonomous Driving

Course project for **ELCE 455: Machine Learning with Python**.

**Team Members:**
- Sultan Zhetpissov
- Aiym Kosdauletova
- Rauan Sabyr

## Project overview

We predict the next **6 seconds (60 timesteps)** of a focal road user's 2D trajectory from the preceding **5 seconds (50 timesteps)** of observed motion in Argoverse 2 (10 Hz). Each model predicts a single future trajectory per scenario (**K = 1**).

- **Input:** `(50, 6)` per scenario: relative x/y position, x/y velocity, and sine/cosine of heading.
- **Target:** `(60, 2)` future x/y positions relative to the last observed position.
- **Preprocessing:** The input feature scaler is fitted on the training partition only, then applied to validation and test data.
- **Metrics:** Average Displacement Error (**ADE**) and Final Displacement Error (**FDE**), in meters; lower is better.

The notebook compares a **Constant Velocity** physics baseline, **Ridge Regression**, **Decision Tree Regression**, **Random Forest Regression**, several **Gated Recurrent Unit (GRU)** configurations, and a **Long Short-Term Memory (LSTM)** network.

The best-performing configuration, **GRU (128 hidden units, 2 layers)**, achieved **test ADE = 3.2060 m** and **test FDE = 8.2789 m** on the sampled test set.

## Repository contents

The enclosing directory can have any name, but execute the notebook **from the directory containing** `data/`, `models/`, and `figures/`:

```text
project-root/
├── README.md
├── autopilot_project.ipynb      # End-to-end experiment notebook
├── figures/                          # Generated output figures
│   ├── error_vs_horizon.png
│   ├── ade_by_agent_type.png
│   ├── ade_by_speed.png
│   ├── ridge_gru_map_comparison.png
│   └── map_examples_by_agent_type.png
├── models/                           # Saved trained models and feature scaler
│   ├── scaler.joblib
│   ├── ridge.joblib
│   ├── decision_tree.joblib
│   ├── random_forest.joblib
│   ├── gru_30pct_h64_l2_ade.pt
│   ├── gru_30pct_h128_l1_ade.pt
│   ├── gru_30pct_h128_l2_ade.pt
│   └── lstm_30pct_h128_l2_ade.pt
└── data/                             # Download separately; not redistributed
    └── argoverse2/
        ├── train/<scenario-id>/
        │   ├── scenario_<scenario-id>.parquet
        │   └── log_map_archive_<scenario-id>.json
        ├── val/<scenario-id>/
        │   ├── scenario_<scenario-id>.parquet
        │   └── log_map_archive_<scenario-id>.json
        ├── test/<scenario-id>/
        │   ├── scenario_<scenario-id>.parquet
        │   └── log_map_archive_<scenario-id>.json
        └── av2_mf_focal_test_annotations.parquet
```

The notebook uses `.parquet` files to extract trajectories. The map `.json` files support exploratory inspection and the final qualitative visualizations; **HD maps are not forecasting-model inputs**. The `figures/` directory is created by the notebook when needed. The `models/` directory contains the trained models and feature scaler used to reproduce the reported comparisons without retraining. To train models again, follow *Mode B* below.

## Software and packages

- Python **3.10 or newer** (3.10/3.11 are practical choices)
- Jupyter Notebook or JupyterLab
- NumPy, pandas, PyArrow, Matplotlib, scikit-learn, joblib
- PyTorch (CPU supported; a CUDA-capable GPU is optional for neural-network training)

From the project root, install the required packages:

```bash
python -m pip install numpy pandas pyarrow matplotlib scikit-learn joblib torch notebook
```

## Obtain and prepare the dataset

1. Download the **Argoverse 2 Motion Forecasting Dataset** (Train, Validation, and Test partitions) from the [official Argoverse website](https://www.argoverse.org/av2.html). See also the [motion forecasting user guide](https://argoverse.github.io/user-guide/tasks/motion_forecasting.html).
2. Download the separately released **Single-Agent Test Annotations**. These are required for independent test-set ADE/FDE evaluation.
3. Extract the official partitions under `data/argoverse2/train/`, `data/argoverse2/val/`, and `data/argoverse2/test/`, retaining the original scenario-folder names and `.parquet`/map `.json` files.
4. Place the released test annotations at exactly `data/argoverse2/av2_mf_focal_test_annotations.parquet`.

Without the downloaded dataset, the notebook cannot perform its data loading, retraining, or evaluation steps.

## Experimental split

The notebook preserves the official, non-overlapping Train/Validation/Test partitions, then samples scenarios **within** each partition using `random.Random(42)`:

| Partition | Fraction of official partition | Selected scenarios | Purpose |
|---|---:|---:|---|
| Train | 30% | 59,972 | Fit models |
| Validation | 10% | 2,498 | Tune hyperparameters and select models |
| Test | 10% | 2,498 | Independent final evaluation |

Earlier preliminary experiments used 10% of the training partition (19,990 scenarios); the current notebook is configured for **30% training**. The same sampled validation and test scenarios are used across the compared methods.

## Run the notebook

Open a terminal **in the project root** and launch:

```bash
jupyter notebook autopilot_project.ipynb
```

After preparing the dataset, choose one of the modes below in the early configuration cell. Then run all cells from top to bottom (**Kernel → Restart & Run All**).

### Mode A: Re-evaluate existing saved models

Use this configuration **only if the required saved models are present** in `models/`:

```python
RETRAIN_CLASSICAL = False
TRAIN_NEURAL = False
LOAD_FOREST = True
```

This loads the saved feature scaler and classical models (`.joblib`) together with the trained GRU/LSTM weights (`.pt`), then generates the validation/test metrics and figures. With `LOAD_FOREST = True`, `models/random_forest.joblib` must be present. To run without Random Forest, set `LOAD_FOREST = False`. The corresponding `.pt` files are needed to evaluate the trained recurrent models.


### Mode B: Retrain the models (optional)

The saved trained models are included in the submission, so retraining is optional. To train the models again, change the configuration to:

```python
RETRAIN_CLASSICAL = True
TRAIN_NEURAL = True
LOAD_FOREST = True
```

The notebook fits the feature scaler and classical models on the training split, selects model configurations using validation ADE, and saves the resulting models to `models/`.

**For a fresh retraining run:** The notebook trains a GRU/LSTM configuration only if its corresponding `.pt` model file is missing. Move or delete previously saved model files before restarting the notebook if you want to retrain every model from scratch. Keep each trained model paired with the scaler fitted for that training run.

Full retraining, particularly the Random Forest hyperparameter search, can be computationally expensive and memory-intensive. A GPU is recommended for faster GRU/LSTM training but is not required.


## Reproduce the reported results and figures

After the notebook finishes successfully:

1. **Validation model comparison:** Section 5 generates ADE/FDE and additional error-analysis tables for the sampled validation split.
2. **Prediction horizon:** `figures/error_vs_horizon.png` plots average displacement error from 0.1 to 6.0 seconds.
3. **Agent categories:** `figures/ade_by_agent_type.png` compares validation ADE across focal-agent types.
4. **Observed-speed groups:** `figures/ade_by_speed.png` compares validation ADE across observed-speed quartiles.
5. **Independent test results:** Section 6 uses the released focal-agent test annotations to evaluate selected models on the sampled test partition.
6. **Ridge versus GRU on HD maps:** `figures/ridge_gru_map_comparison.png` shows selected test examples where GRU or Ridge performs better, alongside a difficult GRU prediction.
7. **Trajectories by road-user type:** `figures/map_examples_by_agent_type.png` shows representative Ridge and GRU predictions for vehicles, pedestrians, buses, cyclists, and motorcyclists on HD maps.

The final two figures use map information **only for visualization**, not for forecasting. Their generation requires the corresponding sampled test-scenario map JSON files.

### Reported test results

The following values are from the notebook's recorded test-comparison output:

| Method | ADE (m) | FDE (m) |
|---|---:|---:|
| Constant Velocity | 4.7381 | 12.2263 |
| Ridge | 3.6355 | 9.7028 |
| Decision Tree | 4.2565 | 10.6896 |
| Random Forest | 3.5085 | 9.0209 |
| **GRU (128×2)** | **3.2060** | **8.2789** |
| LSTM (128×2) | 3.2114 | 8.2964 |

Fresh neural-network training may produce slightly different scores depending on library versions, execution device, and nondeterministic operations. Scenario sampling is seeded with 42.

## External resources and project contributions

- **Argoverse 2 Motion Forecasting:** Publicly released dataset, scenario Parquet records, focal-agent ground-truth annotations, and HD maps. Source: [Argoverse](https://www.argoverse.org/av2.html). Reference: *Argoverse 2: Next Generation Datasets for Self-Driving Perception and Forecasting*.
- **scikit-learn:** StandardScaler, Ridge Regression, Decision Tree, and Random Forest implementations ([documentation](https://scikit-learn.org/stable/)).
- **PyTorch:** GRU and LSTM implementations, automatic differentiation, and model training ([documentation](https://pytorch.org/)).
- **NumPy, pandas, PyArrow, Matplotlib, joblib:** Data preparation, Parquet loading, numerical operations, visualization, and saving trained models.
- **Our project work:** Focal-agent extraction, engineered features, baseline comparisons, model configurations and tuning, training and evaluation pipeline, error analyses, and generated figures, as implemented in the accompanying team notebook. All forecasting models were trained as part of this project; no external pretrained forecasting models were used.

"""Shared constants for the AV2 motion-forecasting project."""

# Argoverse 2 scenarios: 11 s at 10 Hz = 110 timesteps
OBS_LEN = 50          # 5 s of observed history
PRED_LEN = 60         # 6 s prediction horizon
TOTAL_LEN = OBS_LEN + PRED_LEN
DT = 0.1              # seconds per timestep

# Context sizes (kept small so a subset fits in Colab RAM)
MAX_NEIGHBORS = 16    # nearest surrounding agents at t = OBS_LEN-1
NEIGHBOR_RADIUS = 50.0
MAX_LANES = 32        # nearest lane segments
LANE_RADIUS = 60.0
LANE_POINTS = 20      # each lane centerline resampled to this many points

# Per-timestep agent feature vector: x, y, vx, vy, cos(h), sin(h)
AGENT_FEAT_DIM = 6

# Object types (as stored in AV2 parquet files, lowercase)
OBJECT_TYPES = [
    "vehicle", "pedestrian", "motorcyclist", "cyclist", "bus",
    "static", "background", "construction", "riderless_bicycle", "unknown",
]
TYPE_TO_ID = {t: i for i, t in enumerate(OBJECT_TYPES)}
NUM_TYPES = len(OBJECT_TYPES)

# Evaluation (official AV2 single-agent settings)
K_MODES = 6
MISS_THRESHOLD = 2.0  # metres

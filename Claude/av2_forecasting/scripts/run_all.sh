#!/usr/bin/env bash
# Full pipeline: download -> preprocess -> split -> baselines -> neural models -> evaluate -> figures
# Usage: bash scripts/run_all.sh [N_TRAIN] [N_TEST]
set -euo pipefail
N_TRAIN=${1:-20000}
N_TEST=${2:-4000}
WORKERS=${WORKERS:-$(nproc)}
EPOCHS=${EPOCHS:-40}

bash scripts/download_subset.sh train "${N_TRAIN}" data/av2
bash scripts/download_subset.sh val   "${N_TEST}"  data/av2

python -m src.preprocess --raw_dir data/av2/train --out data/processed/train_raw.npz --workers "${WORKERS}"
python -m src.preprocess --raw_dir data/av2/val   --out data/processed/val_raw.npz   --workers "${WORKERS}"
python -m src.split --train_raw data/processed/train_raw.npz --val_raw data/processed/val_raw.npz --out_dir data/processed

python -m src.baselines

python -m src.train --model mlp     --name mlp_k6     --epochs "${EPOCHS}"
python -m src.train --model lstm    --name lstm_k1    --epochs "${EPOCHS}" --k 1
python -m src.train --model lstm    --name lstm_k6    --epochs "${EPOCHS}"
python -m src.train --model context --name context_k6 --epochs "${EPOCHS}"
python -m src.train --model context --name context_nomap    --epochs "${EPOCHS}" --no_map
python -m src.train --model context --name context_nosocial --epochs "${EPOCHS}" --no_social

python -m src.evaluate
python -m src.visualize --models const_vel knn lstm_k6 context_k6

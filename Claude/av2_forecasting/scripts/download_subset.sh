#!/usr/bin/env bash
# Download a subset of the Argoverse 2 Motion Forecasting dataset.
#
# Usage:  bash scripts/download_subset.sh <split> <num_scenarios> <out_dir>
# Example: bash scripts/download_subset.sh train 20000 data/av2
#          bash scripts/download_subset.sh val    4000 data/av2
#
# Requires s5cmd (https://github.com/peak/s5cmd). The bucket is public, no AWS
# account is needed. Scenario IDs are random UUIDs, so taking the first N in
# sorted order is effectively a random, reproducible subset.
set -euo pipefail

SPLIT=${1:?split (train|val|test)}
N=${2:?number of scenarios}
OUT=${3:-data/av2}
BUCKET="s3://argoverse/datasets/av2/motion-forecasting/${SPLIT}"

if ! command -v s5cmd >/dev/null 2>&1; then
  echo "s5cmd not found. Install it, e.g. on Colab/Linux:"
  echo "  wget -q https://github.com/peak/s5cmd/releases/download/v2.2.2/s5cmd_2.2.2_Linux-64bit.tar.gz"
  echo "  tar -xzf s5cmd_2.2.2_Linux-64bit.tar.gz s5cmd && sudo mv s5cmd /usr/local/bin/"
  exit 1
fi

mkdir -p "${OUT}/${SPLIT}"
LIST="${OUT}/${SPLIT}_ids.txt"
CMDS="${OUT}/${SPLIT}_cmds.txt"

echo "Listing ${BUCKET} ..."
s5cmd --no-sign-request ls "${BUCKET}/" | awk '{print $NF}' | sed 's#/$##' | sort | head -n "${N}" > "${LIST}"
echo "Selected $(wc -l < "${LIST}") scenarios"

: > "${CMDS}"
while read -r sid; do
  echo "cp \"${BUCKET}/${sid}/*\" \"${OUT}/${SPLIT}/${sid}/\"" >> "${CMDS}"
done < "${LIST}"

s5cmd --no-sign-request --numworkers 64 run "${CMDS}"
echo "Done: ${OUT}/${SPLIT}"

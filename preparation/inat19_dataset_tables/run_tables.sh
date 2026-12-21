#!/usr/bin/env bash
set -euo pipefail

dataset_root="${1:-$HOME/datasets/inaturalist-19-h}"
output_dir="${2:-$HOME/run/inat19_tables}"

python inat19_tables.py \
    --dataset-root "$dataset_root" \
    --output-dir "$output_dir" \
    --language en

#!/bin/bash
#SBATCH --job-name=cousin-mammalia
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=logs/cousin-mammalia-%j.out
#SBATCH --error=logs/cousin-mammalia-%j.err

set -eo pipefail

cd "$SLURM_SUBMIT_DIR"

source calmip/env.sh
export HC_PROFILE="${HC_PROFILE:-inat21_mammalia_full_soft_cousin_v1}"
echo "HC_PROFILE=$HC_PROFILE"

module list
nvidia-smi

# Vérification de la configuration
python - <<'PY'
import config as cfg

assert cfg.DATASET == "inat21"
assert cfg.DATASET_ROOT.name == "Mammalia"
assert cfg.DATASET_ROOT.parent.name == "inat21_subset_full"
assert cfg.DATASET_ROOT.is_dir()
assert not cfg.EVALUATE_TEST

print("Dataset :", cfg.DATASET_ROOT)
print("Results :", cfg.OUTPUT_ROOT / cfg.EXPERIMENT_NAME)
print("Method :", cfg.METHOD)
print("Experiments :", cfg.EXPERIMENTS)
PY

export BIND_CPUNODE=0

srun --unbuffered gbind python -u main.py

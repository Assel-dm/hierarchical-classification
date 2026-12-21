#!/bin/bash
#SBATCH --job-name=inat19h-cousin
#SBATCH --partition=shared-gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=2-12:00:00
#SBATCH --signal=TERM@120
#SBATCH --output=logs/%x-%j.log
#SBATCH --error=logs/%x-%j.log

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
exec 9>logs/inat19h-cousin.lock
flock -n 9 || { echo "Une campagne est déjà active dans ce projet." >&2; exit 1; }

source calmip/env.sh
export HC_PROFILE="${HC_PROFILE:-inat19h_soft_cousin_v1}"
echo "HC_PROFILE=$HC_PROFILE"
cp config.py "logs/config-${SLURM_JOB_ID}.py"
export BIND_CPUNODE=0
srun --unbuffered gbind python -u main.py

#!/bin/bash
#SBATCH --job-name=sdtt-sm-short
#SBATCH --partition=short-unkillable
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd /network/scratch/s/senthils/diffusion_models_distillation
bash scripts/sdtt/run_sdtt_small_distill.sh

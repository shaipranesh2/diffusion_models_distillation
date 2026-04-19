#!/bin/bash
#SBATCH --job-name=sdtt-sm-distill
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd /network/scratch/s/senthils/diffusion_models_distillation
bash scripts/sdtt/run_sdtt_small_distill.sh

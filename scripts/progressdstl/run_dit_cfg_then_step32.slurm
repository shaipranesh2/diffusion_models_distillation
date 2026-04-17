#!/bin/bash
#SBATCH --job-name=dmd-dit-plain
#SBATCH --partition=long
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
cd /network/scratch/s/senthils/diffusion_models_distillation
bash scripts/progressdstl/run_dit_cfg_then_step32.sh

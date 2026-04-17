#!/bin/bash
#SBATCH --job-name=dmd-dit-coco2
#SBATCH --partition=long
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --exclude=cn-a009
#SBATCH --output=%x-%j.out

set -euo pipefail
cd /network/scratch/s/senthils/diffusion_models_distillation
bash scripts/progressdstl/run_dit_coconut_from_plain_teacher.sh

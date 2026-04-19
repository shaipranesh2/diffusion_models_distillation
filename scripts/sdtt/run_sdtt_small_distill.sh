#!/usr/bin/env bash
set -euo pipefail

sdtt_root="/network/scratch/s/senthils/sdtt"
env_prefix="/network/scratch/s/senthils/conda_envs/sdtt"
conda_root="/home/mila/s/senthils/miniconda3"

source "$conda_root/etc/profile.d/conda.sh"
conda activate "$env_prefix"

export PYTHONPATH="/network/scratch/s/senthils/diffusion_models_distillation/scripts/sdtt/overrides:$sdtt_root/src:$sdtt_root/src/sdtt"
export TOKENIZERS_PARALLELISM=false
export HYDRA_FULL_ERROR=1
export LD_LIBRARY_PATH="/network/scratch/s/senthils/conda_envs/dmdistill/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/network/scratch/s/senthils/diffusion_models_distillation/scripts/sdtt/shims:$PYTHONPATH"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

mkdir -p "$sdtt_root/data_cache"
mkdir -p "$sdtt_root/outputs"

cd "$sdtt_root"
run_dir="$sdtt_root/outputs/distill_small_hf_sm/$(date +%Y.%m.%d)/$(date +%H%M%S)"
export SDTT_RUN_DIR="$run_dir"
checkpoint_path="${CKPT_PATH:-kuleshov-group/mdlm-owt}"
distill_steps="${DISTILL_STEPS:-2}"
grow_dt_every="${GROW_DT_EVERY:-1000000}"
learning_rate="${LR:-1e-5}"
start_from_hf="${START_FROM_HF:-1}"
student_num_steps="${STUDENT_NUM_STEPS:-32}"

use_coconut="${USE_COCONUT:-1}"
if [[ "$use_coconut" == "1" ]]; then
  export SDTT_COCONUT=1
  residual_alpha="${COCONUT_RESIDUAL_ALPHA:-0.1}"
  coconut_args=(
    +parameterization.coconut_student=True
    +parameterization.coconut_num_thoughts=1
    +parameterization.coconut_state_scale=1.0
    +parameterization.coconut_residual_alpha="$residual_alpha"
  )
else
  unset SDTT_COCONUT || true
  coconut_args=()
fi

python /network/scratch/s/senthils/diffusion_models_distillation/scripts/sdtt/train_sdtt_no_tb.py \
  mode=train \
  model=dit-orig-small \
  parameterization=multi-round-sdtt \
  "${coconut_args[@]}" \
  parameterization.checkpoint_path="$checkpoint_path" \
  parameterization.start_from_hf="$start_from_hf" \
  parameterization.num_distill_steps="$distill_steps" \
  parameterization.grow_dt_every="$grow_dt_every" \
  parameterization.distill_mode=kl-bwd \
  time_conditioning=False \
  loader.global_batch_size=8 \
  loader.eval_global_batch_size=8 \
  loader.batch_size=2 \
  loader.eval_batch_size=2 \
  loader.num_workers=8 \
  trainer.devices=4 \
  trainer.num_nodes=1 \
  trainer.accumulate_grad_batches=1 \
  trainer.num_sanity_val_steps=0 \
  trainer.max_steps=80000 \
  trainer.log_every_n_steps=10 \
  trainer.limit_val_batches=16 \
  trainer.val_check_interval=200 \
  eval.valid.n_samples=2 \
  eval.valid.num_steps="$student_num_steps" \
  callbacks.checkpoint_every_n_steps.every_n_train_steps=5000 \
  optim.lr="$learning_rate" \
  compile=False \
  wandb=null \
  data_preprocess.data_cache="$sdtt_root/data_cache" \
  hydra.run.dir="$run_dir"

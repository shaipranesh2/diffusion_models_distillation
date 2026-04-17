#!/usr/bin/env bash
set -euo pipefail

root_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
env_prefix=${ENV_PREFIX:-/network/scratch/s/senthils/conda_envs/dmdistill}
conda_root=${CONDA_ROOT:-/home/mila/s/senthils/miniconda3}

source "$conda_root/etc/profile.d/conda.sh"
conda activate "$env_prefix"

export PYTHONPATH="$root_dir:$root_dir/third_party/stable-diffusion:$root_dir/third_party/taming-transformers"
export HF_HOME="${HF_HOME:-$root_dir/data/imagenet_cache/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME}"

pretrained=${PRETRAINED_MODEL_NAME_OR_PATH:-facebook/DiT-XL-2-256}
run_name=${RUN_NAME:-imagenet_dit_plain_v1}
train_dir=${TRAIN_DATA_DIR:-$root_dir/data/imagenet_cache/autoencoders/data/ILSVRC2012_train/data}
validation_prompts=${VALIDATION_PROMPT_PATH:-$root_dir/configs/imagenet/prompts_imagenet_tiny.txt}
cfg_output_dir=${CFG_OUTPUT_DIR:-$root_dir/data/log/$run_name/cfg_distill/step64}
step_output_dir=${STEP_OUTPUT_DIR:-$root_dir/data/log/$run_name/stage_two_plain/step32}

common_args=(
  --pretrained_model_name_or_path "$pretrained"
  --train_data_dir "$train_dir"
  --validation_prompt_path "$validation_prompts"
  --train_batch_size "${TRAIN_BATCH_SIZE:-8}"
  --learning_rate "${LEARNING_RATE:-5e-6}"
  --num_workers "${NUM_WORKERS:-8}"
  --validation_steps "${VALIDATION_STEPS:-500}"
  --checkpointing_steps "${CHECKPOINTING_STEPS:-500}"
  --guidance_scale "${GUIDANCE_SCALE:-4.0}"
  --seed "${SEED:-23}"
  --lr_warmup_steps "${LR_WARMUP_STEPS:-100}"
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}"
)

echo "Starting plain DiT CFG distillation"
python "$root_dir/scripts/progressdstl/train_dit_plain_distill.py" \
  "${common_args[@]}" \
  --mode cfg \
  --output_dir "$cfg_output_dir" \
  --teacher_steps 64 \
  --student_steps 64 \
  --max_train_steps "${CFG_MAX_TRAIN_STEPS:-2000}" \
  --sample_guidance_scale "${CFG_SAMPLE_GUIDANCE_SCALE:-1.0}"

echo "Starting plain DiT 64->32 step distillation"
python "$root_dir/scripts/progressdstl/train_dit_plain_distill.py" \
  "${common_args[@]}" \
  --mode step \
  --teacher_model_path "$cfg_output_dir/step64" \
  --output_dir "$step_output_dir" \
  --teacher_steps 64 \
  --student_steps 32 \
  --max_train_steps "${STEP32_MAX_TRAIN_STEPS:-2000}" \
  --anchor_weight "${ANCHOR_WEIGHT:-1.0}" \
  --x0_weight "${X0_WEIGHT:-1.0}" \
  --sample_guidance_scale "${STEP32_SAMPLE_GUIDANCE_SCALE:-1.0}"

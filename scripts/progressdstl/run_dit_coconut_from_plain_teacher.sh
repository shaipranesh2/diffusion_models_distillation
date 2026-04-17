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

run_name=${RUN_NAME:-imagenet_dit_coconut_from_plain_v1}
train_dir=${TRAIN_DATA_DIR:-$root_dir/data/imagenet_cache/autoencoders/data/ILSVRC2012_train/data}
validation_prompts=${VALIDATION_PROMPT_PATH:-$root_dir/configs/imagenet/prompts_imagenet_tiny.txt}
teacher_model_path=${TEACHER_MODEL_PATH:-$root_dir/data/log/imagenet_dit_plain_v1/cfg_distill/step64/step64}
student_init_model_path=${STUDENT_INIT_MODEL_PATH:-$root_dir/data/log/imagenet_dit_plain_v1/stage_two_plain/step32/step32}
output_dir=${OUTPUT_DIR:-$root_dir/data/log/$run_name/stage_two_coconut_direct/step32}

python "$root_dir/scripts/progressdstl/train_dit_coconut_from_teacher.py" \
  --teacher_model_path "$teacher_model_path" \
  --student_init_model_path "$student_init_model_path" \
  --train_data_dir "$train_dir" \
  --output_dir "$output_dir" \
  --teacher_steps "${TEACHER_STEPS:-64}" \
  --student_steps "${STUDENT_STEPS:-32}" \
  --max_train_steps "${MAX_TRAIN_STEPS:-2000}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-3}" \
  --train_batch_size "${TRAIN_BATCH_SIZE:-8}" \
  --learning_rate "${LEARNING_RATE:-3e-6}" \
  --num_workers "${NUM_WORKERS:-8}" \
  --validation_steps "${VALIDATION_STEPS:-500}" \
  --checkpointing_steps "${CHECKPOINTING_STEPS:-500}" \
  --validation_prompt_path "$validation_prompts" \
  --resume_from_checkpoint "${RESUME_FROM_CHECKPOINT:-}" \
  --seed "${SEED:-23}" \
  --coconut_state_scale "${COCONUT_STATE_SCALE:-1.0}" \
  --anchor_weight "${ANCHOR_WEIGHT:-1.0}" \
  --x0_weight "${X0_WEIGHT:-1.0}" \
  --lr_warmup_steps "${LR_WARMUP_STEPS:-100}" \
  --max_grad_norm "${MAX_GRAD_NORM:-1.0}"

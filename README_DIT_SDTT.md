# DiT + SDTT Experiment Slice

This branch contains the DiT distillation code that was pushed earlier, plus the SDTT experiment wrapper/overrides used for the discrete text diffusion experiments.

It is not a full generic training framework. The scripts are wired to the scratch layout used during the experiments, so treat this as a reproducible experiment slice rather than a polished package.

## What is included

### DiT

- `diffdstl/dit_coconut.py`
- `diffdstl/dit_distill.py`
- `scripts/progressdstl/train_dit_plain_distill.py`
- `scripts/progressdstl/train_dit_coconut_from_teacher.py`
- `scripts/progressdstl/run_dit_cfg_then_step32.sh`
- `scripts/progressdstl/run_dit_cfg_then_step32.slurm`
- `scripts/progressdstl/run_dit_coconut_from_plain_teacher.sh`
- `scripts/progressdstl/run_dit_coconut_from_plain_teacher.slurm`

### SDTT

- `scripts/sdtt/train_sdtt_no_tb.py`
- `scripts/sdtt/run_sdtt_small_distill.sh`
- `scripts/sdtt/run_sdtt_small_distill.slurm`
- `scripts/sdtt/run_sdtt_small_distill_short.slurm`
- `scripts/sdtt/overrides/sdtt/loading_utils.py`
- `scripts/sdtt/overrides/sdtt/coconut.py`
- `scripts/sdtt/shims/flash_attn/...`

## Expected local layout

The SDTT wrapper assumes:

- this repo is at:
  - `/network/scratch/s/senthils/diffusion_models_distillation`
- the upstream SDTT repo is cloned separately at:
  - `/network/scratch/s/senthils/sdtt`
- the SDTT env is at:
  - `/network/scratch/s/senthils/conda_envs/sdtt`
- the DiT env is at:
  - `/network/scratch/s/senthils/conda_envs/dmdistill`

If your paths differ, edit:

- `scripts/sdtt/run_sdtt_small_distill.sh`
- `scripts/progressdstl/run_dit_cfg_then_step32.sh`
- `scripts/progressdstl/run_dit_coconut_from_plain_teacher.sh`

## Running DiT

### 1. Plain DiT baseline

This runs:

1. CFG distillation at 64 steps
2. plain 64 -> 32 step distillation

```bash
sbatch scripts/progressdstl/run_dit_cfg_then_step32.slurm
```

The main launcher is:

```bash
bash scripts/progressdstl/run_dit_cfg_then_step32.sh
```

Useful env overrides:

- `RUN_NAME`
- `TEACHER_MODEL_PATH`
- `TRAIN_DATA_DIR`
- `VALIDATION_STEPS`
- `CHECKPOINTING_STEPS`
- `GUIDANCE_SCALE`

### 2. Coconut DiT student

This trains the Coconut student from a teacher path and a student init path:

```bash
sbatch scripts/progressdstl/run_dit_coconut_from_plain_teacher.slurm
```

or directly:

```bash
bash scripts/progressdstl/run_dit_coconut_from_plain_teacher.sh
```

Useful env overrides:

- `TEACHER_MODEL_PATH`
- `STUDENT_INIT_MODEL_PATH`
- `RUN_NAME`
- `OUTPUT_DIR`
- `GUIDANCE_SCALE`
- `VALIDATION_STEPS`
- `CHECKPOINTING_STEPS`
- `RESUME_FROM_CHECKPOINT`

Example:

```bash
RUN_NAME=imagenet_dit_coconut_test \
TEACHER_MODEL_PATH=facebook/DiT-XL-2-256 \
STUDENT_INIT_MODEL_PATH=facebook/DiT-XL-2-256 \
GUIDANCE_SCALE=4.0 \
sbatch scripts/progressdstl/run_dit_coconut_from_plain_teacher.slurm
```

## Running SDTT

## Important note

The SDTT code here is a wrapper around the external SDTT repo, not a self-contained copy of SDTT itself.

Before running, clone the SDTT repo outside this tree:

```bash
git clone https://github.com/jdeschena/sdtt /network/scratch/s/senthils/sdtt
```

The wrapper script injects:

- custom loading override from `scripts/sdtt/overrides`
- a fallback `flash_attn` shim from `scripts/sdtt/shims`
- CSV logging instead of TensorBoard-only logging
- optional Coconut student wrapping

### 1. Plain SDTT run

```bash
USE_COCONUT=0 sbatch scripts/sdtt/run_sdtt_small_distill.slurm
```

### 2. Coconut SDTT run

```bash
USE_COCONUT=1 sbatch scripts/sdtt/run_sdtt_small_distill.slurm
```

### 3. Short smoke run

```bash
USE_COCONUT=1 sbatch scripts/sdtt/run_sdtt_small_distill_short.slurm
```

The main SDTT launcher is:

```bash
bash scripts/sdtt/run_sdtt_small_distill.sh
```

Useful env overrides:

- `USE_COCONUT`
- `CKPT_PATH`
- `START_FROM_HF`
- `DISTILL_STEPS`
- `GROW_DT_EVERY`
- `LR`
- `STUDENT_NUM_STEPS`
- `COCONUT_RESIDUAL_ALPHA`

Example plain run:

```bash
USE_COCONUT=0 \
DISTILL_STEPS=4 \
LR=6e-5 \
sbatch scripts/sdtt/run_sdtt_small_distill.slurm
```

Example Coconut run:

```bash
USE_COCONUT=1 \
DISTILL_STEPS=2 \
LR=1e-5 \
COCONUT_RESIDUAL_ALPHA=0.1 \
STUDENT_NUM_STEPS=512 \
sbatch scripts/sdtt/run_sdtt_small_distill.slurm
```

## Logging and outputs

### DiT

Outputs go under:

- `data/log/...`

Validation grids are saved under:

- `data/log/<run>/.../images/epoch0-stepXXX.grid.png`

### SDTT

Outputs go under timestamped folders inside:

- `/network/scratch/s/senthils/sdtt/outputs/distill_small_hf_sm`

Each run writes:

- `config.yaml`
- `logs_train.txt`
- `csv_logs/logs/version_0/metrics.csv`
- `student_checkpoints/...` when checkpointing fires

## Caveats

- Paths are scratch-specific.
- The SDTT integration depends on the external SDTT checkout.
- The `flash_attn` shim is a fallback compatibility layer, not a high-performance replacement.
- This branch captures experiment code, not a cleaned production release.

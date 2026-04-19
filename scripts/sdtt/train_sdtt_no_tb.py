#!/usr/bin/env python3
import os
import sys
from pathlib import Path

import hydra
import lightning as L
import torch
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
from loguru import logger
from omegaconf import OmegaConf
from transformers import AutoTokenizer

from sdtt.data import dataloader
from sdtt.data import utils as dutils
from sdtt.loading_utils import get_diffusion
from sdtt.utils import add_resolvers, prepare_logger, rm_null_values


class StdoutMetricsCallback(Callback):
    def on_validation_epoch_end(self, trainer, pl_module):
        if not trainer.is_global_zero:
            return
        metrics = trainer.callback_metrics
        parts = [f"step={trainer.global_step}"]
        if "valid/loss" in metrics:
            parts.append(f"valid/loss={float(metrics['valid/loss']):.6f}")
        if "valid/gpt2_ppl" in metrics:
            parts.append(f"valid/gpt2_ppl={float(metrics['valid/gpt2_ppl']):.6f}")
        if "teacher/gpt2_ppl" in metrics:
            parts.append(f"teacher/gpt2_ppl={float(metrics['teacher/gpt2_ppl']):.6f}")
        if len(parts) > 1:
            logger.info("Validation summary: " + ", ".join(parts))


def train(config):
    logger.info("Starting training")

    if config.get("wandb", None):
        wandb_args_dict = OmegaConf.to_object(config.wandb)
        wandb_args_dict = rm_null_values(wandb_args_dict)
        wandb_logger = L.pytorch.loggers.WandbLogger(
            config=OmegaConf.to_object(config),
            **wandb_args_dict,
        )
        loggers = (wandb_logger, CSVLogger("csv_logs", name="logs"))
    else:
        loggers = CSVLogger("csv_logs", name="logs")

    if (
        config.checkpointing.resume_from_ckpt
        and config.checkpointing.resume_ckpt_path is not None
        and dutils.fsspec_exists(config.checkpointing.resume_ckpt_path)
    ):
        ckpt_path = config.checkpointing.resume_ckpt_path
        logger.info(f"Training starting from checkpoint at {ckpt_path}")
    else:
        ckpt_path = None
        logger.info("Training starting from scratch (no checkpoint to reload)")

    callbacks = []
    if "callbacks" in config:
        for _, callback in config.callbacks.items():
            callbacks.append(hydra.utils.instantiate(callback))
    callbacks.append(StdoutMetricsCallback())

    tokenizer = AutoTokenizer.from_pretrained(config.tokenizer.name)
    datamodule = dataloader.TextDiffusionDataModule(config, tokenizer)

    model = get_diffusion(config, tokenizer)
    if config.compile:
        model.backbone = torch.compile(model.backbone)

    trainer = hydra.utils.instantiate(
        config.trainer,
        default_root_dir=os.getcwd(),
        callbacks=callbacks,
        strategy=hydra.utils.instantiate(config.strategy),
        logger=loggers,
    )

    trainer.fit(model, datamodule, ckpt_path=ckpt_path)


def main():
    add_resolvers()
    prepare_logger()
    torch.set_float32_matmul_precision("high")

    sdtt_root = Path(os.environ.get("SDTT_ROOT", "/network/scratch/s/senthils/sdtt"))
    config_dir = sdtt_root / "src" / "sdtt" / "configs"

    with hydra.initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = hydra.compose(config_name="config", overrides=sys.argv[1:])

    if hasattr(config, "seed"):
        L.seed_everything(config.seed)
    else:
        L.seed_everything(0)

    run_dir = Path(os.environ["SDTT_RUN_DIR"])
    run_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(run_dir)
    OmegaConf.save(config=config, f=Path(os.getcwd()) / "config.yaml")

    from torch import multiprocessing as mp

    mp.set_start_method("forkserver", force=True)

    logger.info(f"Arguments:\n{OmegaConf.to_yaml(config, resolve=True)}")
    if config.mode != "train":
        raise ValueError(f"This wrapper only supports mode=train, got {config.mode}")

    logger.add(Path(os.getcwd()) / "logs_train.txt")
    train(config)


if __name__ == "__main__":
    main()

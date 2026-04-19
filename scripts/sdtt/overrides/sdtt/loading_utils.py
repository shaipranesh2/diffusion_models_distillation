import os

import sdtt.core.distill.multi_round_sdtt as multi_round_module
from sdtt.coconut import CoconutMultiRoundSDTT


def _use_coconut(config):
    env_flag = os.environ.get("SDTT_COCONUT", "0") == "1"
    cfg_flag = bool(getattr(config.parameterization, "coconut_student", False))
    return env_flag or cfg_flag


def get_diffusion(config, tokenizer):
    mode = config.parameterization.name
    if mode != "multi-round-sdtt":
        raise ValueError(f"Unknown parameterization `{mode}`")
    if _use_coconut(config):
        return CoconutMultiRoundSDTT(config, tokenizer)
    return multi_round_module.MultiRoundSDTT(config, tokenizer)


def get_diffusion_module(config):
    mode = config.parameterization.name
    if mode != "multi-round-sdtt":
        raise ValueError(f"Unknown parameterization `{mode}`")
    return multi_round_module

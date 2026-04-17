import copy
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, DiTPipeline
from diffusers.models import Transformer2DModel


@dataclass
class DiTCoconutOutput:
    sample: torch.FloatTensor
    token_state: Optional[torch.FloatTensor] = None
    final_latent: Optional[torch.FloatTensor] = None


class CoconutDiTTransformer(torch.nn.Module):
    def __init__(self, transformer: Transformer2DModel, strict_coconut: bool = True):
        super().__init__()
        self.transformer = transformer
        self.strict_coconut = strict_coconut

    @property
    def config(self):
        return self.transformer.config

    def _patchify(self, hidden_states):
        if not self.transformer.is_input_patches:
            raise NotImplementedError("This Coconut DiT path expects a patch-based DiT transformer.")
        return self.transformer.pos_embed(hidden_states)

    def _unpatchify(self, hidden_states, timestep, class_labels):
        conditioning = self.transformer.transformer_blocks[0].norm1.emb(
            timestep, class_labels, hidden_dtype=hidden_states.dtype
        )
        shift, scale = self.transformer.proj_out_1(F.silu(conditioning)).chunk(2, dim=1)
        hidden_states = self.transformer.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        hidden_states = self.transformer.proj_out_2(hidden_states)

        height = width = int(hidden_states.shape[1] ** 0.5)
        hidden_states = hidden_states.reshape(
            shape=(-1, height, width, self.transformer.patch_size, self.transformer.patch_size, self.transformer.out_channels)
        )
        hidden_states = torch.einsum("nhwpqc->nchpwq", hidden_states)
        output = hidden_states.reshape(
            shape=(-1, self.transformer.out_channels, height * self.transformer.patch_size, width * self.transformer.patch_size)
        )
        latent_channels = self.transformer.config.in_channels
        if self.transformer.config.out_channels // 2 == latent_channels:
            output, _ = torch.split(output, latent_channels, dim=1)
        return output

    def forward(
        self,
        hidden_states: torch.FloatTensor,
        timestep: torch.LongTensor,
        class_labels: torch.LongTensor,
        coconut_state: Optional[torch.FloatTensor] = None,
        coconut_state_scale: float = 1.0,
        return_token_state: bool = False,
    ):
        hidden_states = self._patchify(hidden_states)
        if coconut_state is not None:
            coconut_state = coconut_state.to(device=hidden_states.device, dtype=hidden_states.dtype)
            if self.strict_coconut:
                hidden_states = coconut_state_scale * coconut_state
            else:
                hidden_states = hidden_states + coconut_state_scale * coconut_state

        for block in self.transformer.transformer_blocks:
            hidden_states = block(hidden_states, timestep=timestep, class_labels=class_labels)

        token_state = hidden_states
        sample = self._unpatchify(hidden_states, timestep, class_labels)
        if return_token_state:
            return DiTCoconutOutput(sample=sample, token_state=token_state)
        return DiTCoconutOutput(sample=sample)


def load_dit_teacher(model_name_or_path: str, torch_dtype=torch.float32):
    pipe = DiTPipeline.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
    ddims = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.scheduler = ddims
    return pipe


def clone_student_from_teacher(pipe: DiTPipeline):
    student_transformer = copy.deepcopy(pipe.transformer)
    student = CoconutDiTTransformer(student_transformer)
    student.requires_grad_(True)
    return student


def ddim_step(scheduler: DDIMScheduler, model_output, timestep, sample):
    if model_output.shape[1] == sample.shape[1] * 2:
        model_output, _ = torch.split(model_output, sample.shape[1], dim=1)
    if torch.is_tensor(timestep):
        timestep = timestep.to(device=sample.device, dtype=torch.long)
        if timestep.ndim == 0:
            timestep = timestep[None]
    else:
        timestep = torch.tensor([timestep], device=sample.device, dtype=torch.long)

    alphas_cumprod = scheduler.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)
    alpha_prod_t = alphas_cumprod[timestep].reshape(sample.shape[0], *([1] * (sample.ndim - 1)))

    step_ratio = scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    prev_timestep = timestep - step_ratio
    final_alpha = torch.as_tensor(scheduler.final_alpha_cumprod, device=sample.device, dtype=sample.dtype)
    alpha_prod_t_prev = torch.where(
        (prev_timestep >= 0).reshape(sample.shape[0], *([1] * (sample.ndim - 1))),
        alphas_cumprod[prev_timestep.clamp(min=0)].reshape(sample.shape[0], *([1] * (sample.ndim - 1))),
        final_alpha.reshape(1, *([1] * (sample.ndim - 1))),
    )

    beta_prod_t = 1 - alpha_prod_t
    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        pred_original_sample = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        pred_epsilon = model_output
    elif prediction_type == "sample":
        pred_original_sample = model_output
        pred_epsilon = (sample - alpha_prod_t.sqrt() * pred_original_sample) / beta_prod_t.sqrt()
    elif prediction_type == "v_prediction":
        pred_original_sample = alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
        pred_epsilon = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type}")

    pred_sample_direction = (1 - alpha_prod_t_prev).sqrt() * pred_epsilon
    prev_sample = alpha_prod_t_prev.sqrt() * pred_original_sample + pred_sample_direction
    return prev_sample

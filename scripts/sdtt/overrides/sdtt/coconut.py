import copy
import os
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from loguru import logger

from sdtt.core.distill.multi_round_sdtt import MultiRoundSDTT
from sdtt.core.diffusion.absorbing import gpt2_eval


class CoconutStudentBackbone(nn.Module):
    def __init__(
        self,
        base_backbone,
        num_thoughts=1,
        state_scale=1.0,
        residual_alpha=0.1,
    ):
        super().__init__()
        self.base = base_backbone
        self.inner = getattr(base_backbone, "backbone", base_backbone)
        self.num_thoughts = num_thoughts
        self.state_scale = state_scale
        self.residual_alpha = residual_alpha

    def _run_blocks(self, x, c):
        rotary_cos_sin = self.inner.rotary_emb(x)
        for block in self.inner.blocks:
            x = block(x, rotary_cos_sin, c, seqlens=None)
        return x

    def forward(self, indices, sigma):
        x = self.inner.vocab_embed(indices)
        c = F.silu(self.inner.sigma_map(sigma))

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            base_hidden = self._run_blocks(x, c)
            thought = base_hidden
            for _ in range(self.num_thoughts):
                thought = self._run_blocks(thought, c)
            corrected_hidden = base_hidden + self.residual_alpha * (thought - base_hidden)
            logits = self.inner.output_layer(corrected_hidden, c)

        return logits


class CoconutMultiRoundSDTT(MultiRoundSDTT):
    def __init__(self, config, tokenizer, verbose=True):
        super().__init__(config, tokenizer, verbose=verbose)
        num_thoughts = int(getattr(config.parameterization, "coconut_num_thoughts", 1))
        state_scale = float(getattr(config.parameterization, "coconut_state_scale", 1.0))
        residual_alpha = float(getattr(config.parameterization, "coconut_residual_alpha", 0.1))
        self._teacher_ppl_logged = False
        self.backbone = CoconutStudentBackbone(
            self.backbone,
            num_thoughts=num_thoughts,
            state_scale=state_scale,
            residual_alpha=residual_alpha,
        )
        self.init_ema()
        if verbose:
            logger.info(
                f"Enabled Coconut student wrapper: num_thoughts={num_thoughts}, "
                f"state_scale={state_scale}, residual_alpha={residual_alpha}, "
                f"trainable=full_student"
            )

    def iter_params(self):
        return (p for p in self.backbone.parameters() if p.requires_grad)

    @torch.no_grad()
    def sample_teacher(
        self,
        n_samples=8,
        num_steps=None,
        seq_len=1024,
        sampler="ancestral",
        verbose=False,
        add_bos=False,
        add_eos=False,
        project_fn=lambda x: x,
    ):
        assert sampler in ("ancestral", "analytic")
        if seq_len is None:
            seq_len = self.config.model.length
        if num_steps is None:
            num_steps = self.tot_num_sampl_steps

        batch = self._sample_prior(n_samples, seq_len)
        batch = project_fn(batch)

        if add_bos:
            batch[:, 0] = self.tokenizer.bos_token_id

        if add_eos:
            batch[:, -1] = self.tokenizer.eos_token_id

        ts = torch.linspace(1.0, self.sampling_eps, steps=num_steps + 1, device=self.device)
        dt = (1 - self.sampling_eps) / num_steps

        for i in range(num_steps):
            t = ts[i] * torch.ones(n_samples, 1, device=self.device)
            if sampler == "ancestral":
                _, new_batch = self._ddpm_update(
                    batch,
                    t,
                    dt,
                    forward=self.forward_teacher,
                )
            else:
                _, new_batch = self._analytic_update(
                    batch,
                    t,
                    dt,
                    forward=self.forward_teacher,
                )
            batch = project_fn(new_batch)

        if (batch == self.mask_index).any():
            t = ts[-1] * torch.ones(n_samples, 1, device=self.device)
            _, batch = self._ddpm_update(
                batch,
                t,
                dt,
                denoise=True,
                mask_idx=self.mask_index,
                forward=self.forward_teacher,
            )
            batch = project_fn(batch)

        return batch

    def on_validation_epoch_start(self):
        super().on_validation_epoch_start()

        if self._teacher_ppl_logged or self.config.eval.valid.n_samples <= 0:
            return

        teacher_samples = self.sample_teacher(
            n_samples=self.config.eval.valid.n_samples,
            num_steps=self.config.parameterization.orig_num_sampling_steps,
        )
        total_loss, total_num_samples = gpt2_eval(self.config, teacher_samples)

        total_loss = self.all_gather(data=torch.tensor(total_loss, device=self.device)).sum()
        total_num_samples = self.all_gather(
            data=torch.tensor(total_num_samples, device=self.device)
        ).sum()
        ppl = (total_loss / total_num_samples).exp()

        self.log(
            name="teacher/gpt2_ppl",
            value=ppl,
            on_step=False,
            on_epoch=True,
            sync_dist=False,
        )
        self._teacher_ppl_logged = True

    def _student_to_teacher(self):
        start = time.perf_counter()
        teacher_target = getattr(self.teacher[0], "backbone", self.teacher[0])
        if self.use_ema_on_growth:
            self.store_ema()
            student_ckpt = copy.deepcopy(self.backbone.inner.state_dict())
            self.restore_ema()
            self.backbone.inner.load_state_dict(student_ckpt)
            self.init_ema()
        else:
            student_ckpt = self.backbone.inner.state_dict()

        teacher_target.load_state_dict(student_ckpt)
        end = time.perf_counter()

        logger.info(f"Swapped Coconut student base into teacher in {end - start:.2f} seconds.")
        save_path = Path(os.getcwd()) / "student_checkpoints" / f"{self.trainer.global_step}.ckpt"
        self.trainer.save_checkpoint(save_path)

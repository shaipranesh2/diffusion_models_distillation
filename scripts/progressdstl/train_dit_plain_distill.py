#!/usr/bin/env python
import argparse
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from diffdstl.dit_distill import (
    cfg_teacher_prediction,
    clone_transformer,
    ddim_step_to,
    epsilon_to_x0,
    get_autocast_dtype,
    get_vae_scale_factor,
    load_dit_pipeline,
    load_validation_prompts,
    make_loader,
    move_scheduler_to_device,
    sample_plain_cfg_model,
    sample_plain_step_model,
    save_plain_model,
    set_seed,
    setup_torch_backends,
    split_model_output,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["cfg", "step"], required=True)
    parser.add_argument("--pretrained_model_name_or_path", required=True, type=str)
    parser.add_argument("--teacher_model_path", type=str, default=None)
    parser.add_argument("--train_data_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--teacher_steps", type=int, default=64)
    parser.add_argument("--student_steps", type=int, default=64)
    parser.add_argument("--max_train_steps", type=int, default=2000)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--validation_prompt_path", type=str, default=None)
    parser.add_argument("--guidance_scale", type=float, default=4.0)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--anchor_weight", type=float, default=1.0)
    parser.add_argument("--x0_weight", type=float, default=1.0)
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--sample_guidance_scale", type=float, default=1.0)
    return parser.parse_args()


def make_optimizer(student, learning_rate):
    kwargs = {"lr": learning_rate}
    if torch.cuda.is_available():
        try:
            return torch.optim.AdamW(student.parameters(), fused=True, **kwargs)
        except TypeError:
            pass
    return torch.optim.AdamW(student.parameters(), **kwargs)


def make_lr_lambda(max_train_steps, warmup_steps):
    def lr_lambda(step):
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = (step - warmup_steps) / float(max(1, max_train_steps - warmup_steps))
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return lr_lambda


def checkpoint_student(student, optimizer, scheduler, output_dir, step):
    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    student.save_pretrained(ckpt_dir / "transformer")
    torch.save(
        {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "global_step": step},
        ckpt_dir / "trainer.pt",
    )


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    setup_torch_backends()
    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast_dtype = get_autocast_dtype(device)
    use_autocast = autocast_dtype is not None
    master_dtype = torch.float32

    teacher_source = args.teacher_model_path or args.pretrained_model_name_or_path
    teacher_pipe = load_dit_pipeline(teacher_source, torch_dtype=master_dtype)
    teacher_pipe.transformer = teacher_pipe.transformer.to(device)
    teacher_pipe.vae = teacher_pipe.vae.to(device)
    teacher_pipe.transformer.eval().requires_grad_(False)
    teacher_pipe.vae.eval().requires_grad_(False)
    teacher_scheduler = teacher_pipe.scheduler
    teacher_scheduler.set_timesteps(args.teacher_steps, device=device)
    move_scheduler_to_device(teacher_scheduler, device)

    student = clone_transformer(teacher_pipe.transformer).to(device)
    optimizer = make_optimizer(student, args.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(args.max_train_steps, args.lr_warmup_steps),
    )

    vae_scale_factor = get_vae_scale_factor(teacher_pipe.vae)
    image_size = teacher_pipe.transformer.config.sample_size * vae_scale_factor
    _, loader = make_loader(args.train_data_dir, args.train_batch_size, args.num_workers, image_size)
    val_class_ids = load_validation_prompts(args.validation_prompt_path)

    factor = args.teacher_steps // args.student_steps
    if args.mode == "step" and factor != 2:
        raise ValueError(f"Current plain step distillation expects a 2x reduction. Got {args.teacher_steps}->{args.student_steps}.")

    global_step = 0
    while global_step < args.max_train_steps:
        for images, class_labels in loader:
            images = images.to(device, dtype=master_dtype, non_blocking=True)
            class_labels = class_labels.to(device, dtype=torch.long, non_blocking=True)

            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                    latents = teacher_pipe.vae.encode(images).latent_dist.sample()
                    latents = latents * teacher_pipe.vae.config.scaling_factor
                noise = torch.randn_like(latents)

                if args.mode == "cfg":
                    timestep_idx = torch.randint(0, len(teacher_scheduler.timesteps), (latents.shape[0],), device=device)
                    timestep = teacher_scheduler.timesteps[timestep_idx]
                    z_t = teacher_scheduler.add_noise(latents, noise, timestep)
                    with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                        teacher_target = cfg_teacher_prediction(
                            teacher_pipe.transformer,
                            z_t,
                            timestep,
                            class_labels,
                            args.guidance_scale,
                        )
                else:
                    coarse_idx = torch.randint(0, args.student_steps, (latents.shape[0],), device=device)
                    t0 = teacher_scheduler.timesteps[2 * coarse_idx]
                    t1 = teacher_scheduler.timesteps[2 * coarse_idx + 1]
                    t2 = torch.where(
                        (2 * coarse_idx + 2) < len(teacher_scheduler.timesteps),
                        teacher_scheduler.timesteps[(2 * coarse_idx + 2).clamp(max=len(teacher_scheduler.timesteps) - 1)],
                        torch.full_like(t0, -1),
                    )
                    z_t = teacher_scheduler.add_noise(latents, noise, t0)
                    with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                        teacher_out0 = teacher_pipe.transformer(z_t, timestep=t0, class_labels=class_labels).sample
                        teacher_out0 = split_model_output(teacher_pipe.transformer, teacher_out0)
                        z1 = ddim_step_to(teacher_scheduler, teacher_out0, t0, t1, z_t)
                        teacher_out1 = teacher_pipe.transformer(z1, timestep=t1, class_labels=class_labels).sample
                        teacher_out1 = split_model_output(teacher_pipe.transformer, teacher_out1)
                        teacher_anchor = ddim_step_to(teacher_scheduler, teacher_out1, t1, t2, z1)
                        teacher_x0 = epsilon_to_x0(teacher_scheduler, teacher_out1, t1, z1)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                student_pred = student(z_t, timestep=timestep if args.mode == "cfg" else t0, class_labels=class_labels).sample
                student_pred = split_model_output(student, student_pred)
                if args.mode == "cfg":
                    loss = F.mse_loss(student_pred, teacher_target)
                else:
                    student_anchor = ddim_step_to(teacher_scheduler, student_pred, t0, t2, z_t)
                    student_x0 = epsilon_to_x0(teacher_scheduler, student_pred, t0, z_t)
                    anchor_loss = F.mse_loss(student_anchor, teacher_anchor)
                    x0_loss = F.mse_loss(student_x0, teacher_x0)
                    loss = args.anchor_weight * anchor_loss + args.x0_weight * x0_loss

            loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            global_step += 1

            if global_step % 50 == 0 or global_step == 1:
                print(
                    f"mode={args.mode} step={global_step} loss={loss.item():.6f} lr={lr_scheduler.get_last_lr()[0]:.7f}",
                    flush=True,
                )

            if global_step % args.validation_steps == 0 or global_step == args.max_train_steps:
                if args.mode == "cfg":
                    sample_plain_cfg_model(
                        student,
                        teacher_pipe.vae,
                        teacher_scheduler,
                        val_class_ids,
                        args.teacher_steps,
                        args.sample_guidance_scale,
                        args.output_dir,
                        global_step,
                    )
                else:
                    sample_plain_step_model(
                        student,
                        teacher_pipe.vae,
                        teacher_scheduler,
                        val_class_ids,
                        args.teacher_steps,
                        args.student_steps,
                        args.sample_guidance_scale,
                        args.output_dir,
                        global_step,
                    )

            if global_step % args.checkpointing_steps == 0 or global_step == args.max_train_steps:
                checkpoint_student(student, optimizer, lr_scheduler, args.output_dir, global_step)

            if global_step >= args.max_train_steps:
                break

    metadata = {
        "mode": args.mode,
        "teacher_steps": args.teacher_steps,
        "student_steps": args.student_steps,
        "guidance_scale": args.guidance_scale,
        "sample_guidance_scale": args.sample_guidance_scale,
        "pipeline_type": "dit_plain_distill",
    }
    save_plain_model(student, teacher_pipe.vae, teacher_scheduler, args.output_dir, metadata)


if __name__ == "__main__":
    main()

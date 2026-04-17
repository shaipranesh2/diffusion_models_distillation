#!/usr/bin/env python
import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from diffdstl.dit_coconut import CoconutDiTTransformer
from diffdstl.dit_distill import (
    ddim_step_to,
    epsilon_to_x0,
    get_autocast_dtype,
    load_dit_pipeline,
    load_validation_prompts,
    make_label_loader,
    move_scheduler_to_device,
    save_image_grid,
    set_seed,
    setup_torch_backends,
    split_model_output,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--teacher_model_path", required=True, type=str)
    parser.add_argument("--student_init_model_path", required=True, type=str)
    parser.add_argument("--train_data_dir", required=True, type=str)
    parser.add_argument("--output_dir", required=True, type=str)
    parser.add_argument("--teacher_steps", type=int, default=64)
    parser.add_argument("--student_steps", type=int, default=32)
    parser.add_argument("--max_train_steps", type=int, default=2000)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=8)
    parser.add_argument("--learning_rate", type=float, default=3e-6)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--validation_steps", type=int, default=500)
    parser.add_argument("--checkpointing_steps", type=int, default=500)
    parser.add_argument("--validation_prompt_path", type=str, default=None)
    parser.add_argument("--resume_from_checkpoint", type=str, default=None)
    parser.add_argument("--seed", type=int, default=23)
    parser.add_argument("--coconut_state_scale", type=float, default=1.0)
    parser.add_argument("--anchor_weight", type=float, default=1.0)
    parser.add_argument("--x0_weight", type=float, default=0.0)
    parser.add_argument("--lr_warmup_steps", type=int, default=100)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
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
        return 0.5 * (1.0 + torch.cos(torch.tensor(torch.pi * progress))).item()

    return lr_lambda


def coconut_student_block(student, scheduler, z0, t0, t2, class_labels, state_scale):
    c0 = student(z0, timestep=t0, class_labels=class_labels, return_token_state=True)
    c1 = student(
        z0,
        timestep=t0,
        class_labels=class_labels,
        coconut_state=c0.token_state,
        coconut_state_scale=state_scale,
        return_token_state=False,
    )
    c_pred = c1.sample
    z2_hat = ddim_step_to(scheduler, c_pred, t0, t2, z0)
    x0_hat = epsilon_to_x0(scheduler, c_pred, t0, z0)
    return c_pred, z2_hat, x0_hat


@torch.no_grad()
def sample_student(student, teacher_pipe, teacher_scheduler, class_ids, student_steps, output_dir, step, state_scale):
    device = next(student.parameters()).device
    generator = torch.Generator(device=device).manual_seed(23)
    teacher_scheduler.set_timesteps(student_steps * 2, device=device)
    move_scheduler_to_device(teacher_scheduler, device)
    coarse = teacher_scheduler.timesteps[::2]
    images = []

    for cid in class_ids:
        class_label = torch.tensor([cid], device=device, dtype=torch.long)
        latents = torch.randn(
            (
                1,
                teacher_pipe.transformer.config.in_channels,
                teacher_pipe.transformer.config.sample_size,
                teacher_pipe.transformer.config.sample_size,
            ),
            generator=generator,
            device=device,
            dtype=next(student.parameters()).dtype,
        )
        for idx, t0 in enumerate(coarse):
            t0 = t0.reshape(1)
            t2 = (
                teacher_scheduler.timesteps[2 * idx + 2].reshape(1)
                if 2 * idx + 2 < len(teacher_scheduler.timesteps)
                else torch.full((1,), -1, device=device, dtype=torch.long)
            )
            _, latents, _ = coconut_student_block(student, teacher_scheduler, latents, t0, t2, class_label, state_scale)

        latents = latents / teacher_pipe.vae.config.scaling_factor
        image = teacher_pipe.vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        images.append(image[0].cpu())

    save_image_grid(images, output_dir, step)


def checkpoint_student(student, optimizer, scheduler, output_dir, step):
    ckpt_dir = Path(output_dir) / f"checkpoint-{step}"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    student.transformer.save_pretrained(ckpt_dir / "transformer")
    torch.save(
        {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "global_step": step},
        ckpt_dir / "trainer.pt",
    )


def resolve_resume_checkpoint(output_dir: str, resume_from_checkpoint: str):
    if not resume_from_checkpoint:
        return None
    if resume_from_checkpoint == "latest":
        candidates = sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
        return candidates[-1] if candidates else None
    return Path(resume_from_checkpoint)


def save_student(student, teacher_pipe, teacher_scheduler, output_dir, teacher_steps, student_steps, state_scale):
    final_dir = Path(output_dir) / f"step{student_steps}"
    final_dir.mkdir(parents=True, exist_ok=True)
    student.transformer.save_pretrained(final_dir / "transformer")
    teacher_pipe.vae.save_pretrained(final_dir / "vae")
    teacher_scheduler.save_pretrained(final_dir / "scheduler")
    with open(final_dir / "coconut_dit_config.json", "w") as f:
        json.dump(
            {
                "teacher_steps": teacher_steps,
                "student_steps": student_steps,
                "coconut_state_scale": state_scale,
                "pipeline_type": "dit_coconut_from_plain_teacher",
            },
            f,
            indent=2,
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

    teacher_pipe = load_dit_pipeline(args.teacher_model_path, torch_dtype=master_dtype)
    teacher_pipe.transformer = teacher_pipe.transformer.to(device)
    teacher_pipe.vae = teacher_pipe.vae.to(device)
    teacher_pipe.transformer.eval().requires_grad_(False)
    teacher_pipe.vae.eval().requires_grad_(False)
    teacher_scheduler = teacher_pipe.scheduler
    teacher_scheduler.set_timesteps(args.teacher_steps, device=device)
    move_scheduler_to_device(teacher_scheduler, device)

    if args.teacher_steps // args.student_steps != 2:
        raise ValueError(f"Current Coconut DiT stage expects a 2x reduction. Got {args.teacher_steps}->{args.student_steps}.")

    student_init_pipe = load_dit_pipeline(args.student_init_model_path, torch_dtype=master_dtype)
    student = CoconutDiTTransformer(student_init_pipe.transformer).to(device)
    student.requires_grad_(True)
    optimizer = make_optimizer(student, args.learning_rate)
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=make_lr_lambda(args.max_train_steps, args.lr_warmup_steps),
    )

    _, loader = make_label_loader(args.train_data_dir, args.train_batch_size, args.num_workers)
    val_class_ids = load_validation_prompts(args.validation_prompt_path)
    coarse = teacher_scheduler.timesteps[::2]
    latent_shape = (
        args.train_batch_size,
        teacher_pipe.transformer.config.in_channels,
        teacher_pipe.transformer.config.sample_size,
        teacher_pipe.transformer.config.sample_size,
    )

    resume_ckpt = resolve_resume_checkpoint(args.output_dir, args.resume_from_checkpoint)
    global_step = 0
    if resume_ckpt is not None and resume_ckpt.exists():
        print(f"Resuming from checkpoint: {resume_ckpt}", flush=True)
        student.transformer = student.transformer.from_pretrained(resume_ckpt / "transformer").to(device)
        trainer_state = torch.load(resume_ckpt / "trainer.pt", map_location="cpu")
        optimizer.load_state_dict(trainer_state["optimizer"])
        lr_scheduler.load_state_dict(trainer_state["scheduler"])
        global_step = int(trainer_state["global_step"])

    for epoch in range(args.num_train_epochs):
        if global_step >= args.max_train_steps:
            break
        for class_labels in loader:
            class_labels = class_labels.to(device, dtype=torch.long, non_blocking=True)

            with torch.no_grad():
                latents_teacher = torch.randn(latent_shape, device=device, dtype=master_dtype)

            optimizer.zero_grad(set_to_none=True)
            anchor_total = 0.0
            x0_total = 0.0
            latents_student = latents_teacher
            for block_idx in range(len(coarse)):
                t0 = coarse[block_idx].reshape(1).repeat(class_labels.shape[0]).to(device)
                t1 = teacher_scheduler.timesteps[2 * block_idx + 1].reshape(1).repeat(class_labels.shape[0]).to(device)
                t2 = (
                    teacher_scheduler.timesteps[2 * block_idx + 2].reshape(1).repeat(class_labels.shape[0]).to(device)
                    if 2 * block_idx + 2 < len(teacher_scheduler.timesteps)
                    else torch.full((class_labels.shape[0],), -1, device=device, dtype=torch.long)
                )

                with torch.no_grad():
                    with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                        teacher_out0 = teacher_pipe.transformer(latents_teacher, timestep=t0, class_labels=class_labels).sample
                        teacher_out0 = split_model_output(teacher_pipe.transformer, teacher_out0)
                        z1 = ddim_step_to(teacher_scheduler, teacher_out0, t0, t1, latents_teacher)
                        teacher_out1 = teacher_pipe.transformer(z1, timestep=t1, class_labels=class_labels).sample
                        teacher_out1 = split_model_output(teacher_pipe.transformer, teacher_out1)
                        teacher_anchor = ddim_step_to(teacher_scheduler, teacher_out1, t1, t2, z1)
                    teacher_x0 = (
                        epsilon_to_x0(teacher_scheduler, teacher_out0, t0, latents_teacher)
                        if args.x0_weight > 0
                        else None
                    )

                with torch.autocast(device_type=device, dtype=autocast_dtype, enabled=use_autocast):
                    _, student_anchor, student_x0 = coconut_student_block(
                        student,
                        teacher_scheduler,
                        latents_student,
                        t0,
                        t2,
                        class_labels,
                        args.coconut_state_scale,
                    )
                    anchor_loss_step = F.l1_loss(student_anchor, teacher_anchor)
                    if args.x0_weight > 0:
                        x0_loss_step = F.l1_loss(student_x0, teacher_x0)
                        loss_step = args.anchor_weight * anchor_loss_step + args.x0_weight * x0_loss_step
                    else:
                        x0_loss_step = torch.zeros((), device=device, dtype=student_anchor.dtype)
                        loss_step = args.anchor_weight * anchor_loss_step

                loss_step.backward()
                anchor_total += anchor_loss_step.detach().item()
                x0_total += x0_loss_step.detach().item()

                latents_teacher = teacher_anchor.detach()
                latents_student = student_anchor.detach()

            anchor_loss = anchor_total / len(coarse)
            x0_loss = x0_total / len(coarse)
            loss = args.anchor_weight * anchor_loss + args.x0_weight * x0_loss

            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(student.parameters(), args.max_grad_norm)
            optimizer.step()
            lr_scheduler.step()
            global_step += 1

            if global_step % 50 == 0 or global_step == 1:
                print(
                    f"mode=coconut step={global_step} loss={float(loss):.6f} "
                    f"anchor={float(anchor_loss):.6f} x0={float(x0_loss):.6f} lr={lr_scheduler.get_last_lr()[0]:.7f}",
                    flush=True,
                )

            if global_step % args.validation_steps == 0 or global_step == args.max_train_steps:
                sample_student(
                    student,
                    teacher_pipe,
                    teacher_scheduler,
                    val_class_ids,
                    args.student_steps,
                    args.output_dir,
                    global_step,
                    args.coconut_state_scale,
                )

            if global_step % args.checkpointing_steps == 0 or global_step == args.max_train_steps:
                checkpoint_student(student, optimizer, lr_scheduler, args.output_dir, global_step)

            if global_step >= args.max_train_steps:
                break

    save_student(student, teacher_pipe, teacher_scheduler, args.output_dir, args.teacher_steps, args.student_steps, args.coconut_state_scale)


if __name__ == "__main__":
    main()

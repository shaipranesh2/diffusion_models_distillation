import copy
import json
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import yaml
from diffusers import AutoencoderKL, DDIMScheduler, DiTPipeline
from diffusers.models import Transformer2DModel
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.utils import make_grid


NULL_CLASS_LABEL = 1000


class ImageNetFolderDataset(Dataset):
    def __init__(self, root, transform):
        self.root = Path(root)
        self.transform = transform
        index_synset = None
        for parent in [self.root, *self.root.parents]:
            candidate = parent / "index_synset.yaml"
            if candidate.exists():
                index_synset = candidate
                break
        if index_synset is None:
            raise FileNotFoundError(f"Missing ImageNet index mapping above {self.root}")
        with open(index_synset) as f:
            idx_to_synset = yaml.safe_load(f)
        self.synset_to_idx = {syn: int(idx) for idx, syn in idx_to_synset.items()}
        self.samples = []
        for synset_dir in sorted(self.root.iterdir()):
            if not synset_dir.is_dir() or synset_dir.name not in self.synset_to_idx:
                continue
            class_idx = self.synset_to_idx[synset_dir.name]
            for image_path in sorted(synset_dir.iterdir()):
                if image_path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                    self.samples.append((image_path, class_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, class_idx = self.samples[index]
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return image, class_idx


class ImageNetLabelDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        index_synset = None
        for parent in [self.root, *self.root.parents]:
            candidate = parent / "index_synset.yaml"
            if candidate.exists():
                index_synset = candidate
                break
        if index_synset is None:
            raise FileNotFoundError(f"Missing ImageNet index mapping above {self.root}")
        with open(index_synset) as f:
            idx_to_synset = yaml.safe_load(f)
        self.synset_to_idx = {syn: int(idx) for idx, syn in idx_to_synset.items()}
        self.labels = []
        for synset_dir in sorted(self.root.iterdir()):
            if not synset_dir.is_dir() or synset_dir.name not in self.synset_to_idx:
                continue
            class_idx = self.synset_to_idx[synset_dir.name]
            for image_path in sorted(synset_dir.iterdir()):
                if image_path.suffix.lower() in {".jpeg", ".jpg", ".png"}:
                    self.labels.append(class_idx)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.labels[index]


def set_seed(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_torch_backends():
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")


def get_autocast_dtype(device: str):
    if device != "cuda":
        return None
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_vae_scale_factor(vae):
    return 2 ** (len(vae.config.block_out_channels) - 1)


def make_loader(train_dir, batch_size, num_workers, image_size):
    tfm = transforms.Compose(
        [
            transforms.Resize(image_size, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
        ]
    )
    ds = ImageNetFolderDataset(train_dir, transform=tfm)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": True,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return ds, DataLoader(ds, **kwargs)


def make_label_loader(train_dir, batch_size, num_workers):
    ds = ImageNetLabelDataset(train_dir)
    kwargs = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": True,
    }
    if num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return ds, DataLoader(ds, **kwargs)


def load_validation_prompts(path):
    if not path:
        return [0, 217, 482, 491, 497, 566, 569, 571, 574, 701]
    with open(path) as f:
        return [int(line.strip()) for line in f if line.strip()]


def split_model_output(transformer, model_output):
    latent_channels = transformer.config.in_channels
    if transformer.config.out_channels // 2 == latent_channels:
        model_output, _ = torch.split(model_output, latent_channels, dim=1)
    return model_output


def load_dit_pipeline(model_name_or_path: str, torch_dtype=torch.float32):
    model_path = Path(model_name_or_path)
    if model_path.exists() and (model_path / "transformer").exists():
        transformer = Transformer2DModel.from_pretrained(model_path / "transformer", torch_dtype=torch_dtype)
        vae = AutoencoderKL.from_pretrained(model_path / "vae", torch_dtype=torch_dtype)
        scheduler = DDIMScheduler.from_pretrained(model_path, subfolder="scheduler")
        metadata = {}
        metadata_path = model_path / "dit_distill_config.json"
        if metadata_path.exists():
            with open(metadata_path) as f:
                metadata = json.load(f)

        class LocalPipe:
            pass

        pipe = LocalPipe()
        pipe.transformer = transformer
        pipe.vae = vae
        pipe.scheduler = scheduler
        pipe.metadata = metadata
        return pipe

    pipe = DiTPipeline.from_pretrained(model_name_or_path, torch_dtype=torch_dtype)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe.metadata = {}
    return pipe


def clone_transformer(transformer):
    student = copy.deepcopy(transformer)
    student.requires_grad_(True)
    return student


def move_scheduler_to_device(scheduler, device):
    if hasattr(scheduler, "alphas_cumprod"):
        scheduler.alphas_cumprod = scheduler.alphas_cumprod.to(device)
    if hasattr(scheduler, "timesteps"):
        scheduler.timesteps = scheduler.timesteps.to(device)
    return scheduler


def cfg_teacher_prediction(transformer, latents, timestep, class_labels, guidance_scale):
    batch = latents.shape[0]
    if guidance_scale <= 1.0:
        pred = transformer(latents, timestep=timestep, class_labels=class_labels).sample
        return split_model_output(transformer, pred)
    null_labels = torch.full_like(class_labels, NULL_CLASS_LABEL)
    latent_input = torch.cat([latents, latents], dim=0)
    timestep_input = torch.cat([timestep, timestep], dim=0)
    label_input = torch.cat([class_labels, null_labels], dim=0)
    pred = transformer(latent_input, timestep=timestep_input, class_labels=label_input).sample
    pred = split_model_output(transformer, pred)
    pred_cond, pred_uncond = torch.split(pred, batch, dim=0)
    return pred_uncond + guidance_scale * (pred_cond - pred_uncond)


def epsilon_to_x0(scheduler: DDIMScheduler, epsilon, timestep, sample):
    if not torch.is_tensor(timestep):
        timestep = torch.full((sample.shape[0],), int(timestep), device=sample.device, dtype=torch.long)
    alphas_cumprod = scheduler.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)
    alpha_prod_t = alphas_cumprod[timestep].reshape(sample.shape[0], *([1] * (sample.ndim - 1)))
    beta_prod_t = 1 - alpha_prod_t
    return (sample - beta_prod_t.sqrt() * epsilon) / alpha_prod_t.sqrt()


def ddim_step_to(scheduler: DDIMScheduler, model_output, timestep, prev_timestep, sample):
    model_output = model_output.to(dtype=sample.dtype)
    if not torch.is_tensor(timestep):
        timestep = torch.full((sample.shape[0],), int(timestep), device=sample.device, dtype=torch.long)
    else:
        timestep = timestep.to(device=sample.device, dtype=torch.long).reshape(sample.shape[0])

    if not torch.is_tensor(prev_timestep):
        prev_timestep = torch.full((sample.shape[0],), int(prev_timestep), device=sample.device, dtype=torch.long)
    else:
        prev_timestep = prev_timestep.to(device=sample.device, dtype=torch.long).reshape(sample.shape[0])

    alphas_cumprod = scheduler.alphas_cumprod.to(device=sample.device, dtype=sample.dtype)
    alpha_prod_t = alphas_cumprod[timestep].reshape(sample.shape[0], *([1] * (sample.ndim - 1)))
    alpha_prod_t_prev = torch.where(
        (prev_timestep >= 0).reshape(sample.shape[0], *([1] * (sample.ndim - 1))),
        alphas_cumprod[prev_timestep.clamp(min=0)].reshape(sample.shape[0], *([1] * (sample.ndim - 1))),
        torch.as_tensor(scheduler.final_alpha_cumprod, device=sample.device, dtype=sample.dtype).reshape(
            1, *([1] * (sample.ndim - 1))
        ),
    )

    beta_prod_t = 1 - alpha_prod_t
    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        pred_x0 = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        pred_epsilon = model_output
    elif prediction_type == "sample":
        pred_x0 = model_output
        pred_epsilon = (sample - alpha_prod_t.sqrt() * pred_x0) / beta_prod_t.sqrt()
    elif prediction_type == "v_prediction":
        pred_x0 = alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
        pred_epsilon = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type}")

    pred_sample_direction = (1 - alpha_prod_t_prev).sqrt() * pred_epsilon
    prev_sample = alpha_prod_t_prev.sqrt() * pred_x0 + pred_sample_direction
    return prev_sample


@torch.no_grad()
def sample_plain_cfg_model(transformer, vae, scheduler, class_ids, teacher_steps, guidance_scale, output_dir, step):
    device = next(transformer.parameters()).device
    generator = torch.Generator(device=device).manual_seed(23)
    scheduler.set_timesteps(teacher_steps, device=device)
    move_scheduler_to_device(scheduler, device)
    images = []
    latent_shape = (
        1,
        transformer.config.in_channels,
        transformer.config.sample_size,
        transformer.config.sample_size,
    )
    for cid in class_ids:
        class_label = torch.tensor([cid], device=device, dtype=torch.long)
        latents = torch.randn(latent_shape, generator=generator, device=device, dtype=next(transformer.parameters()).dtype)
        for idx, timestep in enumerate(scheduler.timesteps):
            timestep = timestep.reshape(1)
            pred = transformer(latents, timestep=timestep, class_labels=class_label).sample
            pred = split_model_output(transformer, pred)
            prev_t = (
                scheduler.timesteps[idx + 1].reshape(1)
                if idx + 1 < len(scheduler.timesteps)
                else torch.full((1,), -1, device=device, dtype=torch.long)
            )
            latents = ddim_step_to(scheduler, pred, timestep, prev_t, latents)

        latents = latents / vae.config.scaling_factor
        image = vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        images.append(image[0].cpu())
    save_image_grid(images, output_dir, step)


@torch.no_grad()
def sample_plain_step_model(transformer, vae, scheduler, class_ids, teacher_steps, student_steps, guidance_scale, output_dir, step):
    device = next(transformer.parameters()).device
    generator = torch.Generator(device=device).manual_seed(23)
    scheduler.set_timesteps(teacher_steps, device=device)
    move_scheduler_to_device(scheduler, device)
    factor = teacher_steps // student_steps
    coarse = scheduler.timesteps[::factor]
    next_anchor = scheduler.timesteps[factor::factor]
    latent_shape = (
        1,
        transformer.config.in_channels,
        transformer.config.sample_size,
        transformer.config.sample_size,
    )
    images = []
    for cid in class_ids:
        class_label = torch.tensor([cid], device=device, dtype=torch.long)
        latents = torch.randn(latent_shape, generator=generator, device=device, dtype=next(transformer.parameters()).dtype)
        for idx, t0 in enumerate(coarse):
            t0 = t0.reshape(1)
            prev_t = next_anchor[idx].reshape(1) if idx < len(next_anchor) else torch.full((1,), -1, device=device, dtype=torch.long)
            if guidance_scale > 1.0:
                pred_cond = transformer(latents, timestep=t0, class_labels=class_label).sample
                pred_uncond = transformer(
                    latents,
                    timestep=t0,
                    class_labels=torch.full_like(class_label, NULL_CLASS_LABEL),
                ).sample
                pred_cond = split_model_output(transformer, pred_cond)
                pred_uncond = split_model_output(transformer, pred_uncond)
                pred = pred_uncond + guidance_scale * (pred_cond - pred_uncond)
            else:
                pred = transformer(latents, timestep=t0, class_labels=class_label).sample
                pred = split_model_output(transformer, pred)
            latents = ddim_step_to(scheduler, pred, t0, prev_t, latents)

        latents = latents / vae.config.scaling_factor
        image = vae.decode(latents).sample
        image = (image / 2 + 0.5).clamp(0, 1)
        images.append(image[0].cpu())
    save_image_grid(images, output_dir, step)


def save_image_grid(images, output_dir, step):
    image_dir = Path(output_dir) / "images" / f"epoch0-step{step}"
    image_dir.mkdir(parents=True, exist_ok=True)
    for idx, image in enumerate(images):
        transforms.ToPILImage()(image).save(image_dir / f"{idx:03d}.png")
    grid = make_grid(images, nrow=min(10, len(images)))
    transforms.ToPILImage()(grid).save(Path(output_dir) / "images" / f"epoch0-step{step}.grid.png")


def save_plain_model(transformer, vae, scheduler, output_dir, metadata):
    final_dir = Path(output_dir) / f"step{metadata['student_steps']}"
    final_dir.mkdir(parents=True, exist_ok=True)
    transformer.save_pretrained(final_dir / "transformer")
    vae.save_pretrained(final_dir / "vae")
    scheduler.save_pretrained(final_dir / "scheduler")
    with open(final_dir / "dit_distill_config.json", "w") as f:
        json.dump(metadata, f, indent=2)
    return final_dir

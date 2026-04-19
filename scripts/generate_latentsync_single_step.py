"""Single-step predictions from LatentSync 1.6 at each DDIM timestep.

Modes:
  fresh_noise: at each step k, x_t = sqrt(α̅_t)·x_0 + sqrt(1-α̅_t)·ε (fixed-seed ε)
  euler_jump:  at each step k, load saved step_k_xt.pt from trajectory, run UNet once

Both modes produce the same artifact layout as generate_latentsync_ode_pairs_full.py:
  step_{i:03d}_x0.pt, ode_schedule.json
(We don't re-save xt since it's loaded from the parent trajectory.)

Usage:
    python scripts/generate_latentsync_single_step.py \
        --mode euler_jump \
        --traj_dir /home/work/.local/ode_full_trajectories/latentsync_1.6 \
        --output_dir /home/work/.local/ode_analysis/latentsync_1.6/euler_cfg15_cfg15 \
        --inference_ckpt_path checkpoints/latentsync_unet.pt \
        --cfg_step0 1.5 --skip_existing
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Dict

import torch
from einops import rearrange
from omegaconf import OmegaConf
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask
from latentsync.whisper.audio2feature import Audio2Feature

# Reuse the helpers from the trajectory script
sys.path.insert(0, os.path.dirname(__file__))
from generate_latentsync_ode_pairs_full import load_sample  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, required=True, choices=["euler_jump", "fresh_noise"])
    p.add_argument("--traj_dir", type=str, required=True,
                   help="Parent trajectory dir (for input_latents.pt and step_XXX_xt.pt)")
    p.add_argument("--data_dir", type=str,
                   default="/home/work/stableavatar_data/v2v_validation_data/recon")
    p.add_argument("--output_dir", type=str, required=True)
    p.add_argument("--inference_ckpt_path", type=str, required=True)
    p.add_argument("--unet_config_path", type=str,
                   default="/home/work/.local/LatentSync/configs/unet/stage2_512.yaml")
    p.add_argument("--scheduler_config_dir", type=str,
                   default="/home/work/.local/LatentSync/configs")
    p.add_argument("--whisper_ckpt_path", type=str,
                   default="/home/work/.local/LatentSync/checkpoints/whisper/tiny.pt")
    p.add_argument("--samples", type=str, default=None,
                   help="Comma-separated sample names; default = all in traj_dir")
    p.add_argument("--num_frames", type=int, default=16)
    p.add_argument("--num_inference_steps", type=int, default=50)
    p.add_argument("--guidance_scale", type=float, default=1.5,
                   help="Used only for fresh_noise mode")
    p.add_argument("--cfg_step0", type=float, default=1.5,
                   help="CFG scale for the UNet forward pass (euler_jump mode)")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--video_fps", type=int, default=25)
    p.add_argument("--audio_feat_length", type=int, nargs=2, default=[2, 2])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_existing", action="store_true")
    return p.parse_args()


@torch.no_grad()
def run_unet_single_step(unet, scheduler, latents, sample, t, guidance_scale, dtype):
    audio = sample["audio_embeds"]
    mask_ = sample["mask_latent"]
    masked = sample["masked_image_latents"]
    ref = sample["ref_latents"]

    do_cfg = guidance_scale > 1.0
    if do_cfg:
        audio_in = torch.cat([torch.zeros_like(audio), audio], dim=0)
        mask_in = torch.cat([mask_] * 2, dim=0)
        masked_in = torch.cat([masked] * 2, dim=0)
        ref_in = torch.cat([ref] * 2, dim=0)
        latents_in = torch.cat([latents] * 2, dim=0)
    else:
        audio_in = audio
        mask_in = mask_
        masked_in = masked
        ref_in = ref
        latents_in = latents

    latents_in = scheduler.scale_model_input(latents_in, t)
    unet_input = torch.cat([latents_in, mask_in, masked_in, ref_in], dim=1)
    noise_pred = unet(unet_input, t, encoder_hidden_states=audio_in).sample

    if do_cfg:
        u, c = noise_pred.chunk(2)
        noise_pred = u + guidance_scale * (c - u)

    return noise_pred


def derive_x0(x_t, noise_pred, alpha_bar, dtype):
    sqrt_alpha_bar = alpha_bar.sqrt().to(dtype)
    sqrt_one_minus = (1 - alpha_bar).sqrt().to(dtype)
    return (x_t - sqrt_one_minus * noise_pred) / sqrt_alpha_bar


@torch.no_grad()
def run_sample(sample_dir_out, sample_name, mode, traj_dir, args,
               unet, scheduler, image_processor, audio_encoder, vae,
               device, dtype):

    data_sample_dir = os.path.join(args.data_dir, sample_name)
    loaded = load_sample(
        data_sample_dir, image_processor, audio_encoder, vae,
        args.num_frames, args.video_fps, device, dtype,
    )
    if loaded is None:
        print(f"Load failed: {sample_name}")
        return

    traj_sample_dir = os.path.join(traj_dir, sample_name)
    gt_latents = torch.load(os.path.join(traj_sample_dir, "input_latents.pt"),
                            map_location=device, weights_only=True).to(dtype).unsqueeze(0)  # [1,4,F,H,W]

    scheduler.set_timesteps(args.num_inference_steps, device=device)
    timesteps = scheduler.timesteps
    alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)

    # Save schedule (same as trajectory's)
    schedule_info = {
        "t_list": [int(t.item()) for t in timesteps],
        "num_steps": args.num_inference_steps,
        "guidance_scale": args.cfg_step0 if mode == "euler_jump" else args.guidance_scale,
        "scheduler": "DDIM",
        "mode": mode,
    }
    with open(os.path.join(sample_dir_out, "ode_schedule.json"), "w") as f:
        json.dump(schedule_info, f, indent=2)

    gen = torch.Generator(device=device).manual_seed(args.seed)

    for step_idx, t in enumerate(timesteps):
        out_path = os.path.join(sample_dir_out, f"step_{step_idx:03d}_x0.pt")
        if args.skip_existing and os.path.exists(out_path):
            continue

        alpha_bar = alphas_cumprod[t]

        if mode == "euler_jump":
            x_t_path = os.path.join(traj_sample_dir, f"step_{step_idx:03d}_xt.pt")
            x_t = torch.load(x_t_path, map_location=device, weights_only=True).to(dtype).unsqueeze(0)
            cfg = args.cfg_step0
        else:  # fresh_noise
            eps = torch.randn(gt_latents.shape, generator=gen, device=device, dtype=dtype)
            sqrt_a = alpha_bar.sqrt().to(dtype)
            sqrt_1ma = (1 - alpha_bar).sqrt().to(dtype)
            x_t = sqrt_a * gt_latents + sqrt_1ma * eps
            cfg = args.guidance_scale

        noise_pred = run_unet_single_step(unet, scheduler, x_t, loaded, t, cfg, dtype)
        x0_pred = derive_x0(x_t, noise_pred, alpha_bar, dtype)

        torch.save(x0_pred.squeeze(0).to(torch.bfloat16).cpu(), out_path)

    # Also save input_latents for eval downstream
    torch.save(gt_latents.squeeze(0).to(torch.bfloat16).cpu(),
               os.path.join(sample_dir_out, "input_latents.pt"))


def main():
    args = parse_args()
    device = torch.device("cuda")
    dtype = torch.float16 if torch.cuda.get_device_capability()[0] > 7 else torch.float32

    config = OmegaConf.load(args.unet_config_path)
    scheduler = DDIMScheduler.from_pretrained(args.scheduler_config_dir)

    audio_encoder = Audio2Feature(
        model_path=args.whisper_ckpt_path, device="cuda",
        num_frames=args.num_frames, audio_feat_length=list(args.audio_feat_length),
    )

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype).to(device).eval()
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        args.inference_ckpt_path, device="cpu",
    )
    unet = unet.to(device=device, dtype=dtype).eval()

    mask_image = load_fixed_mask(args.resolution,
                                  "/home/work/.local/LatentSync/latentsync/utils/mask.png")
    image_processor = ImageProcessor(args.resolution, device="cuda", mask_image=mask_image)

    os.makedirs(args.output_dir, exist_ok=True)

    # Samples: explicit list or all in traj_dir
    if args.samples:
        sample_names = args.samples.split(",")
    else:
        sample_names = sorted([d for d in os.listdir(args.traj_dir)
                                if os.path.isdir(os.path.join(args.traj_dir, d))
                                and os.path.exists(os.path.join(args.traj_dir, d, "ode_schedule.json"))])

    for name in tqdm(sample_names, desc="samples"):
        out = os.path.join(args.output_dir, name)
        os.makedirs(out, exist_ok=True)
        t0 = time.time()
        run_sample(out, name, args.mode, args.traj_dir, args,
                   unet, scheduler, image_processor, audio_encoder, vae, device, dtype)
        print(f"  done {name} ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()

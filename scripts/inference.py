# Copyright (c) 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import os
import sys
import tempfile
from omegaconf import OmegaConf
import torch
from diffusers import AutoencoderKL, DDIMScheduler
from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from accelerate.utils import set_seed
from latentsync.whisper.audio2feature import Audio2Feature
from DeepCache import DeepCacheSDHelper
sys.path.insert(0, '/home/work/.local')
from timing_helper import StageTimer


def main(config, args):
    if not args.temp_dir:
        args.temp_dir = tempfile.mkdtemp(prefix="latentsync_tmp_")

    if not os.path.exists(args.video_path):
        raise RuntimeError(f"Video path '{args.video_path}' not found")
    if not os.path.exists(args.audio_path):
        raise RuntimeError(f"Audio path '{args.audio_path}' not found")

    # Check if the GPU supports float16
    is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
    dtype = torch.float16 if is_fp16_supported else torch.float32

    print(f"Input video path: {args.video_path}")
    print(f"Input audio path: {args.audio_path}")
    print(f"Loaded checkpoint path: {args.inference_ckpt_path}")

    # ============================================================
    # SECTION 1: Scheduler + Audio Encoder Initialization
    # ============================================================
    scheduler = DDIMScheduler.from_pretrained("configs")

    if config.model.cross_attention_dim == 768:
        whisper_model_path = "checkpoints/whisper/small.pt"
    elif config.model.cross_attention_dim == 384:
        whisper_model_path = "checkpoints/whisper/tiny.pt"
    else:
        raise NotImplementedError("cross_attention_dim must be 768 or 384")

    audio_encoder = Audio2Feature(
        model_path=whisper_model_path,
        device="cuda",
        num_frames=config.data.num_frames,
        audio_feat_length=config.data.audio_feat_length,
    )

    # ============================================================
    # SECTION 2: VAE + UNet Model Loading
    # ============================================================
    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
    vae.config.scaling_factor = 0.18215
    vae.config.shift_factor = 0

    unet, _ = UNet3DConditionModel.from_pretrained(
        OmegaConf.to_container(config.model),
        args.inference_ckpt_path,
        device="cpu",
    )

    unet = unet.to(dtype=dtype)

    # ============================================================
    # SECTION 3: Pipeline Assembly + Optional DeepCache
    # ============================================================
    pipeline = LipsyncPipeline(
        vae=vae,
        audio_encoder=audio_encoder,
        unet=unet,
        scheduler=scheduler,
    ).to("cuda")

    # use DeepCache
    if args.enable_deepcache:
        helper = DeepCacheSDHelper(pipe=pipeline)
        helper.set_params(cache_interval=3, cache_branch_id=0)
        helper.enable()

    # ============================================================
    # SECTION 4: Seed Setup + Pipeline Invocation
    # ============================================================
    if args.seed != -1:
        set_seed(args.seed)
    else:
        torch.seed()

    print(f"Initial seed: {torch.initial_seed()}")

    _timer = StageTimer("LatentSync") if args.timing else None
    pipeline(
        video_path=args.video_path,
        audio_path=args.audio_path,
        video_out_path=args.video_out_path,
        num_frames=config.data.num_frames,
        num_inference_steps=args.inference_steps,
        guidance_scale=args.guidance_scale,
        weight_dtype=dtype,
        width=config.data.resolution,
        height=config.data.resolution,
        mask_image_path=config.data.mask_image_path,
        temp_dir=args.temp_dir,
        profile=args.profile,
        debug_mask_dir=args.debug_mask_dir,
        aligned_preview_dir=args.aligned_preview_dir or None,
        aligned_preview_video_path=args.aligned_preview_video_path or None,
        aligned_out_dir=args.aligned_out_dir or None,
        timer=_timer,
        timing_csv=args.timing_csv,
        defer_composite=args.defer_composite,
    )

    if torch.cuda.is_available():
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        reserved_gb = torch.cuda.max_memory_reserved() / 1e9
        print(f"[VRAM] peak_allocated={peak_gb:.2f} GB peak_reserved={reserved_gb:.2f} GB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--unet_config_path", type=str, default="configs/unet.yaml")
    parser.add_argument("--inference_ckpt_path", type=str, required=True)
    parser.add_argument("--video_path", type=str, required=True)
    parser.add_argument("--audio_path", type=str, required=True)
    parser.add_argument("--video_out_path", type=str, required=True)
    parser.add_argument("--inference_steps", type=int, default=50)
    parser.add_argument("--guidance_scale", type=float, default=1.0)
    parser.add_argument("--temp_dir", type=str, default="")
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--enable_deepcache", action="store_true")
    parser.add_argument("--profile", action="store_true", help="Enable profiling for inference pipeline")
    parser.add_argument("--timing", action="store_true", help="Enable StageTimer timing instrumentation")
    parser.add_argument("--timing_csv", type=str, default="latentsync_timing.csv", help="CSV file path for timing results")
    parser.add_argument("--defer_composite", action="store_true",
                        help="Run paste_surrounding_pixels_back once on the full concatenated "
                             "decoded sequence AFTER record_whole, instead of once per chunk. "
                             "Excludes the lip-blend from encode_to_decode/audio_to_decode and "
                             "removes per-chunk GPU/CPU sync. Bit-identical output.")
    parser.add_argument(
        "--debug_mask_dir",
        type=str,
        default="",
        help="If set, saves intermediate mask/reference frames and prints tensor shapes",
    )
    parser.add_argument(
        "--aligned_preview_dir",
        type=str,
        default="",
        help="Directory to store PNG frames of the aligned faces before they are pasted back",
    )
    parser.add_argument(
        "--aligned_preview_video_path",
        type=str,
        default="",
        help="Optional video path for saving the aligned-face clip before restoration",
    )
    parser.add_argument(
        "--aligned_out_dir",
        type=str,
        default="",
        help="If set, saves the affine-aligned face clip with synced audio as an mp4 into this directory",
    )
    args = parser.parse_args()

    config = OmegaConf.load(args.unet_config_path)

    main(config, args)

# Adapted from https://github.com/guoyww/AnimateDiff/blob/main/animatediff/pipelines/pipeline_animation.py

import sys; sys.path.insert(0, '/home/work/.local'); from timing_helper import StageTimer

import inspect
import math
import os
import shutil
from typing import Callable, List, Optional, Union
import subprocess
from pathlib import Path
import tempfile

import numpy as np
import torch
import torchvision
from torchvision import transforms

from packaging import version

from diffusers.configuration_utils import FrozenDict
from diffusers.models import AutoencoderKL
from diffusers.pipelines import DiffusionPipeline
from diffusers.schedulers import (
    DDIMScheduler,
    DPMSolverMultistepScheduler,
    EulerAncestralDiscreteScheduler,
    EulerDiscreteScheduler,
    LMSDiscreteScheduler,
    PNDMScheduler,
)
from diffusers.utils import deprecate, logging

from einops import rearrange
import cv2

from ..models.unet import UNet3DConditionModel
from ..utils.util import read_video, read_audio, write_video, check_ffmpeg_installed
from ..utils.image_processor import ImageProcessor, load_fixed_mask
from ..whisper.audio2feature import Audio2Feature
import tqdm
import soundfile as sf

logger = logging.get_logger(__name__)  # pylint: disable=invalid-name


class LipsyncPipeline(DiffusionPipeline):
    _optional_components = []

    def __init__(
        self,
        vae: AutoencoderKL,
        audio_encoder: Audio2Feature,
        unet: UNet3DConditionModel,
        scheduler: Union[
            DDIMScheduler,
            PNDMScheduler,
            LMSDiscreteScheduler,
            EulerDiscreteScheduler,
            EulerAncestralDiscreteScheduler,
            DPMSolverMultistepScheduler,
        ],
    ):
        super().__init__()

        if hasattr(scheduler.config, "steps_offset") and scheduler.config.steps_offset != 1:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} is outdated. `steps_offset`"
                f" should be set to 1 instead of {scheduler.config.steps_offset}. Please make sure "
                "to update the config accordingly as leaving `steps_offset` might led to incorrect results"
                " in future versions. If you have downloaded this checkpoint from the Hugging Face Hub,"
                " it would be very nice if you could open a Pull request for the `scheduler/scheduler_config.json`"
                " file"
            )
            deprecate("steps_offset!=1", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["steps_offset"] = 1
            scheduler._internal_dict = FrozenDict(new_config)

        if hasattr(scheduler.config, "clip_sample") and scheduler.config.clip_sample is True:
            deprecation_message = (
                f"The configuration file of this scheduler: {scheduler} has not set the configuration `clip_sample`."
                " `clip_sample` should be set to False in the configuration file. Please make sure to update the"
                " config accordingly as not setting `clip_sample` in the config might lead to incorrect results in"
                " future versions. If you have downloaded this checkpoint from the Hugging Face Hub, it would be very"
                " nice if you could open a Pull request for the `scheduler/scheduler_config.json` file"
            )
            deprecate("clip_sample not set", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(scheduler.config)
            new_config["clip_sample"] = False
            scheduler._internal_dict = FrozenDict(new_config)

        is_unet_version_less_0_9_0 = hasattr(unet.config, "_diffusers_version") and version.parse(
            version.parse(unet.config._diffusers_version).base_version
        ) < version.parse("0.9.0.dev0")
        is_unet_sample_size_less_64 = hasattr(unet.config, "sample_size") and unet.config.sample_size < 64
        if is_unet_version_less_0_9_0 and is_unet_sample_size_less_64:
            deprecation_message = (
                "The configuration file of the unet has set the default `sample_size` to smaller than"
                " 64 which seems highly unlikely. If your checkpoint is a fine-tuned version of any of the"
                " following: \n- CompVis/stable-diffusion-v1-4 \n- CompVis/stable-diffusion-v1-3 \n-"
                " CompVis/stable-diffusion-v1-2 \n- CompVis/stable-diffusion-v1-1 \n- runwayml/stable-diffusion-v1-5"
                " \n- runwayml/stable-diffusion-inpainting \n you should change 'sample_size' to 64 in the"
                " configuration file. Please make sure to update the config accordingly as leaving `sample_size=32`"
                " in the config might lead to incorrect results in future versions. If you have downloaded this"
                " checkpoint from the Hugging Face Hub, it would be very nice if you could open a Pull request for"
                " the `unet/config.json` file"
            )
            deprecate("sample_size<64", "1.0.0", deprecation_message, standard_warn=False)
            new_config = dict(unet.config)
            new_config["sample_size"] = 64
            unet._internal_dict = FrozenDict(new_config)

        self.register_modules(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        self.vae_scale_factor = 2 ** (len(self.vae.config.block_out_channels) - 1)

        self.set_progress_bar_config(desc="Steps")

    def enable_vae_slicing(self):
        self.vae.enable_slicing()

    def disable_vae_slicing(self):
        self.vae.disable_slicing()

    @property
    def _execution_device(self):
        if self.device != torch.device("meta") or not hasattr(self.unet, "_hf_hook"):
            return self.device
        for module in self.unet.modules():
            if (
                hasattr(module, "_hf_hook")
                and hasattr(module._hf_hook, "execution_device")
                and module._hf_hook.execution_device is not None
            ):
                return torch.device(module._hf_hook.execution_device)
        return self.device

    def decode_latents(self, latents, timer=None):
        latents = latents / self.vae.config.scaling_factor + self.vae.config.shift_factor
        latents = rearrange(latents, "b c f h w -> (b f) c h w")
        if timer:
            timer.start("pure_vae_decode", gpu=True)
        decoded_latents = self.vae.decode(latents).sample
        if timer:
            timer.stop("pure_vae_decode", gpu=True)
            timer.update_span_end("pure_encode_to_decode", "pure_e2d_start", gpu=True)
        return decoded_latents

    def prepare_extra_step_kwargs(self, generator, eta):
        # prepare extra kwargs for the scheduler step, since not all schedulers have the same signature
        # eta (η) is only used with the DDIMScheduler, it will be ignored for other schedulers.
        # eta corresponds to η in DDIM paper: https://arxiv.org/abs/2010.02502
        # and should be between [0, 1]

        accepts_eta = "eta" in set(inspect.signature(self.scheduler.step).parameters.keys())
        extra_step_kwargs = {}
        if accepts_eta:
            extra_step_kwargs["eta"] = eta

        # check if the scheduler accepts generator
        accepts_generator = "generator" in set(inspect.signature(self.scheduler.step).parameters.keys())
        if accepts_generator:
            extra_step_kwargs["generator"] = generator
        return extra_step_kwargs

    def check_inputs(self, height, width, callback_steps):
        assert height == width, "Height and width must be equal"

        if height % 8 != 0 or width % 8 != 0:
            raise ValueError(f"`height` and `width` have to be divisible by 8 but are {height} and {width}.")

        if (callback_steps is None) or (
            callback_steps is not None and (not isinstance(callback_steps, int) or callback_steps <= 0)
        ):
            raise ValueError(
                f"`callback_steps` has to be a positive integer but is {callback_steps} of type"
                f" {type(callback_steps)}."
            )

    def prepare_latents(self, num_frames, num_channels_latents, height, width, dtype, device, generator):
        shape = (
            1,
            num_channels_latents,
            1,
            height // self.vae_scale_factor,
            width // self.vae_scale_factor,
        )  # (b, c, f, h, w)
        rand_device = "cpu" if device.type == "mps" else device
        latents = torch.randn(shape, generator=generator, device=rand_device, dtype=dtype).to(device)
        latents = latents.repeat(1, 1, num_frames, 1, 1)

        # scale the initial noise by the standard deviation required by the scheduler
        latents = latents * self.scheduler.init_noise_sigma
        return latents

    def prepare_mask_latents(
        self, mask, masked_image, height, width, dtype, device, generator, do_classifier_free_guidance, timer=None
    ):
        # resize the mask to latents shape as we concatenate the mask to the latents
        # we do that before converting to dtype to avoid breaking in case we're using cpu_offload
        # and half precision
        mask = torch.nn.functional.interpolate(
            mask, size=(height // self.vae_scale_factor, width // self.vae_scale_factor)
        )
        masked_image = masked_image.to(device=device, dtype=dtype)

        # encode the mask image into latents space so we can concatenate it to the latents
        if timer:
            timer.mark_first("pure_e2d_start", gpu=True)
            timer.start("pure_vae_encode", gpu=True)
        masked_image_latents = self.vae.encode(masked_image).latent_dist.sample(generator=generator)
        if timer:
            timer.stop("pure_vae_encode", gpu=True)
        masked_image_latents = (masked_image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor

        # aligning device to prevent device errors when concating it with the latent model input
        masked_image_latents = masked_image_latents.to(device=device, dtype=dtype)
        mask = mask.to(device=device, dtype=dtype)

        # assume batch size = 1
        mask = rearrange(mask, "f c h w -> 1 c f h w")
        masked_image_latents = rearrange(masked_image_latents, "f c h w -> 1 c f h w")

        mask = torch.cat([mask] * 2) if do_classifier_free_guidance else mask
        masked_image_latents = (
            torch.cat([masked_image_latents] * 2) if do_classifier_free_guidance else masked_image_latents
        )
        return mask, masked_image_latents

    def prepare_image_latents(self, images, device, dtype, generator, do_classifier_free_guidance, timer=None):
        images = images.to(device=device, dtype=dtype)
        if timer:
            timer.start("pure_vae_encode", gpu=True)
        image_latents = self.vae.encode(images).latent_dist.sample(generator=generator)
        if timer:
            timer.stop("pure_vae_encode", gpu=True)
        image_latents = (image_latents - self.vae.config.shift_factor) * self.vae.config.scaling_factor
        image_latents = rearrange(image_latents, "f c h w -> 1 c f h w")
        image_latents = torch.cat([image_latents] * 2) if do_classifier_free_guidance else image_latents

        return image_latents

    def set_progress_bar_config(self, **kwargs):
        if not hasattr(self, "_progress_bar_config"):
            self._progress_bar_config = {}
        self._progress_bar_config.update(kwargs)

    @staticmethod
    def paste_surrounding_pixels_back(decoded_latents, pixel_values, masks, device, weight_dtype):
        # Paste the surrounding pixels back, because we only want to change the mouth region
        pixel_values = pixel_values.to(device=device, dtype=weight_dtype)
        masks = masks.to(device=device, dtype=weight_dtype)
        combined_pixel_values = decoded_latents * masks + pixel_values * (1 - masks)
        return combined_pixel_values

    @staticmethod
    def pixel_values_to_images(pixel_values: torch.Tensor):
        pixel_values = rearrange(pixel_values, "f c h w -> f h w c")
        pixel_values = (pixel_values / 2 + 0.5).clamp(0, 1)
        images = (pixel_values * 255).to(torch.uint8)
        images = images.cpu().numpy()
        return images

    def affine_transform_video(self, video_frames: np.ndarray):
        faces = []
        boxes = []
        affine_matrices = []
        print(f"Affine transforming {len(video_frames)} faces...")
        for frame in tqdm.tqdm(video_frames):
            face, box, affine_matrix = self.image_processor.affine_transform(frame)
            faces.append(face)
            boxes.append(box)
            affine_matrices.append(affine_matrix)

        faces = torch.stack(faces)
        return faces, boxes, affine_matrices

    def restore_video(self, faces: torch.Tensor, video_frames: np.ndarray, boxes: list, affine_matrices: list):
        video_frames = video_frames[: len(faces)]
        out_frames = []
        print(f"Restoring {len(faces)} faces...")
        for index, face in enumerate(tqdm.tqdm(faces)):
            x1, y1, x2, y2 = boxes[index]
            height = int(y2 - y1)
            width = int(x2 - x1)
            face = torchvision.transforms.functional.resize(
                face, size=(height, width), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
            )
            out_frame = self.image_processor.restorer.restore_img(video_frames[index], face, affine_matrices[index])
            out_frames.append(out_frame)
        return np.stack(out_frames, axis=0)

    def loop_video_by_length(self, num_chunks: int, video_frames: np.ndarray):
        """Same as loop_video but takes an integer length instead of whisper_chunks list.

        Used when we want to run face_detect_align BEFORE whisper_encode.
        """
        return self.loop_video([None] * num_chunks, video_frames)

    def loop_video(self, whisper_chunks: list, video_frames: np.ndarray):
        # If the audio is longer than the video, we need to loop the video
        if len(whisper_chunks) > len(video_frames):
            faces, boxes, affine_matrices = self.affine_transform_video(video_frames)
            num_loops = math.ceil(len(whisper_chunks) / len(video_frames))
            loop_video_frames = []
            loop_faces = []
            loop_boxes = []
            loop_affine_matrices = []
            for i in range(num_loops):
                if i % 2 == 0:
                    loop_video_frames.append(video_frames)
                    loop_faces.append(faces)
                    loop_boxes += boxes
                    loop_affine_matrices += affine_matrices
                else:
                    loop_video_frames.append(video_frames[::-1])
                    loop_faces.append(faces.flip(0))
                    loop_boxes += boxes[::-1]
                    loop_affine_matrices += affine_matrices[::-1]

            video_frames = np.concatenate(loop_video_frames, axis=0)[: len(whisper_chunks)]
            faces = torch.cat(loop_faces, dim=0)[: len(whisper_chunks)]
            boxes = loop_boxes[: len(whisper_chunks)]
            affine_matrices = loop_affine_matrices[: len(whisper_chunks)]
        else:
            video_frames = video_frames[: len(whisper_chunks)]
            faces, boxes, affine_matrices = self.affine_transform_video(video_frames)

        return video_frames, faces, boxes, affine_matrices

    @torch.no_grad()
    def __call__(
        self,
        video_path: str,
        audio_path: str,
        video_out_path: str,
        num_frames: int = 16,
        video_fps: int = 25,
        audio_sample_rate: int = 16000,
        height: Optional[int] = None,
        width: Optional[int] = None,
        num_inference_steps: int = 20,
        guidance_scale: float = 1.5,
        weight_dtype: Optional[torch.dtype] = torch.float16,
        eta: float = 0.0,
        mask_image_path: str = "latentsync/utils/mask.png",
        temp_dir: str = "temp",
        generator: Optional[Union[torch.Generator, List[torch.Generator]]] = None,
        callback: Optional[Callable[[int, int, torch.FloatTensor], None]] = None,
        callback_steps: Optional[int] = 1,
        profile: bool = False,
        debug_mask_dir: Optional[str] = None,
        aligned_preview_dir: Optional[str] = None,
        aligned_preview_video_path: Optional[str] = None,
        aligned_out_dir: Optional[str] = None,
        timer: StageTimer = None,
        timing_csv: str = 'latentsync_timing.csv',
        defer_composite: bool = False,
        **kwargs,
    ):
        is_train = self.unet.training
        self.unet.eval()

        check_ffmpeg_installed()

        # 0. Define call parameters
        device = self._execution_device

        # Set up profiling if requested
        use_mem_prof = profile and torch.cuda.is_available()
        if profile:
            encode_start = torch.cuda.Event(enable_timing=True)
            encode_end = torch.cuda.Event(enable_timing=True)
            diffusion_start = torch.cuda.Event(enable_timing=True)
            diffusion_end = torch.cuda.Event(enable_timing=True)
            decode_start = torch.cuda.Event(enable_timing=True)
            decode_end = torch.cuda.Event(enable_timing=True)
            encode_time_ms = 0.0
            diffusion_time_ms = 0.0
            decode_time_ms = 0.0
        if use_mem_prof:
            encode_peak_mem_bytes = 0
            diffusion_peak_mem_bytes = 0
            decode_peak_mem_bytes = 0

        mask_image = load_fixed_mask(height, mask_image_path)
        self.image_processor = ImageProcessor(height, device="cuda", mask_image=mask_image)
        self.set_progress_bar_config(desc=f"Sample frames: {num_frames}")

        # 1. Default height and width to unet
        height = height or self.unet.config.sample_size * self.vae_scale_factor
        width = width or self.unet.config.sample_size * self.vae_scale_factor

        # 2. Check inputs
        self.check_inputs(height, width, callback_steps)

        # here `guidance_scale` is defined analog to the guidance weight `w` of equation (2)
        # of the Imagen paper: https://arxiv.org/pdf/2205.11487.pdf . `guidance_scale = 1`
        # corresponds to doing no classifier free guidance.
        do_classifier_free_guidance = guidance_scale > 1.0

        # 3. set timesteps
        self.scheduler.set_timesteps(num_inference_steps, device=device)
        timesteps = self.scheduler.timesteps

        # 4. Prepare extra step kwargs.
        extra_step_kwargs = self.prepare_extra_step_kwargs(generator, eta)

        # Audio conditioning features (Whisper)
        if profile:
            encode_start.record()
        if use_mem_prof:
            torch.cuda.reset_peak_memory_stats()

        if timer:
            timer.mark("whole_total_start")

        # ============================================================
        # STAGE 1: Video Decode + Face Detection + Affine Align (face_detect FIRST)
        # ============================================================
        # Compute approximate audio duration to estimate number of chunks
        # without running the expensive Whisper encoder.
        import librosa
        _audio_duration = librosa.get_duration(filename=audio_path)
        # Slight over-estimate; we trim down to actual whisper chunk count after encoding.
        _num_chunks_estimate = int(_audio_duration * video_fps) + 2

        audio_samples = read_audio(audio_path)
        if timer:
            timer.start("face_detect_align")
        video_frames = read_video(video_path, use_decord=False)

        video_frames, faces, boxes, affine_matrices = self.loop_video_by_length(
            _num_chunks_estimate, video_frames
        )
        if timer:
            timer.stop("face_detect_align")

        # ============================================================
        # STAGE 2: Audio Feature Extraction - Whisper (GPU)
        # ============================================================
        # _a2d_t0: start of audio_to_decode span (Def 1).
        if timer:
            timer.mark("audio_to_decode_start", gpu=True)
            timer.start("whisper_encode", gpu=True)
        whisper_feature = self.audio_encoder.audio2feat(audio_path)
        whisper_chunks = self.audio_encoder.feature2chunks(feature_array=whisper_feature, fps=video_fps)
        if timer:
            timer.stop("whisper_encode", gpu=True)

        # Trim face_detect outputs down to the actual whisper chunk count
        n = len(whisper_chunks)
        video_frames = video_frames[:n]
        faces = faces[:n]
        boxes = boxes[:n]
        affine_matrices = affine_matrices[:n]

        if profile:
            encode_end.record()
            torch.cuda.synchronize()
            encode_time_ms += encode_start.elapsed_time(encode_end)
        if use_mem_prof:
            encode_peak_mem_bytes = max(encode_peak_mem_bytes, torch.cuda.max_memory_allocated())
        aligned_input_video_path = None
        aligned_out_dir = aligned_out_dir or None
        if aligned_out_dir:
            os.makedirs(aligned_out_dir, exist_ok=True)
            aligned_input_video_path = os.path.join(aligned_out_dir, f"{Path(video_path).stem}_aligned.mp4")

        synced_video_frames = []
        # When defer_composite=True, stash per-chunk ref/mask tensors so we
        # can run paste_surrounding_pixels_back once on the concatenated
        # tensors AFTER record_whole. That keeps the lip-blend out of the
        # encode_to_decode / audio_to_decode timing windows (matching how
        # restore_video / full-res affine warp is already excluded) and
        # avoids per-chunk GPU/CPU sync inside the chunk loop.
        deferred_ref_pixels = []
        deferred_masks = []

        num_channels_latents = self.vae.config.latent_channels

        # Prepare latent variables
        all_latents = self.prepare_latents(
            len(whisper_chunks),
            num_channels_latents,
            height,
            width,
            weight_dtype,
            device,
            generator,
        )

        num_inferences = math.ceil(len(whisper_chunks) / num_frames)

        debug_mask_dir = debug_mask_dir or None
        debug_has_saved = False

        for i in tqdm.tqdm(range(num_inferences), desc="Doing inference..."):
            if timer and i == 0:
                timer.mark("encode_to_decode_start", gpu=True)
            if profile:
                encode_start.record()
            if use_mem_prof:
                torch.cuda.reset_peak_memory_stats()

            if self.unet.add_audio_layer:
                audio_embeds = torch.stack(whisper_chunks[i * num_frames : (i + 1) * num_frames])
                audio_embeds = audio_embeds.to(device, dtype=weight_dtype)
                if do_classifier_free_guidance:
                    null_audio_embeds = torch.zeros_like(audio_embeds)
                    audio_embeds = torch.cat([null_audio_embeds, audio_embeds])
            else:
                audio_embeds = None
            inference_faces = faces[i * num_frames : (i + 1) * num_frames]
            latents = all_latents[:, :, i * num_frames : (i + 1) * num_frames]
            # ============================================================
            # STAGE 3: VAE Encode - mask + reference latents
            # ============================================================
            if timer:
                timer.start("vae_encode", gpu=True)
                timer.start("mask_prep", gpu=False)
            ref_pixel_values, masked_pixel_values, masks = self.image_processor.prepare_masks_and_masked_images(
                inference_faces, affine_transform=False
            )
            if timer:
                timer.stop("mask_prep", gpu=False)

            if debug_mask_dir and not debug_has_saved:
                os.makedirs(debug_mask_dir, exist_ok=True)

                orig_video = video_frames[i * num_frames : (i + 1) * num_frames]
                orig_video_tensor = torch.from_numpy(orig_video)
                if orig_video_tensor.ndim == 3:
                    orig_video_tensor = orig_video_tensor.unsqueeze(0)
                if orig_video_tensor.shape[-1] == 3:
                    orig_video_tensor = rearrange(orig_video_tensor, "f h w c -> f c h w")
                orig_video_tensor = orig_video_tensor.float() / 255.0

                inference_faces_vis = inference_faces.float() / 255.0
                ref_vis = (ref_pixel_values + 1) / 2
                masked_vis = (masked_pixel_values + 1) / 2
                mask_vis = masks.repeat(1, 3, 1, 1)

                torchvision.utils.save_image(
                    orig_video_tensor.cpu(), os.path.join(debug_mask_dir, f"orig_{i:03d}.png")
                )
                torchvision.utils.save_image(
                    inference_faces_vis.cpu(), os.path.join(debug_mask_dir, f"aligned_{i:03d}.png")
                )
                torchvision.utils.save_image(
                    ref_vis.cpu(), os.path.join(debug_mask_dir, f"ref_{i:03d}.png")
                )
                torchvision.utils.save_image(
                    masked_vis.cpu(), os.path.join(debug_mask_dir, f"masked_{i:03d}.png")
                )
                torchvision.utils.save_image(
                    mask_vis.cpu(), os.path.join(debug_mask_dir, f"mask_{i:03d}.png")
                )

                print("[LatentSync][debug] orig_video_tensor:", tuple(orig_video_tensor.shape))
                print("[LatentSync][debug] inference_faces:", tuple(inference_faces.shape))
                print("[LatentSync][debug] ref_pixel_values:", tuple(ref_pixel_values.shape))
                print("[LatentSync][debug] masked_pixel_values:", tuple(masked_pixel_values.shape))
                print("[LatentSync][debug] masks:", tuple(masks.shape))

                debug_has_saved = True

            # 7. Prepare mask latent variables
            mask_latents, masked_image_latents = self.prepare_mask_latents(
                masks,
                masked_pixel_values,
                height,
                width,
                weight_dtype,
                device,
                generator,
                do_classifier_free_guidance,
                timer=timer,
            )

            # 8. Prepare image latents
            ref_latents = self.prepare_image_latents(
                ref_pixel_values,
                device,
                weight_dtype,
                generator,
                do_classifier_free_guidance,
                timer=timer,
            )
            if timer:
                timer.stop("vae_encode", gpu=True)

            if profile:
                encode_end.record()
                torch.cuda.synchronize()
                encode_time_ms += encode_start.elapsed_time(encode_end)
            if use_mem_prof:
                encode_peak_mem_bytes = max(encode_peak_mem_bytes, torch.cuda.max_memory_allocated())

            if profile:
                diffusion_start.record()
            if use_mem_prof:
                torch.cuda.reset_peak_memory_stats()

            # ============================================================
            # STAGE 4: DDIM Denoising Loop
            # ============================================================
            # 9. Denoising loop
            num_warmup_steps = len(timesteps) - num_inference_steps * self.scheduler.order
            if timer:
                timer.start("ddim_denoise", gpu=True)
                timer.start("pure_diffusion", gpu=True)
            with self.progress_bar(total=num_inference_steps) as progress_bar:
                for j, t in enumerate(timesteps):
                    # expand the latents if we are doing classifier free guidance
                    unet_input = torch.cat([latents] * 2) if do_classifier_free_guidance else latents

                    unet_input = self.scheduler.scale_model_input(unet_input, t)

                    # concat latents, mask, masked_image_latents in the channel dimension
                    unet_input = torch.cat([unet_input, mask_latents, masked_image_latents, ref_latents], dim=1)

                    # predict the noise residual
                    noise_pred = self.unet(unet_input, t, encoder_hidden_states=audio_embeds).sample

                    # perform guidance
                    if do_classifier_free_guidance:
                        noise_pred_uncond, noise_pred_audio = noise_pred.chunk(2)
                        noise_pred = noise_pred_uncond + guidance_scale * (noise_pred_audio - noise_pred_uncond)

                    # compute the previous noisy sample x_t -> x_t-1
                    latents = self.scheduler.step(noise_pred, t, latents, **extra_step_kwargs).prev_sample

                    # call the callback, if provided
                    if j == len(timesteps) - 1 or ((j + 1) > num_warmup_steps and (j + 1) % self.scheduler.order == 0):
                        progress_bar.update()
                        if callback is not None and j % callback_steps == 0:
                            callback(j, t, latents)

            if timer:
                timer.stop("ddim_denoise", gpu=True)
                timer.stop("pure_diffusion", gpu=True)
            if profile:
                diffusion_end.record()
                torch.cuda.synchronize()
                diffusion_time_ms += diffusion_start.elapsed_time(diffusion_end)
            if use_mem_prof:
                diffusion_peak_mem_bytes = max(diffusion_peak_mem_bytes, torch.cuda.max_memory_allocated())

            if profile:
                decode_start.record()
            if use_mem_prof:
                torch.cuda.reset_peak_memory_stats()

            # ============================================================
            # STAGE 5: VAE Decode + Mouth Compositing
            # ============================================================
            # Recover the pixel values
            if timer:
                timer.start("vae_decode_composite", gpu=True)
                timer.start("vae_decode", gpu=True)
            decoded_latents = self.decode_latents(latents, timer=timer)
            if timer:
                timer.stop("vae_decode", gpu=True)
                # First-frame latency markers: end-point is "end of first
                # chunk's vae.decode" -- same point as where pure_e2d_start's
                # span gets updated inside decode_latents. Captured BEFORE
                # paste_surrounding_pixels_back so it's measurable whether
                # defer_composite is on or off.
                if i == 0:
                    timer.update_span_end(
                        "ff_audio_to_decode",  "audio_to_decode_start",  gpu=True)
                    timer.update_span_end(
                        "ff_encode_to_decode", "encode_to_decode_start", gpu=True)
                    timer.update_span_end(
                        "ff_pure_encode_to_decode", "pure_e2d_start", gpu=True)
            if defer_composite:
                # Stash refs + masks for the post-loop one-shot paste-back.
                deferred_ref_pixels.append(ref_pixel_values)
                deferred_masks.append(masks)
            else:
                if timer:
                    timer.start("pixel_pasteback", gpu=True)
                decoded_latents = self.paste_surrounding_pixels_back(
                    decoded_latents, ref_pixel_values, 1 - masks, device, weight_dtype
                )
                if timer:
                    timer.stop("pixel_pasteback", gpu=True)
            if timer:
                timer.stop("vae_decode_composite", gpu=True)
            synced_video_frames.append(decoded_latents)

            if profile:
                decode_end.record()
                torch.cuda.synchronize()
                decode_time_ms += decode_start.elapsed_time(decode_end)
            if use_mem_prof:
                decode_peak_mem_bytes = max(decode_peak_mem_bytes, torch.cuda.max_memory_allocated())

        if timer:
            timer.record_whole("encode_to_decode", "encode_to_decode_start", gpu=True)
            timer.record_whole("audio_to_decode", "audio_to_decode_start", gpu=True)

        # Deferred lip-blend: run paste_surrounding_pixels_back once on the
        # full concatenated decoded sequence AFTER record_whole so it's not
        # counted in encode_to_decode / audio_to_decode. Bit-identical to
        # per-chunk paste-back since the op has no temporal coupling.
        if defer_composite and deferred_ref_pixels:
            full_decoded = torch.cat(synced_video_frames, dim=0)
            full_refs    = torch.cat(deferred_ref_pixels, dim=0)
            full_masks   = torch.cat(deferred_masks, dim=0)
            full_decoded = self.paste_surrounding_pixels_back(
                full_decoded, full_refs, 1 - full_masks, device, weight_dtype
            )
            aligned_faces = full_decoded
        else:
            aligned_faces = torch.cat(synced_video_frames)
        aligned_audio_samples_length = int(aligned_faces.shape[0] / video_fps * audio_sample_rate)
        preview_audio_samples = audio_samples[:aligned_audio_samples_length]

        preview_frames_np = None
        if aligned_preview_dir or aligned_preview_video_path:
            preview_frames_np = self.pixel_values_to_images(aligned_faces)
            if aligned_preview_dir:
                os.makedirs(aligned_preview_dir, exist_ok=True)
                preview_tensors = (aligned_faces / 2 + 0.5).clamp(0, 1)
                for frame_idx, frame_tensor in enumerate(preview_tensors):
                    output_path = os.path.join(aligned_preview_dir, f"{frame_idx:05d}.png")
                    torchvision.utils.save_image(frame_tensor.cpu(), output_path)
            if aligned_preview_video_path:
                preview_tmp_dir = tempfile.mkdtemp(prefix="latentsync_preview_")
                preview_video_tmp = os.path.join(preview_tmp_dir, "video.mp4")
                preview_audio_tmp = os.path.join(preview_tmp_dir, "audio.wav")
                write_video(preview_video_tmp, preview_frames_np, fps=video_fps)
                sf.write(preview_audio_tmp, preview_audio_samples.cpu().numpy(), audio_sample_rate)
                command = (
                    f"ffmpeg -y -loglevel error -nostdin -i {preview_video_tmp} -i {preview_audio_tmp} "
                    f"-c:v libx264 -crf 18 -c:a aac -q:v 0 -q:a 0 {aligned_preview_video_path}"
                )
                subprocess.run(command, shell=True)
                shutil.rmtree(preview_tmp_dir, ignore_errors=True)

        # ============================================================
        # STAGE 6: Affine Restore / Paste-back
        # ============================================================
        if timer:
            timer.start("affine_restore")
        synced_video_frames = self.restore_video(aligned_faces, video_frames, boxes, affine_matrices)
        if timer:
            timer.stop("affine_restore")

        audio_samples_remain_length = int(synced_video_frames.shape[0] / video_fps * audio_sample_rate)
        audio_samples = audio_samples[:audio_samples_remain_length].cpu().numpy()

        if is_train:
            self.unet.train()

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)

        if aligned_input_video_path:
            aligned_input_frames = (
                rearrange(faces, "f c h w -> f h w c").clamp(0, 255).cpu().numpy().astype(np.uint8)
            )
            aligned_input_video_tmp = os.path.join(temp_dir, "aligned_input_video.mp4")
            aligned_input_audio_tmp = os.path.join(temp_dir, "aligned_input_audio.wav")
            write_video(aligned_input_video_tmp, aligned_input_frames, fps=video_fps)
            sf.write(aligned_input_audio_tmp, audio_samples, audio_sample_rate)
            command_aligned = (
                f"ffmpeg -y -loglevel error -nostdin -i {aligned_input_video_tmp} -i {aligned_input_audio_tmp} "
                f"-c:v libx264 -crf 18 -c:a aac -q:v 0 -q:a 0 {aligned_input_video_path}"
            )
            subprocess.run(command_aligned, shell=True)

        # ============================================================
        # STAGE 7: Video + Audio Writing
        # ============================================================
        if timer:
            timer.start("video_write")
        write_video(os.path.join(temp_dir, "video.mp4"), synced_video_frames, fps=video_fps)

        sf.write(os.path.join(temp_dir, "audio.wav"), audio_samples, audio_sample_rate)

        command = f"ffmpeg -y -loglevel error -nostdin -i {os.path.join(temp_dir, 'video.mp4')} -i {os.path.join(temp_dir, 'audio.wav')} -c:v libx264 -crf 18 -c:a aac -q:v 0 -q:a 0 {video_out_path}"
        subprocess.run(command, shell=True)
        if timer:
            timer.stop("video_write")

        if timer:
            timer.record_whole("whole_total", "whole_total_start")
            num_video_frames = len(whisper_chunks)
            timer.set_meta("num_video_frames", num_video_frames)
            timer.set_meta("clip_name", os.path.basename(video_path))
            ve = timer.get("pure_vae_encode")
            pf = timer.get("pure_diffusion")
            vd = timer.get("pure_vae_decode")
            timer.stages["ablation_1"] = ve + pf + vd
            timer.stages["ablation_2"] = timer.get("pure_encode_to_decode")
            timer.stages["ablation_3"] = timer.get("encode_to_decode")
            timer.stages["ablation_4"] = timer.get("whisper_encode") + ve + pf + vd
            # LatentSync processes entire video as one batch — first frame = whole
            timer.stages["ff_ablation_1"] = ve + pf + vd
            timer.stages["ff_ablation_2"] = timer.get("pure_encode_to_decode")
            timer.stages["ff_ablation_3"] = timer.get("whole_total")
            timer.stages["ff_ablation_4"] = timer.get("whisper_encode") + ve + pf + vd
            timer.print_summary(num_frames=num_video_frames)
            if torch.cuda.is_available():
                timer.meta["peak_alloc_gb"] = torch.cuda.max_memory_allocated() / 1e9
                timer.meta["peak_reserved_gb"] = torch.cuda.max_memory_reserved() / 1e9
            timer.save_csv(timing_csv, clip_name=os.path.basename(video_path))

        if profile:
            # Summarize encode/diffusion/decode timings (GPU-only core steps)
            encode_time_s = encode_time_ms / 1000.0
            diffusion_time_s = diffusion_time_ms / 1000.0
            decode_time_s = decode_time_ms / 1000.0
            total_time_s = encode_time_s + diffusion_time_s + decode_time_s

            if use_mem_prof:
                encode_peak_mem_gb = encode_peak_mem_bytes / (1024.0 ** 3)
                diffusion_peak_mem_gb = diffusion_peak_mem_bytes / (1024.0 ** 3)
                decode_peak_mem_gb = decode_peak_mem_bytes / (1024.0 ** 3)
            else:
                encode_peak_mem_gb = 0.0
                diffusion_peak_mem_gb = 0.0
                decode_peak_mem_gb = 0.0

            encode_ratio = 100.0 * encode_time_s / total_time_s if total_time_s > 0 else 0.0
            diffusion_ratio = 100.0 * diffusion_time_s / total_time_s if total_time_s > 0 else 0.0
            decode_ratio = 100.0 * decode_time_s / total_time_s if total_time_s > 0 else 0.0

            num_frames = int(synced_video_frames.shape[0])

            encode_sec_per_frame = encode_time_s / num_frames if num_frames > 0 else 0.0
            diffusion_sec_per_frame = diffusion_time_s / num_frames if num_frames > 0 else 0.0
            decode_sec_per_frame = decode_time_s / num_frames if num_frames > 0 else 0.0
            total_sec_per_frame = total_time_s / num_frames if num_frames > 0 else 0.0

            encode_fps = num_frames / encode_time_s if encode_time_s > 0 else 0.0
            diffusion_fps = num_frames / diffusion_time_s if diffusion_time_s > 0 else 0.0
            decode_fps = num_frames / decode_time_s if decode_time_s > 0 else 0.0
            total_fps = num_frames / total_time_s if total_time_s > 0 else 0.0

            # Store stats on the pipeline for external logging
            self.profile_stats = {
                "num_frames": num_frames,
                "encode_time_s": encode_time_s,
                "diffusion_time_s": diffusion_time_s,
                "decode_time_s": decode_time_s,
                "total_time_s": total_time_s,
                "encode_peak_mem_gb": encode_peak_mem_gb,
                "diffusion_peak_mem_gb": diffusion_peak_mem_gb,
                "decode_peak_mem_gb": decode_peak_mem_gb,
                "encode_ratio": encode_ratio,
                "diffusion_ratio": diffusion_ratio,
                "decode_ratio": decode_ratio,
                "encode_sec_per_frame": encode_sec_per_frame,
                "diffusion_sec_per_frame": diffusion_sec_per_frame,
                "decode_sec_per_frame": decode_sec_per_frame,
                "total_sec_per_frame": total_sec_per_frame,
                "encode_fps": encode_fps,
                "diffusion_fps": diffusion_fps,
                "decode_fps": decode_fps,
                "total_fps": total_fps,
            }

            print("Profiling results:")
            print(f"  - Encoding time: {encode_time_s} s ({encode_ratio}%)")
            print(f"  - Diffusion time: {diffusion_time_s} s ({diffusion_ratio}%)")
            print(f"  - Decoding time: {decode_time_s} s ({decode_ratio}%)")
            print(f"  - Total core pipeline time: {total_time_s} s")

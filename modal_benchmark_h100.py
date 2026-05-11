"""LatentSync benchmark on H100: 5 HDTF clips, audio_to_decode + encode_to_decode.

Volumes:
    fastgen-assets   - shared HDTF clips at /assets-fast/hdtf/videos_batch/
    latentsync-input - LatentSync checkpoints at /assets/latentsync_ckpts/

Usage:
    modal run modal_benchmark_h100.py::upload_checkpoints   # one-time
    modal run modal_benchmark_h100.py::sweep
"""

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# Volumes ---------------------------------------------------------------
LS_VOL_NAME = "latentsync-input"
FG_VOL_NAME = "fastgen-assets"
ls_volume = modal.Volume.from_name(LS_VOL_NAME, create_if_missing=True)
fg_volume = modal.Volume.from_name(FG_VOL_NAME, create_if_missing=False)

ASSETS_MOUNT = "/assets"          # latentsync ckpts
FG_MOUNT = "/assets-fast"         # shared HDTF clips
TEST_CLIPS_DIR = f"{FG_MOUNT}/hdtf/videos_batch"
CKPT_VOLUME_DIR = f"{ASSETS_MOUNT}/latentsync_ckpts"

REPO_DIR = "/latentsync"
TIMING_HELPER_DIR = "/timing"

# Measured 5 clips (no warmup needed for LatentSync).
CLIPS = [
    "WDA_BarackObama_000_cfr25.mp4",
    "WDA_DonnaShalala1_000_cfr25.mp4",
    "WDA_NancyPelosi0_000_cfr25.mp4",
    "WRA_AdamKinzinger1_000_cfr25.mp4",
    "WRA_MittRomney_000_cfr25.mp4",
]

app = modal.App("latentsync-benchmark-h100")

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04",
        add_python="3.10",
    )
    .apt_install(
        "ffmpeg", "git", "libgl1", "libglib2.0-0",
        "build-essential", "g++", "clang",
    )
    .pip_install(
        "torch==2.5.1", "torchvision==0.20.1",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "diffusers==0.32.2", "transformers==4.48.0", "decord==0.6.0",
        "accelerate==0.26.1", "einops==0.7.0", "omegaconf==2.3.0",
        "opencv-python==4.9.0.80", "mediapipe==0.10.11", "librosa==0.10.1",
        "ffmpeg-python==0.2.0", "imageio==2.31.1", "imageio-ffmpeg==0.5.1",
        "face-alignment==1.4.1", "kornia==0.8.0", "insightface==0.7.3",
        "onnxruntime-gpu==1.21.0", "DeepCache==0.1.1", "soundfile",
        "numpy==1.26.4", "huggingface_hub==0.30.2",
        "python_speech_features==0.6", "scenedetect==0.6.1", "lpips==0.1.4",
    )
    .add_local_dir(
        local_path="/home/work/.local/LatentSync",
        remote_path=REPO_DIR,
        copy=True,
        ignore=[
            "checkpoints/**", "__pycache__/**", "**/__pycache__/**", "*.pyc",
            "outputs*/**", "wandb/**", "temp*/**", "debug/**",
            "raw_data/**", "processed_data/**", "assets/**", "eval/**",
            "video_outputs/**", "long_vid_result/**", "$/**",
            "**/audio_embeds/**",
        ],
    )
    .add_local_file(
        local_path="/home/work/.local/timing_helper.py",
        remote_path=f"{TIMING_HELPER_DIR}/timing_helper.py",
        copy=True,
    )
    .env({"PYTHONPATH": f"{REPO_DIR}:{TIMING_HELPER_DIR}"})
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={ASSETS_MOUNT: ls_volume, FG_MOUNT: fg_volume},
)
def run_benchmark(video_name: str, defer_composite: bool = False) -> str:
    video_path = f"{TEST_CLIPS_DIR}/{video_name}"
    clip_stem = Path(video_name).stem

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Clip not found on volume: {video_path}")

    ckpt_link = f"{REPO_DIR}/checkpoints"
    if not os.path.exists(ckpt_link):
        os.symlink(CKPT_VOLUME_DIR, ckpt_link)

    with tempfile.TemporaryDirectory(prefix="latentsync_bench_") as tmpdir:
        audio_path = os.path.join(tmpdir, f"{clip_stem}.wav")
        video_out_path = os.path.join(tmpdir, f"{clip_stem}_out.mp4")
        timing_csv = os.path.join(tmpdir, f"{clip_stem}_timing.csv")

        ffmpeg_cmd = [
            "ffmpeg", "-y", "-i", video_path, "-vn",
            "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", audio_path,
        ]
        print(f"[{clip_stem}] Extracting audio ...")
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[{clip_stem}] ffmpeg stderr:\n{result.stderr}")
            raise RuntimeError(f"ffmpeg failed for {video_name}")

        inference_cmd = [
            sys.executable, "-m", "scripts.inference",
            "--unet_config_path", f"{REPO_DIR}/configs/unet/stage2_512.yaml",
            "--inference_ckpt_path", f"{CKPT_VOLUME_DIR}/latentsync_unet.pt",
            "--inference_steps", "20",
            "--guidance_scale", "1.5",
            "--video_path", video_path,
            "--audio_path", audio_path,
            "--video_out_path", video_out_path,
            "--timing",
            "--timing_csv", timing_csv,
        ]
        if defer_composite:
            inference_cmd.append("--defer_composite")
        print(f"[{clip_stem}] Running inference ...")
        result = subprocess.run(
            inference_cmd, capture_output=True, text=True, cwd=REPO_DIR,
        )
        print(result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout)
        if result.returncode != 0:
            print(f"[{clip_stem}] STDERR:\n{result.stderr[-4000:]}")
            raise RuntimeError(f"Inference failed for {video_name} (exit {result.returncode})")

        if os.path.exists(video_out_path):
            vol_dir = f"{ASSETS_MOUNT}/bench_h100_5clips/output_videos/latentsync"
            os.makedirs(vol_dir, exist_ok=True)
            import shutil
            shutil.copy2(video_out_path, f"{vol_dir}/{clip_stem}.mp4")
            ls_volume.commit()

        if os.path.exists(timing_csv):
            with open(timing_csv, "r") as fh:
                csv_content = fh.read()
            print(f"[{clip_stem}] Timing CSV:\n{csv_content}")
            return csv_content
        print(f"[{clip_stem}] Warning: timing CSV not found at {timing_csv}")
        return ""


@app.local_entrypoint()
def sweep(defer_composite: bool = False):
    import csv

    tag = "defer" if defer_composite else "default"
    print(f"[latentsync-{tag}] Running {len(CLIPS)} clips on H100 (parallel via .map).")

    args = [(vn, defer_composite) for vn in CLIPS]
    results = list(run_benchmark.starmap(args, return_exceptions=True))

    aggregated_rows = []
    fieldnames_order = []

    for clip_name, csv_content in zip(CLIPS, results):
        if isinstance(csv_content, Exception):
            print(f"[ERROR] {clip_name}: {csv_content}")
            continue
        if not csv_content:
            print(f"[WARN]  {clip_name}: empty timing CSV")
            continue
        reader = csv.DictReader(io.StringIO(csv_content))
        for row in reader:
            for field in (reader.fieldnames or []):
                if field not in fieldnames_order:
                    fieldnames_order.append(field)
            aggregated_rows.append(row)

    if not aggregated_rows:
        print("No timing data collected.")
        return

    out_path = (f"latentsync_h100_5clips_results"
                f"{'_defer' if defer_composite else ''}.csv")
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames_order, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(aggregated_rows)

    print(f"\nAggregated results: {out_path}  ({len(aggregated_rows)} clips)")
    print("\n--- Timing summary (audio_to_decode, encode_to_decode) ---")
    for row in aggregated_rows:
        clip = row.get("clip_name", "?")
        a2d = row.get("audio_to_decode", "?")
        e2d = row.get("encode_to_decode", "?")
        print(f"  {clip}: audio_to_decode={a2d}s  encode_to_decode={e2d}s")


@app.function(
    image=modal.Image.debian_slim(),
    volumes={ASSETS_MOUNT: ls_volume},
    timeout=3600,
)
def _upload_checkpoints_remote(file_name: str, data: bytes, dest_path: str):
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"  -> {dest_path} ({len(data) / 1e6:.1f} MB)")
    ls_volume.commit()


@app.local_entrypoint()
def upload_checkpoints():
    """Upload local checkpoints/ to /assets/latentsync_ckpts/ on the volume."""
    local_ckpt_root = Path("/home/work/.local/LatentSync/checkpoints")
    if not local_ckpt_root.exists():
        print(f"Local ckpt dir not found: {local_ckpt_root}")
        return

    files = sorted(f for f in local_ckpt_root.rglob("*") if f.is_file())
    total_gb = sum(f.stat().st_size for f in files) / 1e9
    print(f"Found {len(files)} files totalling {total_gb:.2f} GB")

    for local_file in files:
        rel = local_file.relative_to(local_ckpt_root)
        dest_path = f"{CKPT_VOLUME_DIR}/{rel}"
        size_mb = local_file.stat().st_size / 1e6
        print(f"Uploading {rel} ({size_mb:.1f} MB)")
        data = local_file.read_bytes()
        _upload_checkpoints_remote.remote(local_file.name, data, dest_path)

    print("All checkpoints uploaded.")

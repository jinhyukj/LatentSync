"""Modal benchmark script for LatentSync lip-sync inference on H100.

Usage:
    # Upload checkpoints to the volume (run once):
    modal run modal_benchmark.py::upload_checkpoints

    # Run benchmark sweep over all test clips:
    modal run modal_benchmark.py::sweep
"""

import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Volume & app
# ---------------------------------------------------------------------------

VOLUME_NAME = "v2v-benchmark"
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

ASSETS_MOUNT = "/assets"
TEST_CLIPS_DIR = f"{ASSETS_MOUNT}/test_clips"
CKPT_VOLUME_DIR = f"{ASSETS_MOUNT}/latentsync_ckpts"

# Where the source repo lands inside the container
REPO_DIR = "/latentsync"
# Where timing_helper.py lands
TIMING_HELPER_DIR = "/timing"

app = modal.App("latentsync-benchmark")

# ---------------------------------------------------------------------------
# Container image
# ---------------------------------------------------------------------------

image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04",
        add_python="3.10",
    )
    .apt_install(
        "ffmpeg",
        "git",
        "libgl1",
        "libglib2.0-0",
        "build-essential",
        "g++",
        "clang",
    )
    .pip_install(
        # PyTorch with CUDA 12.1 wheels
        "torch==2.5.1",
        "torchvision==0.20.1",
        extra_options="--extra-index-url https://download.pytorch.org/whl/cu121",
    )
    .pip_install(
        "diffusers==0.32.2",
        "transformers==4.48.0",
        "decord==0.6.0",
        "accelerate==0.26.1",
        "einops==0.7.0",
        "omegaconf==2.3.0",
        "opencv-python==4.9.0.80",
        "mediapipe==0.10.11",
        "librosa==0.10.1",
        "ffmpeg-python==0.2.0",
        "imageio==2.31.1",
        "imageio-ffmpeg==0.5.1",
        "face-alignment==1.4.1",
        "kornia==0.8.0",
        "insightface==0.7.3",
        "onnxruntime-gpu==1.21.0",
        "DeepCache==0.1.1",
        "soundfile",
        "numpy==1.26.4",
        "huggingface_hub==0.30.2",
        "python_speech_features==0.6",
        "scenedetect==0.6.1",
        "lpips==0.1.4",
    )
    # Mount source repo (exclude large checkpoint files — those live on volume)
    .add_local_dir(
        local_path="/home/work/.local/LatentSync",
        remote_path=REPO_DIR,
        copy=True,
        ignore=[
            "checkpoints/**",
            "__pycache__/**",
            "**/__pycache__/**",
            "*.pyc",
            "outputs*/**",
            "wandb/**",
            "temp*/**",
            "debug/**",
            "raw_data/**",
            "processed_data/**",
            "assets/**",
            "eval/**",
            "video_outputs/**",
            "long_vid_result/**",
            "$/**",
            "**/audio_embeds/**",
        ],
    )
    # Mount timing helper
    .add_local_file(
        local_path="/home/work/.local/timing_helper.py",
        remote_path=f"{TIMING_HELPER_DIR}/timing_helper.py",
        copy=True,
    )
    # Make both importable
    .env({"PYTHONPATH": f"{REPO_DIR}:{TIMING_HELPER_DIR}"})
)

# ---------------------------------------------------------------------------
# GPU function: run_benchmark
# ---------------------------------------------------------------------------

@app.function(
    image=image,
    gpu="H200",
    timeout=3600,
    volumes={ASSETS_MOUNT: volume},
)
def run_benchmark(video_name: str) -> str:
    """Run LatentSync inference on a single clip and return timing CSV content.

    Parameters
    ----------
    video_name:
        Filename (basename) of the clip inside /assets/test_clips/, e.g.
        ``"RD_Radio18_000.mp4"``.

    Returns
    -------
    str
        Raw CSV text from the timing output file.  An empty string is returned
        if inference failed.
    """
    import subprocess
    import tempfile

    video_path = f"{TEST_CLIPS_DIR}/{video_name}"
    clip_stem = Path(video_name).stem

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Clip not found on volume: {video_path}")

    # Symlink checkpoints from volume into the repo tree so the script can find
    # configs-relative paths like "checkpoints/whisper/small.pt".
    ckpt_link = f"{REPO_DIR}/checkpoints"
    if not os.path.exists(ckpt_link):
        os.symlink(CKPT_VOLUME_DIR, ckpt_link)

    with tempfile.TemporaryDirectory(prefix="latentsync_bench_") as tmpdir:
        audio_path = os.path.join(tmpdir, f"{clip_stem}.wav")
        video_out_path = os.path.join(tmpdir, f"{clip_stem}_out.mp4")
        timing_csv = os.path.join(tmpdir, f"{clip_stem}_timing.csv")

        # ----------------------------------------------------------------
        # Step 1: extract audio from video
        # ----------------------------------------------------------------
        ffmpeg_cmd = [
            "ffmpeg", "-y",
            "-i", video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            audio_path,
        ]
        print(f"[{clip_stem}] Extracting audio …")
        result = subprocess.run(ffmpeg_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            print(f"[{clip_stem}] ffmpeg stderr:\n{result.stderr}")
            raise RuntimeError(f"ffmpeg audio extraction failed for {video_name}")

        # ----------------------------------------------------------------
        # Step 2: run LatentSync inference
        # ----------------------------------------------------------------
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
        print(f"[{clip_stem}] Running inference …")
        result = subprocess.run(
            inference_cmd,
            capture_output=True,
            text=True,
            cwd=REPO_DIR,
        )
        print(result.stdout[-4000:] if len(result.stdout) > 4000 else result.stdout)
        if result.returncode != 0:
            print(f"[{clip_stem}] STDERR:\n{result.stderr[-4000:]}")
            raise RuntimeError(f"Inference failed for {video_name} (exit {result.returncode})")

        # ----------------------------------------------------------------
        # Copy output video to volume
        # ----------------------------------------------------------------
        if os.path.exists(video_out_path):
            vol_dir = "/assets/output_videos/latentsync"
            os.makedirs(vol_dir, exist_ok=True)
            import shutil
            shutil.copy2(video_out_path, f"{vol_dir}/{clip_stem}.mp4")
            volume.commit()

        # ----------------------------------------------------------------
        # Step 3: read and return timing CSV
        # ----------------------------------------------------------------
        if os.path.exists(timing_csv):
            with open(timing_csv, "r") as fh:
                csv_content = fh.read()
            print(f"[{clip_stem}] Timing CSV:\n{csv_content}")
            return csv_content
        else:
            print(f"[{clip_stem}] Warning: timing CSV not found at {timing_csv}")
            return ""


# ---------------------------------------------------------------------------
# Local entrypoint: sweep
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def sweep():
    """Discover all test clips on the volume and run benchmark over all of them."""
    import csv
    import io

    print("Discovering test clips …")
    # List files on the volume by calling a lightweight remote function
    clip_names = list_test_clips.remote()

    if not clip_names:
        print(f"No .mp4 files found under {TEST_CLIPS_DIR} on volume '{VOLUME_NAME}'.")
        print("Upload clips to the volume first:")
        print(f"  modal volume put {VOLUME_NAME} <local_clip.mp4> {TEST_CLIPS_DIR}/")
        return

    print(f"Found {len(clip_names)} clip(s): {clip_names}")

    # Run all clips in parallel via .map()
    timing_csvs = list(run_benchmark.map(clip_names, return_exceptions=True))

    # Aggregate results
    aggregated_rows = []
    fieldnames_order = []

    for clip_name, csv_content in zip(clip_names, timing_csvs):
        if isinstance(csv_content, Exception):
            print(f"[ERROR] {clip_name}: {csv_content}")
            continue
        if not csv_content:
            print(f"[WARN] {clip_name}: empty timing CSV")
            continue
        reader = csv.DictReader(io.StringIO(csv_content))
        for row in reader:
            # Track field ordering
            for field in (reader.fieldnames or []):
                if field not in fieldnames_order:
                    fieldnames_order.append(field)
            aggregated_rows.append(row)

    if not aggregated_rows:
        print("No timing data collected.")
        return

    # Write aggregated CSV locally
    out_path = "latentsync_benchmark_results.csv"
    with open(out_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames_order, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(aggregated_rows)

    print(f"\nAggregated results written to: {out_path}")
    print(f"Total clips processed: {len(aggregated_rows)}")

    # Print a quick summary table
    print("\n--- Timing Summary ---")
    for row in aggregated_rows:
        clip = row.get("clip_name", "?")
        gpu = row.get("gpu", "?")
        # Print all numeric stage columns
        stage_cols = [k for k in row if k not in ("model", "clip_name", "gpu")]
        parts = [f"{k}={row[k]}s" for k in stage_cols if row.get(k)]
        print(f"  {clip} [{gpu}]: {', '.join(parts)}")


# ---------------------------------------------------------------------------
# Helper: list clips on the volume (lightweight CPU function)
# ---------------------------------------------------------------------------

@app.function(
    image=modal.Image.debian_slim(),
    volumes={ASSETS_MOUNT: volume},
    timeout=60,
)
def list_test_clips() -> list[str]:
    """Return sorted list of .mp4 filenames in the test_clips directory."""
    clips_dir = Path(TEST_CLIPS_DIR)
    if not clips_dir.exists():
        return []
    return sorted(p.name for p in clips_dir.iterdir() if p.suffix.lower() == ".mp4")


# ---------------------------------------------------------------------------
# Checkpoint upload entrypoint
# ---------------------------------------------------------------------------

@app.function(
    image=modal.Image.debian_slim(),
    volumes={ASSETS_MOUNT: volume},
    timeout=3600,
)
def _upload_checkpoints_remote(file_name: str, data: bytes, dest_path: str):
    """Write a single checkpoint file to the volume."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    print(f"Uploaded {file_name} -> {dest_path} ({len(data) / 1e6:.1f} MB)")
    volume.commit()


@app.local_entrypoint()
def upload_checkpoints():
    """Upload local checkpoints/ directory to the Modal volume.

    Local path:  /home/work/.local/LatentSync/checkpoints/
    Remote path: /assets/latentsync_ckpts/

    Run with:
        modal run modal_benchmark.py::upload_checkpoints
    """
    local_ckpt_root = Path("/home/work/.local/LatentSync/checkpoints")
    if not local_ckpt_root.exists():
        print(f"Local checkpoint directory not found: {local_ckpt_root}")
        return

    files = sorted(f for f in local_ckpt_root.rglob("*") if f.is_file())
    print(f"Found {len(files)} checkpoint file(s) totalling "
          f"{sum(f.stat().st_size for f in files) / 1e9:.2f} GB")

    for local_file in files:
        rel = local_file.relative_to(local_ckpt_root)
        dest_path = f"{CKPT_VOLUME_DIR}/{rel}"
        print(f"Uploading {rel} …")
        data = local_file.read_bytes()
        _upload_checkpoints_remote.remote(local_file.name, data, dest_path)

    print("All checkpoints uploaded.")

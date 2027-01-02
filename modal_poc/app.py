"""Modal App for an isolated ComfyUI FLUX.2 Klein 4B proof of concept."""

from __future__ import annotations

import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

import modal

APP_NAME = "comfyui-flux2-klein-poc"
VOLUME_NAME = "comfyui-flux2-klein-models"
MODELS_MOUNT = PurePosixPath("/models")
COMFYUI_DIR = PurePosixPath("/root/ComfyUI")
COMFYUI_HOST = "127.0.0.1"
COMFYUI_PORT = 8188
COMFYUI_URL = f"http://{COMFYUI_HOST}:{COMFYUI_PORT}"

COMFYUI_COMMIT = "934c2c68a64adcc0e4b7dce23a1fb3f203704556"
PIXAROMA_COMMIT = "f1de92aa856cd050afcae1d8f5693a0c6248134c"

GPU_PRICE_PER_SECOND_USD: dict[str, float] = {
    "T4": 0.000150,
    "L4": 0.000206,
    "A10": 0.000275,
    "A100": 0.000608,
}


def _rate_for_gpu(gpu_name: str | None) -> tuple[str, float]:
    name = (gpu_name or "").upper()
    for key, rate in GPU_PRICE_PER_SECOND_USD.items():
        if key in name:
            return key, rate
    return "A10", GPU_PRICE_PER_SECOND_USD["A10"]

REQUIRED_MODELS: tuple[dict[str, str], ...] = (
    {
        "subdir": "diffusion_models",
        "filename": "flux-2-klein-4b-fp8.safetensors",
        "repo_id": "black-forest-labs/FLUX.2-klein-4b-fp8",
        "repo_filename": "flux-2-klein-4b-fp8.safetensors",
    },
    {
        "subdir": "vae",
        "filename": "flux2-vae.safetensors",
        "repo_id": "Comfy-Org/Flux-2-Dev",
        "repo_filename": "split_files/vae/flux2-vae.safetensors",
    },
    {
        "subdir": "clip",
        "filename": "Qwen3_4b_fp8.safetensors",
        "repo_id": "Comfy-Org/Z-Image-Turbo",
        "repo_filename": "split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors",
    },
)

app = modal.App(APP_NAME)
models_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Lightweight image for CPU-only model download/inspection tasks.
download_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("huggingface_hub>=0.25.0")
)

# GPU image pinned to the exact verified local ComfyUI and Pixaroma commits.
comfy_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libglib2.0-0", "curl")
    .run_commands(
        f"git clone https://github.com/Comfy-Org/ComfyUI.git {COMFYUI_DIR}",
        f"git -C {COMFYUI_DIR} checkout {COMFYUI_COMMIT}",
        f"pip install --no-cache-dir -r {COMFYUI_DIR}/requirements.txt",
        "pip install --no-cache-dir 'requests>=2.31.0,<3.0'",
        (
            f"git clone https://github.com/pixaroma/ComfyUI-Pixaroma.git "
            f"{COMFYUI_DIR}/custom_nodes/ComfyUI-Pixaroma"
        ),
        (
            f"git -C {COMFYUI_DIR}/custom_nodes/ComfyUI-Pixaroma "
            f"checkout {PIXAROMA_COMMIT}"
        ),
        (
            f"if [ -f {COMFYUI_DIR}/custom_nodes/ComfyUI-Pixaroma/requirements.txt ]; then "
            f"pip install --no-cache-dir -r "
            f"{COMFYUI_DIR}/custom_nodes/ComfyUI-Pixaroma/requirements.txt; fi"
        ),
    )
    .add_local_python_source("modules")
)


def _is_valid_png(path: Path) -> bool:
    try:
        if path.stat().st_size < 32:
            return False
        with path.open("rb") as file:
            return file.read(8) == b"\x89PNG\r\n\x1a\n"
    except OSError:
        return False


def _query_gpu_memory_mb() -> dict[str, Any]:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        line = proc.stdout.strip().splitlines()[0]
        name, used, total = [part.strip() for part in line.split(",")]
        return {
            "gpu_name": name,
            "memory_used_mb": int(used),
            "memory_total_mb": int(total),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def _link_model_dirs() -> list[str]:
    """Symlink Volume subdirectories into ComfyUI/models without hiding defaults."""
    missing: list[str] = []
    comfy_dir = Path(str(COMFYUI_DIR))
    models_mount = Path(str(MODELS_MOUNT))
    if not (comfy_dir / "models").is_dir():
        raise FileNotFoundError(f"Expected ComfyUI models directory at {comfy_dir / 'models'}")
    for subdir in ("diffusion_models", "vae", "clip"):
        target = models_mount / subdir
        link = comfy_dir / "models" / subdir
        target.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.is_file():
            link.unlink()
        elif link.is_dir():
            shutil.rmtree(link)
        link.symlink_to(target)

    for spec in REQUIRED_MODELS:
        model_path = models_mount / spec["subdir"] / spec["filename"]
        if not model_path.is_file() or model_path.stat().st_size == 0:
            missing.append(str(model_path))
    return missing


@app.function(
    image=download_image,
    volumes={str(MODELS_MOUNT): models_vol},
    timeout=1800,
)
def download_models(include_text_encoder: bool = False) -> dict[str, Any]:
    """Download missing model weights into the persistent Modal Volume (CPU only)."""
    from huggingface_hub import hf_hub_download

    started = time.monotonic()
    models_vol.reload()
    results: list[dict[str, Any]] = []

    models_mount = Path(str(MODELS_MOUNT))
    for spec in REQUIRED_MODELS:
        if spec["subdir"] == "clip" and not include_text_encoder:
            dest = models_mount / spec["subdir"] / spec["filename"]
            results.append(
                {
                    "path": str(dest),
                    "status": "skipped_upload_expected" if not dest.is_file() else "exists",
                    "size_gb": round(dest.stat().st_size / 1024**3, 3) if dest.is_file() else None,
                }
            )
            continue

        dest_dir = models_mount / spec["subdir"]
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest = dest_dir / spec["filename"]

        if dest.is_file() and dest.stat().st_size > 0:
            results.append(
                {
                    "path": str(dest),
                    "status": "exists",
                    "size_gb": round(dest.stat().st_size / 1024**3, 3),
                }
            )
            continue

        file_started = time.monotonic()
        downloaded = hf_hub_download(
            repo_id=spec["repo_id"],
            filename=spec["repo_filename"],
            local_dir="/tmp/hf_download",
        )
        shutil.move(downloaded, dest)
        results.append(
            {
                "path": str(dest),
                "source": f"{spec['repo_id']}/{spec['repo_filename']}",
                "status": "downloaded",
                "size_gb": round(dest.stat().st_size / 1024**3, 3),
                "seconds": round(time.monotonic() - file_started, 2),
            }
        )

    models_vol.commit()
    return {
        "volume": VOLUME_NAME,
        "elapsed_seconds": round(time.monotonic() - started, 2),
        "files": results,
    }


@app.function(
    image=download_image,
    volumes={str(MODELS_MOUNT): models_vol},
    timeout=120,
)
def check_models() -> list[dict[str, Any]]:
    """Verify which required model files exist in the Modal Volume."""
    models_vol.reload()
    models_mount = Path(str(MODELS_MOUNT))
    report: list[dict[str, Any]] = []
    for spec in REQUIRED_MODELS:
        path = models_mount / spec["subdir"] / spec["filename"]
        exists = path.is_file()
        report.append(
            {
                "path": str(path),
                "exists": exists,
                "size_gb": round(path.stat().st_size / 1024**3, 3) if exists else None,
            }
        )
    return report


@app.cls(
    image=comfy_image,
    gpu="A10",
    volumes={str(MODELS_MOUNT): models_vol},
    min_containers=0,
    scaledown_window=60,
    startup_timeout=300,
    timeout=600,
)
class ComfyUIPoC:
    """On-demand single-container ComfyUI server on A10 (24 GB) for PoC validation."""

    @modal.enter()
    def start_comfyui(self) -> None:
        import requests

        enter_started = time.monotonic()
        models_vol.reload()
        missing = _link_model_dirs()
        if missing:
            raise FileNotFoundError(
                "Missing required model file(s) in Modal Volume: " + ", ".join(missing)
            )

        self._comfy_log = open("/tmp/comfyui.log", "w", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        self._proc = subprocess.Popen(
            [
                "python",
                "main.py",
                "--listen",
                COMFYUI_HOST,
                "--port",
                str(COMFYUI_PORT),
                "--disable-auto-launch",
            ],
            cwd=str(COMFYUI_DIR),
            stdout=self._comfy_log,
            stderr=subprocess.STDOUT,
            env=env,
        )

        deadline = time.monotonic() + 240
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                self._comfy_log.flush()
                tail = Path("/tmp/comfyui.log").read_text(encoding="utf-8")[-4000:]
                raise RuntimeError(f"ComfyUI exited early ({self._proc.returncode}):\n{tail}")
            try:
                resp = requests.get(f"{COMFYUI_URL}/system_stats", timeout=2)
                if resp.status_code == 200:
                    self.cold_start_seconds = round(time.monotonic() - enter_started, 2)
                    self.call_count = 0
                    return
            except requests.RequestException:
                pass
            time.sleep(1.0)

        raise TimeoutError("ComfyUI did not respond on /system_stats within 240s.")

    @modal.exit()
    def stop_comfyui(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file = getattr(self, "_comfy_log", None)
        if log_file is not None:
            log_file.close()

    @modal.method()
    def generate(
        self,
        workflow: dict[str, Any],
        reference_images_bytes: dict[str, bytes],
        prompt: str,
        enabled_aspects: list[str] | None = None,
        seed: int | None = None,
        product_id: str = "product_001",
        prompt_id: str = "prompt_001",
    ) -> dict[str, Any]:
        """Run one workflow on loopback ComfyUI and return generated PNG bytes."""
        from modules.comfyui_api import ComfyUIClient
        from modules.workflow import OUTPUT_NODES, inject_workflow_data

        self.call_count += 1
        aspects = set(enabled_aspects or ["1x1"])
        run_id = uuid.uuid4().hex[:12]
        run_dir = Path("/tmp/comfy_poc") / run_id
        inputs_dir = run_dir / "inputs"
        # Save inside ComfyUI's own output directory so PixaromaSaveImage allows it without allow_any.
        outputs_dir = Path(str(COMFYUI_DIR)) / "output" / "poc" / run_id
        inputs_dir.mkdir(parents=True, exist_ok=True)
        outputs_dir.mkdir(parents=True, exist_ok=True)

        total_started = time.monotonic()
        vram_before = _query_gpu_memory_mb()

        try:
            ref_paths: dict[str, Path] = {}
            for view, data in reference_images_bytes.items():
                path = inputs_dir / f"{product_id}_{view}.png"
                path.write_bytes(data)
                ref_paths[view] = path

            with ComfyUIClient(server_url=COMFYUI_URL) as client:
                upload_started = time.monotonic()
                uploaded = client.upload_reference_images(
                    reference_images=ref_paths,
                    subfolder=f"poc/{run_id}",
                )
                upload_seconds = round(time.monotonic() - upload_started, 2)

                injected = inject_workflow_data(
                    workflow=workflow,
                    reference_images=uploaded,
                    prompt=prompt,
                    output_directory=outputs_dir,
                    product_id=product_id,
                    prompt_id=prompt_id,
                    enabled_aspects=aspects,
                    seed=seed,
                )
                used_seed = injected["75:83"]["inputs"]["seed"]

                gen_started = time.monotonic()
                comfyui_prompt_id = client.queue_prompt(injected)
                client.wait_for_completion(
                    prompt_id=comfyui_prompt_id,
                    poll_interval=1.0,
                    timeout=480.0,
                )
                generation_seconds = round(time.monotonic() - gen_started, 2)

            vram_after = _query_gpu_memory_mb()
            outputs: dict[str, dict[str, Any]] = {}
            missing_aspects: list[str] = []

            for aspect in sorted(aspects):
                _, suffix = OUTPUT_NODES[aspect]
                base = f"{product_id}_{prompt_id}_{suffix}"
                matches = sorted(
                    outputs_dir.glob(f"{base}*.png"),
                    key=lambda p: (len(p.name), p.name.casefold()),
                )
                valid_path = next((p for p in matches if _is_valid_png(p)), None)
                if valid_path is None:
                    missing_aspects.append(aspect)
                    continue
                outputs[aspect] = {
                    "filename": valid_path.name,
                    "bytes": valid_path.read_bytes(),
                }

            if missing_aspects:
                log_tail = ""
                log_path = Path("/tmp/comfyui.log")
                if log_path.is_file():
                    log_tail = log_path.read_text(encoding="utf-8")[-3000:]
                raise RuntimeError(
                    f"Missing valid PNG output(s): {', '.join(missing_aspects)}\n"
                    f"Output dir entries: {[p.name for p in outputs_dir.iterdir()]}\n"
                    f"ComfyUI log tail:\n{log_tail}"
                )

            total_method_seconds = round(time.monotonic() - total_started, 2)
            gpu_tier, gpu_rate = _rate_for_gpu(vram_after.get("gpu_name"))
            cold_start = self.cold_start_seconds if self.call_count == 1 else 0.0
            return {
                "run_id": run_id,
                "call_index_in_container": self.call_count,
                "comfyui_prompt_id": comfyui_prompt_id,
                "seed": used_seed,
                "aspects": sorted(aspects),
                "outputs": outputs,
                "timings": {
                    "cold_start_seconds": cold_start,
                    "upload_seconds": upload_seconds,
                    "generation_seconds": generation_seconds,
                    "total_method_seconds": total_method_seconds,
                },
                "vram": {
                    "before": vram_before,
                    "after": vram_after,
                },
                "estimated_gpu_cost_usd": {
                    "gpu_tier": gpu_tier,
                    "rate_per_second_usd": gpu_rate,
                    "method_only": round(total_method_seconds * gpu_rate, 6),
                    "including_cold_start_if_first": round(
                        (total_method_seconds + cold_start) * gpu_rate,
                        6,
                    ),
                },
            }
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)
            shutil.rmtree(outputs_dir, ignore_errors=True)

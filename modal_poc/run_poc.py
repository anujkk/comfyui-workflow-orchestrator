"""Local runner for the isolated Modal ComfyUI PoC."""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import modal
from modules.product import load_prompts, load_reference_images
from modules.workflow import load_workflow
from modal_poc.app import ComfyUIPoC, app, check_models, download_models

DEFAULT_WORKFLOW = PROJECT_ROOT / "workflows" / "Flux2-Klein-4B-Generate-API.json"
DEFAULT_PRODUCTS_DIR = PROJECT_ROOT / "products"
DEFAULT_PRODUCT_ID = "product_001"
OUTPUT_ROOT = PROJECT_ROOT / "logs" / "modal_poc"


def _is_valid_png_bytes(data: bytes) -> bool:
    return len(data) >= 32 and data[:8] == b"\x89PNG\r\n\x1a\n"


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(data)
    temp.replace(path)


def _atomic_write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(path)


def _save_run_outputs(result: dict, label: str, output_dir: Path) -> dict:
    saved_files: dict[str, str] = {}
    for aspect, item in result["outputs"].items():
        raw: bytes = item["bytes"]
        if not _is_valid_png_bytes(raw):
            raise RuntimeError(f"Retrieved PNG for {aspect} failed signature/size validation.")
        dest = output_dir / f"{label}_{item['filename']}"
        _atomic_write_bytes(dest, raw)
        saved_files[aspect] = str(dest)

    summary = {
        "label": label,
        "run_id": result["run_id"],
        "call_index_in_container": result["call_index_in_container"],
        "comfyui_prompt_id": result["comfyui_prompt_id"],
        "seed": result["seed"],
        "aspects": result["aspects"],
        "saved_files": saved_files,
        "timings": result["timings"],
        "vram": result["vram"],
        "estimated_gpu_cost_usd": result["estimated_gpu_cost_usd"],
    }
    print(f"\n[{label.upper()}] run_id={summary['run_id']} seed={summary['seed']}")
    print(f"  timings: {summary['timings']}")
    print(f"  vram:    {summary['vram']}")
    print(f"  cost $:  {summary['estimated_gpu_cost_usd']}")
    for aspect, path in saved_files.items():
        print(f"  saved {aspect}: {path}")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the isolated Modal ComfyUI PoC.")
    parser.add_argument(
        "--check-models",
        action="store_true",
        help="Only check which models exist in the Modal Volume.",
    )
    parser.add_argument(
        "--download-models",
        action="store_true",
        help="Download missing diffusion + VAE models (and optionally text encoder) to Volume.",
    )
    parser.add_argument(
        "--include-text-encoder",
        action="store_true",
        help="Also download qwen_3_4b_fp8_mixed.safetensors as Qwen3_4b_fp8.safetensors.",
    )
    parser.add_argument("--product", default=DEFAULT_PRODUCT_ID)
    parser.add_argument("--aspects", nargs="+", default=["1x1"], choices=["1x1", "4x5", "9x16"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--prompt", default=None)
    parser.add_argument(
        "--warm-check",
        action="store_true",
        help="Run a second generation in the same warm container to measure warm latency.",
    )
    args = parser.parse_args()

    if args.check_models:
        with modal.enable_output(), app.run():
            print(json.dumps(check_models.remote(), indent=2))
        return 0

    if args.download_models:
        with modal.enable_output(), app.run():
            print(
                json.dumps(
                    download_models.remote(include_text_encoder=args.include_text_encoder),
                    indent=2,
                )
            )
        return 0

    workflow = load_workflow(DEFAULT_WORKFLOW)
    refs = load_reference_images(DEFAULT_PRODUCTS_DIR, args.product)
    ref_bytes = {view: path.read_bytes() for view, path in refs.items()}
    prompts = load_prompts(DEFAULT_PRODUCTS_DIR, args.product, enabled_only=True)
    prompt_data = prompts[0]
    prompt_text = args.prompt or prompt_data["prompt"]
    prompt_id = prompt_data["id"]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = OUTPUT_ROOT / f"POC_{stamp}"
    wall_started = time.monotonic()

    with modal.enable_output(), app.run():
        worker = ComfyUIPoC()
        cold_result = worker.generate.remote(
            workflow=workflow,
            reference_images_bytes=ref_bytes,
            prompt=prompt_text,
            enabled_aspects=args.aspects,
            seed=args.seed,
            product_id=args.product,
            prompt_id=prompt_id,
        )
        runs = [_save_run_outputs(cold_result, "cold", output_dir)]

        if args.warm_check:
            warm_result = worker.generate.remote(
                workflow=workflow,
                reference_images_bytes=ref_bytes,
                prompt=prompt_text,
                enabled_aspects=args.aspects,
                seed=args.seed,
                product_id=args.product,
                prompt_id=prompt_id,
            )
            runs.append(_save_run_outputs(warm_result, "warm", output_dir))

    report = {
        "product_id": args.product,
        "prompt_id": prompt_id,
        "aspects": args.aspects,
        "total_wall_seconds": round(time.monotonic() - wall_started, 2),
        "runs": runs,
    }
    report_path = output_dir / "poc_report.json"
    _atomic_write_json(report_path, report)
    print(f"\nPoC report saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

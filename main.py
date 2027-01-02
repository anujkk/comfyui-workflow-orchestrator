"""Batch-aware ComfyUI product image generation with resumable parent batches."""
from pathlib import Path
from datetime import datetime
import argparse
import json
import re
import sys
import secrets

from modules.comfyui_api import ComfyUIClient, ComfyUIError
from modules.file_utils import atomic_write_json
from modules.job_manager import JobManager, generate_job_id
from modules.modal_backend import ModalBackend
from modules.product import discover_products, load_prompts, load_reference_images
from modules.workflow import OUTPUT_NODES

PROJECT_ROOT = Path(__file__).resolve().parent
PRODUCTS_DIRECTORY = PROJECT_ROOT / "products"
WORKFLOW_PATH = PROJECT_ROOT / "workflows" / "Flux2-Klein-4B-Generate-API.json"
DEFAULT_COMFYUI_SERVER = "http://127.0.0.1:8188"
MAX_PRODUCTS = 2
MAX_PROMPTS_PER_PRODUCT = 2
BATCHES_DIRECTORY = PROJECT_ROOT / "logs" / "batches"


def parse_args():
    parser = argparse.ArgumentParser(description="Generate product advertising images using ComfyUI.")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--product", help="Process one named product (default: product_001).")
    modes.add_argument("--batch", action="store_true", help="Create a new batch of up to two products.")
    modes.add_argument("--resume-batch", metavar="BATCH_ID", help="Resume an existing parent batch.")
    parser.add_argument(
        "--backend",
        choices=("local", "modal"),
        default="local",
        help="Execution backend (default: local).",
    )
    parser.add_argument(
        "--server",
        default=None,
        help=f"ComfyUI server address for --backend local (default: {DEFAULT_COMFYUI_SERVER}).",
    )
    parser.add_argument(
        "--modal-gpu",
        default=None,
        help="Override GPU type for --backend modal (default: A10).",
    )
    parser.add_argument("--poll-interval", type=float, default=2)
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--resume", metavar="JOB_ID", help="Resume one product job; requires --product.")
    return parser.parse_args()


def safe_id(value, field):
    if not isinstance(value, str):
        raise ValueError(f"Invalid {field}: {value!r}")
    value = value.strip()
    if not value or value in {".", ".."}:
        raise ValueError(f"Invalid {field}: {value!r}")
    if re.search(r'[<>:"/\\|?*\x00-\x1f]', value):
        raise ValueError(f"Invalid {field}: {value!r}")
    return value


def batch_path(batch_id):
    return BATCHES_DIRECTORY / safe_id(batch_id, "batch ID") / "batch_report.json"


def atomic_save(path, data):
    atomic_write_json(path, data)


def load_batch(batch_id):
    batch_id = safe_id(batch_id, "batch ID")
    path = batch_path(batch_id)
    if not path.is_file():
        raise FileNotFoundError(f"Batch report not found: {path}")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read batch report {path}: {exc}") from exc
    if not isinstance(report, dict):
        raise ValueError("Invalid batch report: root must be a JSON object.")
    backend = report.get("backend", "local")
    if backend not in {"local", "modal"}:
        raise ValueError(f"Invalid batch backend: {backend!r}")
    products = report.get("products")
    if report.get("batch_id") != batch_id or not isinstance(products, list) or not products:
        raise ValueError("Invalid batch report or batch ID mismatch.")
    job_ids = []
    for index, item in enumerate(products):
        if not isinstance(item, dict):
            raise ValueError(f"Batch report product entry at index {index} must be an object.")
        if "status" in item and item["status"] is not None and not isinstance(item["status"], str):
            raise ValueError(f"Batch report product entry at index {index} has invalid status.")
        item["product_id"] = safe_id(item.get("product_id"), f"product ID at index {index}")
        job_id = safe_id(item.get("job_id"), f"child job ID at index {index}")
        item["job_id"] = job_id
        job_ids.append(job_id)
    if len(job_ids) != len(set(job_ids)):
        raise ValueError(
            "Batch report contains duplicate child job IDs. "
            "Correct the report before resuming to avoid output collisions."
        )
    return report


def _read_child_report(child_path):
    try:
        data = json.loads(child_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read child job report {child_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Child job report {child_path} must be a JSON object.")
    return data


def _sync_child_counts(item, child_path):
    if not child_path.is_file():
        return
    try:
        child = _read_child_report(child_path)
    except ValueError:
        return
    for field in ("completed_prompts", "prompt_count"):
        value = child.get(field)
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            item[field] = value


def _all_child_outputs_valid(manager, product_id, job_id, child_report):
    if child_report.get("status") != "completed":
        return False
    if child_report.get("product_id") != product_id:
        return False
    prompts = child_report.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        return False
    expected_count = child_report.get("prompt_count")
    if isinstance(expected_count, int) and not isinstance(expected_count, bool):
        if len(prompts) < expected_count:
            return False
    job_dir = PRODUCTS_DIRECTORY / product_id / "output" / job_id
    if not job_dir.is_dir():
        return False
    for entry in prompts:
        if not isinstance(entry, dict) or entry.get("status") != "completed":
            return False
        prompt_id = safe_id(entry.get("prompt_id"), "prompt ID")
        found = manager.find_valid_aspect_outputs(job_dir / prompt_id, product_id, prompt_id)
        if not all(found.get(aspect) for aspect in OUTPUT_NODES):
            return False
    return True


def prepare_product(product_id):
    refs = load_reference_images(PRODUCTS_DIRECTORY, product_id)
    all_prompts = load_prompts(
        products_directory=PRODUCTS_DIRECTORY, product_id=product_id, enabled_only=True
    )
    prompts = all_prompts[:MAX_PROMPTS_PER_PRODUCT]
    return refs, all_prompts, prompts


def print_product_report(report):
    print(f"Product: {report['product_id']} | Job: {report['job_id']} | Status: {report['status']}")
    print(f"Prompts: {report.get('completed_prompts', 0)}/{report.get('prompt_count', 0)} completed")
    for prompt in report.get("prompts", []):
        print(f"  {prompt.get('prompt_id')}: {prompt.get('status')} (seed {prompt.get('seed')})")


def _new_batch_products(product_ids):
    """Assign a distinct, unused child job ID to every product in this batch."""
    products = []
    used_ids = set()
    for product_id in product_ids:
        while True:
            job_id = generate_job_id()
            if job_id in used_ids:
                continue
            log_report = PROJECT_ROOT / "logs" / "jobs" / job_id / "job_report.json"
            output_dir = PRODUCTS_DIRECTORY / product_id / "output" / job_id
            if log_report.exists() or output_dir.exists():
                continue
            used_ids.add(job_id)
            break
        products.append({
            "product_id": product_id,
            "job_id": job_id,
            "status": "pending",
            "started_at": None,
            "finished_at": None,
            "error": None,
        })
    return products


def new_batch(backend="local"):
    product_ids = discover_products(PRODUCTS_DIRECTORY)[:MAX_PRODUCTS]
    if not product_ids:
        raise RuntimeError(f"No product folders found in {PRODUCTS_DIRECTORY}")
    batch_stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    batch_id = f"BATCH_{batch_stamp}_{secrets.token_hex(4).upper()}"
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    return {
        "batch_id": batch_id,
        "backend": backend,
        "status": "pending",
        "created_at": now,
        "updated_at": now,
        "product_limit": MAX_PRODUCTS,
        "prompt_limit_per_product": MAX_PROMPTS_PER_PRODUCT,
        "products": _new_batch_products(product_ids),
    }


def update_batch_status(report):
    statuses = [p.get("status") for p in report["products"]]
    if all(s == "completed" for s in statuses):
        report["status"] = "completed"
    elif any(s in {"failed", "completed_with_errors"} for s in statuses):
        report["status"] = "completed_with_errors" if "completed" in statuses else "failed"
    elif "running" in statuses:
        report["status"] = "running"
    elif "interrupted" in statuses:
        report["status"] = "interrupted"
    else:
        report["status"] = "pending"
    report["updated_at"] = datetime.now().astimezone().isoformat(timespec="seconds")


def run_batch(args, manager):
    requested_backend = getattr(args, "backend", "local")
    if args.batch:
        report = new_batch(backend=requested_backend)
        atomic_save(batch_path(report["batch_id"]), report)
        print(f"Created batch: {report['batch_id']} (backend: {requested_backend})")
    else:
        report = load_batch(args.resume_batch)
        existing_backend = report.get("backend", "local")
        if existing_backend != requested_backend:
            raise ValueError(
                f"Batch {report['batch_id']} uses backend {existing_backend!r}, "
                f"not {requested_backend!r}."
            )
        print(f"Resuming batch: {report['batch_id']} (backend: {existing_backend})")

    for index, item in enumerate(report["products"], 1):
        skipped = False
        child_path = None
        product_id = str(item.get("product_id", "<unknown>"))
        try:
            product_id = safe_id(item.get("product_id"), "product ID")
            job_id = safe_id(item.get("job_id"), "job ID")
            child_path = PROJECT_ROOT / "logs" / "jobs" / job_id / "job_report.json"

            child = _read_child_report(child_path) if child_path.is_file() else None
            if child is not None and item.get("status") == "completed":
                if _all_child_outputs_valid(manager, product_id, job_id, child):
                    print(f"Skipping completed product: {product_id}")
                    skipped = True
                    continue

            item["status"] = "running"
            item["started_at"] = item.get("started_at") or datetime.now().astimezone().isoformat(timespec="seconds")
            item["error"] = None
            update_batch_status(report)
            atomic_save(batch_path(report["batch_id"]), report)

            print(f"\nPRODUCT {index}/{len(report['products'])}: {product_id}")
            refs, all_prompts, prompts = prepare_product(product_id)
            print(f"Reference images: {len(refs)}; enabled prompts: {len(all_prompts)}; selected: {len(prompts)}")
            if child is not None:
                if child.get("product_id") != product_id:
                    raise ValueError(f"Job {job_id} belongs to another product.")
                result = manager.run_product(
                    product_id=product_id, reference_images=refs, prompts=prompts,
                    enabled_only=True, resume_job_id=job_id,
                )
            else:
                result = manager.run_product(
                    product_id=product_id, reference_images=refs, prompts=prompts,
                    enabled_only=True, job_id=job_id,
                )
            print_product_report(result)
            item["status"] = result.get("status", "failed")
            item["completed_prompts"] = result.get("completed_prompts", 0)
            item["prompt_count"] = result.get("prompt_count", len(prompts))
            item["error"] = result.get("job_error")
            if item["status"] != "completed" and not item["error"]:
                item["error"] = "Product job did not complete successfully."
        except KeyboardInterrupt:
            if child_path is not None:
                _sync_child_counts(item, child_path)
            item["status"] = "interrupted"
            item["error"] = "Batch interrupted by user (KeyboardInterrupt)."
            print(f"\nInterrupted while processing {product_id}.")
            raise
        except Exception as exc:
            if child_path is not None:
                _sync_child_counts(item, child_path)
            item["status"] = "failed"
            item["error"] = f"{type(exc).__name__}: {exc}"
            print(f"Product error: {item['error']}")
        finally:
            if not skipped:
                item["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                update_batch_status(report)
                atomic_save(batch_path(report["batch_id"]), report)

    update_batch_status(report)
    report["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    atomic_save(batch_path(report["batch_id"]), report)
    print("\nBATCH SUMMARY")
    print(f"Batch ID: {report['batch_id']}")
    print(f"Status: {report['status']}")
    for item in report["products"]:
        print(f"  {item['product_id']}: {item['status']} ({item['job_id']})")
    print(f"Report: {batch_path(report['batch_id'])}")
    return 0 if report["status"] == "completed" else 1


def main():
    args = parse_args()
    if not WORKFLOW_PATH.is_file():
        raise FileNotFoundError(f"Workflow file not found: {WORKFLOW_PATH}")
    if args.resume and (not args.product or args.batch or args.resume_batch):
        raise ValueError("--resume requires --product and cannot be used with batch mode.")
    if args.resume_batch and args.product:
        raise ValueError("--resume-batch cannot be combined with --product.")
    if args.poll_interval <= 0 or args.timeout <= 0:
        raise ValueError("--poll-interval and --timeout must be greater than zero.")
    if args.backend == "modal" and args.server is not None:
        raise ValueError("--server cannot be used with --backend modal.")
    if args.backend == "local" and args.modal_gpu is not None:
        raise ValueError("--modal-gpu requires --backend modal.")

    if args.backend == "modal":
        modal_backend = ModalBackend(gpu=args.modal_gpu)
        manager = JobManager(
            project_root=PROJECT_ROOT, products_directory=PRODUCTS_DIRECTORY,
            workflow_path=WORKFLOW_PATH, comfyui_client=None,
            poll_interval=args.poll_interval, timeout=args.timeout,
            backend="modal", modal_backend=modal_backend,
        )
        if args.batch or args.resume_batch:
            return run_batch(args, manager)
        product_id = args.product or "product_001"
        refs, all_prompts, prompts = prepare_product(product_id)
        result = manager.run_product(
            product_id=product_id, reference_images=refs, prompts=prompts,
            enabled_only=True, resume_job_id=args.resume,
        )
        print_product_report(result)
        return 0 if result.get("status") == "completed" else 1

    server_url = args.server or DEFAULT_COMFYUI_SERVER

    if args.batch or args.resume_batch:
        with ComfyUIClient(server_url=server_url) as client:
            if not client.check_connection():
                raise ComfyUIError(f"ComfyUI server did not respond at {server_url}")
            manager = JobManager(
                project_root=PROJECT_ROOT, products_directory=PRODUCTS_DIRECTORY,
                workflow_path=WORKFLOW_PATH, comfyui_client=client,
                poll_interval=args.poll_interval, timeout=args.timeout,
            )
            return run_batch(args, manager)

    product_id = args.product or "product_001"
    refs, all_prompts, prompts = prepare_product(product_id)
    with ComfyUIClient(server_url=server_url) as client:
        if not client.check_connection():
            raise ComfyUIError(f"ComfyUI server did not respond at {server_url}")
        manager = JobManager(
            project_root=PROJECT_ROOT, products_directory=PRODUCTS_DIRECTORY,
            workflow_path=WORKFLOW_PATH, comfyui_client=client,
            poll_interval=args.poll_interval, timeout=args.timeout,
        )
        result = manager.run_product(
            product_id=product_id, reference_images=refs, prompts=prompts,
            enabled_only=True, resume_job_id=args.resume,
        )
    print_product_report(result)
    return 0 if result.get("status") == "completed" else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print(
            "\nStopped safely. Pending prompts submitted by this application "
            "were removed where possible. Active ComfyUI work was not globally interrupted."
        )
        sys.exit(130)
    except Exception as exc:
        print(f"\nFATAL ERROR: {type(exc).__name__}: {exc}")
        sys.exit(1)

# Architecture

## Overview

ComfyUI Workflow Orchestrator is a task-specific Python application that automates product-advertising image generation using a pinned FLUX.2 Klein 4B ComfyUI API workflow.

Product configuration, workflow injection, filesystem validation, backend transport, and job orchestration are separated into focused modules. The same orchestrator drives both **local ComfyUI** (`--backend local`, default) and **Modal serverless GPU** (`--backend modal`) execution without duplicating business or recovery logic.

## System Architecture

```mermaid
flowchart TD
    CLI["CLI / main.py"] --> PROD["modules/product.py"]
    CLI --> JM["modules/job_manager.py"]
    JM --> FU["modules/file_utils.py"]
    JM --> WF["modules/workflow.py"]

    JM -->|"backend = local"| LOCAL["modules/comfyui_api.py"]
    LOCAL -->|"HTTP /upload, /prompt, /queue, /history"| LCUI["Local ComfyUI Server"]

    JM -->|"backend = modal"| MB["modules/modal_backend.py"]
    MB -->|"Authenticated RPC: spawn() / FunctionCall.from_id()"| WORKER["modal_app/app.py<br/>ComfyUIWorker (A10 GPU)"]
    WORKER -->|"Loopback HTTP"| RCUI["Container ComfyUI<br/>(127.0.0.1:8188)"]
    VOL["Modal Volume v2<br/>(comfyui-flux2-klein-models)"] -.->|"Mounted /models"| RCUI

    LCUI --> DISK["Local Output PNGs"]
    WORKER -->|"Validated PNG bytes"| MB
    MB -->|"Atomic write"| DISK

    JM --> JREP["logs/jobs/JOB_ID/job_report.json"]
    CLI --> BREP["logs/batches/BATCH_ID/batch_report.json"]
```

## Module Responsibilities

### `main.py` — Application Entry Point
- Parses CLI arguments (`--product`, `--batch`, `--resume-batch`, `--resume`, `--backend`, `--server`, `--modal-gpu`, `--poll-interval`, `--timeout`).
- Validates backend-specific flags (`--server` only with `local`, `--modal-gpu` only with `modal`) and positive polling/timeout values upfront.
- Manages parent batch creation, strict batch report validation (`load_batch()`), backend mismatch checks, per-product error isolation (`run_batch()`), and disk-verified skipping of completed products.
- Enforces `MAX_PRODUCTS = 2` and `MAX_PROMPTS_PER_PRODUCT = 2`.

### `modules/product.py` — Product Configuration
- Discovers product directories safely (rejects path traversal and hidden folders).
- Validates the four mandatory reference image filenames (`front`, `three_quarter`, `back`, `side`).
- Loads and validates `prompts.json`, including filesystem-safe prompt IDs, duplicate detection, and `enabled` filtering.

### `modules/workflow.py` — Workflow Preparation
- Loads and deep-copies the API-format workflow JSON without mutating the source dict.
- Injects uploaded reference image names, prompt text, a shared 64-bit seed across all three KSampler nodes, and output folder/pattern settings.
- Removes unused `PixaromaSaveImage` sink nodes so ComfyUI skips already-completed aspect-ratio branches.
- Validates required nodes, sampler seeds, non-empty `enabled_aspects`, and `SaveImageState` JSON structure (`saveOnRun is True`).

### `modules/file_utils.py` — Shared Persistence & PNG Validation
- `atomic_write_json()`: writes JSON to a sibling `.tmp` file and atomically replaces the target path (shared by `main.py` and `modules/job_manager.py`).
- `is_valid_png_file()` / `is_valid_png_bytes()`: streaming stdlib validator verifying the 8-byte PNG signature, `IHDR` (first chunk, length 13) → `IDAT` → `IEND` (final chunk, length 0), per-chunk CRC-32 checksums, and absence of trailing garbage bytes. Reused by `job_manager.py`, `modal_backend.py`, and `modal_app/app.py`.

### `modules/comfyui_api.py` — Local ComfyUI HTTP Client
- Wraps `requests.Session` for `/system_stats`, `/upload/image`, `/prompt`, `/queue`, and `/history/{prompt_id}`.
- Validates JSON responses are objects before accessing fields.
- Cancels only specific pending prompts via `POST /queue {"delete": [prompt_id]}`. Deliberately avoids global `/interrupt` so unrelated ComfyUI work is never disrupted.

### `modules/modal_backend.py` — Modal Client Adapter
- Lazy-imports `modal` so local installs and CI remain Modal-free.
- Connects to the deployed `comfyui-flux2-klein-worker` / `ComfyUIWorker` (supporting optional `--modal-gpu` override via `with_options()`).
- Uses `spawn()` (returning `fc-...` immediately) rather than blocking `.remote()`.
- Distinguishes `"completed"`, `"running"`, and terminal `"failed"` states from transient transport errors (which raise `ModalBackendError` so callers never submit duplicate jobs).
- Atomically validates and saves returned PNG bytes to the standard local output directory.

### `modal_app/app.py` — Deployed Modal Worker
- Self-contained Modal App (`min_containers=0`, `max_containers=1`, `scaledown_window=120`, `timeout=900`, default GPU `A10`).
- Container image pinned to `Comfy-Org/ComfyUI` (`934c2c68a64adcc0e4b7dce23a1fb3f203704556`) and `pixaroma/ComfyUI-Pixaroma` (`f1de92aa856cd050afcae1d8f5693a0c6248134c`).
- Uses `PurePosixPath` for all Linux container paths so Windows hosts never inject backslashes into remote build commands.
- Mounts Modal Volume v2 (`comfyui-flux2-klein-models`) at `/models` and symlinks `diffusion_models`, `vae`, and `clip` into `/root/ComfyUI/models/`.
- Writes outputs under `/root/ComfyUI/output/jobs/<job_id>/<prompt_id>/<run_id>` so `PixaromaSaveImage` permits saving without enabling `allow_any`.
- Returns validated PNG bytes, `comfyui_prompt_id`, workflow snapshot, timings, `nvidia-smi` VRAM usage, and estimated GPU cost, then removes temporary run files in `finally:`.

### `modules/job_manager.py` — Job Orchestration & Recovery
- Coordinates single-product jobs across both `local` and `modal` backends.
- Treats valid CRC-checked PNG files on disk as authoritative before deciding whether to skip or regenerate a prompt.
- Validates backend ownership (`job_report.json["backend"]`, defaulting to `"local"` for older reports) on resume.
- Computes `completed_prompts` / `failed_prompts` strictly against currently selected prompt IDs.
- Persists prompt seeds before submission and persists execution IDs immediately after submission (`comfyui_prompt_id` for local, `modal_call_id` for Modal).

## Recovery & Interruption Flow

```mermaid
flowchart TD
    A["Check valid CRC-checked PNGs on disk"] --> B{"All 3 aspects valid?"}
    B -->|Yes| C["Skip prompt"]
    B -->|No| D{"Recorded execution ID?<br/>(comfyui_prompt_id / modal_call_id)"}
    D -->|Yes| E["Inspect remote/queue state"]
    E -->|"Completed"| F["Retrieve/validate outputs"]
    E -->|"Queued / Running"| G["Wait instead of submitting duplicate"]
    E -->|"Transient API error"| H["Fail safely (refuse duplicate submit)"]
    E -->|"Expired / Gone"| I["Regenerate missing aspects with persisted seed"]
    D -->|No| I
    I --> J["Save seed -> submit -> persist ID -> wait -> validate PNGs"]
```

- **Local `Ctrl+C`:** Marks job `"interrupted"`, inspects the active prompt (even during resume waits), removes it only if pending in `/queue`, and leaves running work untouched.
- **Modal `Ctrl+C`:** Marks job `"interrupted"` and preserves `modal_call_id` (`status: "interrupted_waiting_for_modal"`). Running `--resume JOB_ID --backend modal` reconnects via `FunctionCall.from_id()` to retrieve finished PNGs without paying twice.

## Output & Report Organization

```text
products/<product_id>/output/<JOB_ID>/<prompt_id>/
    <product_id>_<prompt_id>_1x1.png
    <product_id>_<prompt_id>_4x5.png
    <product_id>_<prompt_id>_9x16.png

logs/jobs/<JOB_ID>/
    job_report.json
    <prompt_id>_workflow.json

logs/batches/<BATCH_ID>/
    batch_report.json
```

See sanitized example reports in `examples/sample-reports/`.

## Current Scope

- Deliberately task-specific to the four-view product-advertising workflow (no generic workflow plugin framework).
- Batch limits remain `MAX_PRODUCTS = 2` and `MAX_PROMPTS_PER_PRODUCT = 2`.
- Automated tests (`tests/`, `81` tests) run on GitHub Actions across Python `3.10`, `3.11`, and `3.12` using mocked HTTP and Modal interfaces.

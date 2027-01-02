# ComfyUI Workflow Orchestrator

[![Tests](https://github.com/anujkk/comfyui-workflow-orchestrator/actions/workflows/tests.yml/badge.svg)](https://github.com/anujkk/comfyui-workflow-orchestrator/actions/workflows/tests.yml)

A Python application for automating product-advertising image generation with ComfyUI, supporting **local** and **Modal serverless GPU** execution, multi-product batches, persistent job tracking, and interruption recovery.

## Features

- Load four product reference images (`front`, `three_quarter`, `back`, `side`) and inject prompts into the FLUX.2 Klein 4B ComfyUI API workflow.
- Run locally (`--backend local`, default) or on Modal serverless GPUs (`--backend modal`) without duplicating product, workflow, batch, or recovery logic.
- Generate outputs across three aspect ratios: `1:1`, `4:5`, and `9:16`.
- Track jobs and parent batches with unique IDs, atomic JSON reports, and persisted seeds.
- Validate generated PNG files structurally (signature, `IHDR` → `IDAT` → `IEND` chunks, CRC-32 checksums, and no trailing garbage).
- Resume interrupted product jobs and batches, regenerating only missing aspect-ratio outputs.
- Reconnect to in-flight Modal calls via `modal_call_id` (`FunctionCall.from_id()`) and reuse active local ComfyUI prompts to prevent duplicate work.
- Handle `Ctrl+C` safely: local mode deletes only application-owned pending queue entries (never calls global `/interrupt`); Modal mode preserves `modal_call_id` so the next resume retrieves finished outputs.
- Automated `pytest` suite (`81` tests) with GitHub Actions CI across Python `3.10`, `3.11`, and `3.12`.

## Requirements

- **Python:** 3.10 or later.
- **Core dependency:** `requests>=2.31.0,<3.0` (`requirements.txt`).
- **Optional Modal dependency:** `modal>=1.0,<2.0` (`requirements-modal.txt`, lazy-imported so local installs and CI do not require it).
- **Development / testing:** `pytest>=8.0,<9.0` (`requirements-dev.txt`).
- **Workflow pins (used by `modal_app/app.py` and verified against local ComfyUI):**
  - `Comfy-Org/ComfyUI` @ `934c2c68a64adcc0e4b7dce23a1fb3f203704556`
  - `pixaroma/ComfyUI-Pixaroma` @ `f1de92aa856cd050afcae1d8f5693a0c6248134c`
  - Models:
    - `diffusion_models/flux-2-klein-4b-fp8.safetensors` (`black-forest-labs/FLUX.2-klein-4b-fp8`)
    - `vae/flux2-vae.safetensors` (`Comfy-Org/Flux-2-Dev`, `split_files/vae/flux2-vae.safetensors`)
    - `clip/Qwen3_4b_fp8.safetensors` (Modal downloads `Comfy-Org/Z-Image-Turbo`, `split_files/text_encoders/qwen_3_4b_fp8_mixed.safetensors`)

## Installation

```bash
git clone https://github.com/anujkk/comfyui-workflow-orchestrator.git
cd comfyui-workflow-orchestrator
python -m pip install -r requirements.txt
```

Optional installs:

```bash
# For Modal remote execution
python -m pip install -r requirements-modal.txt

# For running automated tests
python -m pip install -r requirements-dev.txt
```

## Configuration

### Product Configuration

Each product lives under `products/<product_id>/` with four required reference images in `images/` and a `prompts.json` file. Start from [examples/product-template/prompts.json](examples/product-template/prompts.json):

```text
products/
└── product_001/
    ├── images/
    │   ├── product_001_front.png
    │   ├── product_001_three_quarter.png
    │   ├── product_001_back.png
    │   └── product_001_side.png
    └── prompts.json
```

### Local ComfyUI

Start ComfyUI with API access enabled (default: `http://127.0.0.1:8188`). A different address can be passed with `--server` (local backend only).

### Modal Remote Execution

1. Authenticate Modal once:

   ```bash
   python -m modal setup
   ```

2. Populate the persistent Modal Volume v2 (`comfyui-flux2-klein-models`, CPU-only download):

   ```bash
   python -m modal run modal_app/app.py --action download-models
   python -m modal run modal_app/app.py --action check-models
   ```

3. Deploy the on-demand worker (`min_containers=0`, `max_containers=1`, `scaledown_window=120`, `timeout=900`, default GPU `A10`):

   ```bash
   python -m modal deploy modal_app/app.py
   ```

   Because `min_containers=0`, the deployed app incurs no GPU compute cost when idle. Model storage uses a persistent Modal Volume (~`9.35 GiB`).

## Usage

### Local Execution (Default)

```bash
# Single product (default: product_001)
python main.py
python main.py --product product_001

# New batch (up to 2 products × 2 enabled prompts × 3 aspect ratios = 12 images)
python main.py --batch

# Resume interrupted product job or batch
python main.py --product product_001 --resume JOB_ID
python main.py --resume-batch BATCH_ID
```

### Modal Execution

```bash
# Single product on Modal
python main.py --backend modal --product product_001

# Full batch (reuses one warm GPU container across prompts and products)
python main.py --backend modal --batch

# Resume interrupted Modal job or batch (reconnects via modal_call_id)
python main.py --backend modal --product product_001 --resume JOB_ID
python main.py --backend modal --resume-batch BATCH_ID

# Override GPU type
python main.py --backend modal --batch --modal-gpu A10
```

### Execution Options

| Argument | Description | Default |
|---|---|---|
| `--backend` | Execution backend (`local` or `modal`) | `local` |
| `--server` | ComfyUI server address (`local` backend only) | `http://127.0.0.1:8188` |
| `--modal-gpu` | GPU override (`modal` backend only) | `A10` |
| `--poll-interval` | Queue/call polling interval in seconds | `2` |
| `--timeout` | Execution timeout in seconds | `3600` |
| `--resume JOB_ID` | Resume one product job (requires `--product`) | — |
| `--resume-batch BATCH_ID` | Resume an existing parent batch | — |

Current deliberate batch caps: `MAX_PRODUCTS = 2`, `MAX_PROMPTS_PER_PRODUCT = 2`.

## Verified Modal Benchmark (`NVIDIA A10`, 24 GB)

Measured on a live end-to-end batch (`2 products × 2 prompts × 3 aspect ratios = 12 images`) against the deployed `comfyui-flux2-klein-worker`:

| Product | Prompt | Cold Start | Generation (3 aspects) | Wall Time | Peak VRAM | Est. GPU Cost |
|---|---|---:|---:|---:|---:|---:|
| `product_001` | `prompt_001` | `9.27s` | `57.31s` | `81.00s` | `9,843 / 23,028 MB` | `$0.018323` |
| `product_001` | `prompt_002` | `0.0s` (warm) | `52.08s` | `59.47s` | `9,843 / 23,028 MB` | `$0.014336` |
| `product_002` | `prompt_003` | `0.0s` (warm) | `52.30s` | `58.45s` | `9,843 / 23,028 MB` | `$0.014394` |
| `product_002` | `prompt_004` | `0.0s` (warm) | `53.08s` | `61.92s` | `9,843 / 23,028 MB` | `$0.014611` |
| **Total** | **4 prompts (12 images)** | **`9.27s` (1×)** | **`214.77s`** | **`4m22s`** | **`9,843 MB`** | **`$0.061664`** (**`$0.00514`/image**) |

*Costs reflect active `A10` runtime (`$0.000275/s`). Add up to `$0.033` for the `120s` scale-to-zero idle tail and persistent Volume storage (~`9.35 GiB`).*

## Testing

The automated test suite uses temporary directories and mocked ComfyUI/Modal calls (no live server, GPU, or `modal` package required):

```bash
python -m compileall -q main.py modules modal_app tests
python -m pytest -v
```

GitHub Actions (`.github/workflows/tests.yml`) runs these checks on every push and pull request to `main` across Python `3.10`, `3.11`, and `3.12`.

## Project Structure

```text
comfyui-workflow-orchestrator/
├── .github/workflows/tests.yml
├── main.py
├── ARCHITECTURE.md
├── LICENSE
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-modal.txt
├── .gitattributes
├── .gitignore
├── examples/
│   ├── product-template/prompts.json
│   └── sample-reports/
│       ├── sample_batch_report.json
│       └── sample_job_report.json
├── modal_app/
│   ├── __init__.py
│   └── app.py
├── modules/
│   ├── __init__.py
│   ├── comfyui_api.py
│   ├── file_utils.py
│   ├── job_manager.py
│   ├── modal_backend.py
│   ├── product.py
│   └── workflow.py
├── products/
│   ├── product_001/prompts.json
│   └── product_002/prompts.json
├── tests/
│   ├── test_batch.py
│   ├── test_comfyui_api.py
│   ├── test_file_utils.py
│   ├── test_job_manager.py
│   ├── test_modal_backend.py
│   ├── test_product.py
│   └── test_workflow.py
└── workflows/
    ├── Flux2-Klein-4B-Generate-API.json
    └── Flux2-Klein-4B-Generate.json
```

Product reference images, generated outputs, runtime logs, and archived local notes are excluded from version control. Sanitized example reports are available in `examples/sample-reports/`.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.

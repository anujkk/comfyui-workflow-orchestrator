# ComfyUI Workflow Orchestrator

A Python-based application for automating and orchestrating ComfyUI workflows, with support for multi-product batch execution, job tracking, and interruption recovery.

## Features

- Load product reference images and inject prompts into ComfyUI workflows.
- Execute multiple products and prompts through batch processing.
- Generate outputs across multiple aspect ratios (1:1, 4:5, and 9:16).
- Manage jobs with unique IDs and persistent reports.
- Support reproducible generation through seed management.
- Validate generated PNG outputs.
- Resume interrupted product jobs and batches.
- Skip outputs that already exist, avoiding unnecessary regeneration.
- Handle Ctrl+C safely without globally interrupting ComfyUI.
- Cancel specific pending prompts while protecting unrelated queued work.

## Requirements

- Python 3.10 or later.
- ComfyUI running with API access enabled.
- Required custom nodes used by the supplied workflow.
- Python dependency: `requests`.

## Installation

Clone the repository:

```bash
git clone https://github.com/anujkk/comfyui-workflow-orchestrator.git
cd comfyui-workflow-orchestrator
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Configuration

### ComfyUI

Start ComfyUI with API access enabled.

The default server address is:

```text
http://127.0.0.1:8188
```

A different server address can be supplied using the `--server` argument.

### Workflows

The application uses the API-format workflow:

```text
workflows/Flux2-Klein-4B-Generate-API.json
```

The workflow must be compatible with your ComfyUI installation and have its required custom nodes installed.

### Product Configuration

Each product has its own directory under `products/`.

Add four reference images under the appropriate product's `images/` directory:

- Front
- Three-quarter
- Back
- Side

Configure generation prompts in the product's `prompts.json` file.

### Example Configuration

A generic product configuration template is available in:

```text
examples/product-template/prompts.json
```

Use it as a starting point when configuring a new product.

1. Create a new product directory under `products/`.
2. Add an `images/` directory containing the four required reference images.
3. Copy the example `prompts.json` into the product directory.
4. Edit the prompt names, descriptions and enabled states to suit your product.

The example demonstrates the supported prompt configuration structure. It does not include product reference images.

## Usage

### Process a product

Process the default product (`product_001`):

```bash
python main.py
```

Process a specific product:

```bash
python main.py --product product_001
```

### Batch processing

Create a batch of up to two products:

```bash
python main.py --batch
```

### Resume interrupted jobs

Resume an existing product job:

```bash
python main.py --product product_001 --resume JOB_ID
```

Resume an existing batch:

```bash
python main.py --resume-batch BATCH_ID
```

### Execution options

| Argument | Description | Default |
|---|---|---|
| `--server` | ComfyUI server address | `http://127.0.0.1:8188` |
| `--poll-interval` | Queue polling interval in seconds | `2` |
| `--timeout` | Execution timeout in seconds | `3600` |

Example using a custom server address:

```bash
python main.py --product product_001 --server http://192.168.1.100:8188
```

Example with custom polling and timeout settings:

```bash
python main.py --batch --poll-interval 5 --timeout 7200
```

For a complete list of available arguments:

```bash
python main.py --help
```

## Project Structure

```text
comfyui-workflow-orchestrator/
├── main.py
├── modules/
│   ├── __init__.py
│   ├── comfyui_api.py
│   ├── job_manager.py
│   ├── product.py
│   └── workflow.py
├── products/
│   ├── product_001/
│   │   └── prompts.json
│   └── product_002/
│       └── prompts.json
├── workflows/
│   ├── Flux2-Klein-4B-Generate-API.json
│   └── Flux2-Klein-4B-Generate.json
├── logs/
├── .gitattributes
├── .gitignore
├── README.md
└── requirements.txt
```

Product reference images and generated outputs are excluded from version control.

## License

This project is licensed under the Apache License 2.0. See [LICENSE](LICENSE) for details.
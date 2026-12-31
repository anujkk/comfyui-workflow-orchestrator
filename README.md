# ComfyUI Workflow Orchestrator

A Python-based application for automating and orchestrating ComfyUI workflows, with support for multi-product batch execution, job tracking, and interruption recovery.

## Features

- Load product reference images and inject prompts into ComfyUI workflows.
- Execute multiple products and prompts through batch processing.
- Generate outputs across multiple aspect ratios.
- Manage jobs with unique IDs and persistent reports.
- Support reproducible generation through seed management.
- Validate generated PNG outputs.
- Resume interrupted jobs and batches.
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

Install the Python dependency:

```bash
python -m pip install requests
```

## Configuration

1. Start your ComfyUI server.
2. Configure the workflow files in the `workflows/` directory.
3. Add four product reference images under the appropriate `products/` directory.
4. Configure prompts in each product's `prompts.json` file.

The application expects four reference views per product:

- Front
- Three-quarter
- Back
- Side

## Usage

Run a batch:

```bash
python main.py --batch
```

Run a specific product:

```bash
python main.py --product product_001
```

Resume an interrupted product job:

```bash
python main.py --product product_001 --resume JOB_ID
```

Resume an interrupted batch:

```bash
python main.py --resume-batch BATCH_ID
```

## Project Structure

```text
comfyui-workflow-orchestrator/
├── main.py
├── modules/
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
├── README.md
└── .gitignore
```

## License

License not yet specified.
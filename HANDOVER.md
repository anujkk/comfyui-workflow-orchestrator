# Engineering Handover — ComfyUI Workflow Orchestrator

**Repository:** https://github.com/anujkk/comfyui-workflow-orchestrator  
**Owner:** Anuj Kumar  
**Current Windows project directory:** `D:\Job-Prep\Projects\Project-001\comfyui-workflow-orchestrator`

**Purpose:** Transfer project context, architecture, implementation details, development decisions, constraints, and outstanding work to another AI coding agent or engineer without relying on previous conversations.

---

# 1. Instructions for the receiving coding agent

This is an existing Python project, not a greenfield development task. The repository source code is the authority for current implementation details. Treat this document as context and verify it against the actual files.

## 1.1 Mandatory working rules

1. Inspect the actual repository before relying on this document.
2. Do not rewrite working modules merely to introduce a different architecture or coding style.
3. Preserve existing functionality unless a change is explicitly approved.
4. Prefer small, targeted, independently verifiable changes.
5. Do not remove existing features, configuration fields, report fields, or recovery mechanisms without understanding their dependencies.
6. Do not modify ComfyUI workflow JSON files unless necessary and the workflow structure is understood.
7. Do not run image-generation jobs or connect to a live ComfyUI instance unless explicitly requested.
8. Do not use real product reference images or generated outputs for automated tests.
9. Never overwrite, delete, or modify user data, product images, generated outputs, or runtime reports during testing.
10. Do not run destructive Git commands, including `git reset --hard`, without explicit approval.
11. Do not commit, push, publish releases, or change Git history without explicit approval.
12. Do not add dependencies without explaining why they are needed.
13. Do not claim tests passed unless they were actually executed and their results verified.
14. Before editing, explain the issue, proposed change, affected files, and tests.

## 1.2 Required approach

1. Inspect repository structure and Git status.
2. Read README.md and ARCHITECTURE.md.
3. Inspect all Python modules and workflow files.
4. Understand existing execution and recovery behaviour.
5. Identify issues and explain their impact.
6. Propose a minimal implementation plan.
7. Wait for approval before modifying files.
8. Implement changes incrementally.
9. Run relevant tests and report exact results.
10. Summarize modified files, behavioural changes, and remaining risks.

The project owner prefers incremental development, clear explanations, and explicit approval before significant changes.

---

# 2. Project overview

## 2.1 What the project does

ComfyUI Workflow Orchestrator is a Python application that automates product advertising image generation using a local ComfyUI server.

It accepts:
- Four reference photographs of a product.
- A collection of advertising prompts.
- A predefined ComfyUI API workflow.

It dynamically injects the reference images and prompt into the workflow, submits the workflow to ComfyUI, monitors execution, and organizes the generated images.

The current workflow generates three aspect ratios:

| Aspect ratio | Intended use |
|---|---|
| 1:1 | Square social posts and product listings |
| 4:5 | Instagram portrait advertising |
| 9:16 | Stories and vertical advertising |

The current generation workflow uses FLUX.2 Klein 4B and Pixaroma custom save nodes.

## 2.2 Main objectives

- Automate repetitive product advertising image generation.
- Support multiple products and prompts.
- Execute ComfyUI workflows through its HTTP API.
- Generate multiple aspect ratios from one prompt.
- Maintain reproducible generation through seed persistence.
- Avoid duplicate generation when resuming interrupted jobs.
- Preserve completed outputs and regenerate only missing outputs.
- Track execution through structured JSON reports.
- Recover from application interruptions.
- Keep orchestration logic independent from the ComfyUI workflow implementation.

## 2.3 Current development scope

The application currently has deliberate safety limits:

```python
MAX_PRODUCTS = 2
MAX_PROMPTS_PER_PRODUCT = 2
```

Each selected prompt produces up to three aspect-ratio outputs.

Maximum expected outputs in batch mode:

```text
2 products × 2 prompts × 3 aspect ratios = 12 images
```

These are development-phase limits, not necessarily permanent product requirements. Do not remove or increase them without discussing the implications.

---

# 3. Technology stack

| Component | Technology |
|---|---|
| Main language | Python |
| Minimum Python version | Python 3.10 |
| Workflow engine | ComfyUI |
| Workflow interface | ComfyUI HTTP API |
| Image generation model | FLUX.2 Klein 4B |
| Output saving | Pixaroma custom save nodes |
| HTTP client | Requests |
| Configuration | JSON |
| Job persistence | JSON reports |
| Version control | Git |
| Hosting | GitHub |
| Development environment | Windows / PowerShell |

The only currently identified third-party Python runtime dependency is:

```text
requests>=2.31.0,<3.0
```

Other imports are Python standard-library modules or project modules.

The ComfyUI installation, model weights, and custom nodes are external runtime requirements. They are not installed by `requirements.txt`.

---

# 4. Repository structure

The repository is organized approximately as follows:

```text
comfyui-workflow-orchestrator/
│
├── main.py
├── README.md
├── ARCHITECTURE.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── .gitattributes
│
├── modules/
│   ├── __init__.py
│   ├── comfyui_api.py
│   ├── job_manager.py
│   ├── product.py
│   └── workflow.py
│
├── workflows/
│   ├── Flux2-Klein-4B-Generate-API.json
│   └── Flux2-Klein-4B-Generate.json
│
├── products/
│   ├── product_001/
│   │   ├── prompts.json
│   │   └── images/
│   │
│   └── product_002/
│       ├── prompts.json
│       └── images/
│
└── examples/
    └── product-template/
        └── prompts.json
```

Runtime directories are created by the application and excluded from version control.

Important ignored data includes product reference images, generated product outputs, job logs and reports, temporary files, Python cache files, local environment files, and IDE settings.

Do not assume runtime folders or product images are available in a fresh clone.

---

# 5. Architecture and module responsibilities

The application uses a modular structure with five primary Python files.

## 5.1 main.py — Application entry point

Responsibilities:

- Parse command-line arguments.
- Discover product directories.
- Load product reference images and prompts.
- Enforce product and prompt limits.
- Initialize the ComfyUI API client.
- Check ComfyUI connectivity.
- Initialize the JobManager.
- Execute individual product jobs.
- Create and resume parent batches.
- Maintain parent batch reports.
- Display execution summaries.

Important constants:

```python
PROJECT_ROOT = Path(__file__).resolve().parent
PRODUCTS_DIRECTORY = PROJECT_ROOT / "products"
WORKFLOW_PATH = PROJECT_ROOT / "workflows" / "Flux2-Klein-4B-Generate-API.json"
DEFAULT_COMFYUI_SERVER = "http://127.0.0.1:8188"

MAX_PRODUCTS = 2
MAX_PROMPTS_PER_PRODUCT = 2

BATCHES_DIRECTORY = PROJECT_ROOT / "logs" / "batches"
```

Important functions include:

- `parse_args()`
- `safe_id()`
- `batch_path()`
- `atomic_save()`
- `load_batch()`
- `prepare_product()`
- `print_product_report()`
- `_new_batch_products()`
- `new_batch()`
- `update_batch_status()`
- `run_batch()`
- `main()`

Review the actual source for complete function signatures and current behaviour.

## 5.2 modules/product.py — Product configuration and validation

This module handles product-related filesystem operations.

Responsibilities:

- Discover available product directories.
- Resolve product directories safely.
- Validate required reference images.
- Load and validate `prompts.json`.
- Filter enabled prompts when requested.

Expected product structure:

```text
products/
└── product_001/
    ├── prompts.json
    ├── images/
    │   ├── product_001_front.png
    │   ├── product_001_three_quarter.png
    │   ├── product_001_back.png
    │   └── product_001_side.png
    └── output/
```

The four reference image views are mandatory.

Important functions:
- `discover_products()`
- `get_product_directory()`
- `load_reference_images()`
- `load_prompts()`

This module does not upload images or communicate with ComfyUI.

### Prompt configuration

Example:

```json
{
  "prompts": [
    {
      "id": "prompt_001",
      "name": "Minimalist Studio",
      "enabled": true,
      "prompt": "Create a premium photorealistic commercial product photograph..."
    },
    {
      "id": "prompt_002",
      "name": "Lifestyle Setting",
      "enabled": false,
      "prompt": "Create a premium photorealistic lifestyle advertising photograph..."
    }
  ]
}
```

Configuration fields:

- `id`: Required, unique, non-empty prompt identifier.
- `prompt`: Required, non-empty generation prompt.
- `enabled`: Optional boolean, defaults to true.
- `name`: Optional descriptive name.

Only enabled prompts are selected by the normal application execution path. The main application further limits selected prompts to two.

## 5.3 modules/workflow.py — Workflow loading and injection

This module prepares a ComfyUI API workflow for a specific generation request.

Responsibilities:

- Load the API workflow JSON.
- Validate required nodes and inputs.
- Inject four uploaded reference image names.
- Inject the advertising prompt.
- Inject a common random or supplied seed into KSampler nodes.
- Configure output directories and filenames.
- Enable or disable aspect-ratio output branches.
- Validate the resulting workflow.
- Save workflow snapshots.

Important node mappings:

```python
REFERENCE_IMAGE_NODES = {
    "front": "76",
    "back": "128",
    "three_quarter": "129",
    "side": "130",
}

PROMPT_NODE_ID = "75:74"

SAMPLER_NODE_IDS = (
    "75:83",
    "75:141",
    "75:145",
)

OUTPUT_NODES = {
    "1x1": ("187", "1x1"),
    "4x5": ("190", "4x5"),
    "9x16": ("191", "9x16"),
}
```

These IDs are specific to the current workflow. Do not change them without inspecting the corresponding ComfyUI API workflow.

### Seed handling

The workflow injection code supports a 64-bit integer seed.

When no seed is supplied, it generates one using Python's `secrets` module. The same seed is injected into all three KSampler nodes.

The JobManager persists the seed so a resumed prompt can reuse its original seed.

### Partial aspect regeneration

The workflow injection code accepts an `enabled_aspects` set.

When an aspect has already been generated successfully, its output node can be excluded from the submitted workflow. This prevents completed aspects from being saved again while missing aspects are regenerated.

Preserve the actual workflow graph and validation logic when changing this behaviour.

## 5.4 modules/comfyui_api.py — ComfyUI API client

This module encapsulates communication with ComfyUI.

Responsibilities include:

- Managing an HTTP session.
- Checking server connectivity.
- Uploading reference images.
- Submitting API workflows.
- Retrieving queue information.
- Retrieving prompt history.
- Monitoring prompt execution.
- Handling timeout and failure states.
- Cancelling a specific queued prompt where possible.

Default ComfyUI endpoint:

```text
http://127.0.0.1:8188
```

Important API endpoints:

| Endpoint | Purpose |
|---|---|
| `/system_stats` | Check server connectivity |
| `/upload/image` | Upload product reference images |
| `/prompt` | Submit a workflow |
| `/queue` | Inspect and remove queued prompts |
| `/history/{prompt_id}` | Retrieve execution history |

The client tracks prompt IDs submitted by its own instance.

### Important cancellation design

The client does not use the global `/interrupt` endpoint to cancel an individual job.

Instead:

- If a prompt is pending, it can request deletion of that specific prompt.
- If a prompt is already running, it does not attempt to terminate unrelated ComfyUI work.
- It checks queue state before and after cancellation attempts.

This is an intentional safety decision. Do not replace it with global interruption logic.

## 5.5 modules/job_manager.py — Job orchestration and recovery

This module contains the core generation lifecycle.

Responsibilities:

- Generate unique job IDs.
- Create product-specific output directories.
- Upload reference images.
- Load the base workflow.
- Inject prompt and image data.
- Submit workflows to ComfyUI.
- Monitor execution.
- Validate output files.
- Maintain job reports.
- Resume incomplete jobs.
- Handle Ctrl+C interruptions.
- Preserve existing successful outputs.

Important functions and methods include:

- `generate_job_id()`
- `JobManager.__init__()`
- `create_job_directory()`
- `_is_valid_png()`
- `find_valid_aspect_outputs()`
- `save_job_report()`
- `_read_job_report()`
- `run_prompt()`
- `run_product()`

Review the current source for the exact method list and implementation.

---

# 6. Execution flows

## 6.1 Single-product execution

Conceptually:

```text
User runs application
        |
        v
Parse CLI arguments
        |
        v
Validate workflow file
        |
        v
Load product configuration
        |
        v
Validate four reference images
        |
        v
Load enabled prompts
        |
        v
Apply prompt limit
        |
        v
Connect to ComfyUI
        |
        v
Initialize JobManager
        |
        v
Create job directory and report
        |
        v
Upload reference images
        |
        v
Load base API workflow
        |
        v
For each selected prompt:
        |
        v
Check existing outputs
        |
        +---- All outputs valid?
        |          |
        |          +---- Yes: Skip prompt
        |          |
        |          +---- No: Determine missing aspects
        |
        v
Inject prompt, references, seed and output settings
        |
        v
Save workflow snapshot
        |
        v
Submit workflow to ComfyUI
        |
        v
Persist ComfyUI prompt ID
        |
        v
Monitor execution
        |
        v
Validate generated outputs
        |
        v
Update job report
        |
        v
Print summary
```

## 6.2 Batch execution

Batch mode discovers product directories and selects up to two products.

A parent batch report is created before product execution. Each product receives a distinct child job ID. Products are processed serially.

```text
Create parent batch
        |
        v
Save batch report
        |
        v
Product 1
        |
        v
Create/resume child job
        |
        v
Generate images
        |
        v
Update parent batch report
        |
        v
Product 2
        |
        v
Create/resume child job
        |
        v
Generate images
        |
        v
Update parent batch report
        |
        v
Finalize parent batch status
```

The parent batch report and child job reports are separate:

- The parent report tracks product-level progress.
- The child report tracks prompt-level and generation-level progress.

## 6.3 Batch resume

The application supports resuming a parent batch using its batch ID.

Intended recovery behaviour:

- Load the existing parent batch report.
- Identify each product's child job ID.
- Skip a product when the parent and child reports both indicate completion.
- Resume an existing child job where possible.
- Create the child job using its assigned ID if its report does not yet exist.
- Update parent status after product execution.

A child job is responsible for recovering individual prompts and their aspect-ratio outputs.

Do not introduce duplicate child jobs when resuming an existing batch.

---

# 7. Persistence and output structure

## 7.1 Job IDs

Job IDs are generated using a timestamp and random suffix. They are intended to be unique across runs.

Batch IDs also use timestamp and random suffix components.

Do not assume timestamps alone provide uniqueness.

## 7.2 Output directory

Intended structure:

```text
products/
└── product_001/
    └── output/
        └── JOB_<job-id>/
            ├── prompt_001/
            │   ├── product_001_prompt_001_1x1.png
            │   ├── product_001_prompt_001_4x5.png
            │   └── product_001_prompt_001_9x16.png
            │
            └── prompt_002/
                ├── product_001_prompt_002_1x1.png
                ├── product_001_prompt_002_4x5.png
                └── product_001_prompt_002_9x16.png
```

Pixaroma may append numeric collision suffixes to filenames. The output validator accounts for numeric collision suffixes.

## 7.3 Job reports

Job reports are stored under:

```text
logs/jobs/<job-id>/job_report.json
```

They track information such as:

- Job ID and product ID.
- Start and finish information.
- Output directory.
- Selected prompt count.
- Prompt execution results.
- Prompt seeds.
- ComfyUI prompt IDs.
- Aspect-ratio output status.
- Errors and recovery information.

The precise report schema must be taken from the current implementation.

Job reports are written through temporary files followed by replacement, reducing the risk of partially written JSON reports.

## 7.4 Batch reports

Batch reports are stored under:

```text
logs/batches/<batch-id>/batch_report.json
```

They track:

- Parent batch ID.
- Batch status.
- Creation and update timestamps.
- Product and prompt limits.
- Child product entries.
- Child job IDs.
- Product-level status.
- Errors and timestamps.

The batch report is also written using a temporary-file replacement approach.

---

# 8. Recovery and interruption design

Recovery is one of the project's most important features. Do not simplify or remove these behaviours without careful consideration.

## 8.1 Disk is authoritative for generated outputs

The JobManager checks output files on disk.

A report's `completed` flag alone is not sufficient to establish that outputs exist. This protects against situations where a report says a prompt completed but an output file was deleted or lost.

## 8.2 PNG validation

The current validator checks:

- File existence.
- Minimum size of 32 bytes.
- PNG signature.

The PNG signature is:

```python
b"\x89PNG\r\n\x1a\n"
```

This is a lightweight validation mechanism. It does not decode the PNG or prove that the complete image data is intact.

## 8.3 Partial output recovery

If only some aspect-ratio images exist:

- Existing valid outputs are retained.
- Missing aspect ratios are identified.
- The workflow is submitted with only the missing save outputs enabled.
- Existing outputs are not intentionally overwritten.

## 8.4 Seed recovery

The original prompt seed is persisted. When resuming, the existing seed should be reused rather than generating a new one. This is important for reproducibility and recovery.

## 8.5 ComfyUI prompt recovery

If the job report contains a ComfyUI prompt ID, the JobManager checks whether that prompt is still queued or running.

It waits for the existing prompt rather than submitting a duplicate generation request.

If the previous prompt is no longer available and valid outputs are incomplete, recovery logic determines whether a new submission is required.

## 8.6 Ctrl+C handling

The application handles keyboard interruption.

Expected behaviour:

- Record interruption in the job report.
- Check whether the submitted prompt is pending or running.
- Attempt to remove only the relevant pending prompt.
- Do not globally interrupt ComfyUI.
- Leave already running work alone.
- Preserve any output files that have already been generated.
- Save the final job report.

The parent batch also records interruption information.

---

# 9. Command-line interface

Current CLI help:

```text
usage: main.py [-h]
               [--product PRODUCT | --batch | --resume-batch BATCH_ID]
               [--server SERVER]
               [--poll-interval POLL_INTERVAL]
               [--timeout TIMEOUT]
               [--resume JOB_ID]

Generate product advertising images using ComfyUI.
```

## 9.1 Normal single-product execution

```powershell
python main.py
```

Uses `product_001` by default.

Explicit product:

```powershell
python main.py --product product_001
```

## 9.2 Batch execution

```powershell
python main.py --batch
```

Creates a new parent batch and processes up to two products.

## 9.3 Resume one product job

```powershell
python main.py --product product_001 --resume JOB_ID
```

Replace `JOB_ID` with the actual existing job ID.

## 9.4 Resume a parent batch

```powershell
python main.py --resume-batch BATCH_ID
```

Replace `BATCH_ID` with the actual batch ID.

## 9.5 Custom ComfyUI server

```powershell
python main.py --server http://127.0.0.1:8188
```

## 9.6 Custom polling and timeout

```powershell
python main.py --poll-interval 2 --timeout 3600
```

Current defaults:

| Setting | Default |
|---|---:|
| Server | `http://127.0.0.1:8188` |
| Poll interval | 2 seconds |
| Timeout | 3600 seconds |

---

# 10. Installation and runtime requirements

## 10.1 Python

Python 3.10 or later.

## 10.2 Dependencies

Install the Python dependency:

```powershell
python -m pip install -r requirements.txt
```

## 10.3 ComfyUI

A working local ComfyUI installation is required.

The server must expose the ComfyUI HTTP API.

Default address:

```text
http://127.0.0.1:8188
```

The relevant model and custom-node dependencies must be installed in the ComfyUI environment.

The API workflow relies on its specific node structure and Pixaroma save nodes. A stock ComfyUI installation may not be sufficient.

---

# 11. Workflow files

Two workflow files are present:

```text
workflows/
├── Flux2-Klein-4B-Generate-API.json
└── Flux2-Klein-4B-Generate.json
```

The application uses `Flux2-Klein-4B-Generate-API.json`.

The other workflow is intended for normal ComfyUI UI use.

The API workflow is the source of node IDs and input structure used by `modules/workflow.py`. Workflow snapshots are saved for individual prompts as part of job execution. These snapshots help with debugging and reproducibility.

The normal UI workflow has had historical local-path metadata removed from its Pixaroma save-node properties. Avoid reintroducing machine-specific paths into tracked workflow files.

---

# 12. GitHub and version-control state

## 12.1 Repository

```text
https://github.com/anujkk/comfyui-workflow-orchestrator
```

The repository is public.

## 12.2 Current confirmed baseline

At the latest verified checkpoint:

```text
Branch: main
HEAD: f082bd7
Remote: origin/main
Working tree: clean
```

Latest commit:

```text
f082bd7 Add system architecture documentation
```

The local repository was explicitly synchronized with GitHub after discarding an uncommitted local modification made during an attempted Codex audit.

**Important:** The intended starting point is the committed GitHub version, not the discarded local Codex modification.

Before making changes, verify:

```powershell
git status -sb
git log -1 --oneline
```

## 12.3 Relevant commit history

| Commit | Description |
|---|---|
| `fa9db12` | Initial commit: ComfyUI workflow orchestrator |
| `a9c7639` | Add cross-platform line ending configuration |
| `a883d03` | Improve README usage and configuration documentation |
| `e6004a6` | Add example product configuration |
| `56ca8d9` | Apache 2.0 license |
| `3f4d64a` | Document Apache 2.0 license in README |
| `f082bd7` | Add system architecture documentation |

The exact Git history should be checked in the repository.

## 12.4 License

Apache License 2.0. Do not change the license without explicit approval.

## 12.5 Git configuration

`.gitattributes` enforces LF line endings for ordinary text files and CRLF for Windows scripts.

The `.gitignore` excludes runtime outputs, private reference images, logs, and temporary files.

Do not use broad staging commands without reviewing the staged file list.

---

# 13. Existing validation and manual testing

The project has undergone substantial manual testing during development.

The following behaviours have previously been exercised:

- ComfyUI connection checks.
- Workflow injection.
- Reference-image upload.
- Prompt injection.
- Shared seed injection across sampler nodes.
- Different seeds for different prompts.
- Job ID uniqueness.
- Batch execution with two products.
- Two selected prompts per product.
- Three aspect-ratio outputs per prompt.
- Maximum expected batch output count of twelve.
- Successful job report creation.
- Parent batch report creation.
- Resume of incomplete generation.
- Skipping already existing valid outputs.
- Regeneration of missing aspect-ratio outputs.
- Recovery after Python process interruption.
- Recovery when the previous ComfyUI queue state is unavailable.
- Handling Ctrl+C without globally interrupting unrelated ComfyUI jobs.
- Protection against duplicate job submissions in recovery scenarios.

These were manual or development-time checks.

**Do not represent them as an existing automated pytest suite.**

The following validation commands have also succeeded:

```powershell
python -m compileall -q main.py modules
```

```powershell
python main.py --help
```

The Git working tree was clean after the final synchronization.

---

# 14. Known limitations and areas requiring further investigation

The following are potential improvement areas, not all confirmed defects.

## 14.1 Batch report validation

Inspect `load_batch()` carefully.

The existing implementation checks the batch ID, the presence of products, and child job ID validity and uniqueness.

However, the structure and types of every product entry should be reviewed.

Potential malformed data scenarios include:

- Product entries that are not dictionaries.
- Missing product IDs.
- Invalid product IDs.
- Invalid status values.
- Invalid timestamps.
- Missing or incorrectly typed fields.
- Corrupted JSON reports.

Any proposed validation should preserve compatibility with valid reports already created by the application.

## 14.2 Child report handling during batch resume

Inspect the completed-child skip path in `run_batch()`.

The existing implementation reads the child job report before entering the per-product exception handler.

A missing, malformed, or unreadable child report may therefore terminate batch recovery earlier than intended.

Consider whether a damaged child report should cause:

- A controlled product-level failure.
- A safe attempt to recover using disk outputs.
- A controlled resume of the existing child job.
- A clear diagnostic requiring manual intervention.

Do not assume the correct recovery behaviour without tracing the entire job lifecycle.

## 14.3 PNG integrity

Current validation only checks the PNG signature and minimum file size.

A file could pass this test but still contain corrupt image data.

Potential future improvement: optional deeper PNG validation. Any deeper validation should balance reliability against processing overhead.

## 14.4 Automated tests

No formal test suite is currently established. This is one of the most important outstanding improvements.

## 14.5 Error handling

Review:

- ComfyUI connection failures.
- HTTP timeouts.
- Invalid API responses.
- Malformed job reports.
- Malformed batch reports.
- Missing output directories.
- Interrupted writes.
- Missing reference images.
- Invalid workflow nodes.
- Failed image uploads.

Avoid broad exception handling that hides the underlying failure.

## 14.6 Configuration flexibility

Current product and prompt caps are hardcoded. Consider whether they should eventually become configurable. Do not introduce a configuration framework merely for the sake of abstraction.

---

# 15. Proposed development roadmap

This is a suggested roadmap. It is not authorization to implement all items automatically.

## Priority 1 — Batch recovery robustness

Review and improve:

- Batch report validation.
- Product entry validation.
- Child job report handling.
- Recovery from malformed or missing reports.
- Safe handling of unexpected report states.

Preserve existing valid batch-resume behaviour.

## Priority 2 — Automated test suite

Introduce pytest as a development dependency.

Suggested test organization:

```text
tests/
├── test_product.py
├── test_workflow.py
├── test_comfyui_api.py
├── test_job_manager.py
└── test_batch.py
```

Potential coverage:

### Product tests

- Product discovery.
- Missing products directory.
- Product path validation.
- Missing reference images.
- Valid prompt configuration.
- Invalid JSON.
- Missing prompt IDs.
- Duplicate prompt IDs.
- Invalid prompt types.
- Enabled and disabled prompt selection.

### Workflow tests

- Correct reference image injection.
- Correct prompt injection.
- Seed validation.
- Shared seed injection.
- Output directory injection.
- Correct aspect-ratio node configuration.
- Missing required nodes.
- Invalid save-node JSON.
- Input workflow remains unchanged after injection.

### ComfyUI API tests

Mock HTTP requests.

- Connection success and failure.
- Image upload success and failure.
- Workflow submission.
- Invalid API response.
- Queue retrieval.
- Prompt history retrieval.
- Specific queued-prompt cancellation.
- No global interrupt call.

### Job manager tests

- Job ID uniqueness.
- Safe job directory creation.
- PNG validation.
- Output filename matching.
- Collision suffix handling.
- Completed output skipping.
- Partial output recovery.
- Seed reuse.
- Job report persistence.
- Resume with missing or invalid reports.
- Interrupted job handling.
- Duplicate submission prevention.

### Batch tests

- Batch creation.
- Unique child job IDs.
- Batch status calculation.
- Batch report persistence.
- Invalid batch report handling.
- Missing child report handling.
- Resume of incomplete products.
- Skipping completed products.
- Product-level failures without losing the rest of the batch.

Use temporary directories and mocked ComfyUI interactions. Tests must not depend on GPU availability or real model weights.

## Priority 3 — GitHub Actions

After local automated tests are stable, add CI.

Potential workflow:

```text
.github/
└── workflows/
    └── tests.yml
```

The CI pipeline should:

- Set up supported Python versions.
- Install dependencies.
- Install pytest.
- Run automated tests.
- Run basic Python compilation checks.

Do not run real image generation in CI.

## Priority 4 — Code quality

Review:

- Type annotations.
- Error messages.
- Logging.
- Function complexity.
- Report schema consistency.
- Path handling.
- HTTP error handling.
- Maintainability.

Do not refactor working code without a clear benefit.

## Priority 5 — Repository polish

Potential improvements:

- Add test instructions to README.
- Add sample sanitized job and batch reports.
- Improve dependency documentation.
- Add CI status badge.
- Add troubleshooting documentation.
- Document required ComfyUI custom nodes and model setup more precisely.

Do not expose private reference images, generated product images, local file paths, or credentials.

---

# 16. Development environment and owner preferences

Primary development environment:

```text
OS: Windows
Shell: Windows PowerShell 5.1
Python: 3.11
Git: 2.56.0.windows.3
Editor: VS Code
```

The owner prefers:

- Step-by-step implementation.
- Complete explanations of meaningful code changes.
- Explicit identification of files being changed.
- Clear distinction between confirmed bugs and potential improvements.
- Actual test results rather than assumptions.
- Small changes with a clear purpose.
- Preservation of existing successful functionality.
- No unnecessary abstractions or overengineering.

The repository is intended to demonstrate engineering ability to recruiters, startups, and potential employers.

It should remain a clean, understandable, technically credible public portfolio project.

---

# 17. First task for the receiving agent

Do not immediately start modifying the code. Begin with a repository audit.

## Phase A — Establish the baseline

Run:

```powershell
git status -sb
git log -5 --oneline
```

Confirm that the working tree is clean.

## Phase B — Inspect the project

Read:

```text
README.md
ARCHITECTURE.md
main.py
modules/product.py
modules/workflow.py
modules/comfyui_api.py
modules/job_manager.py
requirements.txt
.gitignore
.gitattributes
```

Inspect both workflow JSON files where necessary.

## Phase C — Audit recovery behaviour

Trace:

1. New batch creation.
2. Parent batch report persistence.
3. Child job ID creation.
4. Single product execution.
5. Job report persistence.
6. Prompt-level resume.
7. Parent batch resume.
8. Ctrl+C handling.
9. Recovery from missing and invalid reports.

## Phase D — Report findings

Return:

- Confirmed bugs.
- Potential bugs.
- Existing behaviour that must be preserved.
- Recommended changes.
- Automated tests needed.
- Any architectural concerns.

Do not modify files until the owner approves the plan.

---

# 18. Definition of success

The project should ultimately be a reliable, maintainable, and well-documented Python application that:

- Can be cloned and configured by another developer.
- Can connect to a compatible ComfyUI installation.
- Can generate product advertising images from structured product configurations.
- Supports multiple products and prompts.
- Produces the configured aspect ratios.
- Tracks jobs and batches reliably.
- Can recover from interruptions without unnecessary duplicate work.
- Has meaningful automated tests.
- Has a reproducible development and CI process.
- Has clear documentation and a clean GitHub history.

The priority is not to maximize the amount of code or introduce fashionable technologies.

The priority is to make the existing application robust, understandable, and professionally maintainable.

---

**End of handover document.**

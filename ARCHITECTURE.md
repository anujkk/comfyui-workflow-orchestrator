# Architecture

## Overview

ComfyUI Workflow Orchestrator is a Python application that automates product advertising image generation through ComfyUI's HTTP API.

The application separates product configuration, workflow preparation, API communication, and job orchestration into independent modules.

It supports single-product execution, multi-product batch processing, persistent job reports, and recovery of interrupted generation jobs.

## System Architecture

```mermaid
flowchart TD
    A[CLI / main.py]

    A --> B[Product Configuration]
    A --> C[Job Manager]

    B --> D[product.py]

    C --> E[workflow.py]
    C --> F[comfyui_api.py]

    D --> C
    E --> G[ComfyUI API Workflow]
    F --> H[ComfyUI Server]
    G --> F

    H --> I[Generated Images]
    C --> J[Job Reports]
    A --> K[Batch Reports]
```

## Module Responsibilities

### main.py — Application Entry Point

Responsible for:

- Parsing command-line arguments.
- Selecting single-product, batch, or batch-resume execution.
- Discovering products and preparing their inputs.
- Creating unique batch and child job IDs.
- Managing parent batch reports.
- Coordinating product execution through `JobManager`.
- Handling application-level exceptions and keyboard interruption.

Supported execution modes:

- Single product generation.
- New batch processing.
- Resuming an existing product job.
- Resuming an existing batch.

Batch execution currently supports up to two products and two enabled prompts per product.

### modules/product.py — Product Configuration

Responsible for product discovery and input validation.

Main operations:

- Discover product directories.
- Validate product directory paths.
- Locate the four required reference images.
- Load and validate `prompts.json`.
- Filter enabled prompts.

Expected product structure:

```text
products/
└── product_001/
    ├── images/
    │   ├── product_001_front.png
    │   ├── product_001_three_quarter.png
    │   ├── product_001_back.png
    │   └── product_001_side.png
    ├── prompts.json
    └── output/
```

This module does not upload images or communicate with ComfyUI.

### modules/workflow.py — Workflow Preparation

Responsible for loading, modifying, and validating ComfyUI API-format workflows.

Main operations:

- Load the base workflow JSON.
- Inject uploaded reference image filenames.
- Inject the generation prompt.
- Apply a shared seed to all configured KSampler nodes.
- Configure output directories and filenames.
- Enable or remove selected output branches.
- Validate the resulting workflow.
- Save workflow snapshots for execution records.

The current workflow supports three output aspect ratios:

- 1:1
- 4:5
- 9:16

Completed aspect-ratio branches can be excluded from subsequent executions so that only missing outputs are regenerated.

### modules/comfyui_api.py — ComfyUI API Client

Responsible for HTTP communication with the ComfyUI server.

Main operations:

- Check server connectivity.
- Upload product reference images.
- Submit API-format workflows.
- Inspect running and pending queue entries.
- Retrieve execution history.
- Wait for workflow completion.
- Remove specific pending prompts when cancellation is required.

The client tracks prompt IDs submitted by its own instance.

It deliberately avoids ComfyUI's global interrupt endpoint. Running work is not globally interrupted, protecting unrelated ComfyUI executions.

### modules/job_manager.py — Job Orchestration

Responsible for coordinating individual product jobs and prompt execution.

Main operations:

- Create unique job directories.
- Upload reference images.
- Load the base workflow.
- Generate and persist prompt seeds.
- Inject workflow data for each prompt.
- Submit workflows to ComfyUI.
- Track execution status and duration.
- Validate generated PNG files.
- Persist job reports.
- Resume interrupted jobs.

Each prompt produces outputs for the configured aspect ratios.

Output files are validated using their PNG signature and file size rather than relying only on ComfyUI execution status.

## Execution Flow

### Single Product Execution

```mermaid
flowchart TD
    A[Start Application] --> B[Load Product Configuration]
    B --> C[Validate Reference Images and Prompts]
    C --> D[Connect to ComfyUI]
    D --> E[Create Job]
    E --> F[Upload Reference Images]
    F --> G[Load Base Workflow]
    G --> H[Process Enabled Prompt]
    H --> I[Inject Prompt, Images and Seed]
    I --> J[Submit Workflow]
    J --> K[Wait for Completion]
    K --> L[Validate PNG Outputs]
    L --> M{All Outputs Valid?}
    M -->|Yes| N[Mark Prompt Completed]
    M -->|No| O[Record Failure]
    N --> P{More Prompts?}
    O --> P
    P -->|Yes| H
    P -->|No| Q[Save Final Job Report]
```

### Batch Execution

A batch consists of a parent batch report and individual product jobs.

1. Discover available product directories.
2. Select up to the configured product limit.
3. Create a unique parent batch ID.
4. Assign a unique child job ID to each product.
5. Persist the initial batch report.
6. Execute each product through `JobManager`.
7. Update the parent report after each product.
8. Finalise the batch status and report.

Each child job maintains its own job report and output directory.

## Job Persistence

Job reports are stored under:

```text
logs/
└── jobs/
    └── JOB_ID/
        ├── job_report.json
        └── prompt_001_workflow.json
```

Batch reports are stored under:

```text
logs/
└── batches/
    └── BATCH_ID/
        └── batch_report.json
```

Reports contain execution metadata, prompt statuses, seeds, ComfyUI prompt IDs, output paths, and error information.

Job and batch reports are written through temporary files and replaced into their final paths to reduce the risk of incomplete report files.

## Interruption and Recovery

Recovery uses both persisted job reports and the actual output files on disk.

### Existing Output Validation

For each prompt, the orchestrator checks the expected output files for all configured aspect ratios.

A file is considered valid when:

- Its filename matches the expected product, prompt, and aspect-ratio pattern.
- Any collision suffix follows the supported numeric format.
- Its file size is at least 32 bytes.
- Its PNG signature is valid.

The presence of a completed status in a previous report alone is not sufficient to skip generation.

### Partial Output Recovery

If some aspect-ratio outputs already exist, the orchestrator preserves them and generates only the missing outputs.

Completed output branches are removed from the injected workflow, preventing unnecessary regeneration.

### Seed Persistence

The prompt seed is saved before submitting the workflow to ComfyUI.

When a job is resumed, the existing seed is reused, preserving the generation seed for the missing outputs.

### ComfyUI Execution Recovery

If the previous Python process stopped while a ComfyUI prompt was still queued or running, the orchestrator checks its recorded ComfyUI prompt ID.

When the prompt is still active, the orchestrator waits for that execution instead of submitting a duplicate.

After completion, it validates the resulting files and updates the job report.

### Safe Interruption

When Ctrl+C is received:

- The job is marked as interrupted.
- The active ComfyUI prompt is inspected.
- A specific pending prompt can be removed from the queue.
- A running prompt is allowed to continue.
- The global ComfyUI interrupt endpoint is not called.
- Execution metadata is persisted for a subsequent resume.

This protects unrelated ComfyUI queue activity.

## Output Organization

Generated files are organised by product, job, and prompt:

```text
products/
└── product_001/
    └── output/
        └── JOB_ID/
            ├── prompt_001/
            │   ├── product_001_prompt_001_1x1.png
            │   ├── product_001_prompt_001_4x5.png
            │   └── product_001_prompt_001_9x16.png
            └── prompt_002/
                ├── product_001_prompt_002_1x1.png
                ├── product_001_prompt_002_4x5.png
                └── product_001_prompt_002_9x16.png
```

Actual filenames may include numeric collision suffixes.

## Design Considerations

- **Separation of responsibilities:** Product configuration, workflow manipulation, API communication, and job orchestration are handled by separate modules.
- **Persistent execution state:** Job and batch reports allow execution to be resumed across application restarts.
- **Disk-based recovery:** Actual output files are validated before deciding whether generation can be skipped.
- **Duplicate prevention:** Previously submitted ComfyUI prompts are checked before a resumed job submits another workflow.
- **Queue isolation:** Cancellation targets individual pending prompts instead of interrupting the entire ComfyUI server.
- **Reproducibility:** Prompt seeds are persisted and reused during recovery.
- **Selective execution:** Only missing aspect-ratio outputs need to be regenerated.

## Current Scope

The current implementation is designed for local ComfyUI execution through its HTTP API.

It uses JSON-based product configurations, JSON job reports, and filesystem-based output validation.

Batch processing is currently limited to two products and two enabled prompts per product.
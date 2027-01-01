"""
ComfyUI API workflow loading and dynamic input injection.
"""

from __future__ import annotations

import copy
import json
import re
import secrets
from pathlib import Path
from typing import Mapping

REFERENCE_IMAGE_NODES = {
    "front": "76",
    "back": "128",
    "three_quarter": "129",
    "side": "130",
}
PROMPT_NODE_ID = "75:74"
SAMPLER_NODE_IDS = ("75:83", "75:141", "75:145")
OUTPUT_NODES = {
    "1x1": ("187", "1x1"),
    "4x5": ("190", "4x5"),
    "9x16": ("191", "9x16"),
}


class WorkflowError(RuntimeError):
    """Raised when a workflow cannot be loaded, injected, or validated."""


def load_workflow(workflow_path: str | Path) -> dict:
    path = Path(workflow_path)
    if not path.is_file():
        raise FileNotFoundError(f"Workflow file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as file:
            workflow = json.load(file)
    except json.JSONDecodeError as exc:
        raise WorkflowError(
            f"Workflow JSON is invalid: {path} (line {exc.lineno}, "
            f"column {exc.colno}): {exc.msg}"
        ) from exc
    if not isinstance(workflow, dict):
        raise WorkflowError("Workflow root must be a JSON object.")
    return workflow


def _safe_name(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    value = value.strip()
    if value in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', value):
        raise ValueError(
            f"{field_name} contains characters that are not allowed: {value!r}"
        )
    return value


def _require_node(workflow: dict, node_id: str, input_name: str) -> dict:
    node = workflow.get(node_id)
    if not isinstance(node, dict):
        raise WorkflowError(f"Required workflow node {node_id!r} was not found.")
    inputs = node.get("inputs")
    if not isinstance(inputs, dict) or input_name not in inputs:
        raise WorkflowError(
            f"Input {input_name!r} was not found on workflow node {node_id!r}."
        )
    return inputs


def inject_workflow_data(
    workflow: dict,
    reference_images: Mapping[str, str],
    prompt: str,
    output_directory: str | Path,
    product_id: str,
    prompt_id: str,
    enabled_aspects: set[str] | None = None,
    seed: int | None = None,
) -> dict:
    """
    Inject prompt, reference images, and one shared seed into all KSamplers.

    If seed is omitted, a cryptographically strong random 64-bit seed is generated.
    The selected seed is also stored in the injected KSampler nodes.

    enabled_aspects controls which Pixaroma save nodes remain in the graph.
    Unused sink nodes are removed so ComfyUI skips completed aspect branches
    while missing aspects rerun.
    """
    if not isinstance(workflow, dict):
        raise TypeError("workflow must be a dictionary.")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string.")

    product_id = _safe_name(product_id, "product_id")
    prompt_id = _safe_name(prompt_id, "prompt_id")
    missing_views = set(REFERENCE_IMAGE_NODES) - set(reference_images)
    if missing_views:
        raise ValueError(
            "Missing reference image entries: " + ", ".join(sorted(missing_views))
        )

    if enabled_aspects is None:
        enabled_aspects = set(OUTPUT_NODES)
    if not enabled_aspects:
        raise ValueError("enabled_aspects must contain at least one aspect.")
    unknown = set(enabled_aspects) - set(OUTPUT_NODES)
    if unknown:
        raise ValueError(f"Unknown output aspect(s): {', '.join(sorted(unknown))}")

    injected = copy.deepcopy(workflow)
    for view, node_id in REFERENCE_IMAGE_NODES.items():
        image_name = reference_images[view]
        if not isinstance(image_name, str) or not image_name.strip():
            raise ValueError(f"Reference image filename for {view!r} is empty.")
        _require_node(injected, node_id, "image")["image"] = image_name

    _require_node(injected, PROMPT_NODE_ID, "text")["text"] = prompt

    if seed is None:
        seed = secrets.randbelow(2**64)
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
        raise ValueError("seed must be an integer in the range 0 to 2**64 - 1.")

    for sampler_node_id in SAMPLER_NODE_IDS:
        _require_node(injected, sampler_node_id, "seed")["seed"] = seed

    output_path = str(Path(output_directory).resolve())

    for aspect, (node_id, suffix) in OUTPUT_NODES.items():
        if aspect not in enabled_aspects:
            # Remove the unused sink entirely. ComfyUI then has no reason to
            # execute that aspect's upstream branch.
            injected.pop(node_id, None)
            continue

        inputs = _require_node(injected, node_id, "SaveImageState")
        try:
            state = json.loads(inputs["SaveImageState"])
        except (TypeError, json.JSONDecodeError) as exc:
            raise WorkflowError(
                f"SaveImageState on node {node_id!r} is not valid JSON."
            ) from exc
        if not isinstance(state, dict):
            raise WorkflowError(
                f"SaveImageState on node {node_id!r} must decode to an object."
            )
        state["folder"] = output_path
        state["pattern"] = f"{product_id}_{prompt_id}_{suffix}"
        state["saveOnRun"] = aspect in enabled_aspects
        inputs["SaveImageState"] = json.dumps(
            state, ensure_ascii=False, separators=(",", ":")
        )

    validate_workflow(injected, enabled_aspects=enabled_aspects)
    return injected


def validate_workflow(workflow: dict, enabled_aspects: set[str] | None = None) -> None:
    for view, node_id in REFERENCE_IMAGE_NODES.items():
        value = _require_node(workflow, node_id, "image")["image"]
        if not isinstance(value, str) or not value.strip():
            raise WorkflowError(
                f"Reference image input for {view!r} (node {node_id}) is empty."
            )
    prompt = _require_node(workflow, PROMPT_NODE_ID, "text")["text"]
    if not isinstance(prompt, str) or not prompt.strip():
        raise WorkflowError("Injected prompt is empty.")
    for sampler_node_id in SAMPLER_NODE_IDS:
        seed = _require_node(workflow, sampler_node_id, "seed")["seed"]
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**64:
            raise WorkflowError(
                f"Seed on sampler node {sampler_node_id!r} is invalid: {seed!r}"
            )
    aspects_to_validate = set(OUTPUT_NODES) if enabled_aspects is None else enabled_aspects
    if not aspects_to_validate:
        raise WorkflowError("Workflow must enable at least one output aspect.")
    for aspect in aspects_to_validate:
        node_id, _ = OUTPUT_NODES[aspect]
        raw = _require_node(workflow, node_id, "SaveImageState")["SaveImageState"]
        try:
            state = json.loads(raw)
        except (TypeError, json.JSONDecodeError) as exc:
            raise WorkflowError(
                f"SaveImageState for {aspect} (node {node_id}) is invalid."
            ) from exc
        if not isinstance(state, dict):
            raise WorkflowError(
                f"SaveImageState for {aspect} (node {node_id}) must decode to an object."
            )
        if not state.get("folder") or not state.get("pattern"):
            raise WorkflowError(f"Output folder/pattern for {aspect} is empty.")
        if state.get("saveOnRun") is not True:
            raise WorkflowError(f"Save node for enabled aspect {aspect} is disabled.")


def save_workflow(workflow: dict, destination: str | Path) -> Path:
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(workflow, file, ensure_ascii=False, indent=2)
    return path

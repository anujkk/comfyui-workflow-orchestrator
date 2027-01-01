"""Tests for modules.workflow."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from modules.workflow import (
    OUTPUT_NODES,
    PROMPT_NODE_ID,
    REFERENCE_IMAGE_NODES,
    SAMPLER_NODE_IDS,
    WorkflowError,
    inject_workflow_data,
    load_workflow,
    validate_workflow,
)

REPO_WORKFLOW = (
    Path(__file__).resolve().parent.parent
    / "workflows"
    / "Flux2-Klein-4B-Generate-API.json"
)
REFS = {
    "front": "product_references/p1_front.png",
    "back": "product_references/p1_back.png",
    "three_quarter": "product_references/p1_three_quarter.png",
    "side": "product_references/p1_side.png",
}


def _minimal_workflow() -> dict:
    wf: dict = {
        PROMPT_NODE_ID: {"inputs": {"text": "old prompt"}},
    }
    for node_id in REFERENCE_IMAGE_NODES.values():
        wf[node_id] = {"inputs": {"image": "old.png"}}
    for node_id in SAMPLER_NODE_IDS:
        wf[node_id] = {"inputs": {"seed": 0}}
    for node_id, _ in OUTPUT_NODES.values():
        wf[node_id] = {
            "inputs": {
                "SaveImageState": json.dumps(
                    {"folder": "", "pattern": "old", "saveOnRun": True}
                )
            }
        }
    return wf


def test_repo_api_workflow_has_no_local_folder_and_injects(tmp_path: Path) -> None:
    wf = load_workflow(REPO_WORKFLOW)
    for node_id, _ in OUTPUT_NODES.values():
        state = json.loads(wf[node_id]["inputs"]["SaveImageState"])
        assert state["folder"] == ""

    injected = inject_workflow_data(
        workflow=wf,
        reference_images=REFS,
        prompt="studio shot",
        output_directory=tmp_path / "out",
        product_id="product_001",
        prompt_id="prompt_001",
        seed=12345,
    )
    validate_workflow(injected)
    for node_id in SAMPLER_NODE_IDS:
        assert injected[node_id]["inputs"]["seed"] == 12345


def test_load_workflow_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_workflow(tmp_path / "missing.json")

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{oops", encoding="utf-8")
    with pytest.raises(WorkflowError):
        load_workflow(bad_json)

    list_json = tmp_path / "list.json"
    list_json.write_text("[]", encoding="utf-8")
    with pytest.raises(WorkflowError):
        load_workflow(list_json)


def test_inject_workflow_does_not_mutate_input_and_removes_unused_outputs(
    tmp_path: Path,
) -> None:
    base = _minimal_workflow()
    snapshot = copy.deepcopy(base)

    injected = inject_workflow_data(
        workflow=base,
        reference_images=REFS,
        prompt="luxury shot",
        output_directory=tmp_path / "outputs",
        product_id="product_001",
        prompt_id="prompt_001",
        enabled_aspects={"1x1", "9x16"},
        seed=999,
    )

    assert base == snapshot
    for view, node_id in REFERENCE_IMAGE_NODES.items():
        assert injected[node_id]["inputs"]["image"] == REFS[view]
    assert injected[PROMPT_NODE_ID]["inputs"]["text"] == "luxury shot"
    assert all(injected[nid]["inputs"]["seed"] == 999 for nid in SAMPLER_NODE_IDS)
    assert OUTPUT_NODES["4x5"][0] not in injected
    for aspect in ("1x1", "9x16"):
        node_id, suffix = OUTPUT_NODES[aspect]
        state = json.loads(injected[node_id]["inputs"]["SaveImageState"])
        assert state["folder"] == str((tmp_path / "outputs").resolve())
        assert state["pattern"] == f"product_001_prompt_001_{suffix}"
        assert state["saveOnRun"] is True


def test_inject_workflow_generates_shared_seed_when_omitted(tmp_path: Path) -> None:
    injected = inject_workflow_data(
        workflow=_minimal_workflow(),
        reference_images=REFS,
        prompt="shot",
        output_directory=tmp_path,
        product_id="p1",
        prompt_id="pr1",
    )
    seeds = {injected[nid]["inputs"]["seed"] for nid in SAMPLER_NODE_IDS}
    assert len(seeds) == 1
    seed = next(iter(seeds))
    assert isinstance(seed, int) and not isinstance(seed, bool)
    assert 0 <= seed < 2**64


@pytest.mark.parametrize("bad_seed", [True, -1, 2**64, "123"])
def test_inject_workflow_rejects_invalid_seed(tmp_path: Path, bad_seed: object) -> None:
    with pytest.raises(ValueError):
        inject_workflow_data(
            workflow=_minimal_workflow(),
            reference_images=REFS,
            prompt="shot",
            output_directory=tmp_path,
            product_id="p1",
            prompt_id="pr1",
            seed=bad_seed,  # type: ignore[arg-type]
        )


def test_inject_workflow_rejects_invalid_aspects_and_missing_nodes(
    tmp_path: Path,
) -> None:
    wf = _minimal_workflow()
    with pytest.raises(ValueError, match="at least one"):
        inject_workflow_data(wf, REFS, "shot", tmp_path, "p1", "pr1", enabled_aspects=set())

    with pytest.raises(ValueError, match="Unknown output aspect"):
        inject_workflow_data(
            wf, REFS, "shot", tmp_path, "p1", "pr1", enabled_aspects={"16x9"}
        )

    del wf[PROMPT_NODE_ID]
    with pytest.raises(WorkflowError):
        inject_workflow_data(wf, REFS, "shot", tmp_path, "p1", "pr1")


def test_validate_workflow_rejects_bad_state_and_seed(tmp_path: Path) -> None:
    injected = inject_workflow_data(
        _minimal_workflow(), REFS, "shot", tmp_path, "p1", "pr1", enabled_aspects={"1x1"}, seed=7
    )

    with pytest.raises(WorkflowError):
        validate_workflow(injected, enabled_aspects=set())

    bad_seed = copy.deepcopy(injected)
    bad_seed[SAMPLER_NODE_IDS[0]]["inputs"]["seed"] = True
    with pytest.raises(WorkflowError):
        validate_workflow(bad_seed, enabled_aspects={"1x1"})

    bad_state = copy.deepcopy(injected)
    bad_state[OUTPUT_NODES["1x1"][0]]["inputs"]["SaveImageState"] = "[]"
    with pytest.raises(WorkflowError):
        validate_workflow(bad_state, enabled_aspects={"1x1"})

    bad_save = copy.deepcopy(injected)
    state = json.loads(bad_save[OUTPUT_NODES["1x1"][0]]["inputs"]["SaveImageState"])
    state["saveOnRun"] = "yes"
    bad_save[OUTPUT_NODES["1x1"][0]]["inputs"]["SaveImageState"] = json.dumps(state)
    with pytest.raises(WorkflowError):
        validate_workflow(bad_save, enabled_aspects={"1x1"})

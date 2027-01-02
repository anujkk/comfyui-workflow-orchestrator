"""Tests for modules.job_manager."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from modules.job_manager import JobManager, JobManagerError, generate_job_id


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
    + _png_chunk(b"IEND", b"")
)
REPO_WORKFLOW = (
    Path(__file__).resolve().parent.parent
    / "workflows"
    / "Flux2-Klein-4B-Generate-API.json"
)
UPLOADED_REFS = {
    "front": "product_references/p1_front.png",
    "back": "product_references/p1_back.png",
    "three_quarter": "product_references/p1_three_quarter.png",
    "side": "product_references/p1_side.png",
}


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    return path


def _setup_manager(tmp_path: Path, product_id: str = "p1") -> tuple[JobManager, MagicMock]:
    products_dir = tmp_path / "products"
    images_dir = products_dir / product_id / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for view in ("front", "three_quarter", "back", "side"):
        _write_png(images_dir / f"{product_id}_{view}.png")
    client = MagicMock()
    client.upload_reference_images.return_value = UPLOADED_REFS
    manager = JobManager(tmp_path, products_dir, REPO_WORKFLOW, client)
    return manager, client


def test_generate_job_id_unique() -> None:
    ids = {generate_job_id() for _ in range(50)}
    assert len(ids) == 50
    assert all(job_id.startswith("JOB_") for job_id in ids)


def test_create_job_directory_validation(tmp_path: Path) -> None:
    manager, _ = _setup_manager(tmp_path)
    job_id, job_dir = manager.create_job_directory("p1", "JOB_TEST_1")
    assert job_id == "JOB_TEST_1"
    assert job_dir.is_dir()

    with pytest.raises(FileExistsError):
        manager.create_job_directory("p1", "JOB_TEST_1", allow_existing=False)

    manager.create_job_directory("p1", "JOB_TEST_1", allow_existing=True)

    with pytest.raises(FileNotFoundError):
        manager.create_job_directory("missing_product", "JOB_TEST_2")

    with pytest.raises(ValueError):
        manager.create_job_directory("p1", "../escape")


def test_is_valid_png_and_aspect_matching(tmp_path: Path) -> None:
    manager, _ = _setup_manager(tmp_path)
    out_dir = tmp_path / "out"
    valid_main = _write_png(out_dir / "p[1]_pr1_1x1.png")
    valid_suffix = _write_png(out_dir / "p[1]_pr1_1x1_001.png")
    _write_png(out_dir / "p[1]_pr1_1x1_extra.png")
    _write_png(out_dir / "p[1]_pr1_1x1_\u00b2.png")
    _write_png(out_dir / "p1_pr1_1x1.png")
    bad_magic = out_dir / "p[1]_pr1_4x5.png"
    bad_magic.parent.mkdir(parents=True, exist_ok=True)
    bad_magic.write_bytes(b"not a png" * 10)
    too_small = out_dir / "p[1]_pr1_9x16.png"
    too_small.write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 5)

    assert manager._is_valid_png(valid_main) is True
    assert manager._is_valid_png(bad_magic) is False
    assert manager._is_valid_png(too_small) is False
    assert manager._is_valid_png(out_dir / "does_not_exist.png") is False

    found = manager.find_valid_aspect_outputs(out_dir, "p[1]", "pr1")
    assert found["1x1"] == [str(valid_main.resolve()), str(valid_suffix.resolve())]
    assert found["4x5"] == []
    assert found["9x16"] == []


def test_read_job_report_validation(tmp_path: Path) -> None:
    manager, _ = _setup_manager(tmp_path)
    with pytest.raises(JobManagerError, match="not found"):
        manager._read_job_report("JOB_NONE")

    path = manager.logs_directory / "JOB_BAD" / "job_report.json"
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text("{corrupt", encoding="utf-8")
    with pytest.raises(JobManagerError, match="Cannot read"):
        manager._read_job_report("JOB_BAD")

    path.write_text("[]", encoding="utf-8")
    with pytest.raises(JobManagerError, match="JSON object"):
        manager._read_job_report("JOB_BAD")

    path.write_text(
        json.dumps({"job_id": "JOB_BAD", "product_id": "p1", "prompts": ["bad"]}),
        encoding="utf-8",
    )
    with pytest.raises(JobManagerError, match="invalid 'prompts'"):
        manager._read_job_report("JOB_BAD")


def test_resume_skips_when_disk_complete_and_reuses_seed_on_partial(
    tmp_path: Path,
) -> None:
    manager, client = _setup_manager(tmp_path)
    jid, jdir = manager.create_job_directory("p1", "JOB_PARTIAL")
    _write_png(jdir / "pr1" / "p1_pr1_1x1.png")
    _write_png(jdir / "pr1" / "p1_pr1_4x5.png")
    manager.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "status": "failed",
            "prompts": [{"prompt_id": "pr1", "status": "failed", "seed": 777}],
        },
    )

    captured_workflows: list[dict] = []

    def fake_queue(wf: dict) -> str:
        captured_workflows.append(wf)
        return "cid-new"

    def fake_wait(**kwargs: object) -> dict:
        _write_png(jdir / "pr1" / "p1_pr1_9x16.png")
        return {"status": {"completed": True}, "outputs": {}}

    client.queue_prompt.side_effect = fake_queue
    client.wait_for_completion.side_effect = fake_wait

    report = manager.run_product(
        product_id="p1",
        reference_images={},
        prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
        resume_job_id=jid,
    )
    assert report["status"] == "completed"
    assert report["prompts"][0]["seed"] == 777
    assert "187" not in captured_workflows[0]
    assert "190" not in captured_workflows[0]
    assert "191" in captured_workflows[0]

    # Resuming again skips without submitting anything
    client.reset_mock()
    report2 = manager.run_product(
        product_id="p1",
        reference_images={},
        prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
        resume_job_id=jid,
    )
    assert report2["status"] == "completed"
    client.queue_prompt.assert_not_called()


def test_resume_reuses_active_comfyui_prompt_and_blocks_on_state_error(
    tmp_path: Path,
) -> None:
    manager, client = _setup_manager(tmp_path)
    jid, jdir = manager.create_job_directory("p1", "JOB_ACTIVE")
    (jdir / "pr1").mkdir(parents=True, exist_ok=True)
    manager.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "status": "interrupted",
            "prompts": [
                {
                    "prompt_id": "pr1",
                    "status": "interrupted_waiting_for_comfyui",
                    "seed": 123,
                    "comfyui_prompt_id": "cid-old",
                }
            ],
        },
    )

    # Transient API error -> must NOT submit duplicate
    client.get_prompt_state.side_effect = RuntimeError("timeout")
    rep_err = manager.run_product(
        product_id="p1",
        reference_images={},
        prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
        resume_job_id=jid,
    )
    assert rep_err["status"] == "failed"
    assert "refusing to submit a duplicate" in rep_err["job_error"]
    client.queue_prompt.assert_not_called()

    # Running existing prompt -> waits and recovers without duplicate submission
    client.get_prompt_state.side_effect = None
    client.get_prompt_state.return_value = "running"

    def finish_existing(**kwargs: object) -> dict:
        for aspect in ("1x1", "4x5", "9x16"):
            _write_png(jdir / "pr1" / f"p1_pr1_{aspect}.png")
        return {"status": {"completed": True}, "outputs": {}}

    client.wait_for_completion.side_effect = finish_existing
    rep_ok = manager.run_product(
        product_id="p1",
        reference_images={},
        prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
        resume_job_id=jid,
    )
    assert rep_ok["status"] == "completed"
    assert rep_ok["prompts"][0]["recovered_existing_comfyui_prompt"] is True
    client.queue_prompt.assert_not_called()


def test_completed_prompts_counts_only_selected(tmp_path: Path) -> None:
    manager, _ = _setup_manager(tmp_path)
    jid, jdir = manager.create_job_directory("p1", "JOB_COUNTS")
    for pid in ("pr1", "pr2"):
        for aspect in ("1x1", "4x5", "9x16"):
            _write_png(jdir / pid / f"p1_{pid}_{aspect}.png")
    manager.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "status": "completed",
            "prompts": [
                {"prompt_id": "pr1", "status": "completed", "seed": 1},
                {"prompt_id": "pr2", "status": "completed", "seed": 2},
            ],
        },
    )
    rep = manager.run_product(
        product_id="p1",
        reference_images={},
        prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
        resume_job_id=jid,
    )
    assert rep["status"] == "completed"
    assert rep["completed_prompts"] == 1
    assert rep["prompt_count"] == 1


def test_keyboard_interrupt_cancels_queued_prompt_on_fresh_and_resume(
    tmp_path: Path,
) -> None:
    manager, client = _setup_manager(tmp_path)
    # Fresh run
    client.queue_prompt.return_value = "cid-fresh"
    client.wait_for_completion.side_effect = KeyboardInterrupt()
    client.cancel_queued_prompt.return_value = {
        "state": "removed",
        "cancelled": True,
        "reason": "ok",
    }
    with pytest.raises(KeyboardInterrupt):
        manager.run_product(
            product_id="p1",
            reference_images={},
            prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
            job_id="JOB_KBD_FRESH",
        )
    client.cancel_queued_prompt.assert_called_once_with("cid-fresh")
    saved_fresh = manager._read_job_report("JOB_KBD_FRESH")
    assert saved_fresh["status"] == "interrupted"
    assert saved_fresh["prompts"][0]["status"] == "interrupted_cancelled_queued"

    # Resume wait with non-"running" prior status
    client.reset_mock()
    client.upload_reference_images.return_value = UPLOADED_REFS
    jid, jdir = manager.create_job_directory("p1", "JOB_KBD_RESUME")
    (jdir / "pr1").mkdir(parents=True, exist_ok=True)
    manager.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "status": "interrupted",
            "prompts": [
                {
                    "prompt_id": "pr1",
                    "status": "interrupted_waiting_for_comfyui",
                    "seed": 5,
                    "comfyui_prompt_id": "cid-resume",
                }
            ],
        },
    )
    client.get_prompt_state.return_value = "queued"
    client.wait_for_completion.side_effect = KeyboardInterrupt()
    client.cancel_queued_prompt.return_value = {
        "state": "removed",
        "cancelled": True,
        "reason": "ok",
    }
    with pytest.raises(KeyboardInterrupt):
        manager.run_product(
            product_id="p1",
            reference_images={},
            prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
            resume_job_id=jid,
        )
    client.cancel_queued_prompt.assert_called_once_with("cid-resume")
    saved_resume = manager._read_job_report(jid)
    assert saved_resume["prompts"][0]["status"] == "interrupted_cancelled_queued"


def test_resume_rejects_wrong_product_owner(tmp_path: Path) -> None:
    manager, _ = _setup_manager(tmp_path, product_id="p1")
    jid, _ = manager.create_job_directory("p1", "JOB_OWNER")
    manager.save_job_report(jid, {"job_id": jid, "product_id": "other", "prompts": []})

    with pytest.raises(JobManagerError, match="belongs to product"):
        manager.run_product(
            product_id="p1",
            reference_images={},
            prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
            resume_job_id=jid,
        )

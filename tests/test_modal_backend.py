"""Mocked tests for Modal backend, JobManager Modal mode, and batch backend guards.

These tests do not require the `modal` package, network access, or a GPU.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import types
import zlib
from pathlib import Path
from unittest.mock import MagicMock

import pytest

import main
from modules.job_manager import JobManager, JobManagerError
from modules.modal_backend import ModalBackend, ModalBackendError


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


def _write_png(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    return path


def _make_refs(tmp_path: Path, product_id: str = "p1") -> dict[str, Path]:
    images_dir = tmp_path / "products" / product_id / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    return {
        view: _write_png(images_dir / f"{product_id}_{view}.png")
        for view in ("front", "three_quarter", "back", "side")
    }


def _fake_modal_module(
    *,
    worker_cls: MagicMock | None = None,
    function_call: MagicMock | None = None,
) -> types.SimpleNamespace:
    class NotFoundError(Exception):
        pass

    class OutputExpiredError(Exception):
        pass

    class RemoteError(Exception):
        pass

    exc_mod = types.SimpleNamespace(
        NotFoundError=NotFoundError,
        OutputExpiredError=OutputExpiredError,
        RemoteError=RemoteError,
        TimeoutError=TimeoutError,
    )
    cls_mod = types.SimpleNamespace(
        from_name=MagicMock(return_value=worker_cls or MagicMock())
    )
    fc_mod = types.SimpleNamespace(
        from_id=MagicMock(return_value=function_call or MagicMock())
    )
    return types.SimpleNamespace(
        exception=exc_mod,
        Cls=cls_mod,
        FunctionCall=fc_mod,
    )


def test_modal_backend_spawn_and_gpu_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    refs = _make_refs(tmp_path)
    worker_instance = MagicMock()
    worker_instance.generate.spawn.return_value = types.SimpleNamespace(object_id="fc-123")
    worker_cls = MagicMock()
    worker_cls.with_options.return_value = MagicMock(return_value=worker_instance)
    fake_modal = _fake_modal_module(worker_cls=worker_cls)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)

    backend = ModalBackend(app_name="test-app", cls_name="Worker", gpu="A10")
    call_id = backend.spawn_prompt(
        workflow={"1": {}},
        reference_images=refs,
        prompt="studio shot",
        enabled_aspects={"9x16", "1x1"},
        seed=42,
        product_id="p1",
        prompt_id="pr1",
        job_id="JOB_1",
    )

    assert call_id == "fc-123"
    fake_modal.Cls.from_name.assert_called_once_with("test-app", "Worker")
    worker_cls.with_options.assert_called_once_with(gpu="A10")
    kwargs = worker_instance.generate.spawn.call_args.kwargs
    assert kwargs["enabled_aspects"] == ["1x1", "9x16"]
    assert kwargs["seed"] == 42
    assert set(kwargs["reference_images_bytes"]) == {"front", "back", "three_quarter", "side"}

    with pytest.raises(ValueError, match="Missing reference image"):
        backend.spawn_prompt(
            workflow={},
            reference_images={"front": refs["front"]},
            prompt="x",
            enabled_aspects={"1x1"},
            seed=1,
            product_id="p1",
            prompt_id="pr1",
            job_id="JOB_1",
        )


def test_modal_backend_get_call_status_and_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    fc = MagicMock()
    fake_modal = _fake_modal_module(function_call=fc)
    monkeypatch.setitem(sys.modules, "modal", fake_modal)
    backend = ModalBackend()

    fc.get.return_value = {"outputs": {}}
    assert backend.get_call_status("fc-1") == ("completed", {"outputs": {}})

    fc.get.side_effect = TimeoutError()
    assert backend.get_call_status("fc-1") == ("running", None)

    fc.get.side_effect = fake_modal.exception.NotFoundError("expired")
    status, msg = backend.get_call_status("fc-1")
    assert status == "failed" and "NotFoundError" in msg

    fc.get.side_effect = RuntimeError("network reset")
    with pytest.raises(ModalBackendError, match="refusing to submit a duplicate"):
        backend.get_call_status("fc-1")

    # wait_for_call polls past TimeoutError then returns payload
    fc.get.side_effect = [TimeoutError(), {"ok": True}]
    assert backend.wait_for_call("fc-2", poll_interval=0.05, timeout=2.0) == {"ok": True}

    fc.get.side_effect = None
    fc.get.return_value = ["bad"]
    with pytest.raises(ModalBackendError, match="non-object"):
        backend.wait_for_call("fc-3", poll_interval=0.05, timeout=1.0)


def test_modal_backend_write_outputs_atomically(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    saved = ModalBackend.write_outputs_atomically(
        out_dir, {"1x1": {"filename": "p1_pr1_1x1.png", "bytes": PNG_BYTES}}
    )
    target = out_dir / "p1_pr1_1x1.png"
    assert saved == {"1x1": str(target.resolve())}
    assert target.read_bytes() == PNG_BYTES
    assert list(out_dir.glob("*.tmp")) == []

    with pytest.raises(ModalBackendError, match="filename"):
        ModalBackend.write_outputs_atomically(
            out_dir, {"1x1": {"filename": "../escape.png", "bytes": PNG_BYTES}}
        )

    with pytest.raises(ModalBackendError, match="signature"):
        ModalBackend.write_outputs_atomically(
            out_dir, {"1x1": {"filename": "bad.png", "bytes": b"nope"}}
        )


def _make_remote_payload(
    product_id: str, prompt_id: str, aspects: tuple[str, ...]
) -> dict:
    return {
        "comfyui_prompt_id": "cid-remote-1",
        "comfyui_status": {"completed": True},
        "comfyui_outputs": {},
        "workflow_snapshot": {"75:74": {"inputs": {"text": "hi"}}},
        "timings": {"cold_start_seconds": 9.0, "generation_seconds": 18.0},
        "vram": {"after": {"gpu_name": "NVIDIA A10", "memory_used_mb": 9800}},
        "estimated_gpu_cost_usd": {"gpu_tier": "A10", "method_only": 0.005},
        "outputs": {
            aspect: {
                "filename": f"{product_id}_{prompt_id}_{aspect}.png",
                "bytes": PNG_BYTES,
            }
            for aspect in aspects
        },
    }


def test_job_manager_modal_validation_and_mismatch(tmp_path: Path) -> None:
    _make_refs(tmp_path)
    with pytest.raises(ValueError, match="Unsupported backend"):
        JobManager(tmp_path, tmp_path / "products", REPO_WORKFLOW, backend="other")
    with pytest.raises(ValueError, match="modal_backend is required"):
        JobManager(tmp_path, tmp_path / "products", REPO_WORKFLOW, backend="modal")

    fake_modal = MagicMock(app_name="test-app", gpu="A10")
    jm = JobManager(
        tmp_path,
        tmp_path / "products",
        REPO_WORKFLOW,
        backend="modal",
        modal_backend=fake_modal,
    )
    jid, _ = jm.create_job_directory("p1", "JOB_LOCAL")
    jm.save_job_report(jid, {"job_id": jid, "product_id": "p1", "prompts": []})
    with pytest.raises(JobManagerError, match="uses backend 'local'"):
        jm.run_product(
            product_id="p1",
            reference_images={},
            prompts=[{"id": "pr1", "enabled": True, "prompt": "hi"}],
            resume_job_id=jid,
        )


def test_job_manager_modal_fresh_and_partial_recovery(tmp_path: Path) -> None:
    refs = _make_refs(tmp_path)
    fake_modal = MagicMock(app_name="test-app", gpu="A10")
    fake_modal.write_outputs_atomically.side_effect = ModalBackend.write_outputs_atomically
    fake_modal.spawn_prompt.return_value = "fc-fresh-1"
    fake_modal.wait_for_call.return_value = _make_remote_payload(
        "p1", "pr1", ("1x1", "4x5", "9x16")
    )

    jm = JobManager(
        tmp_path,
        tmp_path / "products",
        REPO_WORKFLOW,
        backend="modal",
        modal_backend=fake_modal,
    )
    report = jm.run_product(
        product_id="p1",
        reference_images=refs,
        prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
        job_id="JOB_M1",
    )
    assert report["status"] == "completed"
    assert report["backend"] == "modal"
    assert report["prompts"][0]["modal_call_id"] == "fc-fresh-1"
    assert report["prompts"][0]["comfyui_prompt_id"] == "cid-remote-1"
    assert report["prompts"][0]["estimated_gpu_cost_usd"]["method_only"] == 0.005
    orig_seed = report["prompts"][0]["seed"]

    # Delete one PNG -> partial resume sends ONLY 9x16 with the persisted seed
    missing_png = tmp_path / "products" / "p1" / "output" / "JOB_M1" / "pr1" / "p1_pr1_9x16.png"
    missing_png.unlink()
    fake_modal.reset_mock()
    fake_modal.write_outputs_atomically.side_effect = ModalBackend.write_outputs_atomically
    fake_modal.get_call_status.return_value = ("failed", "OutputExpiredError: expired")
    fake_modal.spawn_prompt.return_value = "fc-retry-2"
    fake_modal.wait_for_call.return_value = _make_remote_payload("p1", "pr1", ("9x16",))

    report2 = jm.run_product(
        product_id="p1",
        reference_images=refs,
        prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
        resume_job_id="JOB_M1",
    )
    assert report2["status"] == "completed"
    kwargs = fake_modal.spawn_prompt.call_args.kwargs
    assert kwargs["enabled_aspects"] == {"9x16"}
    assert kwargs["seed"] == orig_seed


def test_job_manager_modal_reconnect_and_duplicate_guard(tmp_path: Path) -> None:
    refs = _make_refs(tmp_path)
    fake_modal = MagicMock(app_name="test-app", gpu="A10")
    fake_modal.write_outputs_atomically.side_effect = ModalBackend.write_outputs_atomically
    jm = JobManager(
        tmp_path,
        tmp_path / "products",
        REPO_WORKFLOW,
        backend="modal",
        modal_backend=fake_modal,
    )
    jid, jdir = jm.create_job_directory("p1", "JOB_REC")
    (jdir / "pr1").mkdir(parents=True, exist_ok=True)
    jm.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "backend": "modal",
            "status": "interrupted",
            "prompts": [
                {
                    "prompt_id": "pr1",
                    "status": "interrupted_waiting_for_modal",
                    "seed": 55,
                    "modal_call_id": "fc-old",
                }
            ],
        },
    )

    # Transient state error -> refuses to submit duplicate
    fake_modal.get_call_status.side_effect = ModalBackendError("transient network error")
    rep_err = jm.run_product(
        product_id="p1",
        reference_images=refs,
        prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
        resume_job_id=jid,
    )
    assert rep_err["status"] == "failed"
    assert "transient network error" in rep_err["job_error"]
    fake_modal.spawn_prompt.assert_not_called()

    # Running call -> waits instead of spawning duplicate
    fake_modal.get_call_status.side_effect = None
    fake_modal.get_call_status.return_value = ("running", None)
    fake_modal.wait_for_call.return_value = _make_remote_payload(
        "p1", "pr1", ("1x1", "4x5", "9x16")
    )
    rep_ok = jm.run_product(
        product_id="p1",
        reference_images=refs,
        prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
        resume_job_id=jid,
    )
    assert rep_ok["status"] == "completed"
    assert rep_ok["prompts"][0]["recovered_existing_modal_call"] is True
    fake_modal.spawn_prompt.assert_not_called()


def test_job_manager_modal_completed_call_recovers_without_spawn(tmp_path: Path) -> None:
    refs = _make_refs(tmp_path)
    fake_modal = MagicMock(app_name="test-app", gpu="A10")
    fake_modal.write_outputs_atomically.side_effect = ModalBackend.write_outputs_atomically
    jm = JobManager(
        tmp_path,
        tmp_path / "products",
        REPO_WORKFLOW,
        backend="modal",
        modal_backend=fake_modal,
    )
    jid, jdir = jm.create_job_directory("p1", "JOB_DONE_CALL")
    (jdir / "pr1").mkdir(parents=True, exist_ok=True)
    jm.save_job_report(
        jid,
        {
            "job_id": jid,
            "product_id": "p1",
            "backend": "modal",
            "status": "interrupted",
            "prompts": [
                {
                    "prompt_id": "pr1",
                    "status": "interrupted_waiting_for_modal",
                    "seed": 77,
                    "modal_call_id": "fc-done",
                }
            ],
        },
    )
    fake_modal.get_call_status.return_value = (
        "completed",
        _make_remote_payload("p1", "pr1", ("1x1", "4x5", "9x16")),
    )
    rep = jm.run_product(
        product_id="p1",
        reference_images=refs,
        prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
        resume_job_id=jid,
    )
    assert rep["status"] == "completed"
    assert rep["prompts"][0]["recovered_existing_modal_call"] is True
    fake_modal.spawn_prompt.assert_not_called()
    fake_modal.wait_for_call.assert_not_called()


def test_job_manager_modal_keyboard_interrupt_preserves_call_id(tmp_path: Path) -> None:
    refs = _make_refs(tmp_path)
    fake_modal = MagicMock(app_name="test-app", gpu="A10")
    fake_modal.spawn_prompt.return_value = "fc-inflight"
    fake_modal.wait_for_call.side_effect = KeyboardInterrupt()

    jm = JobManager(
        tmp_path,
        tmp_path / "products",
        REPO_WORKFLOW,
        backend="modal",
        modal_backend=fake_modal,
    )
    with pytest.raises(KeyboardInterrupt):
        jm.run_product(
            product_id="p1",
            reference_images=refs,
            prompts=[{"id": "pr1", "enabled": True, "prompt": "studio"}],
            job_id="JOB_MKBD",
        )

    saved = jm._read_job_report("JOB_MKBD")
    assert saved["status"] == "interrupted"
    assert saved["prompts"][0]["modal_call_id"] == "fc-inflight"
    assert saved["prompts"][0]["status"] == "interrupted_waiting_for_modal"


def test_batch_backend_metadata_and_mismatch_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(main, "PRODUCTS_DIRECTORY", tmp_path / "products")
    monkeypatch.setattr(main, "BATCHES_DIRECTORY", tmp_path / "logs" / "batches")
    _make_refs(tmp_path, "p1")
    (tmp_path / "products" / "p1" / "prompts.json").write_text(
        json.dumps({"prompts": [{"id": "pr1", "enabled": True, "prompt": "studio"}]}),
        encoding="utf-8",
    )

    batch = main.new_batch(backend="modal")
    assert batch["backend"] == "modal"
    main.atomic_save(main.batch_path(batch["batch_id"]), batch)

    with pytest.raises(ValueError, match="uses backend 'modal', not 'local'"):
        main.run_batch(
            argparse.Namespace(batch=False, resume_batch=batch["batch_id"], backend="local"),
            MagicMock(),
        )

    bad_path = main.batch_path("B_BAD_BACKEND")
    main.atomic_save(
        bad_path,
        {
            "batch_id": "B_BAD_BACKEND",
            "backend": "invalid",
            "products": [{"product_id": "p1", "job_id": "J1"}],
        },
    )
    with pytest.raises(ValueError, match="Invalid batch backend"):
        main.load_batch("B_BAD_BACKEND")

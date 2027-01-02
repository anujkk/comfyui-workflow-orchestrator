"""Tests for batch orchestration in main.py."""

from __future__ import annotations

import argparse
import json
import struct
import zlib
from pathlib import Path

import pytest

import main


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


PNG_BYTES = (
    b"\x89PNG\r\n\x1a\n"
    + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0))
    + _png_chunk(b"IDAT", zlib.compress(b"\x00\xff\x00\x00"))
    + _png_chunk(b"IEND", b"")
)


def _write_png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)


def _make_product(root: Path, product_id: str) -> None:
    images_dir = root / "products" / product_id / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for view in ("front", "three_quarter", "back", "side"):
        _write_png(images_dir / f"{product_id}_{view}.png")
    (root / "products" / product_id / "prompts.json").write_text(
        json.dumps(
            {
                "prompts": [
                    {
                        "id": "prompt_001",
                        "name": "Test",
                        "enabled": True,
                        "prompt": "studio photograph",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )


class _FakeManager:
    def __init__(self, fail: Exception | None = None) -> None:
        self.calls: list[tuple[str, str | None, str | None]] = []
        self.fail = fail

    def find_valid_aspect_outputs(
        self, prompt_dir: Path, product_id: str, prompt_id: str
    ) -> dict[str, list[str]]:
        return {
            aspect: (
                [str(prompt_dir / f"{product_id}_{prompt_id}_{aspect}.png")]
                if (prompt_dir / f"{product_id}_{prompt_id}_{aspect}.png").is_file()
                else []
            )
            for aspect in ("1x1", "4x5", "9x16")
        }

    def run_product(self, **kwargs: object) -> dict[str, object]:
        product_id = str(kwargs["product_id"])
        job_id = kwargs.get("job_id")
        resume_job_id = kwargs.get("resume_job_id")
        self.calls.append((product_id, job_id, resume_job_id))  # type: ignore[arg-type]
        if self.fail is not None:
            raise self.fail
        return {
            "product_id": product_id,
            "job_id": job_id or resume_job_id,
            "status": "completed",
            "completed_prompts": 1,
            "prompt_count": 1,
            "prompts": [],
        }


def _patch_dirs(monkeypatch: pytest.MonkeyPatch, root: Path) -> None:
    monkeypatch.setattr(main, "PROJECT_ROOT", root)
    monkeypatch.setattr(main, "PRODUCTS_DIRECTORY", root / "products")
    monkeypatch.setattr(main, "BATCHES_DIRECTORY", root / "logs" / "batches")


@pytest.mark.parametrize("bad", ["", "   ", ".", "..", "a/b", "a\\b", 123, None])
def test_safe_id_rejects_invalid(bad: object) -> None:
    with pytest.raises(ValueError):
        main.safe_id(bad, "id")


def test_safe_id_strips_valid() -> None:
    assert main.safe_id("  product_001  ", "id") == "product_001"


def test_new_batch_assigns_unique_child_ids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dirs(monkeypatch, tmp_path)
    for pid in ("p1", "p2", "p3"):
        _make_product(tmp_path, pid)

    batch = main.new_batch()
    assert len(batch["products"]) == main.MAX_PRODUCTS
    job_ids = [p["job_id"] for p in batch["products"]]
    assert len(job_ids) == len(set(job_ids))


@pytest.mark.parametrize(
    "statuses,expected",
    [
        (["completed", "completed"], "completed"),
        (["completed", "failed"], "completed_with_errors"),
        (["failed", "pending"], "failed"),
        (["completed", "running"], "running"),
        (["completed", "interrupted"], "interrupted"),
        (["pending", "pending"], "pending"),
    ],
)
def test_update_batch_status(statuses: list[str], expected: str) -> None:
    report = {"products": [{"status": s} for s in statuses]}
    main.update_batch_status(report)
    assert report["status"] == expected


@pytest.mark.parametrize(
    "payload",
    [
        "{not json",
        "[]",
        json.dumps({"batch_id": "B1", "products": {}}),
        json.dumps({"batch_id": "B1", "products": ["not-a-dict"]}),
        json.dumps(
            {
                "batch_id": "B1",
                "products": [{"product_id": "p1", "job_id": "J1", "status": 123}],
            }
        ),
        json.dumps(
            {"batch_id": "B1", "products": [{"product_id": "p1/bad", "job_id": "J1"}]}
        ),
        json.dumps(
            {
                "batch_id": "B1",
                "products": [
                    {"product_id": "p1", "job_id": "J1"},
                    {"product_id": "p2", "job_id": "J1"},
                ],
            }
        ),
    ],
)
def test_load_batch_rejects_malformed_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload: str
) -> None:
    _patch_dirs(monkeypatch, tmp_path)
    bp = tmp_path / "logs" / "batches" / "B1" / "batch_report.json"
    bp.parent.mkdir(parents=True, exist_ok=True)
    bp.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError):
        main.load_batch("B1")


def test_run_batch_isolates_corrupt_child_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dirs(monkeypatch, tmp_path)
    _make_product(tmp_path, "p1")
    _make_product(tmp_path, "p2")
    main.atomic_save(
        tmp_path / "logs" / "batches" / "B1" / "batch_report.json",
        {
            "batch_id": "B1",
            "status": "interrupted",
            "products": [
                {"product_id": " p1 ", "job_id": " J1 ", "status": "completed"},
                {"product_id": "p2", "job_id": "J2", "status": "pending"},
            ],
        },
    )
    cp1 = tmp_path / "logs" / "jobs" / "J1" / "job_report.json"
    cp1.parent.mkdir(parents=True, exist_ok=True)
    cp1.write_text("{corrupt", encoding="utf-8")

    mgr = _FakeManager()
    rc = main.run_batch(argparse.Namespace(batch=False, resume_batch="B1"), mgr)
    assert rc == 1
    assert mgr.calls == [("p2", "J2", None)]
    report = main.load_batch("B1")
    assert report["status"] == "completed_with_errors"
    assert report["products"][0]["status"] == "failed"
    assert report["products"][1]["status"] == "completed"


def test_run_batch_verifies_disk_before_skipping_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dirs(monkeypatch, tmp_path)
    _make_product(tmp_path, "p1")
    main.atomic_save(
        tmp_path / "logs" / "batches" / "B2" / "batch_report.json",
        {
            "batch_id": "B2",
            "status": "completed",
            "products": [
                {
                    "product_id": "p1",
                    "job_id": "J10",
                    "status": "completed",
                    "finished_at": "2027-01-01T00:00:00+00:00",
                }
            ],
        },
    )
    main.atomic_save(
        tmp_path / "logs" / "jobs" / "J10" / "job_report.json",
        {
            "job_id": "J10",
            "product_id": "p1",
            "status": "completed",
            "prompt_count": 1,
            "prompts": [{"prompt_id": "prompt_001", "status": "completed"}],
        },
    )
    pdir = tmp_path / "products" / "p1" / "output" / "J10" / "prompt_001"
    for aspect in ("1x1", "4x5", "9x16"):
        _write_png(pdir / f"p1_prompt_001_{aspect}.png")

    mgr = _FakeManager()
    rc = main.run_batch(argparse.Namespace(batch=False, resume_batch="B2"), mgr)
    assert rc == 0
    assert mgr.calls == []
    assert main.load_batch("B2")["products"][0]["finished_at"] == (
        "2027-01-01T00:00:00+00:00"
    )

    # Remove one PNG -> must resume child job
    (pdir / "p1_prompt_001_9x16.png").unlink()
    rc2 = main.run_batch(argparse.Namespace(batch=False, resume_batch="B2"), mgr)
    assert rc2 == 0
    assert mgr.calls == [("p1", None, "J10")]


def test_run_batch_syncs_child_counts_on_failure_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _patch_dirs(monkeypatch, tmp_path)
    _make_product(tmp_path, "p1")
    main.atomic_save(
        tmp_path / "logs" / "batches" / "B3" / "batch_report.json",
        {
            "batch_id": "B3",
            "status": "running",
            "products": [{"product_id": "p1", "job_id": "J30", "status": "running"}],
        },
    )
    main.atomic_save(
        tmp_path / "logs" / "jobs" / "J30" / "job_report.json",
        {
            "job_id": "J30",
            "product_id": "p1",
            "status": "failed",
            "completed_prompts": 1,
            "prompt_count": 2,
            "prompts": [],
        },
    )

    rc = main.run_batch(
        argparse.Namespace(batch=False, resume_batch="B3"),
        _FakeManager(fail=RuntimeError("boom")),
    )
    assert rc == 1
    item = main.load_batch("B3")["products"][0]
    assert item["status"] == "failed"
    assert item["completed_prompts"] == 1
    assert item["prompt_count"] == 2

    with pytest.raises(KeyboardInterrupt):
        main.run_batch(
            argparse.Namespace(batch=False, resume_batch="B3"),
            _FakeManager(fail=KeyboardInterrupt()),
        )
    item2 = main.load_batch("B3")["products"][0]
    assert item2["status"] == "interrupted"
    assert item2["completed_prompts"] == 1
    assert item2["prompt_count"] == 2

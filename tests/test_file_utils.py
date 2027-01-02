"""Tests for modules.file_utils (atomic JSON writes and PNG integrity checks)."""

from __future__ import annotations

import json
import struct
import zlib
from pathlib import Path

from modules.file_utils import atomic_write_json, is_valid_png_bytes, is_valid_png_file


def _chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def make_valid_png_bytes() -> bytes:
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\xff\x00\x00")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def test_atomic_write_json_leaves_no_tmp(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "report.json"
    atomic_write_json(target, {"status": "completed", "label": "café"})
    assert json.loads(target.read_text(encoding="utf-8")) == {
        "status": "completed",
        "label": "café",
    }
    assert list(target.parent.glob("*.tmp")) == []


def test_valid_png_bytes_and_file(tmp_path: Path) -> None:
    raw = make_valid_png_bytes()
    assert is_valid_png_bytes(raw) is True
    path = tmp_path / "ok.png"
    path.write_bytes(raw)
    assert is_valid_png_file(path) is True


def test_invalid_png_variants(tmp_path: Path) -> None:
    raw = make_valid_png_bytes()

    # Truncated before IEND completes
    assert is_valid_png_bytes(raw[:-4]) is False
    # Corrupted CRC
    bad_crc = raw[:-1] + bytes([raw[-1] ^ 0xFF])
    assert is_valid_png_bytes(bad_crc) is False
    # Trailing garbage after IEND
    assert is_valid_png_bytes(raw + b"extra") is False
    # Missing IDAT
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    no_idat = b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IEND", b"")
    assert is_valid_png_bytes(no_idat) is False
    # Wrong magic / fake padding / non-bytes
    assert is_valid_png_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 48) is False
    assert is_valid_png_bytes("not bytes") is False

    # Missing file
    assert is_valid_png_file(tmp_path / "missing.png") is False

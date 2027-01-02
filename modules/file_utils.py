"""Shared filesystem helpers: atomic JSON persistence and PNG integrity checks."""

from __future__ import annotations

import json
import struct
import zlib
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_CHUNK_READ_SIZE = 65536


def atomic_write_json(path: str | Path, data: Any) -> Path:
    """Write JSON to a sibling temporary file, then replace the target path."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    temp.replace(target)
    return target


def _validate_png_stream(stream: BinaryIO) -> bool:
    """Validate PNG signature, chunk structure (IHDR/IDAT/IEND), and chunk CRCs."""
    if stream.read(8) != PNG_SIGNATURE:
        return False

    seen_ihdr = False
    seen_idat = False
    seen_iend = False

    while True:
        header = stream.read(8)
        if not header:
            break
        if len(header) != 8:
            return False

        length = struct.unpack(">I", header[:4])[0]
        chunk_type = header[4:8]

        if not seen_ihdr:
            if chunk_type != b"IHDR" or length != 13:
                return False
            seen_ihdr = True
        elif seen_iend:
            # Unexpected trailing data after IEND chunk.
            return False

        if chunk_type == b"IDAT":
            seen_idat = True
        elif chunk_type == b"IEND":
            if length != 0:
                return False
            seen_iend = True

        crc = zlib.crc32(chunk_type)
        remaining = length
        while remaining > 0:
            block = stream.read(min(_CHUNK_READ_SIZE, remaining))
            if not block:
                return False
            crc = zlib.crc32(block, crc)
            remaining -= len(block)

        expected_crc_bytes = stream.read(4)
        if len(expected_crc_bytes) != 4:
            return False
        expected_crc = struct.unpack(">I", expected_crc_bytes)[0]
        if (crc & 0xFFFFFFFF) != expected_crc:
            return False

    return seen_ihdr and seen_idat and seen_iend


def is_valid_png_bytes(data: Any) -> bool:
    """Return True if data is a structurally valid, CRC-checked PNG byte buffer."""
    if not isinstance(data, (bytes, bytearray)) or len(data) < 45:
        return False
    return _validate_png_stream(BytesIO(data))


def is_valid_png_file(path: str | Path) -> bool:
    """Return True if path exists and contains a structurally valid, CRC-checked PNG."""
    file_path = Path(path)
    try:
        if file_path.stat().st_size < 45:
            return False
        with file_path.open("rb") as file:
            return _validate_png_stream(file)
    except OSError:
        return False

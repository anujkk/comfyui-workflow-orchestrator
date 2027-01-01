"""Tests for modules.product."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from modules.product import (
    ProductError,
    discover_products,
    get_product_directory,
    load_prompts,
    load_reference_images,
)


def _create_product(
    root: Path,
    product_id: str,
    prompts_payload: object | None = None,
    views: tuple[str, ...] = ("front", "three_quarter", "back", "side"),
) -> Path:
    product_dir = root / product_id
    images_dir = product_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    for view in views:
        (images_dir / f"{product_id}_{view}.png").write_bytes(b"placeholder")
    if prompts_payload is not None:
        (product_dir / "prompts.json").write_text(
            json.dumps(prompts_payload), encoding="utf-8"
        )
    return product_dir


def test_discover_products_sorted_and_ignores_hidden(tmp_path: Path) -> None:
    (tmp_path / "product_002").mkdir()
    (tmp_path / "product_001").mkdir()
    (tmp_path / ".hidden").mkdir()
    (tmp_path / "notes.txt").write_text("ignore", encoding="utf-8")

    assert discover_products(tmp_path) == ["product_001", "product_002"]


def test_discover_products_invalid_root(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_products(tmp_path / "missing")

    file_path = tmp_path / "file.txt"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        discover_products(file_path)


def test_get_product_directory_guards_traversal(tmp_path: Path) -> None:
    _create_product(tmp_path, "product_001")
    resolved = get_product_directory(tmp_path, "product_001")
    assert resolved == (tmp_path / "product_001").resolve()

    for bad_id in (".", "..", "../product_001", "a/b"):
        with pytest.raises(ValueError):
            get_product_directory(tmp_path, bad_id)

    with pytest.raises(FileNotFoundError):
        get_product_directory(tmp_path, "product_999")


def test_load_reference_images_valid_and_missing(tmp_path: Path) -> None:
    _create_product(tmp_path, "product_001")
    refs = load_reference_images(tmp_path, "product_001")
    assert set(refs) == {"front", "three_quarter", "back", "side"}
    assert all(path.is_file() for path in refs.values())

    _create_product(tmp_path, "product_002", views=("front", "back"))
    with pytest.raises(ProductError, match="Missing reference image"):
        load_reference_images(tmp_path, "product_002")

    no_images = tmp_path / "product_003"
    no_images.mkdir()
    with pytest.raises(FileNotFoundError):
        load_reference_images(tmp_path, "product_003")


def test_load_prompts_filters_enabled_and_normalizes(tmp_path: Path) -> None:
    _create_product(
        tmp_path,
        "product_001",
        prompts_payload={
            "prompts": [
                {"id": " prompt_001 ", "name": "Studio", "prompt": "  clean shot  "},
                {"id": "prompt_002", "enabled": False, "prompt": "disabled shot"},
                {"id": "prompt_003", "enabled": True, "prompt": "lifestyle"},
            ]
        },
    )

    enabled = load_prompts(tmp_path, "product_001", enabled_only=True)
    assert [item["id"] for item in enabled] == ["prompt_001", "prompt_003"]
    assert enabled[0]["prompt"] == "clean shot"
    assert enabled[0]["enabled"] is True

    all_prompts = load_prompts(tmp_path, "product_001", enabled_only=False)
    assert len(all_prompts) == 3


def test_load_prompts_invalid_json(tmp_path: Path) -> None:
    pdir = _create_product(tmp_path, "product_001")
    (pdir / "prompts.json").write_text("{bad json", encoding="utf-8")
    with pytest.raises(ProductError, match="Invalid JSON"):
        load_prompts(tmp_path, "product_001")


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {},
        {"prompts": "not-a-list"},
        {"prompts": ["not-a-dict"]},
        {"prompts": [{"id": "", "prompt": "x"}]},
        {"prompts": [{"id": "p1", "prompt": "   "}]},
        {"prompts": [{"id": "p1", "prompt": "x", "enabled": "yes"}]},
        {"prompts": [{"id": "p1", "prompt": "x"}, {"id": "p1", "prompt": "y"}]},
        {"prompts": [{"id": "bad/id", "prompt": "x"}]},
        {"prompts": [{"id": "..", "prompt": "x"}]},
        {"prompts": [{"id": "p1", "enabled": False, "prompt": "x"}]},
    ],
)
def test_load_prompts_rejects_invalid_configs(tmp_path: Path, payload: object) -> None:
    _create_product(tmp_path, "product_001", prompts_payload=payload)
    with pytest.raises(ProductError):
        load_prompts(tmp_path, "product_001", enabled_only=True)

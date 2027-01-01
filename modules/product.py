"""
Product discovery, prompt loading, and reference-image validation.

This module reads the project structure:
    products/<product-id>/
        images/
            product_<id>_front.png
            product_<id>_three_quarter.png
            product_<id>_back.png
            product_<id>_side.png
        prompts.json
        output/

It does not upload images or communicate with ComfyUI.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


REFERENCE_IMAGE_SUFFIXES = (
    "front",
    "three_quarter",
    "back",
    "side",
)


class ProductError(RuntimeError):
    """Raised when product data or reference images are invalid."""


def discover_products(products_directory: str | Path) -> list[str]:
    """Return product folder names, sorted alphabetically."""
    root = Path(products_directory)

    if not root.exists():
        raise FileNotFoundError(f"Products directory not found: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"Products path is not a directory: {root}")

    return sorted(
        child.name
        for child in root.iterdir()
        if child.is_dir() and not child.name.startswith(".")
    )


def get_product_directory(
    products_directory: str | Path,
    product_id: str,
) -> Path:
    """Resolve and validate a product directory directly under products/."""
    root = Path(products_directory).resolve()
    product_dir = (root / product_id).resolve()

    if product_dir.parent != root:
        raise ValueError(f"Invalid product ID/path: {product_id!r}")
    if not product_dir.is_dir():
        raise FileNotFoundError(f"Product directory not found: {product_dir}")

    return product_dir


def load_reference_images(
    products_directory: str | Path,
    product_id: str,
) -> dict[str, Path]:
    """
    Find and validate the four expected product reference images.

    Returns a mapping suitable for later upload:
        {
            "front": Path(...),
            "three_quarter": Path(...),
            "back": Path(...),
            "side": Path(...)
        }
    """
    product_dir = get_product_directory(products_directory, product_id)
    images_dir = product_dir / "images"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    expected = {
        "front": f"{product_id}_front.png",
        "three_quarter": f"{product_id}_three_quarter.png",
        "back": f"{product_id}_back.png",
        "side": f"{product_id}_side.png",
    }

    reference_images: dict[str, Path] = {}
    missing: list[str] = []

    for view, filename in expected.items():
        image_path = images_dir / filename
        if image_path.is_file():
            reference_images[view] = image_path
        else:
            missing.append(filename)

    if missing:
        raise ProductError(
            f"Missing reference image(s) for {product_id}: "
            + ", ".join(missing)
        )

    return reference_images


def load_prompts(
    products_directory: str | Path,
    product_id: str,
    enabled_only: bool = True,
) -> list[dict[str, Any]]:
    """
    Load and validate prompts.json for one product.

    Expected structure:
        {
            "prompts": [
                {
                    "id": "prompt_001",
                    "name": "Luxury Bathroom Vanity",
                    "enabled": true,
                    "prompt": "..."
                }
            ]
        }
    """
    product_dir = get_product_directory(products_directory, product_id)
    prompts_path = product_dir / "prompts.json"

    if not prompts_path.is_file():
        raise FileNotFoundError(f"Prompts file not found: {prompts_path}")

    try:
        with prompts_path.open("r", encoding="utf-8") as file:
            data = json.load(file)
    except json.JSONDecodeError as exc:
        raise ProductError(
            f"Invalid JSON in {prompts_path} "
            f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
        ) from exc

    if not isinstance(data, dict):
        raise ProductError("prompts.json root must be a JSON object.")

    prompts = data.get("prompts")
    if not isinstance(prompts, list):
        raise ProductError("prompts.json must contain a 'prompts' array.")

    validated: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    for index, item in enumerate(prompts):
        if not isinstance(item, dict):
            raise ProductError(f"Prompt entry at index {index} must be an object.")

        prompt_id = item.get("id")
        prompt_text = item.get("prompt")
        enabled = item.get("enabled", True)

        if not isinstance(prompt_id, str) or not prompt_id.strip():
            raise ProductError(
                f"Prompt entry at index {index} has a missing or invalid 'id'."
            )
        prompt_id = prompt_id.strip()
        if prompt_id in {".", ".."} or re.search(r'[<>:"/\\|?*\x00-\x1f]', prompt_id):
            raise ProductError(
                f"Prompt ID {prompt_id!r} contains characters that are not allowed."
            )

        if prompt_id in seen_ids:
            raise ProductError(f"Duplicate prompt ID: {prompt_id}")
        seen_ids.add(prompt_id)

        if not isinstance(prompt_text, str) or not prompt_text.strip():
            raise ProductError(
                f"Prompt {prompt_id!r} has a missing or empty 'prompt'."
            )

        if not isinstance(enabled, bool):
            raise ProductError(
                f"'enabled' for prompt {prompt_id!r} must be true or false."
            )

        normalized = dict(item)
        normalized["id"] = prompt_id
        normalized["prompt"] = prompt_text.strip()
        normalized["enabled"] = enabled

        if not enabled_only or enabled:
            validated.append(normalized)

    if enabled_only and not validated:
        raise ProductError(
            f"No enabled prompts found in {prompts_path}."
        )

    return validated


def load_product(
    products_directory: str | Path,
    product_id: str,
    enabled_prompts_only: bool = True,
) -> dict[str, Any]:
    """Load all required input data for a product."""
    product_dir = get_product_directory(products_directory, product_id)

    return {
        "product_id": product_id,
        "product_directory": product_dir,
        "images_directory": product_dir / "images",
        "output_directory": product_dir / "output",
        "reference_images": load_reference_images(
            products_directory, product_id
        ),
        "prompts": load_prompts(
            products_directory,
            product_id,
            enabled_only=enabled_prompts_only,
        ),
    }

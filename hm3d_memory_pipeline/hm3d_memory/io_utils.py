from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import yaml
from PIL import Image


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML object in {path}, got {type(data).__name__}.")
    return data


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_rgb_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image.astype(np.uint8)).save(path)


def save_depth_image(path: Path, depth: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    finite_mask = np.isfinite(depth)
    if not np.any(finite_mask):
        normalized = np.zeros_like(depth, dtype=np.uint8)
    else:
        clipped = depth.copy()
        max_depth = float(np.max(clipped[finite_mask]))
        min_depth = float(np.min(clipped[finite_mask]))
        clipped[~finite_mask] = max_depth
        scale = max(max_depth - min_depth, 1e-6)
        normalized = ((clipped - min_depth) / scale * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(normalized).save(path)


def path_to_str(path: Path | None) -> str | None:
    return None if path is None else str(path)

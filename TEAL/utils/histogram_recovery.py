"""Utilities for recovering from partial/corrupted TEAL histogram artifacts."""

from __future__ import annotations

import json
import os
import shutil
from typing import List, Optional


def _load_num_hidden_layers(model_ref: str) -> Optional[int]:
    config_path = os.path.join(model_ref, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except Exception:  # pylint: disable=broad-except
        return None

    value = config.get("num_hidden_layers")
    if isinstance(value, int) and value > 0:
        return value
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return None
    return parsed if parsed > 0 else None


def find_missing_histogram_files(model_ref: str, hist_dir: str) -> List[str]:
    """Return missing expected histogram files.

    For local model directories with config.json, validate all per-layer files.
    Otherwise, use a conservative probe path as a fallback.
    """
    num_layers = _load_num_hidden_layers(model_ref)
    if num_layers is None:
        probe_mlp = os.path.join(hist_dir, "layer-0", "mlp", "histograms.pt")
        probe_attn = os.path.join(hist_dir, "layer-0", "self_attn", "histograms.pt")
        missing = []
        if not os.path.isfile(probe_mlp):
            missing.append(probe_mlp)
        if not os.path.isfile(probe_attn):
            missing.append(probe_attn)
        return missing

    missing: List[str] = []
    for layer_idx in range(num_layers):
        mlp_hist = os.path.join(hist_dir, f"layer-{layer_idx}", "mlp", "histograms.pt")
        attn_hist = os.path.join(hist_dir, f"layer-{layer_idx}", "self_attn", "histograms.pt")
        if not os.path.isfile(mlp_hist):
            missing.append(mlp_hist)
        if not os.path.isfile(attn_hist):
            missing.append(attn_hist)
    return missing


def summarize_missing_files(missing: List[str], max_items: int = 3) -> str:
    if not missing:
        return ""
    preview = ", ".join(missing[:max_items])
    remaining = len(missing) - max_items
    if remaining > 0:
        preview = f"{preview}, ... (+{remaining} more)"
    return preview


def is_histogram_related_error(exc: Exception, hist_dir: str) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    msg = str(exc).lower()
    return "histogram" in msg or "histograms.pt" in msg or hist_dir.lower() in msg


def remove_histogram_dir(hist_dir: str) -> None:
    if os.path.isdir(hist_dir):
        shutil.rmtree(hist_dir, ignore_errors=True)

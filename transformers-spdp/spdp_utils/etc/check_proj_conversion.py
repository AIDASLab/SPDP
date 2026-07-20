#!/usr/bin/env python
"""Utility to validate projector conversion helpers.

This script fabricates a tiny checkpoint with attention and MLP projector
weights, runs the conversion pipeline with the dummy converter (CPU-friendly),
and checks that the projected weights are replaced with sparse (compressed)
entries while bias handling behaves as expected.
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import Dict, Iterable

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from spdp_utils.tools import hooks
from spdp_utils.tools.edit_proj_weights import process_single_file


ATTN_PREFIX = "model.layers.0.self_attn"
MLP_PREFIX = "model.layers.0.mlp"
EXPECTED_PROJECTIONS = {
    ATTN_PREFIX: ("q_proj", "k_proj", "v_proj", "o_proj"),
    MLP_PREFIX: ("gate_proj", "up_proj", "down_proj"),
}
COMPRESSED_SUFFIXES = {"compressed_val", "bitmap", "tile_offset"}


def _build_dummy_state_dict() -> Dict[str, torch.Tensor]:
    """Create a toy state_dict with projector weights/biases."""

    sd: Dict[str, torch.Tensor] = {}
    weight_shape = (64, 64)
    bias_shape = (weight_shape[0],)

    for prefix, projections in EXPECTED_PROJECTIONS.items():
        for proj in projections:
            base = f"{prefix}.{proj}"
            sd[f"{base}.weight"] = torch.arange(
                weight_shape[0] * weight_shape[1], dtype=torch.float16
            ).view(weight_shape)
            sd[f"{base}.bias"] = torch.arange(bias_shape[0], dtype=torch.float16)

    # include non-projector key to ensure passthrough
    sd["model.layers.0.layernorm.weight"] = torch.ones(128, dtype=torch.float32)
    return sd


def _assert_converted_keys(
    sd: Dict[str, torch.Tensor],
    projections: Iterable[str],
    *,
    bias_expected: bool,
) -> None:
    for proj in projections:
        base = proj
        for suffix in COMPRESSED_SUFFIXES:
            key = f"{base}.{suffix}"
            assert key in sd, f"Missing compressed tensor: {key}"
        dense_key = f"{base}.weight"
        assert dense_key not in sd, f"Dense weight unexpectedly present: {dense_key}"
        bias_key = f"{base}.bias"
        if bias_expected:
            assert bias_key in sd, f"Bias dropped unexpectedly: {bias_key}"
        else:
            assert bias_key not in sd, f"Bias kept unexpectedly: {bias_key}"


def _format_projection_keys(prefix: str) -> Iterable[str]:
    return [f"{prefix}.{proj}" for proj in EXPECTED_PROJECTIONS[prefix]]


def run_single(drop_bias: bool) -> None:
    sd = _build_dummy_state_dict()

    with tempfile.TemporaryDirectory() as tmpdir:
        infile = os.path.join(tmpdir, "model.bin")
        outfile = os.path.join(tmpdir, "model_out.bin")
        torch.save(sd, infile)

        process_single_file(
            infile,
            outfile,
            drop_bias=drop_bias,
            converter=hooks.dummy_convert,
            device=torch.device("cpu"),
        )

        converted = torch.load(outfile, map_location="cpu")
        # untouched key should remain exactly once
        assert "model.layers.0.layernorm.weight" in converted

        for prefix in EXPECTED_PROJECTIONS:
            formatted = _format_projection_keys(prefix)
            _assert_converted_keys(
                converted,
                formatted,
                bias_expected=not drop_bias,
            )

    print(f"[ok] drop_bias={drop_bias} -> {len(converted)} keys")


def main() -> None:
    run_single(drop_bias=False)
    run_single(drop_bias=True)
    print("All projector conversion checks passed.")


if __name__ == "__main__":
    main()

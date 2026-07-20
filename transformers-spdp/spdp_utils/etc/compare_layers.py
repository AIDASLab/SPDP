#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
usage

python compare_layers.py \
  --sparse-model-dir ../llama2_out/Llama-2-7B-hf-spdp \
  --dense-model meta-llama/Llama-2-7b-hf \
  --device cuda \
  --dtype float16 \
  --prompt   "You are a very helpful assistant. Answer concisely.\n User : Please explain about what attention is in the transformers.\n Assistant : " \
  --max-seq-len 256 \
  --csv-dir ./proj_csv \
  --csv-fmt "%.6e"

This script compares a sparse model vs a dense model and dumps per-layer linear outputs
for layers 0,1,2 only:
  - Attention: q_proj, k_proj, v_proj, o_proj
  - FFN:       down_proj

CSV layout: input [B,S,H] (or [..., H]) → saved as [(∏leading), H] float32.
Each CSV has a sidecar .meta.json with shape and tag info.
"""

from __future__ import annotations
import argparse
import importlib
import json
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

HookKey = Tuple[int, str]  # (layer_idx, tag)


# ----------------------------
# Import & model loading utils
# ----------------------------

def _import_from_path(qualified_path: str):
    """Import 'pkg.mod:Attr' or 'pkg.mod.Attr' and return the attribute object."""
    if ":" in qualified_path:
        module_name, attr = qualified_path.split(":", 1)
    else:
        module_name, attr = qualified_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def resolve_model_dir(base: Path) -> Path:
    """If base contains config.json, return base; else try a single child containing config.json."""
    if (base / "config.json").is_file():
        return base
    cands = [c for c in base.iterdir() if c.is_dir() and (c / "config.json").is_file()]
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(
        f"Could not locate a converted checkpoint under {base!s}. "
        "Point --sparse-model-dir directly to a folder containing config.json, "
        "or ensure exactly one converted checkpoint exists."
    )


def load_sparse_or_dense(model_dir: Path,
                         dtype: torch.dtype,
                         force_dense: bool = False) -> nn.Module:
    """
    Load sparse LLaMA (custom class from config 'auto_map') or fall back to dense AutoModel.
    The sparse model class name can be provided via:
      - config['spdp_model_class'] with auto_map['AutoModelForCausalLM']
      - or a hardcoded default path if auto_map entry is unavailable.
    """
    config = AutoConfig.from_pretrained(model_dir)
    if force_dense:
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)

    cfg = config.to_dict()
    sparse_class_name = cfg.get("spdp_model_class")
    if not sparse_class_name:
        # If not a converted sparse checkpoint, just load as dense baseline.
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)

    auto_map = cfg.get("auto_map") or {}
    target_entry: Optional[str] = None
    if isinstance(auto_map, dict):
        entry = auto_map.get("AutoModelForCausalLM")
        if isinstance(entry, str):
            target_entry = entry
        elif isinstance(entry, list):
            for item in reversed(entry):
                if isinstance(item, str):
                    target_entry = item
                    break

    if target_entry is None:
        # Fallback path; adjust if your sparse class is placed elsewhere.
        target_entry = f"transformers.models.llama.modeling_llama_sparse.{sparse_class_name}"

    sparse_cls = _import_from_path(target_entry)
    return sparse_cls.from_pretrained(model_dir, dtype=dtype)


# ----------------------------
# Tokenization helper
# ----------------------------

def build_inputs(prompt: str, device: str,
                 sparse_dir: Path, dense_model_id: str,
                 max_seq_len: Optional[int]) -> Dict[str, torch.Tensor]:
    """Prefer tokenizer from sparse_dir; if it fails, fallback to dense_model_id."""
    try:
        tok = AutoTokenizer.from_pretrained(sparse_dir, use_fast=False)
    except Exception:
        tok = AutoTokenizer.from_pretrained(dense_model_id, use_fast=False)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    enc = tok(prompt, return_tensors="pt")
    if max_seq_len is not None:
        for k in ("input_ids", "attention_mask"):
            if k in enc and enc[k].shape[1] > max_seq_len:
                enc[k] = enc[k][:, :max_seq_len]
    return {k: v.to(device) for k, v in enc.items()}


# ----------------------------
# Capture hooks
# ----------------------------

class Capture:
    """Store captured tensors per (layer_idx, tag). Always move to CPU promptly."""
    def __init__(self) -> None:
        self.data: Dict[HookKey, List[torch.Tensor]] = {}

    def add(self, key: HookKey, t: torch.Tensor):
        # Detach and move to CPU to minimize GPU memory usage during I/O
        tcpu = t.detach().to("cpu", non_blocking=True).contiguous()
        self.data.setdefault(key, []).append(tcpu)

    def cat_last_outputs(self) -> Dict[HookKey, torch.Tensor]:
        out: Dict[HookKey, torch.Tensor] = {}
        for k, lst in self.data.items():
            out[k] = lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)
        return out


def _register_hooks_upto3(model: nn.Module,
                          capture: Capture,
                          tags_to_hook: List[str]) -> List[torch.utils.hooks.RemovableHandle]:
    """
    Register forward hooks for requested projection names on transformer layers,
    but only for layers 0,1,2.
    """
    layers_parent = getattr(model, "model", None)
    if layers_parent is None or not hasattr(layers_parent, "layers"):
        raise AttributeError("Unexpected model structure: expected model.model.layers")
    layers = layers_parent.layers  # type: ignore[attr-defined]

    handles: List[torch.utils.hooks.RemovableHandle] = []
    for i, layer in enumerate(layers):
        if i >= 3:
            break  # capture only first three layers
        attn = layer.self_attn
        mlp  = layer.mlp

        modules = {
            "q_proj": getattr(attn, "q_proj", None),
            "k_proj": getattr(attn, "k_proj", None),
            "v_proj": getattr(attn, "v_proj", None),
            "o_proj": getattr(attn, "o_proj", None),
            "down_proj": getattr(mlp, "down_proj", None),
        }

        for tag, mod in modules.items():
            if mod is None or tag not in tags_to_hook:
                continue

            def make_hook(layer_idx: int, tag_name: str):
                def _hook(_module, _inp, out):
                    # Save module output tensor; handle tuple/list outputs defensively
                    if isinstance(out, torch.Tensor):
                        capture.add((layer_idx, tag_name), out)
                    else:
                        seq = out if isinstance(out, (tuple, list)) else [out]
                        for x in seq:
                            if isinstance(x, torch.Tensor):
                                capture.add((layer_idx, tag_name), x)
                                break
                return _hook

            handles.append(mod.register_forward_hook(make_hook(i, tag)))

    return handles


# ----------------------------
# CSV dump
# ----------------------------

def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def _tensor_to_2d_bsh(t: torch.Tensor) -> torch.Tensor:
    # Accept [B,S,H] (or higher rank with H as last dim) and flatten to [*, H]
    if t.dim() < 2:
        raise ValueError(f"Expected >=2D tensor, got {list(t.shape)}")
    H = t.shape[-1]
    return t.reshape(-1, H)


def _save_tensor_csv(t: torch.Tensor, meta: dict, out_csv: Path, float_fmt: str = "%.6e") -> None:
    arr2d = _tensor_to_2d_bsh(t).to(torch.float32).numpy()
    np.savetxt(out_csv, arr2d, delimiter=",", fmt=float_fmt)
    with open(out_csv.with_suffix(out_csv.suffix + ".meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


def dump_pair_to_csv(
    dense_out: Dict[HookKey, torch.Tensor],
    sparse_out: Dict[HookKey, torch.Tensor],
    tags: List[str],
    csv_dir: Path,
    float_fmt: str = "%.6e",
) -> None:
    """Dump both dense and sparse captured tensors for layers 0..2 and requested tags."""
    _ensure_dir(csv_dir)
    for i in range(3):
        for tag in tags:
            key = (i, tag)
            if key not in dense_out or key not in sparse_out:
                continue
            d = dense_out[key]
            s = sparse_out[key]
            if d.shape != s.shape:
                raise ValueError(f"Shape mismatch at {key}: {tuple(d.shape)} vs {tuple(s.shape)}")

            meta_common = {
                "layer": i,
                "tag": tag,
                "original_shape": list(d.shape),  # e.g., [B,S,H]
                "flatten_rule": "[..., H] -> [prod_of_leading_dims, H]",
                "dtype_saved": "float32",
            }
            _save_tensor_csv(
                d, {**meta_common, "model": "dense"},
                csv_dir / f"dense_L{i}_{tag}.csv",
                float_fmt=float_fmt,
            )
            _save_tensor_csv(
                s, {**meta_common, "model": "sparse"},
                csv_dir / f"sparse_L{i}_{tag}.csv",
                float_fmt=float_fmt,
            )


# ----------------------------
# Core
# ----------------------------

def run_dump(
    sparse_dir: Path,
    dense_model_id: str,
    device: str,
    dtype: torch.dtype,
    prompt: str,
    max_seq_len: Optional[int],
    csv_dir: Path,
    csv_fmt: str,
):
    # Build inputs once and reuse
    inputs = build_inputs(prompt, device, sparse_dir, dense_model_id, max_seq_len)

    # Load models
    dense_model  = AutoModelForCausalLM.from_pretrained(dense_model_id, dtype=dtype).to(device).eval()
    sparse_model = load_sparse_or_dense(sparse_dir, dtype=dtype, force_dense=False).to(device).eval()

    # Tags to capture (q/k/v/o + FFN down only)
    tags = ["q_proj", "k_proj", "v_proj", "o_proj", "down_proj"]

    # Capture & hooks (layers 0..2)
    cap_dense, cap_sparse = Capture(), Capture()
    h_dense  = _register_hooks_upto3(dense_model,  cap_dense,  tags)
    h_sparse = _register_hooks_upto3(sparse_model, cap_sparse, tags)

    # Forward once (dense then sparse to reduce residency overlap)
    with torch.inference_mode():
        _ = dense_model(**inputs)
    with torch.inference_mode():
        _ = sparse_model(**inputs)

    # Remove hooks
    for h in h_dense + h_sparse:
        h.remove()

    # Gather captured outputs
    dense_out  = cap_dense.cat_last_outputs()
    sparse_out = cap_sparse.cat_last_outputs()

    # Dump CSVs
    dump_pair_to_csv(
        dense_out=dense_out,
        sparse_out=sparse_out,
        tags=tags,
        csv_dir=csv_dir,
        float_fmt=csv_fmt,
    )


# ----------------------------
# CLI
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Compare sparse vs dense q/k/v/o and FFN(down_proj) for layers 0..2 to CSV.")
    p.add_argument("--sparse-model-dir", type=Path, required=True,
                   help="Directory of converted sparse checkpoint (contains config.json).")
    p.add_argument("--dense-model", type=str, default="meta-llama/Llama-2-7b-hf",
                   help="HF repo or local path for dense baseline.")
    p.add_argument("--device", type=str, default="cuda",
                   help="torch.device (e.g., cuda, cuda:0, cpu)")
    p.add_argument("--dtype", type=str, default="float16",
                   choices=["float16", "bfloat16", "float32"],
                   help="Computation dtype for both models.")
    p.add_argument("--prompt", type=str, default="Hello world.",
                   help="Single test prompt to drive a forward pass.")
    p.add_argument("--max-seq-len", type=int, default=None,
                   help="Optional: truncate to this many tokens.")
    p.add_argument("--csv-dir", type=Path, default=Path("./proj_csv"),
                   help="Directory to store CSV dumps.")
    p.add_argument("--csv-fmt", type=str, default="%.6e",
                   help="NumPy savetxt float format, e.g., '%.6e' or '%.8g'.")
    return p.parse_args()


def main():
    args = parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    sparse_dir = resolve_model_dir(args.sparse_model_dir)

    run_dump(
        sparse_dir=sparse_dir,
        dense_model_id=args.dense_model,
        device=args.device,
        dtype=dtype,
        prompt=args.prompt,
        max_seq_len=args.max_seq_len,
        csv_dir=args.csv_dir,
        csv_fmt=args.csv_fmt,
    )


if __name__ == "__main__":
    main()

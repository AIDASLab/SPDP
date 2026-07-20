# -*- coding: utf-8 -*-
# Unified dense/sparse model size accounting (parameters + buffers), no forward pass.
# - Detects sparse model class via spdp_model_class/auto_map and loads it.
# - Aggregates per-component / per-layer byte sizes across all named parameters and buffers.
"""
Usage:



"""
from __future__ import annotations
import argparse
import importlib
from pathlib import Path
from collections import defaultdict
from typing import Dict, Tuple

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# -----------------------------
# Human-readable bytes
# -----------------------------
def bytes_human(n: int) -> str:
    if n < 1000: return f"{n} B"
    if n < 1000**2: return f"{n/1e3:.3f} KB"
    if n < 1000**3: return f"{n/1e6:.3f} MB"
    return f"{n/1e9:.3f} GB"

# -----------------------------
# Logical dtype sizes
# -----------------------------
DTYPE_SIZE = {
    "float64": 8, "double": 8,
    "float32": 4, "fp32": 4, "float": 4,
    "bfloat16": 2, "bf16": 2,
    "float16": 2, "fp16": 2, "half": 2,
    "int8": 1, "uint8": 1, "byte": 1, "bool": 1,
    "int16": 2, "short": 2,
    "int32": 4, "int": 4,
    "int64": 8, "long": 8,
}

def logical_nbytes(t: torch.Tensor,
                   assume_dtype: str | None,
                   assume_fp_only: bool) -> int:
    """Compute logical storage bytes without mutating tensor dtype."""
    if assume_dtype:
        es = DTYPE_SIZE.get(assume_dtype.lower())
        if es is None:
            raise ValueError(f"Unknown assume-dtype: {assume_dtype}")
        if assume_fp_only and not t.is_floating_point():
            es = t.element_size()
        return t.numel() * es
    return t.numel() * t.element_size()

# -----------------------------
# Name parsing -> (layer_idx, component, kind)
# -----------------------------
def parse_layer_and_component(tensor_name: str) -> Tuple[int, str, str]:
    """
    Examples:
      'model.layers.3.self_attn.q_proj.weight'          -> (3, 'self_attn.q_proj', 'weight')
      'model.layers.7.mlp.down_proj.compressed_val'     -> (7, 'mlp.down_proj', 'compressed_val')
      'model.embed_tokens.weight'                       -> (-1, 'embed_tokens', 'weight')
      'lm_head.weight'                                  -> (-1, 'lm_head', 'weight')
    """
    parts = tensor_name.split(".")
    kind = parts[-1] if parts else ""

    for i in range(len(parts)-1):
        if parts[i] == "model" and i + 2 < len(parts) and parts[i+1] == "layers":
            try:
                layer_idx = int(parts[i+2])
                comp_parts = parts[i+3:-1]
                component = ".".join(comp_parts) if comp_parts else "<unknown>"
                return layer_idx, component, kind
            except ValueError:
                break

    # Non-layer
    if parts and parts[0] == "model":
        comp = ".".join(parts[1:-1]) if len(parts) > 2 else parts[0]
    else:
        comp = ".".join(parts[:-1]) if len(parts) > 1 else parts[0]
    component = comp if comp else "<root>"
    return -1, component, kind

# -----------------------------
# Sparse loader helpers (from your script)
# -----------------------------
def _import_from_path(qualified_path: str):
    """Return attribute referenced by 'pkg.module:attr' or 'pkg.module.attr'."""
    if ":" in qualified_path:
        module_name, attr = qualified_path.split(":", 1)
    else:
        module_name, attr = qualified_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)

def _resolve_model_dir(base: Path) -> Path:
    """Return a directory that contains config.json."""
    if (base / "config.json").is_file():
        return base
    candidates = [c for c in base.iterdir() if c.is_dir() and (c / "config.json").is_file()]
    if len(candidates) == 1:
        return candidates[0]
    raise FileNotFoundError(
        f"Could not locate a converted checkpoint under {base!s}. "
        "Point --model-path directly to the folder with config.json, "
        "or ensure exactly one converted checkpoint exists in the directory."
    )

def _load_model_for_sizing(model_dir: Path,
                           device_map: str | None,
                           torch_dtype: torch.dtype | None):
    """Load either sparse custom class or dense AutoModelForCausalLM for sizing only."""
    cfg = AutoConfig.from_pretrained(model_dir)
    cfg_dict = cfg.to_dict()
    sparse_class_name = cfg_dict.get("spdp_model_class")
    if not sparse_class_name:
        # Dense path
        return AutoModelForCausalLM.from_pretrained(
            model_dir, device_map=device_map, torch_dtype=torch_dtype
        )

    # Try auto_map entry for AutoModelForCausalLM
    target_entry = None
    auto_map = cfg_dict.get("auto_map") or {}
    if isinstance(auto_map, dict):
        entry = auto_map.get("AutoModelForCausalLM")
        if isinstance(entry, str):
            target_entry = entry
        elif isinstance(entry, list):
            target_entry = next((it for it in reversed(entry) if isinstance(it, str)), None)
    if target_entry is None:
        # Fallback to canonical path you used
        target_entry = f"transformers.models.llama.modeling_llama_sparse.{sparse_class_name}"

    sparse_cls = _import_from_path(target_entry)
    return sparse_cls.from_pretrained(
        model_dir, device_map=device_map, torch_dtype=torch_dtype
    )

def _torch_dtype_from_str(s: str | None) -> torch.dtype | None:
    if not s: return None
    key = s.lower()
    if key in {"fp16", "half", "float16"}:     return torch.float16
    if key in {"bf16", "bfloat16"}:            return torch.bfloat16
    if key in {"fp32", "float32", "float"}:    return torch.float32
    if key in {"fp64", "float64", "double"}:   return torch.float64
    raise ValueError(f"Unsupported --torch-dtype: {s}")

# -----------------------------
# Tied weight detection
# -----------------------------
def is_tied(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        return False
    try:
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    except Exception:
        return False

# -----------------------------
# Argparse
# -----------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Parameter+Buffer size accounting (dense/sparse).")
    p.add_argument("--model-path", type=Path, required=True,
                   help="Path to a directory with config.json or its parent (auto-resolve single child).")
    p.add_argument("--device-map", type=str, default="cpu", help='e.g., "cpu" or "auto"')
    p.add_argument("--torch-dtype", type=str, default=None,
                   help="Cast weights at load time (fp16, bf16, fp32...). If unset, keep checkpoint dtype.")
    p.add_argument("--assume-dtype", type=str, default=None,
                   help="Logical dtype for sizing math only (no casting). Applies to FP by default.")
    p.add_argument("--assume-dtype-fp-only", type=lambda s: s.lower() not in {"0","false","no"},
                   default=True, help="Apply --assume-dtype only to floating-point tensors.")
    p.add_argument("--include-buffers", type=lambda s: s.lower() not in {"0","false","no"},
                   default=True, help="Include named_buffers (sparse metadata).")
    p.add_argument("--skip-empty", type=lambda s: s.lower() not in {"0","false","no"},
                   default=True, help="Skip tensors with numel()==0.")
    p.add_argument("--print-per-tensor", action="store_true",
                   help="Verbose dump of each parameter/buffer row.")
    p.add_argument("--load-tokenizer", type=lambda s: s.lower() in {"1","true","yes"},
                   default=False, help="Load tokenizer (not needed for sizing).")
    p.add_argument("--tokenizer-fast", type=lambda s: s.lower() in {"1","true","yes"},
                   default=True, help="If loading tokenizer, prefer fast tokenizer.")
    return p

# -----------------------------
# Main
# -----------------------------
def main():
    args = build_arg_parser().parse_args()

    model_dir = _resolve_model_dir(Path(args.model_path))
    torch_dtype = _torch_dtype_from_str(args.torch_dtype)

    # Optional tokenizer (usually skip)
    if args.load_tokenizer:
        _ = AutoTokenizer.from_pretrained(model_dir, use_fast=args.tokenizer_fast)

    # Load model (sparse-aware)
    model = _load_model_for_sizing(model_dir, device_map=args.device_map, torch_dtype=torch_dtype)

    # Aggregates
    comp_total_bytes: Dict[str, int] = defaultdict(int)                 # per component (across layers)
    comp_layer_bytes: Dict[str, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
    kind_total_bytes: Dict[str, int] = defaultdict(int)                 # weight/bias/compressed_val/tile_offsets/bitmap/...
    grand_total = 0

    if args.print_per_tensor:
        print("=" * 120)
        print("[Per-tensor entries]")

    # Parameters
    for name, p in model.named_parameters():
        if args.skip_empty and p.numel() == 0:
            continue
        b = logical_nbytes(p, args.assume_dtype, args.assume_dtype_fp_only)
        layer_idx, component, kind = parse_layer_and_component(name)
        comp_total_bytes[component] += b
        comp_layer_bytes[component][layer_idx] += b
        kind_total_bytes[kind] += b
        grand_total += b
        if args.print_per_tensor:
            print(f"P  {name:70s}  L={layer_idx:3d}  comp={component:35s}  kind={kind:18s}  "
                  f"dtype={str(p.dtype):10s}  bytes={bytes_human(b):>10s}")

    # Buffers (sparse metadata)
    if args.include_buffers:
        for name, buf in model.named_buffers(remove_duplicate=True):
            if not isinstance(buf, torch.Tensor):
                continue
            if args.skip_empty and buf.numel() == 0:
                continue
            b = logical_nbytes(buf, args.assume_dtype, args.assume_dtype_fp_only)
            layer_idx, component, kind = parse_layer_and_component(name)
            comp_total_bytes[component] += b
            comp_layer_bytes[component][layer_idx] += b
            kind_total_bytes[kind] += b
            grand_total += b
            if args.print_per_tensor:
                print(f"B  {name:70s}  L={layer_idx:3d}  comp={component:35s}  kind={kind:18s}  "
                      f"dtype={str(buf.dtype):10s}  bytes={bytes_human(b):>10s}")

    # Tied lm_head ↔ embed_tokens correction for UNIQUE total
    lm_w = getattr(getattr(model, "lm_head", None), "weight", None)
    emb_w = getattr(getattr(model, "model", None), "embed_tokens", None)
    emb_w = getattr(emb_w, "weight", None) if emb_w is not None else None
    tied = is_tied(lm_w, emb_w)

    unique_total = grand_total
    if tied and isinstance(lm_w, torch.Tensor):
        dup_bytes = logical_nbytes(lm_w, args.assume_dtype, args.assume_dtype_fp_only)
        unique_total -= dup_bytes

    # ---- Print summaries ----
    print("=" * 120)
    print("[All Tensors] Per-component totals (summed across layers)")
    print("=" * 120)
    for comp, total_b in sorted(comp_total_bytes.items(), key=lambda x: -x[1]):
        covered_layers = len(comp_layer_bytes[comp])
        print(f"{comp:50s}  total={bytes_human(total_b):>12s}  (layer-keys: {covered_layers})")

    print("-" * 120)
    print("[All Tensors] Per-component per-layer breakdown")
    for comp, lmap in comp_layer_bytes.items():
        items = ", ".join([f"L{li}:{bytes_human(b)}" for li, b in sorted(lmap.items(), key=lambda x: (x[0] is None, x[0]))])
        print(f"{comp:50s} -> {items}")

    print("-" * 120)
    print("[All Tensors] By tensor kind (weight/bias/compressed_val/tile_offsets/bitmap/colinfo/...)")
    for kind, tot in sorted(kind_total_bytes.items(), key=lambda x: -x[1]):
        print(f"{kind:20s}  total={bytes_human(tot):>12s}")

    print("=" * 120)
    print(f"[All Tensors] RAW GRAND TOTAL (params + buffers): {bytes_human(grand_total)}")
    if tied:
        print("NOTE: lm_head.weight is tied to model.embed_tokens.weight (shared storage).")
        print(f"[All Tensors] UNIQUE STORAGE TOTAL (tie-corrected): {bytes_human(unique_total)}")
    print("=" * 120)

if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
usage

python compare_errors.py \
  --sparse-model-dir ../llama2_out/Llama-2-7B-hf-spdp \
  --dense-model meta-llama/Llama-2-7b-hf \
  --device cuda \
  --dtype float16 \
  --prompt   "You are a very helpful assistant. Answer concisely.\n User : Please explain about what attention is in the transformers.\n Assistant : " \
  --outdir ./err_figs \
  --bins 200 \
  --include-down-proj

Compare sparse vs dense LLaMA-2 (HF) internal projection outputs.

Captures per-layer projections:
  - Attention: q_proj, k_proj, v_proj
  - FFN:       gate_proj, up_proj
  - FFN-intermediate: act(gate_proj) * up_proj (post-reconstructed)
  - Optional:  down_proj (if --include-down-proj)

Computes absolute error (|sparse - dense|) histograms and heatmaps.
Saves figures per layer and per projection under --outdir.

Logging: uses Python logging with '[Info]' prefix at INFO level for notable steps.
"""

from __future__ import annotations
import argparse
import importlib
import logging
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")  # headless backend
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

# ----------------------------
# Logging setup
# ----------------------------

def setup_logger() -> logging.Logger:
    logger = logging.getLogger("compare_errors")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[Info] %(asctime)s - %(message)s", datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger

LOGGER = setup_logger()

# ----------------------------
# Types
# ----------------------------

HookKey = Tuple[int, str]  # (layer_idx, tag)

# ----------------------------
# Utilities (imports & model loading)
# ----------------------------

def _import_from_path(qualified_path: str):
    """Import 'pkg.module:Attr' or 'pkg.module.Attr' to get class object."""
    if ":" in qualified_path:
        module_name, attr = qualified_path.split(":", 1)
    else:
        module_name, attr = qualified_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def resolve_model_dir(base: Path) -> Path:
    """If base contains config.json, return base; else try single child containing config.json."""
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
    """Load sparse LLaMA (custom class in config) or fall back to dense AutoModel."""
    config = AutoConfig.from_pretrained(model_dir)
    if force_dense:
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)

    cfg = config.to_dict()
    sparse_class_name = cfg.get("spdp_model_class")
    if not sparse_class_name:
        # Not a converted sparse checkpoint; load as dense
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype)

    auto_map = cfg.get("auto_map") or {}
    target_entry = None
    if isinstance(auto_map, dict):
        entry = auto_map.get("AutoModelForCausalLM")
        if isinstance(entry, str):
            target_entry = entry
        elif isinstance(entry, list):
            # Use the last string entry (often the concrete module)
            for item in reversed(entry):
                if isinstance(item, str):
                    target_entry = item
                    break

    if target_entry is None:
        # Fallback (adjust if your sparse class lives elsewhere)
        target_entry = f"transformers.models.llama.modeling_llama_sparse.{sparse_class_name}"

    sparse_cls = _import_from_path(target_entry)
    return sparse_cls.from_pretrained(model_dir, dtype=dtype)

# ----------------------------
# Capture hooks
# ----------------------------

class Capture:
    """Container for captured tensors per (layer_idx, tag)."""
    def __init__(self) -> None:
        self.data: Dict[HookKey, List[torch.Tensor]] = {}

    def add(self, key: HookKey, t: torch.Tensor):
        # Move to CPU immediately to reduce HBM memory pressure.
        # non_blocking=True is a hint for CUDA copies; harmless on CPU tensors.
        tcpu = t.detach().to("cpu", non_blocking=True).contiguous()
        self.data.setdefault(key, []).append(tcpu)

    def cat_last_outputs(self) -> Dict[HookKey, torch.Tensor]:
        # If multiple calls happen, concatenate on batch dim.
        out: Dict[HookKey, torch.Tensor] = {}
        for k, lst in self.data.items():
            out[k] = lst[0] if len(lst) == 1 else torch.cat(lst, dim=0)
        return out


def _register_projection_hooks(model: nn.Module,
                               capture: Capture,
                               tags_to_hook: List[str]) -> List[torch.utils.hooks.RemovableHandle]:
    """Register forward hooks for requested projection names."""
    layers = getattr(model, "model", None)
    if layers is None or not hasattr(layers, "layers"):
        raise AttributeError("Unexpected model structure: expected model.model.layers")
    layers = layers.layers  # type: ignore[attr-defined]

    handles: List[torch.utils.hooks.RemovableHandle] = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        mlp  = layer.mlp

        attn_dict = {
            "q_proj": getattr(attn, "q_proj", None),
            "k_proj": getattr(attn, "k_proj", None),
            "v_proj": getattr(attn, "v_proj", None),
        }
        mlp_dict = {
            "gate_proj": getattr(mlp, "gate_proj", None),
            "up_proj": getattr(mlp, "up_proj", None),
            "down_proj": getattr(mlp, "down_proj", None),
        }

        for tag, mod in {**attn_dict, **mlp_dict}.items():
            if mod is None or tag not in tags_to_hook:
                continue

            def make_hook(layer_idx: int, tag_name: str):
                def _hook(_module, _inp, out):
                    # Most HF linear layers return Tensor [B,S,H]
                    if isinstance(out, torch.Tensor):
                        capture.add((layer_idx, tag_name), out)
                    else:
                        # Fallback: tuple/list outputs -> pick first Tensor-like
                        seq = out if isinstance(out, (tuple, list)) else [out]
                        for x in seq:
                            if isinstance(x, torch.Tensor):
                                capture.add((layer_idx, tag_name), x)
                                break
                return _hook

            handles.append(mod.register_forward_hook(make_hook(i, tag)))

    return handles

# ----------------------------
# Error & plotting
# ----------------------------

def ensure_same_shape(a: torch.Tensor, b: torch.Tensor, key: HookKey):
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch at {key}: {tuple(a.shape)} vs {tuple(b.shape)}")

def plot_hist(abs_err: torch.Tensor, bins: int, title: str, outpath: Path):
    """Plot histogram of flattened absolute error with log-count y-scale."""
    x = abs_err.reshape(-1).float().cpu().numpy()
    plt.figure()
    plt.hist(x, bins=bins)  # do not fix colors/styles per requirement
    plt.yscale("log")
    plt.title(title)
    plt.xlabel("|sparse - dense|")
    plt.ylabel("count (log)")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

def plot_heatmap(abs_err: torch.Tensor, title: str, outpath: Path):
    """
    Heatmap over [seq, hidden] by averaging batch dimension: [B,S,H] -> [S,H].
    """
    if abs_err.dim() != 3:
        raise ValueError(f"Expected [B,S,H], got {list(abs_err.shape)} for {title}")
    x = abs_err.float().mean(dim=0).cpu().numpy()  # [S, H]
    plt.figure()
    plt.imshow(x, aspect="auto")  # no explicit cmap/colors
    plt.colorbar()
    plt.title(title + " (mean over batch)")
    plt.xlabel("hidden")
    plt.ylabel("seq")
    plt.tight_layout()
    plt.savefig(outpath)
    plt.close()

# ----------------------------
# Core comparison
# ----------------------------

def run_comparison(sparse_dir: Path,
                   dense_model_id: str,
                   device: str,
                   dtype: torch.dtype,
                   prompt: str,
                   max_seq_len: int | None,
                   outdir: Path,
                   bins: int,
                   include_down_proj: bool):
    outdir.mkdir(parents=True, exist_ok=True)

    # Tokenizer
    LOGGER.info("Loading tokenizer from %s", sparse_dir)
    tok = AutoTokenizer.from_pretrained(sparse_dir, use_fast=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    enc = tok(prompt, return_tensors="pt")
    print(enc["input_ids"].shape)   # (batch, seq_len)
    print("num tokens =", enc["input_ids"].shape[1])
    if max_seq_len is not None:
        for k in ("input_ids", "attention_mask"):
            if k in enc and enc[k].shape[1] > max_seq_len:
                enc[k] = enc[k][:, :max_seq_len]
    inputs = {k: v.to(device) for k, v in enc.items()}

    # Models
    LOGGER.info("Loading dense model: %s", dense_model_id)
    dense_model = AutoModelForCausalLM.from_pretrained(dense_model_id, dtype=dtype)
    LOGGER.info("Loading sparse model from %s", sparse_dir)
    sparse_model = load_sparse_or_dense(sparse_dir, dtype=dtype, force_dense=False)

    dense_model.to(device).eval()
    sparse_model.to(device).eval()

    # Hook targets
    tags = ["q_proj", "k_proj", "v_proj", "gate_proj", "up_proj"]
    if include_down_proj:
        tags.append("down_proj")

    # Captures & hooks
    cap_dense, cap_sparse = Capture(), Capture()
    LOGGER.info("Registering hooks for %d tags across layers: %s", len(tags), ", ".join(tags))
    h_dense = _register_projection_hooks(dense_model, cap_dense, tags)
    h_sparse = _register_projection_hooks(sparse_model, cap_sparse, tags)

    # Forward passes
    LOGGER.info("Running forward pass (dense)")
    with torch.inference_mode():
        _ = dense_model(**inputs)

    LOGGER.info("Running forward pass (sparse)")
    with torch.inference_mode():
        _ = sparse_model(**inputs)

    # Remove hooks
    for h in h_dense + h_sparse:
        h.remove()

    # Collect outputs
    LOGGER.info("Collecting captured tensors")
    dense_out = cap_dense.cat_last_outputs()
    sparse_out = cap_sparse.cat_last_outputs()

    # Get activation fn (assume consistent across layers; use layer 0 as ref)
    LOGGER.info("Resolving activation function for FFN reconstruction")
    first_mlp = dense_model.model.layers[0].mlp  # type: ignore[attr-defined]
    act_fn: Callable[[torch.Tensor], torch.Tensor] = first_mlp.act_fn

    num_layers = len(dense_model.model.layers)  # type: ignore[attr-defined]
    LOGGER.info("Computing errors & saving plots for %d layers", num_layers)

    for i in range(num_layers):
        # ----- Attention q/k/v -----
        for tag in ["q_proj", "k_proj", "v_proj"]:
            key = (i, tag)
            if key not in dense_out or key not in sparse_out:
                continue
            a, b = dense_out[key], sparse_out[key]
            ensure_same_shape(a, b, key)
            abs_err = (b - a).abs()

            LOGGER.info("Layer %d %s: plotting hist/heatmap", i, tag)
            plot_hist(abs_err, bins=bins,
                      title=f"Layer {i} {tag} |abs error|",
                      outpath=outdir / f"hist_L{i}_{tag}.png")
            plot_heatmap(abs_err,
                         title=f"Layer {i} {tag} |abs error|",
                         outpath=outdir / f"heatmap_L{i}_{tag}.png")

        # ----- FFN: gate, up, intermediate -----
        gk, uk = (i, "gate_proj"), (i, "up_proj")
        if gk in dense_out and gk in sparse_out and uk in dense_out and uk in sparse_out:
            # gate/up direct
            for tag in ["gate_proj", "up_proj"]:
                key = (i, tag)
                a, b = dense_out[key], sparse_out[key]
                ensure_same_shape(a, b, key)
                abs_err = (b - a).abs()

                LOGGER.info("Layer %d %s: plotting hist/heatmap", i, tag)
                plot_hist(abs_err, bins=bins,
                          title=f"Layer {i} {tag} |abs error|",
                          outpath=outdir / f"hist_L{i}_{tag}.png")
                plot_heatmap(abs_err,
                             title=f"Layer {i} {tag} |abs error|",
                             outpath=outdir / f"heatmap_L{i}_{tag}.png")

            # intermediate = act(gate) * up
            a_gate, b_gate = dense_out[gk], sparse_out[gk]
            a_up,   b_up   = dense_out[uk], sparse_out[uk]
            ensure_same_shape(a_gate, b_gate, gk)
            ensure_same_shape(a_up,   b_up,   uk)

            a_mid = act_fn(a_gate) * a_up
            b_mid = act_fn(b_gate) * b_up
            ensure_same_shape(a_mid, b_mid, (i, "ffn_intermediate"))

            abs_err_mid = (b_mid - a_mid).abs()
            LOGGER.info("Layer %d ffn_intermediate: plotting hist/heatmap", i)
            plot_hist(abs_err_mid, bins=bins,
                      title=f"Layer {i} ffn_calculation(act(gate)*up) |abs error|",
                      outpath=outdir / f"hist_L{i}_ffn_mid.png")
            plot_heatmap(abs_err_mid,
                         title=f"Layer {i} ffn_calculation(act(gate)*up) |abs error|",
                         outpath=outdir / f"heatmap_L{i}_ffn_mid.png")

        # ----- Optional down_proj -----
        if include_down_proj:
            dk = (i, "down_proj")
            if dk in dense_out and dk in sparse_out:
                a, b = dense_out[dk], sparse_out[dk]
                ensure_same_shape(a, b, dk)
                abs_err = (b - a).abs()

                LOGGER.info("Layer %d down_proj: plotting hist/heatmap", i)
                plot_hist(abs_err, bins=bins,
                          title=f"Layer {i} down_proj |abs error|",
                          outpath=outdir / f"hist_L{i}_down_proj.png")
                plot_heatmap(abs_err,
                             title=f"Layer {i} down_proj |abs error|",
                             outpath=outdir / f"heatmap_L{i}_down_proj.png")

    LOGGER.info("Done. Figures saved under: %s", outdir.resolve())

# ----------------------------
# Argparse / entry
# ----------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Compare sparse vs dense projections (LLaMA-2, HF).")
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
    p.add_argument("--outdir", type=Path, default=Path("./compare_err_out"),
                   help="Output directory for figures.")
    p.add_argument("--bins", type=int, default=100, help="Histogram bins.")
    p.add_argument("--include-down-proj", action="store_true",
                   help="Also compare down_proj (FFN output) error.")
    return p.parse_args()


def main():
    args = parse_args()
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    dtype = dtype_map[args.dtype]

    # Resolve sparse checkpoint directory
    sparse_dir = resolve_model_dir(args.sparse_model_dir)
    LOGGER.info("Resolved sparse checkpoint dir: %s", sparse_dir)

    run_comparison(
        sparse_dir=sparse_dir,
        dense_model_id=args.dense_model,
        device=args.device,
        dtype=dtype,
        prompt=args.prompt,
        max_seq_len=args.max_seq_len,
        outdir=args.outdir,
        bins=args.bins,
        include_down_proj=args.include_down_proj,
    )


if __name__ == "__main__":
    main()

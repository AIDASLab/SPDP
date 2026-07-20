#!/usr/bin/env python
"""
Dynamic pruning + weight quantization PPL runner.
Builds TEAL histograms (quantized) and evaluates uniform sparsity PPL.
Supports Llama-2-7b and Qwen3-32B (case-insensitive IDs).
"""

import argparse
import gc
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from optimum.quanto import qint4, qint8, QuantizedModelForCausalLM

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WANDA_ROOT = os.path.abspath(os.path.join(TEAL_ROOT, "..", "wanda"))
for path in (TEAL_ROOT, WANDA_ROOT):
    if path not in sys.path:
        sys.path.append(path)

from utils.utils import get_sparse_model, get_tokenizer
from utils.data import get_dataset
from utils.eval_ppl import eval_ppl as teal_eval_ppl
from utils.histogram_recovery import (
    find_missing_histogram_files,
    is_histogram_related_error,
    remove_histogram_dir,
    summarize_missing_files,
)

# Allowed model ids (case-insensitive) mapped to (canonical_id, slug)
_ALLOWED_MODELS: Dict[str, Tuple[str, str]] = {
    "meta-llama/llama-2-7b-hf": ("meta-llama/Llama-2-7b-hf", "llama2_7b"),
    "qwen/qwen3-32b": ("Qwen/Qwen3-32B", "qwen3_32b"),
}


def _require_spdp_home() -> str:
    spdp_home = os.environ.get("SPDP_HOME")
    if not spdp_home:
        raise EnvironmentError("SPDP_HOME environment variable is not set.")
    return spdp_home


def _canonical_model_and_slug(model_id: str) -> Tuple[str, str]:
    key = model_id.lower()
    if key not in _ALLOWED_MODELS:
        allowed = ", ".join(sorted(v[0] for v in _ALLOWED_MODELS.values()))
        raise ValueError(f"base-model must be one of: {allowed}")
    return _ALLOWED_MODELS[key]


def _normalize_sparsity(val: float) -> float:
    return val / 100.0 if val > 1 else val


def _format_s(val: float) -> str:
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _print_mem(tag: str) -> None:
    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated() / 1e9
    reserved = torch.cuda.memory_reserved() / 1e9
    peak = torch.cuda.max_memory_allocated() / 1e9
    print(f"[MEM] {tag}: alloc={alloc:.2f} GB reserved={reserved:.2f} GB peak={peak:.2f} GB")


def _empty_cuda_cache_all() -> None:
    """Release cached blocks on all visible CUDA devices."""
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        with torch.cuda.device(i):
            torch.cuda.empty_cache()


def _select_weight_dtype(bits: int):
    if bits == 4:
        return qint4
    if bits == 8:
        return qint8
    raise ValueError(f"Only int4/int8 quantization is supported; got bits={bits}")


def _setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(message)s",
    )


def _resolve_input_device(model, fallback):
    """Return a concrete device for feeding inputs when model is sharded."""
    if hasattr(model, "hf_device_map"):
        for key in ("model.embed_tokens", "embed_tokens", "wte"):
            if key in model.hf_device_map:
                dev = model.hf_device_map[key]
                return torch.device(dev) if isinstance(dev, str) else dev
    return fallback


def _grab_histograms(args, model_name: str, output_path: str, device: str, eval_sparsity: bool, seq_len: Optional[int]) -> None:
    os.environ.setdefault("DEBUG_QKV_DTYPE", "1")

    tokenizer = get_tokenizer(model_name)
    model = get_sparse_model(
        model_name,
        device=args.load_device,
        histogram_path=os.path.join(output_path, "histograms"),
        grab_acts=True,
        eval_sparsity=eval_sparsity,
        torch_dtype=torch.float16,
    )
    model.eval()
    weight_dtype = _select_weight_dtype(args.bits)
    model = QuantizedModelForCausalLM.quantize(model, weights=weight_dtype, exclude="lm_head")
    model.eval()
    target_device = args.run_device or ("cuda" if torch.cuda.is_available() else "cpu")
    if target_device != args.load_device and target_device != "auto":
        model = model.to(target_device)
    gc.collect()
    _empty_cuda_cache_all()

    torch.cuda.reset_peak_memory_stats()
    _print_mem("grab_histograms: after load+quant")

    dataset = get_dataset("tatsu-lab/alpaca", subset=None, split="train", size=300)
    text = ""
    for sample in dataset:
        text += sample["text"] + "\n\n"

    bsz, default_seq_len = 10, 2048
    max_seq_len = getattr(model.config, "max_position_embeddings", default_seq_len)
    seq_len = default_seq_len if seq_len is None else min(seq_len, max_seq_len)
    encodings = tokenizer(
        text,
        truncation=True,
        return_tensors="pt",
        max_length=seq_len,
        return_overflowing_tokens=True,
        padding="max_length",
    )
    _print_mem("grab_histograms: after encoding")

    input_device = _resolve_input_device(model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    input_ids = encodings.input_ids[:bsz, :].to(input_device)
    hidden_states = model.model.embed_tokens(input_ids)
    attention_mask = None
    position_ids = torch.arange(seq_len, dtype=torch.long, device=hidden_states.device).unsqueeze(0).repeat(bsz, 1)
    past_key_value = None
    output_attentions = False
    use_cache = False
    cache_position = None
    position_embeddings = model.model.rotary_emb(hidden_states, position_ids)

    act_path = os.path.join(output_path, "activations")
    os.makedirs(act_path, exist_ok=True)

    with torch.inference_mode():
        for i in range(len(model.model.layers)):
            torch.save(hidden_states, os.path.join(act_path, f"act_{i}.pt"))
            layer = model.model.layers[i]
            hidden_states = hidden_states.to(layer.self_attn.q_proj.weight.data.device)
            hidden_states = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_value,
                output_attentions=output_attentions,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
            _print_mem(f"grab_histograms: after layer {i}")

            layer.mlp.activation_module.find_histogram()
            layer.self_attn.activation_module.find_histogram()
            layer.mlp.activation_module.save_histogram()
            layer.self_attn.activation_module.save_histogram()

            del layer.mlp.activation_module.activations
            del layer.self_attn.activation_module.activations
            model.model.layers[i] = None

            gc.collect()
            torch.cuda.empty_cache()

    del model, tokenizer, dataset, hidden_states, encodings, text
    gc.collect()
    torch.cuda.empty_cache()


def _run_teal_ppl(args, model_name: str, teal_path: str, sparsity: float, device: str, eval_sparsity: bool, debug: bool, seq_len: Optional[int]) -> float:
    tokenizer = get_tokenizer(model_name)
    model = get_sparse_model(
        model_name,
        device=args.load_device,
        histogram_path=os.path.join(teal_path, "histograms"),
        eval_sparsity=eval_sparsity,
        torch_dtype=torch.float16,
    )
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    _print_mem("run_teal_ppl: after load")

    weight_dtype = _select_weight_dtype(args.bits)
    model = QuantizedModelForCausalLM.quantize(model, weights=weight_dtype, exclude="lm_head")
    model.eval()
    target_device = args.run_device or ("cuda" if torch.cuda.is_available() else "cpu")
    if target_device != args.load_device and target_device != "auto":
        model = model.to(target_device)
    gc.collect()
    _empty_cuda_cache_all()
    _print_mem("run_teal_ppl: after quantize")

    dataset = get_dataset("wikitext2", subset=None, split="train", size=250)
    model.set_uniform_sparsity(sparsity)
    input_device = _resolve_input_device(model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ppl = teal_eval_ppl(model, tokenizer, device=input_device, dataset=dataset, debug=debug)
    _print_mem("run_teal_ppl: after eval_ppl")

    del model, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()
    return float(ppl)


def _rebuild_histograms(args, hist_dir: str, teal_output: str, reason: str) -> None:
    if os.path.isdir(hist_dir):
        print(f"[WARN] Rebuilding histograms due to {reason}; removing {hist_dir}")
        logging.warning("[WARN] Rebuilding histograms due to %s; removing %s", reason, hist_dir)
        remove_histogram_dir(hist_dir)
    print(f"[INFO] Building TEAL histograms at {teal_output}")
    logging.info(f"[INFO] Building TEAL histograms at {teal_output}")
    _grab_histograms(args, args.base_model, teal_output, device="auto", eval_sparsity=args.eval_sparsity, seq_len=args.seq_len)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dynamic pruning + quantization PPL runner.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive).",
    )
    parser.add_argument("--method", type=str, default="wanda", help="Method label used in path naming.")
    parser.add_argument("--s", type=float, required=True, help="Uniform sparsity (percent or fraction).")
    parser.add_argument("--bits", type=int, default=4, help="Weight quantization bits (4 or 8).")
    parser.add_argument("--seq-len", type=int, default=None, help="Optional sequence length cap for histogram eval.")
    parser.add_argument("--load-device", type=str, default="cpu", help="Device map for pre-quant load (e.g., cpu or auto).")
    parser.add_argument("--run-device", type=str, default=None, help="Device to place model after quantization (default: cuda if available else cpu).")
    parser.add_argument("--eval-sparsity", action="store_true", help="Pass eval_sparsity flag to TEAL.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for CSV/log outputs.")
    parser.add_argument("--log-file", type=str, default=None, help="Log file path.")
    parser.add_argument("--debug", action="store_true", help="Enable tqdm/debug logging in TEAL PPL evaluation.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.base_model)
    args.base_model = canonical_model

    spdp_home = _require_spdp_home()
    final_s = _normalize_sparsity(args.s)

    output_dir = args.output_dir or os.path.join(spdp_home, "results")
    os.makedirs(output_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(output_dir, "qdp_ppl.log")
    _setup_logging(log_file)

    teal_output = os.path.join(spdp_home, "models", "TEAL", "quant-rtn", base_slug, "histogram")
    os.makedirs(teal_output, exist_ok=True)

    hist_dir = os.path.join(teal_output, "histograms")
    if os.path.isdir(hist_dir):
        missing_hist = find_missing_histogram_files(args.base_model, hist_dir)
        if missing_hist:
            preview = summarize_missing_files(missing_hist)
            print(f"[WARN] Existing histogram dir is incomplete: {hist_dir}")
            logging.warning("[WARN] Existing histogram dir is incomplete: %s (missing: %s)", hist_dir, preview)
            _rebuild_histograms(args, hist_dir, teal_output, reason=f"incomplete histograms ({preview})")
        else:
            print(f"[INFO] Skipping histogram build (exists dir): {hist_dir}")
            logging.info(f"[INFO] Skip histogram build (exists dir): {hist_dir}")
    else:
        _rebuild_histograms(args, hist_dir, teal_output, reason="missing histogram directory")

    print(f"[INFO] Evaluating TEAL PPL at sparsity s={final_s:.4f}")
    logging.info(f"[INFO] Evaluating TEAL PPL at sparsity s={final_s:.4f}")
    try:
        ppl = _run_teal_ppl(
            args,
            args.base_model,
            teal_output,
            final_s,
            device="auto",
            eval_sparsity=args.eval_sparsity,
            debug=args.debug,
            seq_len=args.seq_len,
        )
    except Exception as eval_exc:  # pylint: disable=broad-except
        if not is_histogram_related_error(eval_exc, hist_dir):
            raise
        print(f"[WARN] Histogram load failed during eval; rebuilding once and retrying: {eval_exc}")
        logging.warning("[WARN] Histogram load failed during eval; rebuilding once and retrying: %s", eval_exc)
        _rebuild_histograms(args, hist_dir, teal_output, reason=f"eval failure: {eval_exc}")
        ppl = _run_teal_ppl(
            args,
            args.base_model,
            teal_output,
            final_s,
            device="auto",
            eval_sparsity=args.eval_sparsity,
            debug=args.debug,
            seq_len=args.seq_len,
        )
    print(f"[INFO] Uniform PPL={ppl:.3f}")
    logging.info(f"[INFO] Uniform PPL={ppl:.3f}")

    csv_path = os.path.join(output_dir, "qdp_ppl_results.csv")
    df = pd.DataFrame(
        [
            {
                "s": final_s,
                "bits": args.bits,
                "method": args.method,
                "base_model": args.base_model,
                "uniform_ppl": ppl,
            }
        ]
    )
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info(f"[INFO] Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()

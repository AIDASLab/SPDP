#!/usr/bin/env python
"""
Static pruning + weight quantization PPL runner.
Flow: prune at sparsity s1 -> load sparse model -> quantize -> build histograms -> quantize again for PPL -> eval PPL.
Supports Llama-2-7b and Qwen3-32B (case-insensitive IDs).
"""

import argparse
import gc
import json
import logging
import os
import shutil
import sys
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from optimum.quanto import qint4, qint8, QuantizedModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
WANDA_ROOT = os.path.abspath(os.path.join(TEAL_ROOT, "..", "wanda"))
for path in (TEAL_ROOT, WANDA_ROOT):
    if path not in sys.path:
        sys.path.append(path)

from utils.utils import get_sparse_model, get_tokenizer
from utils.data import get_dataset
from utils.eval_ppl import eval_ppl as teal_eval_ppl
from lib.prune import prune_ablate, prune_magnitude, prune_sparsegpt, prune_wanda, check_sparsity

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


def _select_weight_dtype(bits: int):
    if bits == 4:
        return qint4
    if bits == 8:
        return qint8
    raise ValueError(f"Only int4/int8 quantization is supported; got bits={bits}")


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


def _load_num_hidden_layers(model_dir: str) -> Optional[int]:
    config_path = os.path.join(model_dir, "config.json")
    if not os.path.isfile(config_path):
        return None
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
    except Exception as exc:  # pylint: disable=broad-except
        logging.warning("[WARN] Failed to parse config for histogram validation (%s): %s", config_path, exc)
        return None

    value = config.get("num_hidden_layers")
    if isinstance(value, int) and value > 0:
        return value
    try:
        parsed = int(value)
        return parsed if parsed > 0 else None
    except (TypeError, ValueError):
        return None


def _find_missing_histogram_files(model_dir: str, hist_dir: str) -> List[str]:
    num_layers = _load_num_hidden_layers(model_dir)
    if num_layers is None:
        probe = os.path.join(hist_dir, "layer-0", "mlp", "histograms.pt")
        return [] if os.path.isfile(probe) else [probe]

    missing: List[str] = []
    for layer_idx in range(num_layers):
        mlp_hist = os.path.join(hist_dir, f"layer-{layer_idx}", "mlp", "histograms.pt")
        attn_hist = os.path.join(hist_dir, f"layer-{layer_idx}", "self_attn", "histograms.pt")
        if not os.path.isfile(mlp_hist):
            missing.append(mlp_hist)
        if not os.path.isfile(attn_hist):
            missing.append(attn_hist)
    return missing


def _is_histogram_related_error(exc: Exception, hist_dir: str) -> bool:
    if isinstance(exc, FileNotFoundError):
        return True
    msg = str(exc).lower()
    hist_dir_norm = hist_dir.lower()
    return any(token in msg for token in ("histogram", "histograms.pt", hist_dir_norm))


def _rebuild_histograms(args, model_dir: str, teal_output: str, reason: str) -> None:
    hist_dir = os.path.join(teal_output, "histograms")
    if os.path.isdir(hist_dir):
        print(f"[WARN] Rebuilding histograms due to {reason}; removing {hist_dir}")
        logging.warning("[WARN] Rebuilding histograms due to %s; removing %s", reason, hist_dir)
        shutil.rmtree(hist_dir, ignore_errors=True)
    print(f"[INFO] Building TEAL histograms at {teal_output}")
    logging.info(f"[INFO] Building TEAL histograms at {teal_output}")
    _grab_histograms(args, model_dir, teal_output, device="auto", eval_sparsity=args.eval_sparsity, seq_len=args.seq_len)


def _maybe_run_pruning(args, spdp_home: str, s1: float, model_dir: str, seq_len: Optional[int]) -> None:
    if os.path.exists(model_dir):
        print(f"[INFO] Skipping pruning, found existing model at {model_dir}")
        logging.info(f"[INFO] Skip pruning (exists): {model_dir}")
        return

    prune_args = SimpleNamespace(
        model=args.base_model,
        seed=args.prune_seed,
        nsamples=args.prune_nsamples,
        sparsity_ratio=s1,
        sparsity_type=args.prune_sparsity_type,
        prune_method=args.method,
        cache_dir=os.path.join(spdp_home, "llm_weights"),
        use_variant=args.prune_use_variant,
        save=f"{model_dir}_log",
        save_model=model_dir,
        eval_zero_shot=False,
    )

    np.random.seed(prune_args.seed)
    torch.random.manual_seed(prune_args.seed)

    model = AutoModelForCausalLM.from_pretrained(
        prune_args.model,
        torch_dtype=torch.float16,
        cache_dir=prune_args.cache_dir,
        low_cpu_mem_usage=True,
        device_map="auto",
    )
    max_seq_len = getattr(model.config, "max_position_embeddings", None)
    if max_seq_len is None:
        model.seqlen = seq_len
    elif seq_len is None:
        model.seqlen = max_seq_len
    else:
        model.seqlen = min(seq_len, max_seq_len)
    if model.seqlen:
        print(f"[INFO] Using sequence length {model.seqlen} for pruning calibration")
    tokenizer = AutoTokenizer.from_pretrained(prune_args.model, use_fast=False)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if hasattr(model, "hf_device_map"):
        device = model.hf_device_map.get("lm_head", device)

    prune_n = prune_m = 0
    if prune_args.sparsity_type != "unstructured":
        try:
            prune_n, prune_m = map(int, prune_args.sparsity_type.split(":"))
        except Exception as exc:  # pylint: disable=broad-except
            raise ValueError(f"Invalid sparsity_type {prune_args.sparsity_type}") from exc

    print(f"[INFO] Pruning with method={prune_args.prune_method}, s1={s1}")
    logging.info(f"[INFO] Pruning start method={prune_args.prune_method}, s1={s1}")

    if prune_args.prune_method == "wanda":
        prune_wanda(prune_args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
    elif "magnitude" in prune_args.prune_method:
        prune_magnitude(prune_args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
    elif "sparsegpt" in prune_args.prune_method:
        prune_sparsegpt(prune_args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
    elif "ablate" in prune_args.prune_method:
        prune_ablate(prune_args, model, tokenizer, device, prune_n=prune_n, prune_m=prune_m)
    else:
        raise ValueError(f"Unsupported prune_method: {prune_args.prune_method}")

    sparsity_ratio = check_sparsity(model)
    print(f"[INFO] Sparsity sanity check: {sparsity_ratio:.4f}")
    logging.info(f"[INFO] Sparsity sanity check: {sparsity_ratio:.4f}")

    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"[INFO] Saved pruned model to {model_dir}")
    logging.info(f"[INFO] Saved pruned model to {model_dir}")
    del model, tokenizer
    gc.collect()
    torch.cuda.empty_cache()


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


def _run_teal_ppl(args, model_name: str, teal_path: str, device: str, eval_sparsity: bool, debug: bool, seq_len: Optional[int]) -> float:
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
    # Per request: evaluate PPL at sparsity 0 (no additional masking during inference).
    model.set_uniform_sparsity(0.0)
    input_device = _resolve_input_device(model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    ppl = teal_eval_ppl(model, tokenizer, device=input_device, dataset=dataset, debug=debug)
    _print_mem("run_teal_ppl: after eval_ppl")

    del model, tokenizer, dataset
    gc.collect()
    torch.cuda.empty_cache()
    return float(ppl)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Static pruning + quantization PPL runner.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B (case-insensitive).",
    )
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, required=True, help="Pruning sparsity (percent or fraction).")
    parser.add_argument("--bits", type=int, default=4, help="Weight quantization bits (4 or 8).")
    parser.add_argument("--seq-len", type=int, default=None, help="Optional sequence length cap for pruning/histogram eval.")
    parser.add_argument("--load-device", type=str, default="cpu", help="Device map for pre-quant load (e.g., cpu or auto).")
    parser.add_argument("--run-device", type=str, default=None, help="Device to place model after quantization (default: cuda if available else cpu).")
    parser.add_argument("--prune-nsamples", type=int, default=128, help="Calibration samples for pruning.")
    parser.add_argument("--prune-seed", type=int, default=0, help="Seed for pruning data sampling.")
    parser.add_argument("--prune-sparsity-type", type=str, default="unstructured", help="Sparsity type (unstructured or n:m like 2:4).")
    parser.add_argument("--prune-use-variant", action="store_true", help="Use Wanda variant (per original implementation).")
    parser.add_argument("--eval-sparsity", action="store_true", help="Pass eval_sparsity flag to TEAL.")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for CSV outputs.")
    parser.add_argument("--log-file", type=str, default=None, help="Log file path.")
    parser.add_argument("--debug", action="store_true", help="Enable tqdm/debug logging in TEAL PPL evaluation.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.base_model)
    args.base_model = canonical_model

    spdp_home = _require_spdp_home()

    s1 = _normalize_sparsity(args.s1)

    output_dir = args.output_dir or os.path.join(spdp_home, "results")
    os.makedirs(output_dir, exist_ok=True)
    log_file = args.log_file or os.path.join(output_dir, "spq_ppl.log")
    _setup_logging(log_file)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] s1={s1:.4f}")
    logging.info(f"[INFO] s1={s1:.4f}")

    run_tag = f"{args.method}{_format_s(s1)}"
    model_dir = os.path.join(spdp_home, "wanda", "out", base_slug, "unstructured", run_tag)
    wanda_tag = f"wanda{_format_s(s1)}"
    teal_output = os.path.join(spdp_home, "TEAL", "models", "quant-rtn", base_slug, wanda_tag, "histogram")
    os.makedirs(teal_output, exist_ok=True)

    records: List[Dict[str, Any]] = []
    try:
        _maybe_run_pruning(args, spdp_home, s1, model_dir, args.seq_len)

        hist_dir = os.path.join(teal_output, "histograms")
        if os.path.isdir(hist_dir):
            missing_hist = _find_missing_histogram_files(model_dir, hist_dir)
            if missing_hist:
                preview = ", ".join(missing_hist[:3])
                more = len(missing_hist) - 3
                if more > 0:
                    preview = f"{preview}, ... (+{more} more)"
                reason = f"incomplete histogram directory (missing files: {preview})"
                print(f"[WARN] Existing histogram dir is incomplete: {hist_dir}")
                logging.warning("[WARN] Existing histogram dir is incomplete: %s", hist_dir)
                _rebuild_histograms(args, model_dir, teal_output, reason=reason)
            else:
                print(f"[INFO] Skipping histogram build (exists dir): {hist_dir}")
                logging.info(f"[INFO] Skip histogram build (exists dir): {hist_dir}")
        else:
            _rebuild_histograms(args, model_dir, teal_output, reason="missing histogram directory")

        print(f"[INFO] Evaluating TEAL PPL at sparsity s=0.0")
        logging.info(f"[INFO] Evaluating TEAL PPL at sparsity s=0.0")
        try:
            ppl = _run_teal_ppl(
                args,
                model_dir,
                teal_output,
                device="auto",
                eval_sparsity=args.eval_sparsity,
                debug=args.debug,
                seq_len=args.seq_len,
            )
        except Exception as eval_exc:  # pylint: disable=broad-except
            if not _is_histogram_related_error(eval_exc, hist_dir):
                raise
            print(f"[WARN] Histogram load failed during eval; rebuilding once and retrying: {eval_exc}")
            logging.warning("[WARN] Histogram load failed during eval; rebuilding once and retrying: %s", eval_exc)
            _rebuild_histograms(args, model_dir, teal_output, reason=f"eval failure: {eval_exc}")
            ppl = _run_teal_ppl(
                args,
                model_dir,
                teal_output,
                device="auto",
                eval_sparsity=args.eval_sparsity,
                debug=args.debug,
                seq_len=args.seq_len,
            )
        print(f"[INFO] Uniform PPL={ppl:.3f}")
        logging.info(f"[INFO] Uniform PPL={ppl:.3f}")

        records.append(
            {
                "s1": s1,
                "bits": args.bits,
                "method": args.method,
                "base_model": args.base_model,
                "uniform_ppl": ppl,
            }
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Pipeline failed for s1={s1}: {exc}")
        logging.exception("Pipeline failure", exc_info=exc)

    if not records:
        print("[INFO] No records to save; exiting.")
        return

    csv_path = os.path.join(output_dir, "spq_ppl_results.csv")
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info(f"[INFO] Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()

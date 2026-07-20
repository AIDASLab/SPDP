#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HF Transformers TTFT/TPOT benchmark runner for dense and sparse (SPDP/SpInfer) checkpoints.

Example:
python run_model.py \
  --model-id $SPDP_HOME/transformers-spdp/spdp_utils/meta-llama/llama-2-7b-hf-wanda0.45-spinfer \
  --device cuda --dtype float16 \
  --attn sdpa \
  --input-tokens 256 \
  --max-new-tokens 256 \
  --warmup 5 --repeat 15 \
  --save-per-iter 1 \
  --outdir $SPDP_HOME/transformers-spdp/spdp_utils/results

This mirrors `run_sparse_model.py` but keeps the interface lightweight: no histogram or
dynamic pruning knobs are required while still respecting the sparse metadata emitted by
`run_edit_model.py`.
"""

import argparse
import contextlib
import importlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import psutil
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

try:
    from datasets import load_dataset
except ImportError:  # datasets may be optional in some environments
    load_dataset = None


VALID_BASE_TOKEN_LENGTHS = {8, 16, 32, 64, 128}
PROMPT_BATCH_MULTIPLIER = 8
SEMANTIC_PROMPT_SEGMENTS = [
    "System: You are a helpful assistant that reasons about sparse transformer inference.",
    "User: Explain the motivation behind pruning projection matrices in large language models.",
    "Assistant: Pruning removes redundant structure so kernels can skip computation while keeping accuracy high.",
    "User: Summarize how SpInfer compression differs from traditional block sparsity approaches.",
    "Assistant: SpInfer stores bitmap metadata so the kernel selectively multiplies only the surviving weights.",
    "User: Highlight the latency impact when specialized sparse kernels replace dense GEMM operations.",
    "Assistant: Tail latency drops because each decode step touches fewer values and leverages memory friendly layouts.",
]


# ----------------------------
# Utilities
# ----------------------------

def sync():
    """Synchronize CUDA if available."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextlib.contextmanager
def timer(label: str):
    """Wall-clock timer with CUDA sync."""
    sync()
    t0 = time.perf_counter()
    yield
    sync()
    dt = (time.perf_counter() - t0) * 1000.0
    print(f"[TIME] {label}: {dt:.3f} ms")


def run_with_timer(label: str, fn):
    with timer(label):
        return fn()


def humanize_bytes(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if n < 1024:
            return f"{n:.2f}{unit}"
        n /= 1024
    return f"{n:.2f}PB"


def gpu_mem_snapshot(tag: str):
    if not torch.cuda.is_available():
        print(f"[GPU MEM][{tag}] CUDA not available.")
        return
    dev = torch.cuda.current_device()
    cur_alloc = torch.cuda.memory_allocated(dev)
    cur_resv = torch.cuda.memory_reserved(dev)
    peak_alloc = torch.cuda.max_memory_allocated(dev)
    peak_resv = torch.cuda.max_memory_reserved(dev)
    free, total = torch.cuda.mem_get_info(dev)
    print(
        f"[GPU MEM][{tag}] "
        f"alloc={humanize_bytes(cur_alloc)}, reserved={humanize_bytes(cur_resv)}, "
        f"peak_alloc={humanize_bytes(peak_alloc)}, peak_reserved={humanize_bytes(peak_resv)}, "
        f"free={humanize_bytes(free)}, total={humanize_bytes(total)}"
    )


def current_gpu_mem():
    if not torch.cuda.is_available():
        return None
    dev = torch.cuda.current_device()
    free, total = torch.cuda.mem_get_info(dev)
    return {
        "alloc_bytes": int(torch.cuda.memory_allocated(dev)),
        "reserved_bytes": int(torch.cuda.memory_reserved(dev)),
        "peak_alloc_bytes": int(torch.cuda.max_memory_allocated(dev)),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(dev)),
        "free_bytes": int(free),
        "total_bytes": int(total),
    }


def cpu_rss_bytes():
    return int(psutil.Process(os.getpid()).memory_info().rss)


def reset_gpu_peaks():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def to_dtype(dtype_str: str):
    s = dtype_str.lower()
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def sanitize_filename(s: str) -> str:
    import re as _re
    return _re.sub(r"[^a-zA-Z0-9._-]+", "_", s)[:128]


def summarize(xs):
    import numpy as np
    a = np.array(xs, dtype=float)
    return {
        "mean": float(a.mean()),
        "std": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "min": float(a.min()),
        "max": float(a.max()),
        "count": int(a.size),
    }


def _parse_input_tokens(value: str) -> int:
    try:
        tokens = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Input token count must be an integer.") from exc
    if tokens <= 0:
        raise argparse.ArgumentTypeError("Input token count must be positive.")
    if tokens in VALID_BASE_TOKEN_LENGTHS or (tokens >= 128 and tokens % 128 == 0):
        return tokens
    raise argparse.ArgumentTypeError(
        "Input token count must be one of {8, 16, 32, 64, 128} or a multiple of 128."
    )


def _slice_tensor_dict(tensor_dict: dict[str, torch.Tensor], length: int) -> dict[str, torch.Tensor]:
    sliced: dict[str, torch.Tensor] = {}
    for key, value in tensor_dict.items():
        if torch.is_tensor(value):
            if value.ndim > 0 and value.shape[-1] >= length:
                sliced[key] = value[..., :length].clone()
            else:
                sliced[key] = value.clone()
        else:
            sliced[key] = value
    return sliced


def _replicate_batch(tensor_dict: dict[str, torch.Tensor], batch_size: int) -> dict[str, torch.Tensor]:
    if batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    replicated: dict[str, torch.Tensor] = {}
    for key, value in tensor_dict.items():
        if torch.is_tensor(value):
            if value.dim() == 0:
                replicated[key] = value.clone()
            else:
                repeats = [batch_size] + [1] * (value.dim() - 1)
                replicated[key] = value.repeat(*repeats)
        else:
            replicated[key] = value
    return replicated


def _build_static_prompt_inputs(tokenizer, token_count: int) -> tuple[dict[str, torch.Tensor], str]:
    snippet_index = 0
    accumulated_text = ""
    candidate = None
    while True:
        snippet = SEMANTIC_PROMPT_SEGMENTS[snippet_index % len(SEMANTIC_PROMPT_SEGMENTS)]
        accumulated_text = snippet if candidate is None else f"{accumulated_text}\n{snippet}"
        candidate = tokenizer(accumulated_text, return_tensors="pt")
        length = int(candidate["input_ids"].shape[-1])
        snippet_index += 1
        if length >= token_count:
            break

    sliced = _slice_tensor_dict(candidate, token_count)
    actual_len = int(sliced["input_ids"].shape[-1])
    if actual_len != token_count:
        raise ValueError(f"Failed to construct prompt with exactly {token_count} tokens (got {actual_len}).")
    preview = tokenizer.decode(sliced["input_ids"][0], skip_special_tokens=True)
    return sliced, preview


def build_c4_prompt_inputs(tokenizer, token_count: int, *, cache_dir: str | None = None) -> tuple[dict[str, torch.Tensor], str]:
    if token_count <= 0:
        raise ValueError("token_count must be positive.")
    if load_dataset is None:
        print("[prompt] datasets library missing; falling back to static prompt segments.")
        return _build_static_prompt_inputs(tokenizer, token_count)

    dataset = None
    try:
        dataset = load_dataset("c4", "en", split="train", streaming=True, cache_dir=cache_dir)
    except Exception as exc:  # noqa: BLE001
        print(f"[prompt] Failed to load C4 dataset ({exc}). Falling back to static prompt segments.")
        return _build_static_prompt_inputs(tokenizer, token_count)

    collected_text = ""
    for example in dataset:
        text = example.get("text", "")
        if not isinstance(text, str):
            continue
        text = text.strip()
        if not text:
            continue
        collected_text = f"{collected_text}\n{text}" if collected_text else text
        encoded = tokenizer(collected_text, return_tensors="pt")
        length = int(encoded["input_ids"].shape[-1])
        if length >= token_count:
            sliced = _slice_tensor_dict(encoded, token_count)
            actual_len = int(sliced["input_ids"].shape[-1])
            if actual_len != token_count:
                raise ValueError(
                    f"Failed to construct prompt with exactly {token_count} tokens (got {actual_len})."
                )
            preview = tokenizer.decode(sliced["input_ids"][0], skip_special_tokens=True)
            return sliced, preview

    print("[prompt] C4 stream exhausted before reaching desired token count; using static prompt segments.")
    return _build_static_prompt_inputs(tokenizer, token_count)


class MemoryTracker:
    """Keep GPU/CPU memory snapshots in sync with console logging."""

    def __init__(self):
        self._cuda = torch.cuda.is_available()
        self.gpu = {}
        self.cpu = {"before_load": cpu_rss_bytes()}
        if self._cuda:
            torch.cuda.empty_cache()
        reset_gpu_peaks()

    def snapshot_gpu(self, tag: str, *, verbose: bool = False):
        stats = current_gpu_mem() if self._cuda else None
        self.gpu[tag] = stats
        if verbose:
            gpu_mem_snapshot(tag)
        return stats

    def snapshot_cpu(self, tag: str):
        self.cpu[tag] = cpu_rss_bytes()
        return self.cpu[tag]

    def as_dict(self):
        return {
            "before_load": self.gpu.get("before_load"),
            "after_model_load": self.gpu.get("after_model_load"),
            "after_to_device": self.gpu.get("after_to_device"),
            "after_compile": self.gpu.get("after_compile"),
            "cpu_rss_bytes": {
                "before_load": self.cpu.get("before_load"),
                "after_model_load": self.cpu.get("after_model_load"),
            },
        }


# ----------------------------
# Sparse checkpoint support (SPDP / SpInfer)
# ----------------------------

def _import_from_path(qualified_path: str):
    """Import attribute referenced by 'pkg.module:attr' or 'pkg.module.attr'."""
    if ":" in qualified_path:
        module_name, attr = qualified_path.split(":", 1)
    else:
        module_name, attr = qualified_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _resolve_local_model_dir(maybe_path: Path) -> Path | None:
    """Return a local directory containing config.json if resolvable, else None."""
    if not maybe_path.exists():
        return None
    if maybe_path.is_file():
        maybe_path = maybe_path.parent
    if (maybe_path / "config.json").is_file():
        return maybe_path
    candidates = [p for p in maybe_path.iterdir() if p.is_dir() and (p / "config.json").is_file()]
    if len(candidates) == 1:
        return candidates[0]
    return None


def _select_sparse_cls_from_config(config_dict: dict) -> type | None:
    """Return sparse class type if config advertises one, else None."""
    sparse_class_name = config_dict.get("spdp_model_class")
    if not sparse_class_name:
        return None

    auto_map = config_dict.get("auto_map") or {}
    target_entry = None
    if isinstance(auto_map, dict):
        entry = auto_map.get("AutoModelForCausalLM")
        if isinstance(entry, str):
            target_entry = entry
        elif isinstance(entry, list):
            target_entry = next((s for s in reversed(entry) if isinstance(s, str)), None)
    if target_entry is None:
        target_entry = f"transformers.models.llama.modeling_llama_sparse.{sparse_class_name}"
    return _import_from_path(target_entry)


def _resolve_model_ref_for_tokenizer(model_id: str) -> str | Path:
    """Prefer local directory with config.json; otherwise return HF Hub id."""
    p = Path(model_id)
    local = _resolve_local_model_dir(p) if p.exists() else None
    return local if local is not None else model_id


def _load_model_auto(model_id: str, dtype, attn_impl: str):
    """
    Always read AutoConfig (local OR Hub). If config advertises a sparse class,
    import and load it; otherwise fall back to AutoModelForCausalLM.
    """
    kwargs = {}
    if attn_impl and attn_impl != "eager":
        kwargs["attn_implementation"] = attn_impl

    model_ref = _resolve_model_ref_for_tokenizer(model_id)
    config = AutoConfig.from_pretrained(model_ref)
    sparse_cls = _select_sparse_cls_from_config(config.to_dict()) or AutoModelForCausalLM
    model = sparse_cls.from_pretrained(model_ref, dtype=dtype, **kwargs)
    return model, config


def _load_tokenizer(model_id: str, disable_fast: bool):
    src = _resolve_model_ref_for_tokenizer(model_id)
    tok = AutoTokenizer.from_pretrained(src, use_fast=not disable_fast)
    if tok.pad_token is None and tok.eos_token is not None:
        tok.pad_token = tok.eos_token
    return tok


# ----------------------------
# TTFT / TPOT measurement (one run)
# ----------------------------

@torch.no_grad()
def measure_ttft_tpot_once(
    model,
    base_inputs: dict[str, torch.Tensor],
    device: str,
    max_new_tokens: int,
):
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in base_inputs.items()
    }
    input_len = int(inputs["input_ids"].shape[-1])

    _ = model(**inputs, use_cache=True)  # warmup
    sync()

    reset_gpu_peaks()
    torch.cuda.nvtx.range_push(f"measurement range(Prefill)")
    t0 = time.perf_counter()

    outputs = model(**inputs, use_cache=True)
    past_key_values = outputs.past_key_values

    step_inputs = {
        "input_ids": inputs["input_ids"][:, -1:],
        "past_key_values": past_key_values,
        "use_cache": True,
    }
    sync()
    _t1 = time.perf_counter()
    torch.cuda.nvtx.range_pop()
    out1 = model(**step_inputs)
    sync()
    TTFT_ms = (time.perf_counter() - t0) * 1000.0

    next_token = out1.logits[:, -1, :].argmax(-1, keepdim=True)
    generated = torch.cat([inputs["input_ids"], next_token], dim=-1)
    past_key_values = out1.past_key_values

    first_step_ms = (time.perf_counter() - _t1) * 1000.0

    per_token_ms = [float(first_step_ms)]
    tokens_emitted = 1
    torch.cuda.nvtx.range_push(f"measurement range(Decoding)")
    while tokens_emitted < max_new_tokens:
        step_inputs = {
            "input_ids": generated[:, -1:],
            "past_key_values": past_key_values,
            "use_cache": True,
        }
        sync()
        t_s = time.perf_counter()
        out = model(**step_inputs)
        sync()
        dt_ms = (time.perf_counter() - t_s) * 1000.0
        per_token_ms.append(float(dt_ms))

        next_token = out.logits[:, -1, :].argmax(-1, keepdim=True)
        generated = torch.cat([generated, next_token], dim=-1)
        past_key_values = out.past_key_values
        tokens_emitted += 1
    torch.cuda.nvtx.range_pop()
    TPOT_ms = float(sum(per_token_ms) / len(per_token_ms)) if per_token_ms else None
    gen_len = int(generated.shape[-1])
    out_tokens = gen_len - input_len

    return {
        "TTFT_ms": float(TTFT_ms),
        "TPOT_ms": TPOT_ms,
        "per_token_ms": per_token_ms,
        "input_len_tokens": input_len,
        "generated_tokens": out_tokens,
    }


# ----------------------------
# Main helpers
# ----------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", type=str, required=True,
                        help="HF repo id or local checkpoint dir (or its parent) containing config.json")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dtype", type=str, default="bfloat16", choices=["bfloat16", "float16", "float32"])
    parser.add_argument("--attn", type=str, default="sdpa", choices=["eager", "sdpa", "flash_attention_2"])
    parser.add_argument("--disable-fast-tokenizer", action="store_true")

    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--compile-mode", type=str, default="reduce-overhead",
                        choices=["default", "reduce-overhead", "max-autotune"])
    parser.add_argument("--fullgraph", type=int, default=0)

    parser.add_argument("--input-tokens", type=_parse_input_tokens, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=1)

    parser.add_argument("--outdir", type=str, default="./")
    parser.add_argument("--outfile", type=str, default="")
    parser.add_argument("--save-per-iter", type=int, default=0)
    parser.add_argument("--sp-ratio", type=float, default=0.0)
    parser.add_argument("--compression-format", type=str, default="")
    parser.add_argument("--c4-cache-dir", type=str, default=None)

    return parser.parse_args()


def run_benchmark(model, base_inputs_cpu, args):
    ttft_list, tpot_list, per_iter_details = [], [], []
    total_iters = args.warmup + args.repeat
    for i in range(total_iters):
        res = measure_ttft_tpot_once(
            model=model,
            base_inputs=base_inputs_cpu,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        if i < args.warmup:
            if i == args.warmup - 1:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("repeat")
            continue
        iter_idx = i - args.warmup
        ttft_list.append(res["TTFT_ms"])
        tpot_list.append(res["TPOT_ms"])
        if args.save_per_iter:
            per_iter_details.append({
                "iter": iter_idx,
                "TTFT_ms": res["TTFT_ms"],
                "TPOT_ms": res["TPOT_ms"],
                "per_token_ms": res["per_token_ms"],
                "input_len_tokens": res["input_len_tokens"],
                "generated_tokens": res["generated_tokens"],
            })
    return {
        "ttft": ttft_list,
        "tpot": tpot_list,
        "per_iter": per_iter_details,
    }


def build_summary(args, dtype, compiled, tracker, input_len_tokens: int, metrics, timestamp: str, *,
                  model_class: str, spdp_format: str | None, prompt_preview: str, batch_size: int):
    summary = {
        "timestamp": timestamp,
        "config": {
            "repeat": args.repeat,
            "max_new_tokens": args.max_new_tokens,
            "input_tokens": args.input_tokens,
            "batch_multiplier": PROMPT_BATCH_MULTIPLIER,
        },
        "metrics": {
            "TTFT_ms": summarize(metrics["ttft"]),
            "TPOT_ms": summarize(metrics["tpot"]),
        },
        "model": {
            "model_id": args.model_id,
            "dtype": str(dtype).replace("torch.", ""),
            "attn_implementation": args.attn,
            "compiled": compiled,
            "compile_mode": args.compile_mode if compiled else None,
            "fullgraph": bool(args.fullgraph) if compiled else None,
            "class_name": model_class,
            "spdp_format": spdp_format,
            "sp_ratio": args.sp_ratio,
            "compression_format": args.compression_format,
        },
        "tokens": {
            "input_tokens": int(args.input_tokens),
            "input_len_tokens": int(input_len_tokens),
            "generated_tokens": int(args.max_new_tokens),
            "batch_size": int(batch_size),
        },
        "env": {
            "device": args.device,
            "cuda_available": torch.cuda.is_available(),
            "torch_version": torch.__version__,
        },
        "memory": tracker.as_dict(),
        "prompt_preview": prompt_preview[:120],
    }
    if args.save_per_iter:
        summary["per_iteration"] = metrics["per_iter"]
    return summary


def save_summary(summary: dict, args, timestamp: str) -> str:
    model_id_sanitized = sanitize_filename(args.model_id)
    warmup_component = sanitize_filename(f"warm{args.warmup}")
    sp_component = sanitize_filename(f"sp{args.sp_ratio}")
    comp_component = sanitize_filename(f"comp{args.compression_format or 'none'}")
    outfile = args.outfile or (
        f"ttft_tpot_{model_id_sanitized}_{sp_component}_{comp_component}_{warmup_component}_rep{args.repeat}_{timestamp}.json"
    )
    out_path = Path(args.outdir) / outfile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[RESULT] Saved: {out_path}")
    return str(out_path)


# ----------------------------
# Main
# ----------------------------

def main():
    args = parse_args()
    dtype = to_dtype(args.dtype)

    tracker = MemoryTracker()
    tracker.snapshot_gpu("before_load")

    tokenizer = run_with_timer(
        "tokenizer_load",
        lambda: _load_tokenizer(args.model_id, args.disable_fast_tokenizer),
    )
    model, config = run_with_timer(
        "model_load",
        lambda: _load_model_auto(
            args.model_id,
            dtype,
            args.attn,
        ),
    )

    tracker.snapshot_cpu("after_model_load")
    tracker.snapshot_gpu("after_model_load", verbose=True)

    model = run_with_timer(
        "to_device_eval",
        lambda: model.to(args.device).eval(),
    )
    tracker.snapshot_gpu("after_to_device", verbose=True)

    compiled = False
    if args.compile:
        label = f"torch.compile[{args.compile_mode}, fullgraph={bool(args.fullgraph)}]"
        model = run_with_timer(
            label,
            lambda: torch.compile(model, mode=args.compile_mode, fullgraph=bool(args.fullgraph)),
        )
        compiled = True
        tracker.snapshot_gpu("after_compile", verbose=True)

    prompt_inputs_cpu, prompt_preview = build_c4_prompt_inputs(
        tokenizer,
        args.input_tokens,
        cache_dir=args.c4_cache_dir,
    )
    input_len_tokens = int(prompt_inputs_cpu["input_ids"].shape[-1])
    batched_inputs_cpu = _replicate_batch(prompt_inputs_cpu, PROMPT_BATCH_MULTIPLIER)
    torch.cuda.nvtx.range_push("warmup")
    metrics = run_benchmark(model, batched_inputs_cpu, args)
    torch.cuda.nvtx.range_pop()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = build_summary(
        args,
        dtype,
        compiled,
        tracker,
        input_len_tokens,
        metrics,
        timestamp,
        model_class=model.__class__.__name__,
        spdp_format=getattr(config, "spdp_format", None),
        prompt_preview=prompt_preview,
        batch_size=PROMPT_BATCH_MULTIPLIER,
    )
    out_path = save_summary(summary, args, timestamp)

    print(json.dumps({
        "repeat": args.repeat,
        "input_tokens": summary["tokens"]["input_len_tokens"],
        "TTFT_ms.mean": summary["metrics"]["TTFT_ms"]["mean"],
        "TPOT_ms.mean": summary["metrics"]["TPOT_ms"]["mean"],
        "batch_size": PROMPT_BATCH_MULTIPLIER,
        "sp_ratio": args.sp_ratio,
        "compression_format": args.compression_format,
        "outfile": out_path,
    }, indent=2))


if __name__ == "__main__":
    main()

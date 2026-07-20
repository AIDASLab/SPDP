#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SPDP v5 (decode spMspV, N==1) benchmark runner.

v5 reuses the *v3-edited* checkpoint and compressed format; it only swaps the
decode kernel. So this runner loads the same sparse model as the v3 runner and
overrides every SPDP linear's kernel to "v5" post-load. The v5 column-meta
(ColOffsetPacked / ColIDPacked) is derived lazily on the first forward from the
v3 tile_offset + col_info buffers. Runs at batch=1 (v5 supports N==1 only).
"""

import json
from datetime import datetime

import torch

try:
    from . import run_spdp_model as base
except ImportError:  # pragma: no cover - direct script execution
    if __package__:
        raise
    import run_spdp_model as base  # type: ignore[no-redef]


def _validate_v5_contract(config) -> tuple[str, str]:
    cfg_dict = config.to_dict() if hasattr(config, "to_dict") else {}
    spdp_model_class = cfg_dict.get("spdp_model_class")
    if not isinstance(spdp_model_class, str) or "LlamaSparse" not in spdp_model_class:
        raise RuntimeError(
            "v5 runner requires sparse Llama metadata: config.spdp_model_class must contain 'LlamaSparse'."
        )
    if not hasattr(torch.ops, "spmm_package") or not hasattr(torch.ops.spmm_package, "spdp_v5"):
        raise RuntimeError("v5 runner requires torch.ops.spmm_package.spdp_v5 (rebuild the extension).")
    if not hasattr(torch.ops.spmm_package, "build_colmeta_v4"):
        raise RuntimeError("v5 runner requires torch.ops.spmm_package.build_colmeta_v4.")
    return spdp_model_class, "v5"


def _force_v5_kernel(model) -> int:
    """Override every SPDP linear (has _get_colmeta_v4) to the v5 decode kernel."""
    n = 0
    for module in model.modules():
        if hasattr(module, "_get_colmeta_v4") and hasattr(module, "_spdp_kernel"):
            module._spdp_kernel = "v5"
            n += 1
    return n


def main() -> None:
    args = base.parse_args()
    dtype = base.to_dtype(args.dtype)

    tracker = base.MemoryTracker()
    tracker.snapshot_gpu("before_load")

    tokenizer = base.run_with_timer(
        "tokenizer_load",
        lambda: base._load_tokenizer(args.model_id, args.disable_fast_tokenizer),
    )
    model = base.run_with_timer(
        "model_load",
        lambda: base._load_model_sparse_or_dense(
            args.model_id,
            dtype,
            args.attn,
            args.dynamic_pruning,
            args.sp_ratio,  # DYNAMIC ratio (reversed CLI: --sp-ratio carries DP)
            f"{args.histogram_path}/histograms",
        ),
    )

    model_ref = base._resolve_model_ref_for_tokenizer(args.model_id)
    config = base.AutoConfig.from_pretrained(model_ref)
    spdp_model_class, spdp_kernel = _validate_v5_contract(config)

    n_overridden = _force_v5_kernel(model)
    print(f"[v5] overrode {n_overridden} SPDP linear layers to the v5 decode kernel")
    if n_overridden == 0:
        raise RuntimeError("v5 runner found no SPDP linear layers to override (wrong checkpoint?).")

    tracker.snapshot_cpu("after_model_load")
    tracker.snapshot_gpu("after_model_load", verbose=True)

    model = base.run_with_timer("to_device_eval", lambda: model.to(args.device).eval())
    tracker.snapshot_gpu("after_to_device", verbose=True)

    # F1: apply the requested dynamic ratio and FAIL CLOSED if it did not take
    # effect. `args.sp_ratio` is the dynamic ratio (reversed CLI).
    effective = base.apply_and_verify_dynamic_pruning(model, args.sp_ratio, args.dynamic_pruning)
    print(f"[SPARSITY] effective={effective}")

    compiled = False
    if args.compile:
        label = f"torch.compile[{args.compile_mode}, fullgraph={bool(args.fullgraph)}]"
        model = base.run_with_timer(
            label,
            lambda: torch.compile(model, mode=args.compile_mode, fullgraph=bool(args.fullgraph)),
        )
        compiled = True
        tracker.snapshot_gpu("after_compile", verbose=True)

    prompt_inputs_cpu, prompt_preview = base.build_c4_prompt_inputs(
        tokenizer, args.input_tokens, cache_dir=args.c4_cache_dir
    )
    input_len_tokens = int(prompt_inputs_cpu["input_ids"].shape[-1])
    torch.cuda.nvtx.range_push("warmup")
    metrics = base.run_benchmark(model, prompt_inputs_cpu, args)  # batch=1 (v5 requires N==1)
    torch.cuda.nvtx.range_pop()

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary = base.build_summary(args, dtype, compiled, tracker, input_len_tokens, metrics, timestamp, prompt_preview, effective)
    summary.setdefault("model", {})
    summary["model"]["spdp_kernel"] = spdp_kernel
    summary["model"]["spdp_model_class"] = spdp_model_class
    summary.setdefault("tokens", {})["batch_size"] = 1
    out_path = base.save_summary(summary, args, timestamp)

    print(json.dumps({
        "repeat": args.repeat,
        "input_tokens": summary["tokens"]["input_len_tokens"],
        "TTFT_ms.mean": summary["metrics"]["TTFT_ms"]["mean"],
        "TPOT_ms.mean": summary["metrics"]["TPOT_ms"]["mean"],
        "dp_ratio": args.dp_ratio,
        "sp_ratio": args.sp_ratio,
        "compression_format": args.compression_format,
        "spdp_kernel": spdp_kernel,
        "batch_size": 1,
        "outfile": out_path,
    }, indent=2))


if __name__ == "__main__":
    main()

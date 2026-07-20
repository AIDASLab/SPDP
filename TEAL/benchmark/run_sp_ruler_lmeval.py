#!/usr/bin/env python
"""
Structured pruning (SP) + RULER lm-eval-harness driver with sequence-length sweeps.

Example:
export SPDP_HOME=/path/to/spdp
python TEAL/benchmark/run_sp_ruler_lmeval.py \
  --s1 0.10 \
  --method wanda \
  --base-model Qwen/Qwen3-32B \
  --max-seq-lengths \"4096,8192,16384\" \
  --lm-batch auto \
  --lm-max-batch-size 32 \
  --lm-dtype float16 \
  --output-dir results
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from lm_eval import evaluator
from lm_eval.models.huggingface import HFLM


def get_hf_allow_code_eval():
    return os.environ.get("HF_ALLOW_CODE_EVAL") == "1"


def _require_spdp_home() -> str:
    spdp_home = os.environ.get("SPDP_HOME")
    if not spdp_home:
        raise EnvironmentError("SPDP_HOME environment variable is not set.")
    return spdp_home


_ALLOWED_MODELS: Dict[str, Tuple[str, str]] = {
    "meta-llama/llama-2-7b-hf": ("meta-llama/Llama-2-7b-hf", "llama2_7b"),
    "qwen/qwen3-32b": ("Qwen/Qwen3-32B", "qwen3_32b"),
    "qwen3-32b": ("Qwen/Qwen3-32B", "qwen3_32b"),
}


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


def _resolve_torch_dtype(name: Optional[str]):
    if name is None:
        return None
    lowered = str(name).lower()
    if lowered in ("float16", "fp16", "half"):
        return torch.float16
    if lowered in ("bfloat16", "bf16"):
        return torch.bfloat16
    if lowered in ("float32", "fp32"):
        return torch.float32
    return None


def _parse_seq_lengths(seq_lengths: str) -> List[int]:
    """Parse comma/space separated sequence lengths into a sorted unique list."""
    if not seq_lengths:
        raise argparse.ArgumentTypeError("max-seq-lengths cannot be empty.")
    raw_parts = seq_lengths.replace(";", ",").replace(" ", ",").split(",")
    lengths: List[int] = []
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        try:
            val = int(part)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid sequence length: {part}") from exc
        if val <= 0:
            raise argparse.ArgumentTypeError(f"Sequence length must be positive: {part}")
        lengths.append(val)
    if not lengths:
        raise argparse.ArgumentTypeError("No valid sequence lengths were provided.")
    return sorted(set(lengths))


def _parse_lm_batch(value) -> int | str | None:
    """Allow integer batch sizes or the literal 'auto'."""
    if value is None:
        return None
    if isinstance(value, int):
        return value
    text = str(value).strip().lower()
    if text == "auto":
        return "auto"
    try:
        return int(text)
    except ValueError as exc:  # pragma: no cover - arg parsing
        raise argparse.ArgumentTypeError("lm-batch must be an int or 'auto'.") from exc


def _json_default(obj):
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, (np.dtype, torch.dtype)):
        return str(obj)
    raise TypeError(f"Object of type {obj.__class__.__name__} is not JSON serializable")


def _sanitize_for_json(obj):
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj
    if isinstance(obj, dict):
        return {key: _sanitize_for_json(val) for key, val in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_json(val) for val in obj]
    if callable(obj):
        name = getattr(obj, "__name__", obj.__class__.__name__)
        module = getattr(obj, "__module__", None)
        return f"<function {module}.{name}>" if module else f"<function {name}>"
    return repr(obj)


def _maybe_run_pruning(args, spdp_home: str, base_slug: str, s1: float) -> None:
    from utils.pruning_mask import pruning_artifacts_ready, save_pruning_mask_artifacts

    model_dir = os.path.join(
        spdp_home, "wanda", "out", base_slug, args.prune_sparsity_type, f"{args.method}{_format_s(s1)}"
    )
    artifacts_ready = pruning_artifacts_ready(model_dir)
    if artifacts_ready and not args.force_prune:
        print(f"[INFO] Skipping pruning, found existing model at {model_dir}")
        logging.info("[INFO] Skip pruning (exists): %s", model_dir)
        return
    if args.skip_prune:
        if not artifacts_ready:
            raise FileNotFoundError(f"--skip-prune is set but pruning artifact is missing: {model_dir}")
        print("[INFO] Pruning step skipped by flag.")
        logging.info("[INFO] Pruning step skipped by flag.")
        return

    # Late import after path setup in main.
    from lib.prune import prune_ablate, prune_magnitude, prune_sparsegpt, prune_wanda, check_sparsity
    from utils.utils import resolve_input_device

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
    model.seqlen = model.config.max_position_embeddings
    tokenizer = AutoTokenizer.from_pretrained(prune_args.model, use_fast=False)

    device = resolve_input_device(model, torch.device("cuda" if torch.cuda.is_available() else "cpu"))

    prune_n = prune_m = 0
    if prune_args.sparsity_type != "unstructured":
        try:
            prune_n, prune_m = map(int, prune_args.sparsity_type.split(":"))
        except Exception as exc:  # pylint: disable=broad-except
            raise ValueError(f"Invalid sparsity_type {prune_args.sparsity_type}") from exc

    print(f"[INFO] Pruning with method={prune_args.prune_method}, s1={s1}")
    logging.info("[INFO] Pruning start method=%s, s1=%s", prune_args.prune_method, _format_s(s1))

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
    logging.info("[INFO] Sparsity sanity check: %.4f", sparsity_ratio)

    mask_path = save_pruning_mask_artifacts(
        model,
        tokenizer,
        model_dir,
        base_model=prune_args.model,
        prune_method=prune_args.prune_method,
        sparsity_ratio=s1,
        sparsity_type=prune_args.sparsity_type,
    )
    print(f"[INFO] Saved pruning mask to {mask_path}")
    logging.info("[INFO] Saved pruning mask to %s", mask_path)


def _extract_lmeval_metrics(results_payload: Dict[str, Any], tasks: Sequence[str]) -> Dict[str, Any]:
    results = results_payload.get("results", {})
    metrics: Dict[str, Any] = {}
    for task in tasks:
        task_res = results.get(task, {})
        for metric_name, val in task_res.items():
            key = f"{task}_{metric_name}"
            if isinstance(val, dict):
                if "mean" in val:
                    metrics[key] = val["mean"]
                if "stderr" in val:
                    metrics[f"{key}_stderr"] = val["stderr"]
            else:
                metrics[key] = val
    return metrics


def _maybe_run_lmeval(
    args,
    spdp_home: str,
    base_slug: str,
    s1: float,
    tasks: Sequence[str],
    run_name: str,
    seq_lengths: List[int],
) -> Dict[str, Any]:
    from utils.pruning_mask import load_pruned_causal_lm, load_pruned_tokenizer

    if args.skip_lmeval:
        print("[INFO] lm-eval step skipped by flag.")
        logging.info("[INFO] lm-eval step skipped by flag.")
        return {}

    model_dir = os.path.join(
        spdp_home, "wanda", "out", base_slug, args.prune_sparsity_type, f"{args.method}{_format_s(s1)}"
    )
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Pruned model directory not found: {model_dir}")

    tokenizer = load_pruned_tokenizer(model_dir, base_model=args.base_model, use_fast=False)
    torch_dtype = _resolve_torch_dtype(args.lm_dtype)
    model = load_pruned_causal_lm(
        model_dir,
        base_model=args.base_model,
        torch_dtype=torch_dtype,
        device_map="auto" if args.lm_device == "auto" else None,
        trust_remote_code=True,
    )
    if args.lm_device != "auto":
        model.to(args.lm_device)

    hf_kwargs = dict(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        device=args.lm_device if args.lm_device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=args.lm_dtype,
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch_size,
        trust_remote_code=True,
    )
    if args.model_max_length is not None:
        hf_kwargs["max_length"] = args.model_max_length

    hf_lm = HFLM(**hf_kwargs)

    metadata = {"max_seq_lengths": seq_lengths, "tokenizer": args.base_model, "s1": s1}

    results = evaluator.simple_evaluate(
        model=hf_lm,
        tasks=list(tasks),
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch_size,
        limit=args.lm_limit,
        num_fewshot=args.num_fewshot,
        fewshot_random_seed=args.fewshot_random_seed,
        confirm_run_unsafe_code=get_hf_allow_code_eval(),
        metadata=metadata,
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, f"sp_ruler_lmeval_{run_name}.json")
    with open(output_json, "w") as fout:
        json.dump(_sanitize_for_json(results), fout, indent=2, default=_json_default)

    return _extract_lmeval_metrics(results, tasks)


def _setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(message)s",
    )


def _init_wandb(args, run_name: str):
    if not args.enable_wandb:
        return None
    import wandb

    os.environ["WANDB_ENTITY"] = args.wandb_entity
    run = wandb.init(project=args.wandb_project, name=f"sp_ruler_{run_name}", reinit=True)
    return run


def _log_to_wandb(run, payload: Dict[str, Any]) -> None:
    if run is None:
        return
    run.log(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured pruning (SP) + RULER lm-eval-harness driver.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, default=0.05, help="Sparsity (percent or fraction) for pruning.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Base model id (allowed: meta-llama/Llama-2-7b-hf, Qwen/Qwen3-32B; case-insensitive).",
    )
    parser.add_argument("--prune-nsamples", type=int, default=128, help="Calibration samples for pruning.")
    parser.add_argument("--prune-seed", type=int, default=0, help="Seed for pruning data sampling.")
    parser.add_argument(
        "--prune-sparsity-type",
        type=str,
        default="unstructured",
        help="Sparsity type (unstructured or n:m like 2:4).",
    )
    parser.add_argument("--prune-use-variant", action="store_true", help="Use Wanda variant (per original implementation).")
    parser.add_argument("--skip-prune", action="store_true", help="Skip pruning step.")
    parser.add_argument("--force-prune", action="store_true", help="Run pruning even if model dir exists.")
    # ruler / seq sweep
    parser.add_argument(
        "--lm-tasks",
        type=str,
        default="ruler",
        help="Comma-separated lm-eval tasks (default: ruler group).",
    )
    parser.add_argument(
        "--max-seq-lengths",
        type=str,
        default="4096,8192,16384,32768,65536,131072",
        help="Comma- or space-separated sequence lengths to sweep for RULER.",
    )
    parser.add_argument(
        "--model-max-length",
        type=int,
        default=None,
        help="Optional max_length override passed to HFLM; leave unset to use model default.",
    )
    # lm-eval
    parser.add_argument(
        "--skip-lmeval",
        action="store_true",
        help="Skip lm-eval step.",
    )
    parser.add_argument(
        "--lm-batch",
        type=_parse_lm_batch,
        default=1,
        help="Batch size for lm-eval (integer or 'auto').",
    )
    parser.add_argument(
        "--lm-max-batch",
        "--lm-max-batch-size",
        dest="lm_max_batch_size",
        type=int,
        default=None,
        help="Max batch size for lm-eval auto search.",
    )
    parser.add_argument(
        "--lm-dtype",
        type=str,
        default="float16",
        help="dtype hint for lm-eval (e.g., float16, bfloat16, auto).",
    )
    parser.add_argument("--lm-device", type=str, default=None, help="Device string for lm-eval; defaults to cuda if available else cpu.")
    parser.add_argument("--lm-limit", type=float, default=None, help="Limit samples per task for lm-eval.")
    parser.add_argument("--num-fewshot", type=int, default=0, help="Number of fewshots.")
    parser.add_argument("--fewshot-random-seed", type=int, default=1234, help="Seed for few-shot sampling.")
    # logging and wandb
    parser.add_argument("--run-name", type=str, default=None, help="Tag used for output filenames and W&B run name.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for CSV and lm-eval JSON outputs.")
    parser.add_argument("--csv-name", type=str, default="sp_ruler_lmeval_results.csv", help="CSV filename for aggregated metrics.")
    parser.add_argument("--log-file", type=str, default="sp_ruler_lmeval.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", type=str, default="sp-lmeval", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.base_model)
    args.base_model = canonical_model

    spdp_home = _require_spdp_home()
    wanda_path = os.path.join(spdp_home, "wanda")
    if wanda_path not in sys.path:
        sys.path.append(wanda_path)

    args.lm_device = args.lm_device or ("cuda" if torch.cuda.is_available() else "cpu")
    s1 = _normalize_sparsity(args.s1)
    seq_lengths = _parse_seq_lengths(args.max_seq_lengths)

    os.makedirs(args.output_dir, exist_ok=True)
    _setup_logging(args.log_file)

    lm_tasks = [task.strip() for task in args.lm_tasks.split(",") if task.strip()]
    if not lm_tasks and not args.skip_lmeval:
        parser.error("At least one task must be provided via --lm-tasks when lm-eval is enabled.")
    tasks_label = "-".join(lm_tasks) if lm_tasks else "notasks"

    run_name = args.run_name or f"{args.method}_{tasks_label}_{base_slug}_s1_{_format_s(s1)}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] s1={s1:.4f}; seq_lengths={seq_lengths}")
    logging.info("[INFO] s1=%.4f; seq_lengths=%s", s1, seq_lengths)

    records: List[Dict[str, Any]] = []
    wandb_run = _init_wandb(args, run_name)

    try:
        _maybe_run_pruning(args, spdp_home, base_slug, s1)
        lm_metrics = _maybe_run_lmeval(args, spdp_home, base_slug, s1, lm_tasks, run_name, seq_lengths)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] SP RULER pipeline failed for s1={s1}: {exc}")
        logging.exception("SP RULER pipeline failure", exc_info=exc)
        lm_metrics = {}
    else:
        row: Dict[str, Any] = {
            "method": args.method,
            "s1": s1,
            "base_model": args.base_model,
            "run_name": run_name,
            "num_fewshot": args.num_fewshot,
            "max_seq_lengths": ";".join(map(str, seq_lengths)),
        }
        row.update(lm_metrics)
        records.append(row)
        _log_to_wandb(wandb_run, row)

    if wandb_run:
        wandb_run.finish()

    if not records:
        print("[INFO] No records to save; exiting.")
        return

    csv_path = os.path.join(args.output_dir, args.csv_name)
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info("[INFO] Saved CSV to %s", csv_path)


if __name__ == "__main__":
    main()

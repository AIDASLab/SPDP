#!/usr/bin/env python
"""Structured pruning (SP) + dense RULER driver (no lm-eval dependency)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if TEAL_ROOT not in sys.path:
    sys.path.append(TEAL_ROOT)

from run_ruler_dense import (
    _init_wandb,
    _json_default,
    _log_to_wandb,
    _parse_seq_lengths,
    _parse_tasks,
    _resolve_torch_dtype,
    _sanitize_for_json,
    _setup_logging,
    flatten_metrics_for_csv,
    run_dense_ruler_with_model,
)
from utils.yarn import (
    add_yarn_args,
    apply_config_overrides,
    build_yarn_config_overrides,
    format_yarn_suffix,
    resolve_model_tag,
    resolve_pruning_seqlen,
)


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


def _maybe_run_pruning(args, spdp_home: str, base_slug: str, s1: float) -> str:
    from utils.pruning_mask import pruning_artifacts_ready, save_pruning_mask_artifacts

    model_dir = os.path.join(
        spdp_home, "wanda", "out", base_slug, args.prune_sparsity_type, f"{args.method}{_format_s(s1)}"
    )
    artifacts_ready = pruning_artifacts_ready(model_dir)
    if artifacts_ready and not args.force_prune:
        print(f"[INFO] Skipping pruning, found existing model at {model_dir}")
        logging.info("[INFO] Skip pruning (exists): %s", model_dir)
        return model_dir
    if args.skip_prune:
        if not artifacts_ready:
            raise FileNotFoundError(f"--skip-prune is set but pruning artifact is missing: {model_dir}")
        print("[INFO] Pruning step skipped by flag.")
        logging.info("[INFO] Pruning step skipped by flag.")
        return model_dir

    # Keep pruning flow/paths identical to existing SP runner.
    from lib.prune import prune_ablate, prune_magnitude, prune_sparsegpt, prune_wanda, check_sparsity
    from utils.utils import resolve_input_device
    import numpy as np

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
        config=apply_config_overrides(
            AutoConfig.from_pretrained(prune_args.model, cache_dir=prune_args.cache_dir, trust_remote_code=True),
            args.config_overrides,
        ),
        torch_dtype=torch.float16,
        cache_dir=prune_args.cache_dir,
        low_cpu_mem_usage=True,
        # device_map="auto",
        tp_plan="auto",
        trust_remote_code=True,
    )
    max_seq_len = getattr(model.config, "max_position_embeddings", None)
    model.seqlen = resolve_pruning_seqlen(args, args.prune_seq_len, max_seq_len)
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
    return model_dir


def _run_dense(
    args,
    model_dir: str,
    tasks: Sequence[str],
    run_name: str,
    seq_lengths: Sequence[int],
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    from utils.pruning_mask import load_pruned_causal_lm, load_pruned_tokenizer

    torch_dtype = _resolve_torch_dtype(args.dtype)
    tokenizer = load_pruned_tokenizer(
        model_dir,
        base_model=args.base_model,
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model_config = AutoConfig.from_pretrained(args.base_model, trust_remote_code=True)
    apply_config_overrides(model_config, args.config_overrides)
    model = load_pruned_causal_lm(
        model_dir,
        base_model=args.base_model,
        config=model_config,
        torch_dtype=torch_dtype,
        # device_map="auto" if args.device == "auto" else None,
        tp_plan="auto",
        trust_remote_code=True,
    )
    if args.device != "auto":
        model.to(args.device)
    model.eval()
    return run_dense_ruler_with_model(
        args,
        tokenizer,
        model,
        tasks,
        seq_lengths,
        run_name,
        on_seq_complete=on_seq_complete,
    )


def _save_sp_outputs(
    args,
    run_name: str,
    tasks: Sequence[str],
    requested_seq_lengths: Sequence[int],
    metrics: Dict[str, Any],
    s1: float,
    last_seq_len: Optional[int] = None,
) -> Tuple[Dict[str, Any], str, str]:
    completed_seq_lengths = [int(seq_key) for seq_key in metrics.get("per_length", {}).keys()]
    if not completed_seq_lengths:
        raise ValueError("No completed sequence lengths found while saving SP outputs.")
    row = flatten_metrics_for_csv(args.base_model, run_name, completed_seq_lengths, metrics)
    row["method"] = args.method
    row["s1"] = s1

    csv_path = os.path.join(args.output_dir, args.csv_name)
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    seq_len_for_name = int(last_seq_len) if last_seq_len is not None else completed_seq_lengths[-1]
    base_json_name = args.json_name or f"sp_ruler_dense_{run_name}.json"
    stem, ext = os.path.splitext(base_json_name)
    if not ext:
        ext = ".json"
    json_name = f"{stem}_{seq_len_for_name}{ext}"
    json_path = os.path.join(args.output_dir, json_name)
    payload: Dict[str, Any] = {
        "base_model": args.base_model,
        "method": args.method,
        "s1": s1,
        "run_name": run_name,
        "tasks": list(tasks),
        "max_seq_lengths": completed_seq_lengths,
        "requested_max_seq_lengths": list(requested_seq_lengths),
        "metrics": metrics,
    }
    with open(json_path, "w", encoding="utf-8") as fout:
        json.dump(_sanitize_for_json(payload), fout, indent=2, default=_json_default)
    return row, csv_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Structured pruning (SP) + dense RULER driver.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, default=0.05, help="Sparsity (percent or fraction) for pruning.")
    parser.add_argument(
        "--base-model",
        type=str,
        default="Qwen/Qwen3-32B",
        help="Base model id (allowed: meta-llama/Llama-2-7b-hf, Qwen/Qwen3-32B; case-insensitive).",
    )
    parser.add_argument("--prune-nsamples", type=int, default=128, help="Calibration samples for pruning.")
    parser.add_argument("--prune-seed", type=int, default=0, help="Seed for pruning data sampling.")
    parser.add_argument("--prune-sparsity-type", type=str, default="unstructured", help="Sparsity type (unstructured or n:m like 2:4).")
    parser.add_argument("--prune-use-variant", action="store_true", help="Use Wanda variant.")
    parser.add_argument("--prune-seq-len", type=int, default=None, help="Optional pruning calibration sequence-length cap.")
    parser.add_argument("--skip-prune", action="store_true", help="Skip pruning step.")
    parser.add_argument("--force-prune", action="store_true", help="Run pruning even if model dir exists.")
    parser.add_argument("--model-tag", type=str, default=None, help="Optional base slug for pruning/histogram artifacts.")
    parser.add_argument("--tasks", type=str, default="ruler", help="Comma-separated RULER tasks or 'ruler'.")
    parser.add_argument("--max-seq-lengths", type=str, default="4096,8192,16384,32768,65536,131072", help="Seq lengths.")
    parser.add_argument("--model-max-length", type=int, default=None, help="Optional tokenizer truncation max length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size.")
    parser.add_argument("--dtype", type=str, default="float16", help="dtype for model loading.")
    parser.add_argument("--device", type=str, default=None, help="Device string; defaults to cuda if available else cpu.")
    parser.add_argument("--limit", type=float, default=None, help="Limit samples per task (int or 0~1 ratio).")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens for all tasks.")
    parser.add_argument("--top-p", type=float, default=-1, help="Use sampling if > 0.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature when top-p > 0.")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing prediction files.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--use-chat-template", action="store_true", default=False, help="Wrap prompts with tokenizer chat template.")
    parser.add_argument("--no-use-chat-template", dest="use_chat_template", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument("--chat-system-prompt", type=str, default="You are a helpful assistant.", help="System prompt when using chat template.")
    parser.add_argument("--data-root", type=str, default=None, help="RULER data root; expects <len>/<task>/validation.jsonl.")
    parser.add_argument("--run-name", type=str, default=None, help="Tag used for output filenames and W&B run name.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for outputs.")
    parser.add_argument("--csv-name", type=str, default="sp_ruler_dense_results.csv", help="CSV filename.")
    parser.add_argument("--json-name", type=str, default=None, help="Optional explicit JSON filename.")
    parser.add_argument("--log-file", type=str, default="sp_ruler_dense.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default="sp-ruler-dense", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    add_yarn_args(parser)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.base_model)
    args.base_model = canonical_model
    args.config_overrides = build_yarn_config_overrides(args)
    artifact_slug = resolve_model_tag(base_slug, args)

    spdp_home = _require_spdp_home()
    wanda_path = os.path.join(spdp_home, "wanda")
    if wanda_path not in sys.path:
        sys.path.append(wanda_path)

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.data_root = args.data_root or os.path.join(spdp_home, "TEAL", "benchmark", "ruler_data", "data", "qwen")
    s1 = _normalize_sparsity(args.s1)
    seq_lengths = _parse_seq_lengths(args.max_seq_lengths)
    tasks = _parse_tasks(args.tasks)
    if not tasks:
        parser.error("At least one task must be provided via --tasks.")

    os.makedirs(args.output_dir, exist_ok=True)
    _setup_logging(args.log_file)
    yarn_suffix = format_yarn_suffix(args)
    if yarn_suffix:
        print(f"[INFO] YaRN enabled: suffix={yarn_suffix}")
        logging.info("YaRN enabled: suffix=%s", yarn_suffix)

    tasks_label = "-".join(tasks) if tasks else "notasks"
    default_run_name = f"{args.method}_{tasks_label}_{base_slug}_s1_{_format_s(s1)}"
    if yarn_suffix:
        default_run_name = f"{default_run_name}_{yarn_suffix}"
    run_name = args.run_name or default_run_name
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] s1={s1:.4f}; seq_lengths={seq_lengths}")
    logging.info("[INFO] s1=%.4f; seq_lengths=%s", s1, seq_lengths)

    wandb_run = _init_wandb(args, run_name)
    latest_row: Optional[Dict[str, Any]] = None
    latest_csv_path: Optional[str] = None
    latest_json_path: Optional[str] = None

    def _save_progress(seq_len: int, partial_metrics: Dict[str, Any]) -> None:
        nonlocal latest_row, latest_csv_path, latest_json_path
        latest_row, latest_csv_path, latest_json_path = _save_sp_outputs(
            args=args,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=partial_metrics,
            s1=s1,
            last_seq_len=seq_len,
        )
        done = len(partial_metrics.get("per_length", {}))
        print(f"[INFO] Saved checkpoint after seq_len={seq_len} ({done}/{len(seq_lengths)})")
        logging.info("Saved checkpoint after seq_len=%s (%s/%s)", seq_len, done, len(seq_lengths))

    try:
        model_dir = _maybe_run_pruning(args, spdp_home, artifact_slug, s1)
        metrics = _run_dense(args, model_dir, tasks, run_name, seq_lengths, on_seq_complete=_save_progress)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] SP RULER dense pipeline failed for s1={s1}: {exc}")
        logging.exception("SP RULER dense pipeline failure", exc_info=exc)
        if wandb_run:
            wandb_run.finish()
        return

    if latest_row is None or latest_csv_path is None or latest_json_path is None:
        latest_row, latest_csv_path, latest_json_path = _save_sp_outputs(
            args=args,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=metrics,
            s1=s1,
        )

    _log_to_wandb(wandb_run, latest_row)
    if wandb_run:
        wandb_run.finish()

    print(f"[INFO] Saved CSV to {latest_csv_path}")
    logging.info("Saved CSV to %s", latest_csv_path)
    print(f"[INFO] Saved JSON to {latest_json_path}")
    logging.info("Saved JSON to %s", latest_json_path)


if __name__ == "__main__":
    main()

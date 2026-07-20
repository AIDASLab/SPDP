#!/usr/bin/env python
"""Dynamic pruning (DP) + dense RULER TP driver (no lm-eval dependency)."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import pandas as pd
import torch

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
    _sanitize_for_json,
    _setup_logging,
    flatten_metrics_for_csv,
    run_dense_ruler_with_model,
)
from utils.yarn import (
    add_yarn_args,
    build_yarn_config_overrides,
    format_yarn_suffix,
    resolve_model_tag,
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
        raise ValueError(f"model must be one of: {allowed}")
    return _ALLOWED_MODELS[key]


def _normalize_sparsity(val: float) -> float:
    return val / 100.0 if val > 1 else val


def _format_s(val: float) -> str:
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _ensure_histograms(spdp_home: str, model_tag: str) -> str:
    teal_output = os.path.join(spdp_home, "TEAL", "models", model_tag, "histogram")
    hist_dir = os.path.join(teal_output, "histograms")
    if not os.path.isdir(hist_dir):
        raise RuntimeError(
            f"Missing histogram directory: {hist_dir}. "
            "TP runner does not build histograms; prepare them first."
        )

    print(f"[INFO] Using existing histograms: {hist_dir}")
    logging.info("[INFO] Using existing histograms: %s", hist_dir)
    return teal_output


def _load_teal_model(args, spdp_home: str, model_tag: str, s1: float):
    teal_path = _ensure_histograms(spdp_home, model_tag)
    histogram_root = os.path.join(teal_path, "histograms")

    from utils.utils import get_sparse_model, get_tokenizer

    tokenizer = get_tokenizer(args.model)
    model = get_sparse_model(
        args.model,
        device="tp",
        histogram_path=histogram_root,
        eval_sparsity=args.eval_sparsity,
        config_overrides=args.config_overrides,
    )
    model.set_uniform_sparsity(s1)
    model.eval()
    torch.set_grad_enabled(False)
    return tokenizer, model, teal_path


def _run_dense(
    args,
    spdp_home: str,
    model_tag: str,
    s1: float,
    tasks: Sequence[str],
    run_name: str,
    seq_lengths: Sequence[int],
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    tokenizer, model, teal_path = _load_teal_model(args, spdp_home, model_tag, s1)
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token
    metrics = run_dense_ruler_with_model(
        args,
        tokenizer,
        model,
        tasks,
        seq_lengths,
        run_name,
        on_seq_complete=on_seq_complete,
    )
    logging.info("Dense DP TP run done (teal_path=%s)", teal_path)
    return metrics


def _save_dp_outputs(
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
        raise ValueError("No completed sequence lengths found while saving DP outputs.")
    row = flatten_metrics_for_csv(args.model, run_name, completed_seq_lengths, metrics)
    row["method"] = args.method
    row["s1"] = s1

    csv_path = os.path.join(args.output_dir, args.csv_name)
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    seq_len_for_name = int(last_seq_len) if last_seq_len is not None else completed_seq_lengths[-1]
    base_json_name = args.json_name or f"dp_ruler_tp_{run_name}.json"
    stem, ext = os.path.splitext(base_json_name)
    if not ext:
        ext = ".json"
    json_name = f"{stem}_{seq_len_for_name}{ext}"
    json_path = os.path.join(args.output_dir, json_name)
    payload: Dict[str, Any] = {
        "model": args.model,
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
    parser = argparse.ArgumentParser(description="Dynamic pruning (DP) + dense RULER TP driver.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B", help="Allowed: meta-llama/Llama-2-7b-hf, Qwen/Qwen3-32B.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, default=0.05, help="DP sparsity (percent or fraction).")
    parser.add_argument("--model-tag", type=str, default=None, help="Optional base slug for histogram artifacts.")
    parser.add_argument("--eval-sparsity", action="store_true", help="Enable TEAL overlapping sparsity logging.")
    parser.add_argument("--tasks", type=str, default="ruler", help="Comma-separated RULER tasks or 'ruler'.")
    parser.add_argument("--max-seq-lengths", type=str, default="4096,8192,16384,32768,65536,131072", help="Seq lengths.")
    parser.add_argument("--model-max-length", type=int, default=None, help="Optional tokenizer truncation max length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size.")
    parser.add_argument("--dtype", type=str, default="float16", help="Kept for interface consistency (DP model already loaded via TEAL path).")
    parser.add_argument("--device", type=str, default=None, help="Input placement hint for generation; keep 'auto' in TP mode.")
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
    parser.add_argument("--csv-name", type=str, default="dp_ruler_tp_results.csv", help="CSV filename.")
    parser.add_argument("--json-name", type=str, default=None, help="Optional explicit JSON filename.")
    parser.add_argument("--log-file", type=str, default="dp_ruler_tp.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default="dp-ruler-tp", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    add_yarn_args(parser)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.model)
    args.model = canonical_model
    args.config_overrides = build_yarn_config_overrides(args)
    model_tag = resolve_model_tag(base_slug, args)

    spdp_home = _require_spdp_home()
    teal_path = os.path.join(spdp_home, "TEAL")
    if teal_path not in sys.path:
        sys.path.append(teal_path)

    args.device = args.device or "auto"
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
    default_run_name = f"{args.method}_{tasks_label}_{base_slug}_dp_s1_{_format_s(s1)}"
    if yarn_suffix:
        default_run_name = f"{default_run_name}_{yarn_suffix}"
    run_name = args.run_name or default_run_name
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] dp_s1={s1:.4f}; seq_lengths={seq_lengths}")
    logging.info("[INFO] dp_s1=%.4f; seq_lengths=%s", s1, seq_lengths)

    wandb_run = _init_wandb(args, run_name)
    latest_row: Optional[Dict[str, Any]] = None
    latest_csv_path: Optional[str] = None
    latest_json_path: Optional[str] = None

    def _save_progress(seq_len: int, partial_metrics: Dict[str, Any]) -> None:
        nonlocal latest_row, latest_csv_path, latest_json_path
        latest_row, latest_csv_path, latest_json_path = _save_dp_outputs(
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
        metrics = _run_dense(
            args,
            spdp_home,
            model_tag,
            s1,
            tasks,
            run_name,
            seq_lengths,
            on_seq_complete=_save_progress,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] DP RULER TP pipeline failed for s1={s1}: {exc}")
        logging.exception("DP RULER TP pipeline failure", exc_info=exc)
        if wandb_run:
            wandb_run.finish()
        return

    if latest_row is None or latest_csv_path is None or latest_json_path is None:
        latest_row, latest_csv_path, latest_json_path = _save_dp_outputs(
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

#!/usr/bin/env python
"""Dynamic pruning (DP) + dense RULER driver (no lm-eval dependency)."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch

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


def _grab_histograms(model_name: str, output_path: str, load_device: str, eval_sparsity: bool) -> None:
    # Keep histogram generation exactly aligned with existing DP pipeline.
    from utils.utils import get_sparse_model, get_tokenizer, resolve_input_device
    from utils.data import get_dataset

    tokenizer = get_tokenizer(model_name)
    model = get_sparse_model(
        model_name,
        device=load_device,
        histogram_path=os.path.join(output_path, "histograms"),
        grab_acts=True,
        eval_sparsity=eval_sparsity,
    )
    input_device = getattr(model, "input_device", resolve_input_device(model))

    dataset = get_dataset("tatsu-lab/alpaca", subset=None, split="train", size=300)
    text = ""
    for sample in dataset:
        text += sample["text"] + "\n\n"

    bsz, seq_len = 10, 2048
    encodings = tokenizer(
        text,
        truncation=True,
        return_tensors="pt",
        max_length=seq_len,
        return_overflowing_tokens=True,
        padding="max_length",
    )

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

        layer.mlp.activation_module.find_histogram()
        layer.self_attn.activation_module.find_histogram()
        layer.mlp.activation_module.save_histogram()
        layer.self_attn.activation_module.save_histogram()

        del layer.mlp.activation_module.activations
        del layer.self_attn.activation_module.activations
        model.model.layers[i] = None

        gc.collect()
        torch.cuda.empty_cache()


def _ensure_histograms(args, spdp_home: str, base_slug: str, s1: float, force_rebuild: bool = False) -> str:
    from utils.histogram_recovery import (
        find_missing_histogram_files,
        remove_histogram_dir,
        summarize_missing_files,
    )

    teal_output = os.path.join(
        spdp_home, "TEAL", "models", base_slug, "histogram"
    )
    hist_dir = os.path.join(teal_output, "histograms")

    def _rebuild(reason: str) -> None:
        if os.path.isdir(hist_dir):
            print(f"[WARN] Rebuilding histograms due to {reason}; removing {hist_dir}")
            logging.warning("[WARN] Rebuilding histograms due to %s; removing %s", reason, hist_dir)
            remove_histogram_dir(hist_dir)
        print(f"[INFO] Building TEAL histograms at {teal_output} using baseline model {args.model}")
        logging.info("[INFO] Building TEAL histograms at %s using baseline model %s", teal_output, args.model)
        load_device = "auto" if torch.cuda.is_available() else "cpu"
        _grab_histograms(args.model, teal_output, load_device=load_device, eval_sparsity=args.eval_sparsity)

    if force_rebuild:
        _rebuild("forced rebuild after histogram load failure")
        return teal_output

    if os.path.isdir(hist_dir):
        missing_hist = find_missing_histogram_files(args.model, hist_dir)
        if missing_hist:
            preview = summarize_missing_files(missing_hist)
            print(f"[WARN] Existing histogram dir is incomplete: {hist_dir}")
            logging.warning("[WARN] Existing histogram dir is incomplete: %s (missing: %s)", hist_dir, preview)
            _rebuild(f"incomplete histograms ({preview})")
        else:
            print(f"[INFO] Skipping histogram build (exists dir): {hist_dir}")
            logging.info("[INFO] Skip histogram build (exists dir): %s", hist_dir)
    else:
        _rebuild("missing histogram directory")
    return teal_output


def _load_teal_model(args, spdp_home: str, base_slug: str, s1: float):
    from utils.histogram_recovery import is_histogram_related_error

    teal_path = _ensure_histograms(args, spdp_home, base_slug, s1)
    histogram_root = os.path.join(teal_path, "histograms")

    from utils.utils import get_sparse_model, get_tokenizer

    tokenizer = get_tokenizer(args.model)
    try:
        model = get_sparse_model(
            args.model,
            device="auto" if args.device == "auto" else args.device,
            histogram_path=histogram_root,
            eval_sparsity=args.eval_sparsity,
        )
    except Exception as load_exc:  # pylint: disable=broad-except
        if not is_histogram_related_error(load_exc, histogram_root):
            raise
        print(f"[WARN] Histogram load failed; rebuilding once and retrying: {load_exc}")
        logging.warning("[WARN] Histogram load failed; rebuilding once and retrying: %s", load_exc)
        teal_path = _ensure_histograms(args, spdp_home, base_slug, s1, force_rebuild=True)
        histogram_root = os.path.join(teal_path, "histograms")
        model = get_sparse_model(
            args.model,
            device="auto" if args.device == "auto" else args.device,
            histogram_path=histogram_root,
            eval_sparsity=args.eval_sparsity,
        )
    model.set_uniform_sparsity(s1)
    model.eval()
    torch.set_grad_enabled(False)
    return tokenizer, model, teal_path


def _run_dense(
    args,
    spdp_home: str,
    base_slug: str,
    s1: float,
    tasks: Sequence[str],
    run_name: str,
    seq_lengths: Sequence[int],
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    tokenizer, model, teal_path = _load_teal_model(args, spdp_home, base_slug, s1)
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
    logging.info("Dense DP run done (teal_path=%s)", teal_path)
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
    base_json_name = args.json_name or f"dp_ruler_dense_{run_name}.json"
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
    parser = argparse.ArgumentParser(description="Dynamic pruning (DP) + dense RULER driver.")
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-32B", help="Allowed: meta-llama/Llama-2-7b-hf, Qwen/Qwen3-32B.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, default=0.05, help="DP sparsity (percent or fraction).")
    parser.add_argument("--eval-sparsity", action="store_true", help="Enable TEAL overlapping sparsity logging.")
    parser.add_argument("--tasks", type=str, default="ruler", help="Comma-separated RULER tasks or 'ruler'.")
    parser.add_argument("--max-seq-lengths", type=str, default="4096,8192,16384,32768,65536,131072", help="Seq lengths.")
    parser.add_argument("--model-max-length", type=int, default=None, help="Optional tokenizer truncation max length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size.")
    parser.add_argument("--dtype", type=str, default="float16", help="Kept for interface consistency (DP model already loaded via TEAL path).")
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
    parser.add_argument("--csv-name", type=str, default="dp_ruler_dense_results.csv", help="CSV filename.")
    parser.add_argument("--json-name", type=str, default=None, help="Optional explicit JSON filename.")
    parser.add_argument("--log-file", type=str, default="dp_ruler_dense.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default="dp-ruler-dense", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    canonical_model, base_slug = _canonical_model_and_slug(args.model)
    args.model = canonical_model

    spdp_home = _require_spdp_home()
    teal_path = os.path.join(spdp_home, "TEAL")
    if teal_path not in sys.path:
        sys.path.append(teal_path)

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.data_root = args.data_root or os.path.join(spdp_home, "TEAL", "benchmark", "ruler_data", "data", "qwen")
    s1 = _normalize_sparsity(args.s1)
    seq_lengths = _parse_seq_lengths(args.max_seq_lengths)
    tasks = _parse_tasks(args.tasks)
    if not tasks:
        parser.error("At least one task must be provided via --tasks.")

    os.makedirs(args.output_dir, exist_ok=True)
    _setup_logging(args.log_file)

    tasks_label = "-".join(tasks) if tasks else "notasks"
    run_name = args.run_name or f"{args.method}_{tasks_label}_{base_slug}_dp_s1_{_format_s(s1)}"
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
            base_slug,
            s1,
            tasks,
            run_name,
            seq_lengths,
            on_seq_complete=_save_progress,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] DP RULER dense pipeline failed for s1={s1}: {exc}")
        logging.exception("DP RULER dense pipeline failure", exc_info=exc)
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

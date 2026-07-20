#!/usr/bin/env python
"""Structured + dynamic pruning (SPDP) + dense RULER TP driver."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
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


def _compute_s2(final_s: float, s1: float) -> float:
    return 1.0 - (1.0 - final_s) / (1.0 - s1)


def _dist_rank_world() -> Tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, world_size


def _nonempty_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    with os.scandir(path) as entries:
        return any(True for _ in entries)


def _wait_for_path(
    predicate: Callable[[], bool],
    description: str,
    timeout_sec: int = 6 * 60 * 60,
    poll_sec: float = 10.0,
) -> None:
    deadline = time.time() + timeout_sec
    while True:
        if predicate():
            return
        if time.time() >= deadline:
            raise TimeoutError(f"Timed out while waiting for {description}.")
        time.sleep(poll_sec)


def _pruned_model_dir(args, spdp_home: str, base_slug: str, s1: float) -> str:
    return os.path.join(
        spdp_home,
        "wanda",
        "out",
        base_slug,
        args.prune_sparsity_type,
        f"{args.method}{_format_s(s1)}",
    )


def _teal_output_dir(args, spdp_home: str, base_slug: str, s1: float) -> str:
    model_tag = f"{args.method}{_format_s(s1)}"
    return os.path.join(
        spdp_home,
        "TEAL",
        "models",
        base_slug,
        args.prune_sparsity_type,
        model_tag,
        "histogram",
    )


def _maybe_run_pruning(args, spdp_home: str, base_slug: str, s1: float) -> str:
    from utils.pruning_mask import pruning_artifacts_ready, save_pruning_mask_artifacts

    model_dir = _pruned_model_dir(args, spdp_home, base_slug, s1)
    rank, world_size = _dist_rank_world()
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

    if world_size > 1 and rank != 0:
        print(f"[INFO] Rank {rank} waiting for rank 0 pruning output: {model_dir}")
        logging.info("Rank %s waiting for pruning output: %s", rank, model_dir)
        _wait_for_path(
            lambda: pruning_artifacts_ready(model_dir),
            f"pruning artifacts at {model_dir}",
        )
        return model_dir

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
        distributed_save=False,
    )
    print(f"[INFO] Saved pruning mask to {mask_path}")
    logging.info("[INFO] Saved pruning mask to %s", mask_path)
    return model_dir


def _grab_histograms(
    model_name: str,
    output_path: str,
    load_device: str,
    eval_sparsity: bool,
    config_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    from utils.utils import get_sparse_model, get_tokenizer, resolve_input_device
    from utils.data import get_dataset

    tokenizer = get_tokenizer(model_name)
    model = get_sparse_model(
        model_name,
        device=load_device,
        histogram_path=os.path.join(output_path, "histograms"),
        grab_acts=True,
        eval_sparsity=eval_sparsity,
        config_overrides=config_overrides,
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


def _ensure_histograms(args, spdp_home: str, base_slug: str, s1: float, model_dir: str, force_rebuild: bool = False) -> str:
    from utils.histogram_recovery import (
        find_missing_histogram_files,
        remove_histogram_dir,
        summarize_missing_files,
    )

    teal_output = _teal_output_dir(args, spdp_home, base_slug, s1)
    hist_dir = os.path.join(teal_output, "histograms")
    rank, world_size = _dist_rank_world()

    def _histograms_ready() -> bool:
        if not _nonempty_dir(hist_dir):
            return False
        return not find_missing_histogram_files(model_dir, hist_dir)

    def _rebuild(reason: str) -> None:
        if os.path.isdir(hist_dir):
            print(f"[WARN] Rebuilding histograms due to {reason}; removing {hist_dir}")
            logging.warning("[WARN] Rebuilding histograms due to %s; removing %s", reason, hist_dir)
            remove_histogram_dir(hist_dir)
        os.makedirs(teal_output, exist_ok=True)
        print(f"[INFO] Building TEAL histograms at {teal_output}")
        logging.info("[INFO] Building TEAL histograms at %s", teal_output)
        load_device = "auto" if torch.cuda.is_available() else "cpu"
        _grab_histograms(
            model_dir,
            teal_output,
            load_device=load_device,
            eval_sparsity=args.eval_sparsity,
            config_overrides=args.config_overrides,
        )

    if world_size > 1 and rank != 0:
        if force_rebuild or not _histograms_ready():
            print(f"[INFO] Rank {rank} waiting for rank 0 histograms: {hist_dir}")
            logging.info("Rank %s waiting for histograms: %s", rank, hist_dir)
            _wait_for_path(_histograms_ready, f"valid TEAL histograms at {hist_dir}")
        else:
            print(f"[INFO] Skipping histogram build (exists dir): {hist_dir}")
            logging.info("[INFO] Skip histogram build (exists dir): %s", hist_dir)
        return teal_output

    if force_rebuild:
        _rebuild("forced rebuild after histogram load failure")
        return teal_output

    if _histograms_ready():
        print(f"[INFO] Skipping histogram build (exists dir): {hist_dir}")
        logging.info("[INFO] Skip histogram build (exists dir): %s", hist_dir)
        return teal_output

    if os.path.isdir(hist_dir):
        missing_hist = find_missing_histogram_files(model_dir, hist_dir)
        preview = summarize_missing_files(missing_hist)
        print(f"[WARN] Existing histogram dir is incomplete: {hist_dir}")
        logging.warning("[WARN] Existing histogram dir is incomplete: %s (missing: %s)", hist_dir, preview)
        _rebuild(f"incomplete histograms ({preview})")
    else:
        _rebuild("missing histogram directory")
    return teal_output


def _load_teal_model(args, spdp_home: str, base_slug: str, s1: float, s2: float):
    from utils.histogram_recovery import is_histogram_related_error

    model_dir = _pruned_model_dir(args, spdp_home, base_slug, s1)
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Pruned model directory not found: {model_dir}")

    teal_path = _ensure_histograms(args, spdp_home, base_slug, s1, model_dir)
    histogram_root = os.path.join(teal_path, "histograms")

    from utils.utils import get_sparse_model, get_tokenizer

    tokenizer = get_tokenizer(model_dir)
    try:
        model = get_sparse_model(
            model_dir,
            device="tp",
            histogram_path=histogram_root,
            eval_sparsity=args.eval_sparsity,
            config_overrides=args.config_overrides,
        )
    except Exception as load_exc:  # pylint: disable=broad-except
        if not is_histogram_related_error(load_exc, histogram_root):
            raise
        print(f"[WARN] Histogram load failed; rebuilding once and retrying: {load_exc}")
        logging.warning("[WARN] Histogram load failed; rebuilding once and retrying: %s", load_exc)
        teal_path = _ensure_histograms(args, spdp_home, base_slug, s1, model_dir, force_rebuild=True)
        histogram_root = os.path.join(teal_path, "histograms")
        model = get_sparse_model(
            model_dir,
            device="tp",
            histogram_path=histogram_root,
            eval_sparsity=args.eval_sparsity,
            config_overrides=args.config_overrides,
        )
    model.set_uniform_sparsity(s2)
    model.eval()
    torch.set_grad_enabled(False)
    return tokenizer, model, teal_path


def _run_dense(
    args,
    spdp_home: str,
    base_slug: str,
    s1: float,
    s2: float,
    tasks: Sequence[str],
    run_name: str,
    seq_lengths: Sequence[int],
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    tokenizer, model, teal_path = _load_teal_model(args, spdp_home, base_slug, s1, s2)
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
    logging.info("SPDP TP RULER run done (teal_path=%s)", teal_path)
    return metrics


def _save_spdp_outputs(
    args,
    run_name: str,
    tasks: Sequence[str],
    requested_seq_lengths: Sequence[int],
    metrics: Dict[str, Any],
    final_s: float,
    s1: float,
    s2: float,
    last_seq_len: Optional[int] = None,
) -> Tuple[Dict[str, Any], str, str]:
    completed_seq_lengths = [int(seq_key) for seq_key in metrics.get("per_length", {}).keys()]
    if not completed_seq_lengths:
        raise ValueError("No completed sequence lengths found while saving SPDP outputs.")
    row = flatten_metrics_for_csv(args.base_model, run_name, completed_seq_lengths, metrics)
    row["method"] = args.method
    row["final_s"] = final_s
    row["s1"] = s1
    row["s2"] = s2

    csv_path = os.path.join(args.output_dir, args.csv_name)
    pd.DataFrame([row]).to_csv(csv_path, index=False)

    seq_len_for_name = int(last_seq_len) if last_seq_len is not None else completed_seq_lengths[-1]
    base_json_name = args.json_name or f"spdp_ruler_tp_{run_name}.json"
    stem, ext = os.path.splitext(base_json_name)
    if not ext:
        ext = ".json"
    json_name = f"{stem}_{seq_len_for_name}{ext}"
    json_path = os.path.join(args.output_dir, json_name)
    payload: Dict[str, Any] = {
        "base_model": args.base_model,
        "method": args.method,
        "final_s": final_s,
        "s1": s1,
        "s2": s2,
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
    parser = argparse.ArgumentParser(description="Structured + dynamic pruning (SPDP) + dense RULER TP driver.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--final-s", type=float, default=0.30, help="Final sparsity (percent or fraction).")
    parser.add_argument("--s1", type=float, default=0.05, help="S1 sparsity (percent or fraction).")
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
    parser.add_argument("--eval-sparsity", action="store_true", help="Enable TEAL overlapping sparsity logging.")
    parser.add_argument("--tasks", type=str, default="ruler", help="Comma-separated RULER tasks or 'ruler'.")
    parser.add_argument("--max-seq-lengths", type=str, default="4096,8192,16384,32768,65536,131072", help="Seq lengths.")
    parser.add_argument("--model-max-length", type=int, default=None, help="Optional tokenizer truncation max length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Inference batch size.")
    parser.add_argument("--dtype", type=str, default="float16", help="Kept for interface consistency.")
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
    parser.add_argument("--csv-name", type=str, default="spdp_ruler_tp_results.csv", help="CSV filename.")
    parser.add_argument("--json-name", type=str, default=None, help="Optional explicit JSON filename.")
    parser.add_argument("--log-file", type=str, default="spdp_ruler_tp.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to W&B.")
    parser.add_argument("--wandb-project", type=str, default="spdp-ruler-tp", help="wandb project name.")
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
    teal_path = os.path.join(spdp_home, "TEAL")
    for path in (wanda_path, teal_path):
        if path not in sys.path:
            sys.path.append(path)

    args.device = args.device or "auto"
    args.data_root = args.data_root or os.path.join(spdp_home, "TEAL", "benchmark", "ruler_data", "data", "qwen")

    os.makedirs(args.output_dir, exist_ok=True)
    _setup_logging(args.log_file)
    yarn_suffix = format_yarn_suffix(args)
    if yarn_suffix:
        print(f"[INFO] YaRN enabled: suffix={yarn_suffix}")
        logging.info("YaRN enabled: suffix=%s", yarn_suffix)

    final_s = _normalize_sparsity(args.final_s)
    s1 = _normalize_sparsity(args.s1)
    if s1 >= final_s:
        print(f"[INFO] Skipping run because s1={s1} is not less than final_s={final_s}")
        logging.info("[INFO] Skipping run; s1=%s (>= final_s=%s)", s1, final_s)
        return
    s2 = _compute_s2(final_s, s1)

    seq_lengths = _parse_seq_lengths(args.max_seq_lengths)
    tasks = _parse_tasks(args.tasks)
    if not tasks:
        parser.error("At least one task must be provided via --tasks.")

    tasks_label = "-".join(tasks) if tasks else "notasks"
    default_run_name = (
        f"{args.method}_{tasks_label}_{base_slug}_s{_format_s(final_s)}_s1_{_format_s(s1)}_s2_{_format_s(s2)}"
    )
    if yarn_suffix:
        default_run_name = f"{default_run_name}_{yarn_suffix}"
    run_name = args.run_name or default_run_name
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] final_s={final_s:.4f}, s1={s1:.4f}, s2={s2:.4f}; seq_lengths={seq_lengths}")
    logging.info(
        "[INFO] final_s=%.4f, s1=%.4f, s2=%.4f; seq_lengths=%s",
        final_s,
        s1,
        s2,
        seq_lengths,
    )

    wandb_run = _init_wandb(args, run_name)
    latest_row: Optional[Dict[str, Any]] = None
    latest_csv_path: Optional[str] = None
    latest_json_path: Optional[str] = None

    def _save_progress(seq_len: int, partial_metrics: Dict[str, Any]) -> None:
        nonlocal latest_row, latest_csv_path, latest_json_path
        latest_row, latest_csv_path, latest_json_path = _save_spdp_outputs(
            args=args,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=partial_metrics,
            final_s=final_s,
            s1=s1,
            s2=s2,
            last_seq_len=seq_len,
        )
        done = len(partial_metrics.get("per_length", {}))
        print(f"[INFO] Saved checkpoint after seq_len={seq_len} ({done}/{len(seq_lengths)})")
        logging.info("Saved checkpoint after seq_len=%s (%s/%s)", seq_len, done, len(seq_lengths))

    try:
        _maybe_run_pruning(args, spdp_home, artifact_slug, s1)
        metrics = _run_dense(
            args,
            spdp_home,
            artifact_slug,
            s1,
            s2,
            tasks,
            run_name,
            seq_lengths,
            on_seq_complete=_save_progress,
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] SPDP RULER TP pipeline failed for final_s={final_s}, s1={s1}, s2={s2}: {exc}")
        logging.exception("SPDP RULER TP pipeline failure", exc_info=exc)
        if wandb_run:
            wandb_run.finish()
        return

    if latest_row is None or latest_csv_path is None or latest_json_path is None:
        latest_row, latest_csv_path, latest_json_path = _save_spdp_outputs(
            args=args,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=metrics,
            final_s=final_s,
            s1=s1,
            s2=s2,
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

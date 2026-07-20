#!/usr/bin/env python
"""Run dense HF inference on pre-generated RULER synthetic samples (no lm-eval dependency)."""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TEAL_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
if TEAL_ROOT not in sys.path:
    sys.path.append(TEAL_ROOT)

from utils.yarn import (
    add_yarn_args,
    apply_config_overrides,
    build_yarn_config_overrides,
    format_yarn_suffix,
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

RULER_TASKS: List[str] = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]

TASK_TO_MAX_NEW_TOKENS: Dict[str, int] = {task: 256 for task in RULER_TASKS}
TASK_TO_MAX_NEW_TOKENS["qa_1"] = 256
TASK_TO_MAX_NEW_TOKENS["qa_2"] = 256

TASK_TO_METRIC: Dict[str, str] = {
    "niah_single_1": "all",
    "niah_single_2": "all",
    "niah_single_3": "all",
    "niah_multikey_1": "all",
    "niah_multikey_2": "all",
    "niah_multikey_3": "all",
    "niah_multivalue": "all",
    "niah_multiquery": "all",
    "vt": "all",
    "cwe": "all",
    "fwe": "all",
    "qa_1": "part",
    "qa_2": "part",
}


def _canonical_model(model_id: str) -> str:
    key = model_id.lower()
    if key in _ALLOWED_MODELS:
        return _ALLOWED_MODELS[key][0]
    return model_id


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


def _parse_positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {value!r}") from exc
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be positive.")
    return parsed


def _parse_tasks(task_spec: str) -> List[str]:
    if not task_spec:
        return []
    cleaned = [x.strip() for x in task_spec.split(",") if x.strip()]
    if cleaned == ["ruler"]:
        return list(RULER_TASKS)
    unknown = [task for task in cleaned if task not in RULER_TASKS]
    if unknown:
        raise ValueError(f"Unknown RULER task(s): {', '.join(unknown)}")
    return cleaned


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
    return wandb.init(project=args.wandb_project, name=f"ruler_dense_{run_name}", reinit=True)


def _log_to_wandb(run, payload: Dict[str, Any]) -> None:
    if run is None:
        return
    run.log(payload)


def _read_jsonl(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fin:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _append_jsonl(path: str, rows: Iterable[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as fout:
        for row in rows:
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")


def _dedupe_by_index(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_idx: Dict[int, Dict[str, Any]] = {}
    for row in rows:
        idx = int(row.get("index", -1))
        by_idx[idx] = row
    return [by_idx[k] for k in sorted(by_idx)]


def _limit_records(records: List[Dict[str, Any]], limit: Optional[float]) -> List[Dict[str, Any]]:
    if limit is None:
        return records
    if limit <= 0:
        return []
    if 0 < limit < 1:
        n = max(1, int(math.floor(len(records) * limit)))
        return records[:n]
    return records[: int(limit)]


def _string_match_all(preds: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    score = (
        sum(
            [
                sum([1.0 if str(r).lower() in str(pred).lower() else 0.0 for r in ref]) / max(1, len(ref))
                for pred, ref in zip(preds, refs)
            ]
        )
        / max(1, len(preds))
        * 100
    )
    return round(score, 2)


def _string_match_part(preds: Sequence[str], refs: Sequence[Sequence[str]]) -> float:
    score = (
        sum(
            [
                max([1.0 if str(r).lower() in str(pred).lower() else 0.0 for r in ref], default=0.0)
                for pred, ref in zip(preds, refs)
            ]
        )
        / max(1, len(preds))
        * 100
    )
    return round(score, 2)


def _eval_task(task: str, preds: Sequence[str], refs: Sequence[Sequence[str]]) -> Dict[str, Any]:
    metric_type = TASK_TO_METRIC[task]
    if metric_type == "part":
        score = _string_match_part(preds, refs)
    else:
        score = _string_match_all(preds, refs)
    nulls = f"{sum([len(str(x).strip()) == 0 for x in preds])}/{len(preds)}"
    return {"score": score, "nulls": nulls, "num_samples": len(preds)}


def _build_prompt(tokenizer, text: str, use_chat_template: bool, system_prompt: str) -> str:
    if not use_chat_template:
        return text
    if "<|im_start|>" in text or "<|assistant|>" in text:
        return text
    history = []
    if system_prompt:
        history.append({"role": "system", "content": system_prompt})
    history.append({"role": "user", "content": text})
    try:
        return tokenizer.apply_chat_template(history, tokenize=False, add_generation_prompt=True)
    except Exception:  # pylint: disable=broad-except
        return text


def run_dense_ruler_with_model(
    args,
    tokenizer,
    model,
    tasks: Sequence[str],
    seq_lengths: Sequence[int],
    run_name: str,
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    """Run dense RULER evaluation using an already-loaded tokenizer/model."""
    generation_kwargs: Dict[str, Any] = {
        "do_sample": False,
        "pad_token_id": tokenizer.eos_token_id,
    }
    if args.top_p > 0:
        generation_kwargs["do_sample"] = True
        generation_kwargs["top_p"] = args.top_p
        generation_kwargs["temperature"] = args.temperature

    batch_size = args.batch_size
    logging.info("Using inference batch_size=%s", batch_size)

    all_metrics: Dict[str, Any] = {"per_length": {}}
    run_root = os.path.join(args.output_dir, f"ruler_dense_{run_name}")
    os.makedirs(run_root, exist_ok=True)

    with torch.inference_mode():
        for seq_len in seq_lengths:
            seq_key = str(seq_len)
            all_metrics["per_length"][seq_key] = {}
            seq_pred_dir = os.path.join(run_root, seq_key)
            os.makedirs(seq_pred_dir, exist_ok=True)

            for task in tasks:
                data_file = os.path.join(args.data_root, seq_key, task, "validation.jsonl")
                if not os.path.isfile(data_file):
                    raise FileNotFoundError(
                        f"Missing synthetic dataset: {data_file}. "
                        "Prepare samples in TEAL benchmark data root before running."
                    )

                rows = _limit_records(_read_jsonl(data_file), args.limit)
                pred_file = os.path.join(seq_pred_dir, f"{task}.jsonl")
                done_indices = set()
                cached_rows: List[Dict[str, Any]] = []
                if args.resume and os.path.isfile(pred_file):
                    cached_rows = _read_jsonl(pred_file)
                    done_indices = {int(x["index"]) for x in cached_rows if "index" in x}

                pending = [x for x in rows if int(x.get("index", -1)) not in done_indices]
                pbar = tqdm(total=len(pending), desc=f"{task} | {seq_key}", leave=False)

                buffer: List[Dict[str, Any]] = []
                for sample in pending:
                    buffer.append(sample)
                    if len(buffer) < batch_size:
                        continue
                    outputs = _run_generation_batch(model, tokenizer, buffer, task, args, generation_kwargs)
                    _append_jsonl(pred_file, outputs)
                    pbar.update(len(buffer))
                    buffer = []
                if buffer:
                    outputs = _run_generation_batch(model, tokenizer, buffer, task, args, generation_kwargs)
                    _append_jsonl(pred_file, outputs)
                    pbar.update(len(buffer))
                pbar.close()

                final_rows = _dedupe_by_index(_read_jsonl(pred_file))
                final_rows_sorted = sorted(final_rows, key=lambda x: int(x.get("index", -1)))
                preds = [str(x.get("pred", "")) for x in final_rows_sorted]
                refs = [x.get("outputs", []) for x in final_rows_sorted]
                task_metrics = _eval_task(task, preds, refs)
                all_metrics["per_length"][seq_key][task] = task_metrics
                logging.info("len=%s task=%s score=%s nulls=%s", seq_key, task, task_metrics["score"], task_metrics["nulls"])
            if on_seq_complete is not None:
                on_seq_complete(seq_len, all_metrics)

    return all_metrics


def _run_dense_ruler(
    args,
    tasks: Sequence[str],
    seq_lengths: Sequence[int],
    run_name: str,
    on_seq_complete: Optional[Callable[[int, Dict[str, Any]], None]] = None,
) -> Dict[str, Any]:
    torch_dtype = _resolve_torch_dtype(args.dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        cache_dir=args.cache_dir,
        use_fast=False,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model_config = AutoConfig.from_pretrained(args.model, cache_dir=args.cache_dir, trust_remote_code=True)
    apply_config_overrides(model_config, args.config_overrides)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        config=model_config,
        torch_dtype=torch_dtype,
        cache_dir=args.cache_dir,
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


def _run_generation_batch(
    model,
    tokenizer,
    batch_rows: Sequence[Dict[str, Any]],
    task: str,
    args,
    generation_kwargs: Dict[str, Any],
) -> List[Dict[str, Any]]:
    prompts = [
        _build_prompt(
            tokenizer=tokenizer,
            text=str(row["input"]),
            use_chat_template=args.use_chat_template,
            system_prompt=args.chat_system_prompt,
        )
        for row in batch_rows
    ]
    tok_kwargs: Dict[str, Any] = dict(return_tensors="pt", padding=True)
    if args.model_max_length is not None:
        tok_kwargs["max_length"] = args.model_max_length
        tok_kwargs["truncation"] = True
    encoded = tokenizer(prompts, **tok_kwargs)

    if args.device == "auto":
        device = next(model.parameters()).device
    else:
        device = torch.device(args.device)

    encoded = {k: v.to(device) for k, v in encoded.items()}
    input_lens = encoded["attention_mask"].sum(dim=1).tolist()

    gen_ids = model.generate(
        **encoded,
        max_new_tokens=args.max_new_tokens or TASK_TO_MAX_NEW_TOKENS[task],
        **generation_kwargs,
    )

    outputs: List[Dict[str, Any]] = []
    for i, row in enumerate(batch_rows):
        start = int(input_lens[i])
        out_ids = gen_ids[i][start:]
        pred = tokenizer.decode(out_ids, skip_special_tokens=True)
        outputs.append(
            {
                "index": int(row.get("index", i)),
                "pred": pred,
                "input": row.get("input", ""),
                "outputs": row.get("outputs", []),
                "others": row.get("others", {}),
                "truncation": row.get("truncation", -1),
                "length": row.get("length", -1),
            }
        )
    return outputs


def flatten_metrics_for_csv(
    model: str,
    run_name: str,
    seq_lengths: Sequence[int],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "model": model,
        "run_name": run_name,
        "max_seq_lengths": ";".join(map(str, seq_lengths)),
    }
    for seq_key, seq_metrics in metrics["per_length"].items():
        seq_scores: List[float] = []
        for task, task_metrics in seq_metrics.items():
            prefix = f"len{seq_key}_{task}"
            row[f"{prefix}_score"] = task_metrics["score"]
            row[f"{prefix}_nulls"] = task_metrics["nulls"]
            row[f"{prefix}_num_samples"] = task_metrics["num_samples"]
            seq_scores.append(float(task_metrics["score"]))
        row[f"len{seq_key}_mean_score"] = round(float(np.mean(seq_scores)) if seq_scores else 0.0, 4)

    all_scores = [
        float(task_metrics["score"])
        for seq_metrics in metrics["per_length"].values()
        for task_metrics in seq_metrics.values()
    ]
    row["overall_mean_score"] = round(float(np.mean(all_scores)) if all_scores else 0.0, 4)
    return row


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
    return repr(obj)


def _build_seq_json_name(base_json_name: str, seq_len: int) -> str:
    stem, ext = os.path.splitext(base_json_name)
    if not ext:
        ext = ".json"
    return f"{stem}_{seq_len}{ext}"


def _save_dense_outputs(
    args,
    model: str,
    run_name: str,
    tasks: Sequence[str],
    requested_seq_lengths: Sequence[int],
    metrics: Dict[str, Any],
    last_seq_len: Optional[int] = None,
) -> Tuple[Dict[str, Any], str, str]:
    completed_seq_lengths = [int(seq_key) for seq_key in metrics.get("per_length", {}).keys()]
    if not completed_seq_lengths:
        raise ValueError("No completed sequence lengths found while saving dense outputs.")
    payload = flatten_metrics_for_csv(model, run_name, completed_seq_lengths, metrics)

    csv_path = os.path.join(args.output_dir, args.csv_name)
    pd.DataFrame([payload]).to_csv(csv_path, index=False)

    seq_len_for_name = int(last_seq_len) if last_seq_len is not None else completed_seq_lengths[-1]
    base_json_name = args.json_name or f"ruler_dense_{run_name}.json"
    json_name = _build_seq_json_name(base_json_name, seq_len_for_name)
    json_path = os.path.join(args.output_dir, json_name)
    json_payload = {
        "model": model,
        "run_name": run_name,
        "max_seq_lengths": completed_seq_lengths,
        "requested_max_seq_lengths": list(requested_seq_lengths),
        "tasks": list(tasks),
        "metrics": metrics,
    }
    with open(json_path, "w", encoding="utf-8") as fout:
        json.dump(_sanitize_for_json(json_payload), fout, indent=2, default=_json_default)
    return payload, csv_path, json_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run dense RULER benchmark on pre-generated synthetic jsonl.")
    parser.add_argument(
        "--model",
        type=str,
        default="Qwen/Qwen3-32B",
        help="HF repo ID or local path (supports meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B).",
    )
    parser.add_argument(
        "--cache-dir",
        type=str,
        default=None,
        help="HF cache directory (defaults to $SPDP_HOME/llm_weights).",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default=None,
        help="Root directory of pre-generated RULER data (expects <len>/<task>/validation.jsonl).",
    )
    parser.add_argument("--tasks", type=str, default="ruler", help="Comma-separated RULER tasks or 'ruler'.")
    parser.add_argument(
        "--max-seq-lengths",
        type=str,
        default="4096,8192,16384,32768,65536,131072",
        help="Comma- or space-separated sequence lengths to evaluate.",
    )
    parser.add_argument(
        "--model-max-length",
        type=int,
        default=None,
        help="Optional tokenizer truncation max_length before generation.",
    )
    parser.add_argument("--batch-size", type=_parse_positive_int, default=1, help="Inference batch size.")
    parser.add_argument("--dtype", type=str, default="float16", help="dtype for model loading.")
    parser.add_argument("--device", type=str, default=None, help="Device for inference; defaults to cuda if available else cpu.")
    parser.add_argument("--limit", type=float, default=None, help="Limit samples per task (int or 0~1 ratio).")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Override max_new_tokens for all tasks.")
    parser.add_argument("--top-p", type=float, default=-1, help="Use sampling if > 0.")
    parser.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature when top-p > 0.")
    parser.add_argument("--resume", action="store_true", default=True, help="Resume from existing prediction files.")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help=argparse.SUPPRESS)
    parser.add_argument(
        "--use-chat-template",
        action="store_true",
        default=False,
        help="Wrap prompts with tokenizer chat template.",
    )
    parser.add_argument(
        "--no-use-chat-template",
        dest="use_chat_template",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.add_argument(
        "--chat-system-prompt",
        type=str,
        default="You are a helpful assistant.",
        help="System prompt when using chat template.",
    )
    parser.add_argument("--run-name", type=str, default=None, help="Tag used for output filenames and W&B run name.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for outputs.")
    parser.add_argument("--csv-name", type=str, default="ruler_dense_results.csv", help="CSV filename.")
    parser.add_argument("--json-name", type=str, default=None, help="Optional explicit JSON filename.")
    parser.add_argument("--log-file", type=str, default="ruler_dense.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", type=str, default="ruler-dense-monitor", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    add_yarn_args(parser)
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    spdp_home = _require_spdp_home()
    args.cache_dir = args.cache_dir or os.path.join(spdp_home, "llm_weights")
    args.model = _canonical_model(args.model)
    args.config_overrides = build_yarn_config_overrides(args)
    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    args.data_root = args.data_root or os.path.join(spdp_home, "TEAL", "benchmark", "ruler_data", "data", "qwen")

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

    default_run_name = f"ruler_dense_{os.path.basename(args.model).replace('/', '_')}"
    if yarn_suffix:
        default_run_name = f"{default_run_name}_{yarn_suffix}"
    run_name = args.run_name or default_run_name
    logging.info(
        "Running dense RULER on model=%s tasks=%s seq_lengths=%s data_root=%s",
        args.model,
        ",".join(tasks),
        seq_lengths,
        args.data_root,
    )
    print(
        f"[INFO] Running dense RULER on {args.model} with tasks={','.join(tasks)}, "
        f"seq_lengths={seq_lengths}, data_root={args.data_root}"
    )

    wandb_run = _init_wandb(args, run_name)
    latest_payload: Optional[Dict[str, Any]] = None
    latest_csv_path: Optional[str] = None
    latest_json_path: Optional[str] = None

    def _save_progress(seq_len: int, partial_metrics: Dict[str, Any]) -> None:
        nonlocal latest_payload, latest_csv_path, latest_json_path
        latest_payload, latest_csv_path, latest_json_path = _save_dense_outputs(
            args=args,
            model=args.model,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=partial_metrics,
            last_seq_len=seq_len,
        )
        done = len(partial_metrics.get("per_length", {}))
        print(f"[INFO] Saved checkpoint after seq_len={seq_len} ({done}/{len(seq_lengths)})")
        logging.info("Saved checkpoint after seq_len=%s (%s/%s)", seq_len, done, len(seq_lengths))

    try:
        metrics = _run_dense_ruler(args, tasks, seq_lengths, run_name, on_seq_complete=_save_progress)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Dense RULER failed: {exc}")
        logging.exception("Dense RULER failure", exc_info=exc)
        if wandb_run:
            wandb_run.finish()
        return

    if latest_payload is None or latest_csv_path is None or latest_json_path is None:
        latest_payload, latest_csv_path, latest_json_path = _save_dense_outputs(
            args=args,
            model=args.model,
            run_name=run_name,
            tasks=tasks,
            requested_seq_lengths=seq_lengths,
            metrics=metrics,
        )

    _log_to_wandb(wandb_run, latest_payload)
    if wandb_run:
        wandb_run.finish()

    print(f"[INFO] Saved CSV to {latest_csv_path}")
    logging.info("Saved CSV to %s", latest_csv_path)
    print(f"[INFO] Saved JSON to {latest_json_path}")
    logging.info("Saved JSON to %s", latest_json_path)


if __name__ == "__main__":
    main()

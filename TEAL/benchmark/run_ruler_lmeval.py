#!/usr/bin/env python
"""Run lm-eval-harness RULER tasks across a sequence-length sweep."""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Any, Dict, Optional, Sequence, Tuple, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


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


def _extract_lmeval_metrics(results_payload: Dict[str, Any]) -> Dict[str, Any]:
    """Flatten lm-eval results (including group metrics) into a flat dict."""
    metrics: Dict[str, Any] = {}

    def _ingest(prefix: str, res: Dict[str, Any]):
        for metric_name, val in res.items():
            if metric_name == "alias":
                continue
            key = f"{prefix}_{metric_name}"
            if isinstance(val, dict):
                for sub_key, sub_val in val.items():
                    metrics[f"{key}_{sub_key}"] = sub_val
            else:
                metrics[key] = val

    for task_name, task_res in results_payload.get("results", {}).items():
        _ingest(task_name, task_res)
    for group_name, group_res in results_payload.get("groups", {}).items():
        _ingest(group_name, group_res)
    return metrics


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
    return wandb.init(project=args.wandb_project, name=f"lmeval_{run_name}", reinit=True)


def _log_to_wandb(run, payload: Dict[str, Any]) -> None:
    if run is None:
        return
    run.log(payload)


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


def _run_lmeval(args, tasks: Sequence[str], run_name: str, seq_lengths: List[int]) -> Dict[str, Any]:
    from lm_eval import evaluator
    from lm_eval.models.huggingface import HFLM

    torch_dtype = _resolve_torch_dtype(args.lm_dtype)
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, use_fast=False, cache_dir=args.cache_dir, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch_dtype,
        cache_dir=args.cache_dir,
        device_map="auto" if args.lm_device == "auto" else None,
        trust_remote_code=True,
    )
    if args.lm_device != "auto":
        model.to(args.lm_device)

    class ChatWrappedHFLM(HFLM):
        """HFLM that prepends chat template to every prompt string."""

        def __init__(self, *a, system_prompt: Optional[str] = None, **kw):
            self.system_prompt = system_prompt
            super().__init__(*a, **kw)

        def _wrap_chat(self, text: str) -> str:
            if "<|im_start|>" in text or "<|assistant|>" in text:
                return text
            history = []
            if self.system_prompt:
                history.append({"role": "system", "content": self.system_prompt})
            history.append({"role": "user", "content": text})
            try:
                return self.apply_chat_template(history, add_generation_prompt=True)
            except Exception:
                return text

        def tok_encode(
            self,
            string: str,
            add_special_tokens: bool | None = None,
            left_truncate_len: int | None = None,
            **kwargs,
        ) -> list[int]:
            chat_str = self._wrap_chat(string)
            encoding = self.tokenizer.encode(chat_str, add_special_tokens=False)
            if left_truncate_len:
                encoding = encoding[-left_truncate_len:]
            return encoding

    lm_class = ChatWrappedHFLM if args.use_chat_template else HFLM
    chat_kwargs = {"system_prompt": args.chat_system_prompt} if args.use_chat_template else {}

    hf_kwargs = dict(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        device=args.lm_device if args.lm_device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=args.lm_dtype,
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch_size,
        trust_remote_code=True,
        **chat_kwargs,
    )
    if args.model_max_length is not None:
        hf_kwargs["max_length"] = args.model_max_length

    hf_lm = lm_class(**hf_kwargs)

    metadata = {"max_seq_lengths": seq_lengths, "tokenizer": args.model}

    results = evaluator.simple_evaluate(
        model=hf_lm,
        tasks=list(tasks),
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch_size,
        limit=args.lm_limit,
        num_fewshot=args.num_fewshot,
        fewshot_random_seed=args.fewshot_random_seed,
        confirm_run_unsafe_code=get_hf_allow_code_eval(),
        metadata=metadata
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, f"ruler_lmeval_{run_name}.json")
    with open(output_json, "w") as fout:
        json.dump(_sanitize_for_json(results), fout, indent=2, default=_json_default)
    logging.info("Saved lm-eval JSON to %s", output_json)
    return _extract_lmeval_metrics(results)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run lm-eval-harness RULER tasks across sequence lengths.")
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
    parser.add_argument("--lm-tasks", type=str, default="ruler", help="Comma-separated lm-eval tasks (default: ruler group).")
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
    parser.add_argument("--lm-dtype", type=str, default="float16", help="dtype hint for lm-eval (e.g., float16, bfloat16, auto).")
    parser.add_argument("--lm-device", type=str, default=None, help="Device for lm-eval; defaults to cuda if available else cpu. Use 'auto' for HF sharding.")
    parser.add_argument("--lm-limit", type=float, default=None, help="Limit samples per task for lm-eval.")
    parser.add_argument("--num-fewshot", dest="num_fewshot", type=int, default=0, help="Few-shot k value for lm-eval tasks.")
    parser.add_argument("--fewshot-random-seed", dest="fewshot_random_seed", type=int, default=1234, help="Seed for few-shot sampling.")
    parser.add_argument("--run-name", type=str, default=None, help="Tag used for output filenames and W&B run name.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for CSV and lm-eval JSON outputs.")
    parser.add_argument("--csv-name", type=str, default="lmeval_ruler_results.csv", help="CSV filename for aggregated metrics.")
    parser.add_argument("--log-file", type=str, default="ruler_lmeval.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", type=str, default="lmeval-monitor", help="wandb project name.")
    parser.add_argument("--wandb-entity", type=str, default="pruning-spdp", help="wandb entity/team.")
    parser.add_argument(
        "--use-chat-template",
        action="store_true",
        default=False,
        help="Wrap prompts with tokenizer chat template. Disable (default) for raw RULER prompts.",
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
        help="System prompt prepended when using chat templates.",
    )
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    spdp_home = _require_spdp_home()
    args.cache_dir = args.cache_dir or os.path.join(spdp_home, "llm_weights")
    args.model = _canonical_model(args.model)
    args.lm_device = args.lm_device or ("cuda" if torch.cuda.is_available() else "cpu")

    seq_lengths = _parse_seq_lengths(args.max_seq_lengths)

    _setup_logging(args.log_file)
    os.makedirs(args.output_dir, exist_ok=True)

    tasks = [task.strip() for task in args.lm_tasks.split(",") if task.strip()]
    if not tasks:
        parser.error("At least one task must be provided via --lm-tasks.")

    run_name = args.run_name or f"ruler_{os.path.basename(args.model).replace('/', '_')}"
    logging.info("Running RULER lm-eval on %s; tasks=%s; seq_lengths=%s", args.model, ",".join(tasks), seq_lengths)
    print(f"[INFO] Running RULER lm-eval on {args.model} with tasks: {', '.join(tasks)}; seq_lengths={seq_lengths}")

    wandb_run = _init_wandb(args, run_name)
    try:
        metrics = _run_lmeval(args, tasks, run_name, seq_lengths)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] lm-eval failed: {exc}")
        logging.exception("lm-eval failure", exc_info=exc)
        if wandb_run:
            wandb_run.finish()
        return

    row: Dict[str, Any] = {
        "model": args.model,
        "run_name": run_name,
        "num_fewshot": args.num_fewshot,
        "max_seq_lengths": ";".join(map(str, seq_lengths)),
    }
    row.update(metrics)
    _log_to_wandb(wandb_run, row)
    if wandb_run:
        wandb_run.finish()

    csv_path = os.path.join(args.output_dir, args.csv_name)
    pd.DataFrame([row]).to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info("Saved CSV to %s", csv_path)


if __name__ == "__main__":
    main()

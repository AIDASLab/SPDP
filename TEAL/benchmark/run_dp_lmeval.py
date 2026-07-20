#!/usr/bin/env python
"""
Evaluate TEAL dynamic pruning (DP) models with lm-eval-harness using the baseline
Llama-2-7b-hf weights. Histograms are auto-generated if missing.

Example:
export SPDP_HOME=/path/to/spdp
python TEAL/benchmark/run_dp_lmeval.py \
  --s1 0.50 \
  --method wanda \
  --model Qwen/Qwen3-32B \
  --lm-tasks mmlu \
  --lm-batch 16 \
  --lm-dtype float16 \
  --num-fewshot 5 \
  --output-dir results
"""

import argparse
import gc
import json
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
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
        raise ValueError(f"model must be one of: {allowed}")
    return _ALLOWED_MODELS[key]


def _normalize_sparsity(val: float) -> float:
    return val / 100.0 if val > 1 else val


def _format_s(val: float) -> str:
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _parse_lm_batch(value):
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


def _grab_histograms(model_name: str, output_path: str, load_device: str, eval_sparsity: bool) -> None:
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

    # Load TEAL sparse model with histograms and apply uniform DP sparsity.
    teal_path = _ensure_histograms(args, spdp_home, base_slug, s1)
    histogram_root = os.path.join(teal_path, "histograms")

    from utils.utils import get_sparse_model, get_tokenizer

    tokenizer = get_tokenizer(args.model)
    try:
        model = get_sparse_model(
            args.model,
            device="auto" if args.lm_device == "auto" else args.lm_device,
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
            device="auto" if args.lm_device == "auto" else args.lm_device,
            histogram_path=histogram_root,
            eval_sparsity=args.eval_sparsity,
        )
    model.set_uniform_sparsity(s1)
    model.eval()
    torch.set_grad_enabled(False)
    return tokenizer, model, teal_path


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


def _flatten_sparsity_stats(stats_payload: Dict[str, Any]) -> Dict[str, Any]:
    def _pct(v: float) -> float:
        return float(v) * 100.0

    out: Dict[str, Any] = {}
    global_stats = stats_payload.get("global", {})
    dp_global = global_stats.get("dp_activation_sparsity", {})
    overlap_global = global_stats.get("overlapping_sparsity", {})

    out["dp_activation_sparsity_mean_pct"] = _pct(dp_global.get("mean", 0.0))
    out["dp_activation_sparsity_std_pct"] = _pct(dp_global.get("std", 0.0))
    out["dp_activation_sparsity_count"] = int(dp_global.get("count", 0))
    out["overlapping_sparsity_mean_pct"] = _pct(overlap_global.get("mean", 0.0))
    out["overlapping_sparsity_std_pct"] = _pct(overlap_global.get("std", 0.0))
    out["overlapping_sparsity_count"] = int(overlap_global.get("count", 0))

    for location, metrics in sorted(stats_payload.get("by_location", {}).items()):
        safe_loc = location.replace("/", "_").replace("-", "_").replace(" ", "_")
        dp_loc = metrics.get("dp_activation_sparsity", {})
        out[f"dp_activation_sparsity_{safe_loc}_mean_pct"] = _pct(dp_loc.get("mean", 0.0))
        out[f"dp_activation_sparsity_{safe_loc}_std_pct"] = _pct(dp_loc.get("std", 0.0))
    return out


def _save_sparsity_stats(output_dir: str, run_name: str, stats_payload: Dict[str, Any]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"dp_sparsity_stats_{run_name}.json")
    with open(path, "w", encoding="utf-8") as fout:
        json.dump(_sanitize_for_json(stats_payload), fout, indent=2, default=_json_default)
    return path


def _run_lmeval(args, spdp_home: str, base_slug: str, s1: float, tasks: Sequence[str], run_name: str) -> Dict[str, Any]:
    if args.skip_lmeval:
        print("[INFO] lm-eval step skipped by flag.")
        logging.info("[INFO] lm-eval step skipped by flag.")
        return {}

    if args.eval_sparsity:
        from utils.sparsity_stats import reset_sparsity_stats

        reset_sparsity_stats()

    tokenizer, model, teal_path = _load_teal_model(args, spdp_home, base_slug, s1)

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
            add_special_tokens: Optional[bool] = None,
            left_truncate_len: Optional[int] = None,
            **kwargs,
        ) -> List[int]:
            del add_special_tokens, kwargs
            chat_str = self._wrap_chat(string)
            encoding = self.tokenizer.encode(chat_str, add_special_tokens=False)
            if left_truncate_len:
                encoding = encoding[-left_truncate_len:]
            return encoding

        def generate_until(self, requests, disable_tqdm: bool = False):
            """Append ``` to stop sequences before generation."""
            patched = []
            for req in requests:
                ctx, gen_kwargs = req.args
                new_kwargs = dict(gen_kwargs) if isinstance(gen_kwargs, dict) else {}
                until = new_kwargs.get("until")
                if isinstance(until, str):
                    until = [until]
                elif until is None:
                    until = []
                elif not isinstance(until, list):
                    until = list(until)
                if "```" not in until:
                    until.append("```")
                new_kwargs["until"] = until
                req.arguments = (ctx, new_kwargs)
                patched.append(req)
            return super().generate_until(patched, disable_tqdm=disable_tqdm)

    lm_class = ChatWrappedHFLM if args.use_chat_template else HFLM
    chat_kwargs = {"system_prompt": args.chat_system_prompt} if args.use_chat_template else {}

    hf_lm = lm_class(
        pretrained=model,
        backend="causal",
        tokenizer=tokenizer,
        device=args.lm_device if args.lm_device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"),
        dtype=args.lm_dtype,
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch,
        trust_remote_code=True,
        **chat_kwargs,
    )

    results = evaluator.simple_evaluate(
        model=hf_lm,
        tasks=list(tasks),
        batch_size=args.lm_batch,
        max_batch_size=args.lm_max_batch,
        limit=args.lm_limit,
        num_fewshot=args.num_fewshot,
        fewshot_random_seed=args.fewshot_random_seed,
        confirm_run_unsafe_code=get_hf_allow_code_eval(),
    )

    os.makedirs(args.output_dir, exist_ok=True)
    output_json = os.path.join(args.output_dir, f"dp_lmeval_{run_name}.json")
    with open(output_json, "w") as fout:
        json.dump(_sanitize_for_json(results), fout, indent=2, default=_json_default)
    logging.info("Saved lm-eval JSON to %s (teal_path=%s)", output_json, teal_path)

    metrics = _extract_lmeval_metrics(results, tasks)

    if args.eval_sparsity:
        from utils.sparsity_stats import get_sparsity_stats

        stats_payload = get_sparsity_stats()
        stats_path = _save_sparsity_stats(args.output_dir, run_name, stats_payload)
        stats_metrics = _flatten_sparsity_stats(stats_payload)
        metrics.update(stats_metrics)

        mean_pct = stats_metrics.get("dp_activation_sparsity_mean_pct", 0.0)
        std_pct = stats_metrics.get("dp_activation_sparsity_std_pct", 0.0)
        count = stats_metrics.get("dp_activation_sparsity_count", 0)
        print(f"[INFO] DP activation sparsity: mean={mean_pct:.4f}% std={std_pct:.4f}% (count={count})")
        print(f"[INFO] Saved DP sparsity stats to {stats_path}")
        logging.info(
            "DP activation sparsity mean=%.6f%% std=%.6f%% count=%s; stats=%s",
            mean_pct,
            std_pct,
            count,
            stats_path,
        )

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
    run = wandb.init(project=args.wandb_project, name=f"dp_run_{run_name}", reinit=True)
    return run


def _log_to_wandb(run, payload: Dict[str, Any]) -> None:
    if run is None:
        return
    run.log(payload)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Dynamic pruning (DP) + lm-eval-harness driver.")
    parser.add_argument(
        "--model",
        type=str,
        default="meta-llama/Llama-2-7b-hf",
        help="Baseline model HF repo ID or local path (allowed: meta-llama/Llama-2-7b-hf, Qwen/Qwen3-32B; case-insensitive).",
    )
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in path naming.")
    parser.add_argument("--s1", type=float, default=0.05, help="DP sparsity (percent or fraction).")
    parser.add_argument(
        "--eval-sparsity",
        action="store_true",
        help="Collect DP activation sparsity and overlapping sparsity statistics during evaluation.",
    )
    parser.add_argument("--skip-lmeval", action="store_true", help="Skip lm-eval step.")
    # lm-eval
    parser.add_argument("--lm-tasks", type=str, default="wikitext", help="Comma-separated lm-eval tasks.")
    parser.add_argument(
        "--lm-batch",
        type=_parse_lm_batch,
        default=1,
        help="Batch size for lm-eval (integer or 'auto').",
    )
    parser.add_argument(
        "--lm-max-batch",
        "--lm-max-batch-size",
        dest="lm_max_batch",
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
    parser.add_argument(
        "--use-chat-template",
        action="store_true",
        default=True,
        help="Wrap prompts with tokenizer chat template (recommended for chat-tuned models). Disable with --no-use-chat-template.",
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
    # logging and wandb
    parser.add_argument("--run-name", type=str, default=None, help="Tag used for output filenames and W&B run name.")
    parser.add_argument("--output-dir", type=str, default="results", help="Directory for CSV and lm-eval JSON outputs.")
    parser.add_argument("--csv-name", type=str, default="dp_lmeval_results.csv", help="CSV filename for aggregated metrics.")
    parser.add_argument("--log-file", type=str, default="dp_lmeval.log", help="Log file path.")
    parser.add_argument("--enable-wandb", action="store_true", help="Log metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", type=str, default="dp-lmeval", help="wandb project name.")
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

    args.lm_device = args.lm_device or ("cuda" if torch.cuda.is_available() else "cpu")
    s1 = _normalize_sparsity(args.s1)

    os.makedirs(args.output_dir, exist_ok=True)
    _setup_logging(args.log_file)

    lm_tasks = [task.strip() for task in args.lm_tasks.split(",") if task.strip()]
    if not lm_tasks and not args.skip_lmeval:
        parser.error("At least one task must be provided via --lm-tasks when lm-eval is enabled.")
    tasks_label = "-".join(lm_tasks) if lm_tasks else "notasks"

    run_name = args.run_name or f"{args.method}_{tasks_label}_dp_s1_{_format_s(s1)}"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] dp_s1={s1:.4f}")
    logging.info("[INFO] dp_s1=%.4f", s1)

    wandb_run = _init_wandb(args, run_name)
    records: List[Dict[str, Any]] = []

    try:
        lm_metrics = _run_lmeval(args, spdp_home, base_slug, s1, lm_tasks, run_name)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] DP pipeline failed for s1={s1}: {exc}")
        logging.exception("DP pipeline failure", exc_info=exc)
        lm_metrics = {}
    else:
        row: Dict[str, Any] = {
            "method": args.method,
            "s1": s1,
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

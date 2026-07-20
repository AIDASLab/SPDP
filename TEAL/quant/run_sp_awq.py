#!/usr/bin/env python
"""
Static pruning (Wanda) driver for AWQ Qwen3-32B-AWQ PPL evaluation.

Matches the pruning/eval flow from run_pruning_awq.py but is dedicated to the
static-pruning (sp) path.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pandas as pd
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REQUIRED_MODEL_ID = "Qwen/Qwen3-32B-AWQ"
REQUIRED_MODEL_BASENAME = "Qwen3-32B-AWQ"


def _require_spdp_home() -> str:
    spdp_home = os.environ.get("SPDP_HOME")
    if not spdp_home:
        raise EnvironmentError("SPDP_HOME environment variable is not set.")
    return spdp_home


def _normalize_sparsity(val: float) -> float:
    return val / 100.0 if val > 1 else val


def _format_s(val: float) -> str:
    return f"{val:.4f}".rstrip("0").rstrip(".")


def _compute_s2(final_s: float, s1: float) -> float:
    return 1.0 - (1.0 - final_s) / (1.0 - s1)


def _setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(message)s",
    )


def _is_required_model(base_model: str) -> bool:
    if base_model in (REQUIRED_MODEL_ID, REQUIRED_MODEL_BASENAME):
        return True
    return os.path.basename(base_model) == REQUIRED_MODEL_BASENAME


def _require_qwen3_awq(base_model: str) -> None:
    if not _is_required_model(base_model):
        raise ValueError(
            f"Only Qwen3-32B-AWQ is supported; got base_model={base_model!r}. "
            f"Expected {REQUIRED_MODEL_ID} or a path ending with {REQUIRED_MODEL_BASENAME}."
        )


def _load_awq_model(base_model: str, cache_dir: Optional[str], device: str, trust_remote_code: bool):
    device_map = device if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map=device_map,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
        trust_remote_code=trust_remote_code,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        use_fast=False,
        trust_remote_code=trust_remote_code,
    )
    return model, tokenizer


def _maybe_run_pruning(args, spdp_home: str, s1: float) -> str:
    base_tag = os.path.basename(args.base_model)
    model_dir = os.path.join(
        spdp_home, "wanda", "out", base_tag, "unstructured", f"{args.method}{_format_s(s1)}"
    )
    if os.path.exists(model_dir):
        print(f"[INFO] Skipping pruning, found existing model at {model_dir}")
        logging.info(f"[INFO] Skip pruning (exists): {model_dir}")
        return model_dir

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_idx)

    from lib.prune import prune_ablate, prune_magnitude, prune_sparsegpt, prune_wanda, check_sparsity

    cache_dir = args.cache_dir or os.path.join(spdp_home, "llm_weights")
    prune_args = SimpleNamespace(
        model=args.base_model,
        seed=args.prune_seed,
        nsamples=args.prune_nsamples,
        sparsity_ratio=s1,
        sparsity_type=args.prune_sparsity_type,
        prune_method=args.method,
        cache_dir=cache_dir,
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

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if any(x in prune_args.model for x in ("30b", "65b", "70b")) and hasattr(model, "hf_device_map"):
        device = model.hf_device_map.get("lm_head", device)

    prune_n = prune_m = 0
    if prune_args.sparsity_type != "unstructured":
        try:
            prune_n, prune_m = map(int, prune_args.sparsity_type.split(":"))
        except Exception as exc:  # pylint: disable=broad-except
            raise ValueError(f"Invalid sparsity_type {prune_args.sparsity_type}") from exc

    print(f"[INFO] Pruning with method={prune_args.prune_method}, s1={s1}")
    logging.info(f"[INFO] Pruning start method={prune_args.prune_method}, s1={s1}")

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
    logging.info(f"[INFO] Sparsity sanity check: {sparsity_ratio:.4f}")

    os.makedirs(model_dir, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"[INFO] Saved pruned model to {model_dir}")
    logging.info(f"[INFO] Saved pruned model to {model_dir}")
    return model_dir


def _run_ppl(model, tokenizer, device: str, debug: bool) -> float:
    from utils.data import get_dataset
    from utils.eval_ppl import eval_ppl

    dataset = get_dataset("wikitext2", subset=None, split="train", size=250)
    ppl = eval_ppl(model, tokenizer, device=device, dataset=dataset, debug=debug)
    return float(ppl)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Static-pruning AWQ Qwen3-32B-AWQ + PPL driver.")
    parser.add_argument("--method", type=str, default="wanda", help="Pruning method name used in logging only.")
    parser.add_argument("--base-model", type=str, default=REQUIRED_MODEL_ID, help="Model id (must be Qwen3-32B-AWQ).")
    parser.add_argument("--final-s", type=float, default=0.50, help="Final sparsity (percent or fraction).")
    parser.add_argument("--s1", type=float, default=0.05, help="S1 sparsity (percent or fraction).")
    parser.add_argument("--gpu-idx", type=int, default=0, help="GPU index to use.")
    parser.add_argument("--cache-dir", type=str, default=None, help="HF cache dir (defaults to $SPDP_HOME/llm_weights).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for CSV outputs.")
    parser.add_argument("--log-file", type=str, default=None, help="Log file path.")
    parser.add_argument("--debug", action="store_true", help="Enable tqdm/debug logging in PPL evaluation.")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code when loading the model.")
    parser.add_argument("--prune-nsamples", type=int, default=128, help="Calibration samples for pruning.")
    parser.add_argument("--prune-seed", type=int, default=0, help="Seed for pruning data sampling.")
    parser.add_argument("--prune-sparsity-type", type=str, default="unstructured", help="Sparsity type (unstructured or n:m like 2:4).")
    parser.add_argument("--prune-use-variant", action="store_true", help="Use Wanda variant (per original implementation).")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    _require_qwen3_awq(args.base_model)

    spdp_home = _require_spdp_home()
    wanda_path = os.path.join(spdp_home, "wanda")
    teal_path = os.path.join(spdp_home, "TEAL")
    for path in (wanda_path, teal_path):
        if path not in sys.path:
            sys.path.append(path)

    final_s = _normalize_sparsity(args.final_s)
    s1 = _normalize_sparsity(args.s1)
    if s1 >= final_s:
        print(f"[INFO] Skipping run because s1={s1} is not less than final_s={final_s}")
        return

    s2 = _compute_s2(final_s, s1)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_idx)
    device = f"cuda:{args.gpu_idx}" if torch.cuda.is_available() else "cpu"

    cache_dir = args.cache_dir or os.path.join(spdp_home, "llm_weights")
    output_dir = args.output_dir or os.path.join(spdp_home, "results")
    os.makedirs(output_dir, exist_ok=True)

    log_file = args.log_file or os.path.join(output_dir, "sp_pruning_awq.log")
    _setup_logging(log_file)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"[INFO {timestamp}] final_s={final_s:.4f}, s1={s1:.4f}, s2={s2:.4f}, "
        f"method={args.method}, base_model={args.base_model}, device={device}"
    )
    logging.info(
        f"[INFO] final_s={final_s:.4f}, s1={s1:.4f}, s2={s2:.4f}, "
        f"method={args.method}, base_model={args.base_model}, device={device}"
    )

    records: List[Dict[str, Any]] = []
    try:
        pruned_dir = _maybe_run_pruning(args, spdp_home, s1)

        print("[INFO] Loading pruned AWQ model...")
        logging.info("[INFO] Loading pruned AWQ model...")
        model, tokenizer = _load_awq_model(pruned_dir, cache_dir, device, args.trust_remote_code)

        print("[INFO] Evaluating PPL on wikitext2 (train subset size=250)...")
        logging.info("[INFO] Evaluating PPL on wikitext2 (train subset size=250)...")
        ppl = _run_ppl(model, tokenizer, device, debug=args.debug)

        print(f"[INFO] PPL={ppl:.3f}")
        logging.info(f"[INFO] PPL={ppl:.3f}")

        records.append(
            {
                "base_model": args.base_model,
                "final_s": final_s,
                "s1": s1,
                "s2": s2,
                "ppl": ppl,
            }
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] AWQ pipeline failed: {exc}")
        logging.exception("AWQ pipeline failure", exc_info=exc)

    if not records:
        print("[INFO] No records to save; exiting.")
        return

    csv_path = os.path.join(output_dir, "sp_pruning_awq_results.csv")
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info(f"[INFO] Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()

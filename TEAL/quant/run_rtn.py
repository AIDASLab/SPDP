#!/usr/bin/env python
"""
Evaluate RTN-quantized base model PPL (no sparsity pruning, no TEAL model patching).

Loads the base Llama-2-7b-hf, applies runtime int8 RTN weight-only quantization with optimum.quanto,
and computes wikitext2 PPL using TEAL's eval_ppl utility.
"""

import argparse
import logging
import os
import sys
from datetime import datetime
from typing import Any, Dict, List

import pandas as pd
import torch
from optimum.quanto import quantize, qint4, qint8
from transformers import AutoModelForCausalLM, AutoTokenizer


def _require_spdp_home() -> str:
    spdp_home = os.environ.get("SPDP_HOME")
    if not spdp_home:
        raise EnvironmentError("SPDP_HOME environment variable is not set.")
    return spdp_home


def _setup_logging(log_file: str) -> None:
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(message)s",
    )


def _load_base_model(base_model: str, cache_dir: str, device: str):
    # Load HF model without TEAL sparse wrappers.
    device_map = device if torch.cuda.is_available() else None
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype="auto",
        device_map=device_map,
        cache_dir=cache_dir,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model, use_fast=False)
    return model, tokenizer


def _run_rtn_quantize(model, bits: int):
    if bits not in (4, 8):
        raise ValueError(f"Only int4/int8 RTN quantization is supported; got bits={bits}")
    weight_dtype = qint4 if bits == 4 else qint8
    # Weight-only quantization; activations stay in float.
    quantize(model, weights=weight_dtype)


def _run_ppl(model, tokenizer, device: str, debug: bool):
    from utils.data import get_dataset
    from utils.eval_ppl import eval_ppl

    dataset = get_dataset("wikitext2", subset=None, split="train", size=250)
    ppl = eval_ppl(model, tokenizer, device=device, dataset=dataset, debug=debug)
    return float(ppl)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Runtime RTN quantization + PPL (no sparsity/pruning).")
    parser.add_argument("--base-model", type=str, default="meta-llama/Llama-2-7b-hf", help="Base model id.")
    parser.add_argument("--bits", type=int, default=8, help="RTN weight bits (int4 or int8), weight-only.")
    parser.add_argument("--gpu-idx", type=int, default=0, help="GPU index to use.")
    parser.add_argument("--cache-dir", type=str, default=None, help="HF cache dir (defaults to $SPDP_HOME/llm_weights).")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for CSV/log outputs.")
    parser.add_argument("--log-file", type=str, default=None, help="Log file path.")
    parser.add_argument("--debug", action="store_true", help="Enable tqdm/debug logging in PPL evaluation.")
    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    spdp_home = _require_spdp_home()
    teal_path = os.path.join(spdp_home, "TEAL")
    if teal_path not in sys.path:
        sys.path.append(teal_path)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_idx)
    device = f"cuda:{args.gpu_idx}" if torch.cuda.is_available() else "cpu"

    cache_dir = args.cache_dir or os.path.join(spdp_home, "llm_weights")
    output_dir = args.output_dir or os.path.join(spdp_home, "results")
    os.makedirs(output_dir, exist_ok=True)

    log_file = args.log_file or os.path.join(output_dir, "rtn.log")
    _setup_logging(log_file)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[INFO {timestamp}] base_model={args.base_model}, bits={args.bits}, device={device}")
    logging.info(f"[INFO] base_model={args.base_model}, bits={args.bits}, device={device}")

    records: List[Dict[str, Any]] = []
    try:
        print("[INFO] Loading base model...")
        logging.info("[INFO] Loading base model...")
        model, tokenizer = _load_base_model(args.base_model, cache_dir, device)

        print("[INFO] Applying RTN int8 quantization (runtime only)...")
        logging.info("[INFO] Applying RTN int8 quantization (runtime only)...")
        _run_rtn_quantize(model, args.bits)

        print("[INFO] Evaluating PPL on wikitext2 (train subset size=250)...")
        logging.info("[INFO] Evaluating PPL on wikitext2 (train subset size=250)...")
        ppl = _run_ppl(model, tokenizer, device, debug=args.debug)

        print(f"[INFO] PPL={ppl:.3f}")
        logging.info(f"[INFO] PPL={ppl:.3f}")

        records.append(
            {
                "base_model": args.base_model,
                "bits": args.bits,
                "ppl": ppl,
            }
        )
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] RTN pipeline failed: {exc}")
        logging.exception("RTN pipeline failure", exc_info=exc)

    if not records:
        print("[INFO] No records to save; exiting.")
        return

    csv_path = os.path.join(output_dir, "rtn_results.csv")
    df = pd.DataFrame(records)
    df.to_csv(csv_path, index=False)
    print(f"[INFO] Saved CSV to {csv_path}")
    logging.info(f"[INFO] Saved CSV to {csv_path}")


if __name__ == "__main__":
    main()

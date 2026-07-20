"""Utility to verify sparse LLaMA checkpoints produced by ``run_edit_model``.

This script mirrors ``model_load.py`` but points to the converted ``llama2_out``
folder and ensures the sparse ``LlamaSparseForCausalLM`` implementation is used.
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

DTYPE=torch.float16

def _import_from_path(qualified_path: str):
    """Return the attribute referenced by ``qualified_path``.

    ``qualified_path`` must follow the ``pkg.module:attr`` or ``pkg.module.attr``
    convention used in ``auto_map`` entries.
    """

    if ":" in qualified_path:
        module_name, attr = qualified_path.split(":", 1)
    else:
        module_name, attr = qualified_path.rsplit(".", 1)

    module = importlib.import_module(module_name)
    return getattr(module, attr)


def _load_sparse_model(model_dir: Path, config) -> torch.nn.Module:
    """Instantiate the sparse model implementation when requested.

    Converted checkpoints produced by ``run_edit_model`` include metadata that
    advertises the sparse model class through ``spdp_model_class`` and the
    ``auto_map`` entries. Older checkpoints might miss some of those hints, so
    this helper inspects both metadata fields and falls back to the dense
    ``AutoModelForCausalLM`` implementation when nothing matches.
    """

    config_dict = config.to_dict()
    sparse_class_name = config_dict.get("spdp_model_class")
    if not sparse_class_name:
        return AutoModelForCausalLM.from_pretrained(model_dir, dtype=DTYPE)

    auto_map = config_dict.get("auto_map") or {}
    target_entry = None
    if isinstance(auto_map, dict):
        entry = auto_map.get("AutoModelForCausalLM")
        if isinstance(entry, str):
            target_entry = entry
        elif isinstance(entry, list):
            # Use the last entry which usually points to the concrete module.
            target_entry = next((item for item in reversed(entry) if isinstance(item, str)), None)

    if target_entry is None:
        target_entry = f"transformers.models.llama.modeling_llama_sparse.{sparse_class_name}"

    sparse_cls = _import_from_path(target_entry)
    return sparse_cls.from_pretrained(model_dir, dtype=DTYPE)


def _resolve_model_dir(base: Path) -> Path:
    """Return a concrete checkpoint directory containing ``config.json``.

    ``base`` can point either directly to the checkpoint or to a folder that
    contains a single converted checkpoint directory. The helper mirrors the
    default layout created by ``run_edit_model`` where the sparse weights are
    saved under ``<out_dir>/<repo-name>-spdp``.
    """

    if (base / "config.json").is_file():
        return base

    candidates = [
        child for child in base.iterdir() if child.is_dir() and (child / "config.json").is_file()
    ]
    if len(candidates) == 1:
        return candidates[0]

    raise FileNotFoundError(
        f"Could not locate a converted checkpoint under {base!s}. "
        "Either point --model-dir directly to the folder that contains ``config.json`` "
        "or ensure exactly one converted checkpoint exists in the directory."
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Smoke-test sparse LLaMA checkpoints")
    default_model_root = Path(__file__).resolve().parent.parent / "llama2_out"
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=default_model_root,
        help=(
            "Converted checkpoint directory (defaults to spdp_utils/llama2_out). "
            "You may pass either the directory that contains config.json or its parent."
        ),
    )
    parser.add_argument(
        "--prompt",
        default=(
            "You are a very helpful assistant. Answer concisely.\n User : Please explain about what attention is in the transformers.\n Assistant : "
        ),
        help="Prompt used for the sampling run.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128, help="Number of tokens to sample")
    parser.add_argument("--temperature", type=float, default=0.7, help="Softmax temperature")
    parser.add_argument("--top-p", type=float, default=0.9, help="Nucleus sampling probability mass")
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device identifier passed to torch.device",
    )
    return parser


def main() -> None:
    args = _build_arg_parser().parse_args()
    model_dir = _resolve_model_dir(args.model_dir)
    print(f"[checkpoint] {model_dir}")

    config = AutoConfig.from_pretrained(model_dir)
    print("[config]", config.__class__.__name__, config.to_dict().get("spdp_model_class"))

    tokenizer = AutoTokenizer.from_pretrained(model_dir, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    device = torch.device(args.device)

    inputs = tokenizer(args.prompt, return_tensors="pt")
    inputs = {key: value.to(device) for key, value in inputs.items()}
    print(f"[input] {inputs['input_ids'].shape} tokens")

    model = _load_sparse_model(model_dir, config)
    print("[model-class]", model.__class__.__name__)

    model.to(device)
    model.eval()

    generation_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=True,      # set False for greedy decoding
        temperature=args.temperature,
        top_p=args.top_p,
        use_cache=True,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_kwargs)

    print("\n=== Generated ===\n")
    print(tokenizer.decode(output_ids[0], skip_special_tokens=True))


if __name__ == "__main__":
    main()

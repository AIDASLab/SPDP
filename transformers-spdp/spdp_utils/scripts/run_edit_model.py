# -*- coding: utf-8 -*-
"""
Example script:
1) Download "meta-llama/Llama-3.1-8B-Instruct"
2) Edit checkpoint to replace attention/MLP projector dense weights with sparse (compressed) entries.
3) Save to an output directory.
"""

import os
import argparse
import json
import shutil
from typing import Dict, Iterable

from ..tools.download import download_hf_repo
from ..tools.edit_proj_weights import process_sharded_dir, process_single_file
from ..tools import hooks

FORMAT_INFOS = {
    "spdp": {
        "suffix": "-spdp",
        "arch_rewrites": {
            "LlamaForCausalLM": "LlamaSparseForCausalLM",
            "LlamaModel": "LlamaSparseModel",
            "LlamaPreTrainedModel": "LlamaSparsePreTrainedModel",
            "LlamaForSequenceClassification": "LlamaSparseForSequenceClassification",
            "LlamaForQuestionAnswering": "LlamaSparseForQuestionAnswering",
            "LlamaForTokenClassification": "LlamaSparseForTokenClassification",
        },
        "auto_map_overrides": {
            "AutoModel": "transformers.models.llama.modeling_llama_sparse.LlamaSparseModel",
            "AutoModelForCausalLM": "transformers.models.llama.modeling_llama_sparse.LlamaSparseForCausalLM",
            "AutoModelForQuestionAnswering": "transformers.models.llama.modeling_llama_sparse.LlamaSparseForQuestionAnswering",
            "AutoModelForSequenceClassification": "transformers.models.llama.modeling_llama_sparse.LlamaSparseForSequenceClassification",
            "AutoModelForTokenClassification": "transformers.models.llama.modeling_llama_sparse.LlamaSparseForTokenClassification",
        },
        "metadata": {
            "spdp_format": "spdp",
            "spdp_model_class": "LlamaSparseForCausalLM",
            "spdp_kernel": "v2",
        },
        "converter": hooks.convert_weight_to_compressed,
    },
    "spinfer": {
        "suffix": "-spinfer",
        "arch_rewrites": {
            "LlamaForCausalLM": "LlamaSpinferForCausalLM",
            "LlamaModel": "LlamaSpinferModel",
            "LlamaPreTrainedModel": "LlamaSpinferPreTrainedModel",
        },
        "auto_map_overrides": {
            "AutoModel": "transformers.models.llama.modeling_llama_sparse.LlamaSpinferModel",
            "AutoModelForCausalLM": "transformers.models.llama.modeling_llama_sparse.LlamaSpinferForCausalLM",
        },
        "metadata": {
            "spdp_format": "spinfer",
            "spdp_model_class": "LlamaSpinferForCausalLM",
        },
        "converter": hooks.convert_weight_to_spinfer,
    },
}


def _append_suffix(name: str, suffix: str) -> str:
    return name if name.endswith(suffix) else f"{name}{suffix}"


def _rewrite_architectures(values: Iterable[str], mapping: Dict[str, str]) -> Iterable[str]:
    for value in values:
        yield mapping.get(value, value)


def _rewrite_auto_map(value: str, mapping: Dict[str, str]) -> str:
    if "modeling_llama" not in value:
        return value

    updated = value.replace("modeling_llama.", "modeling_llama_sparse.")
    for src, dst in mapping.items():
        updated = updated.replace(src, dst)
    return updated


def _update_config(config_path: str, new_model_id: str, fmt: str, spdp_kernel: str = "v2") -> None:
    format_info = FORMAT_INFOS[fmt]
    arch_map = format_info["arch_rewrites"]
    with open(config_path, "r", encoding="utf-8") as f:
        config: Dict[str, object] = json.load(f)

    config["_name_or_path"] = new_model_id

    architectures = config.get("architectures")
    if isinstance(architectures, list):
        config["architectures"] = list(_rewrite_architectures(architectures, arch_map))

    auto_map = config.get("auto_map")
    if isinstance(auto_map, dict):
        new_map = {}
        for key, value in auto_map.items():
            if isinstance(value, str):
                new_map[key] = _rewrite_auto_map(value, arch_map)
            elif isinstance(value, list):
                new_map[key] = [_rewrite_auto_map(v, arch_map) for v in value]
            else:
                new_map[key] = value
    else:
        new_map = {}

    for key, value in format_info["auto_map_overrides"].items():
        new_map[key] = value

    if new_map:
        config["auto_map"] = new_map

    for key, value in format_info["metadata"].items():
        config[key] = value
    if fmt == "spdp":
        config["spdp_kernel"] = spdp_kernel

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")


def _prepare_output_dir(snapshot_path: str, out_dir_root: str, target_repo_id: str) -> str:
    out_dir_root = os.path.abspath(out_dir_root)
    repo_parts = [part for part in target_repo_id.split("/") if part]
    if not repo_parts:
        raise ValueError("Target repo id must not be empty.")

    target_dir = os.path.join(out_dir_root, *repo_parts)
    parent_dir = os.path.dirname(target_dir) or "."
    os.makedirs(parent_dir, exist_ok=True)

    if os.path.exists(target_dir):
        shutil.rmtree(target_dir)

    if os.path.abspath(snapshot_path) == target_dir:
        raise ValueError("Output directory must differ from the snapshot directory.")

    shutil.copytree(snapshot_path, target_dir)
    print(f"[prepare] Copied snapshot to: {target_dir}")

    return target_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="meta-llama/Llama-2-7B-hf",
                    help="HF repo id")
    ap.add_argument("--cached", action="store_true",
                help="Identify cached")
    ap.add_argument("--cache_dir", default="./models_cache",
                    help="Where to download the snapshot")
    ap.add_argument("--out_dir", default="./models_out",
                    help="Where to write the edited checkpoint")
    ap.add_argument("--target_repo", default=None,
                    help="Target repo id to configure and choose output directory")
    ap.add_argument("--drop-bias", action="store_true",
                    help="Drop projector bias parameters")
    ap.add_argument("--dummy", action="store_true",
                    help="Use dummy converter for smoke test")
    ap.add_argument(
        "--format",
        choices=list(FORMAT_INFOS.keys()),
        default="spdp",
        help="Compression format to apply (spdp or spinfer).",
    )
    ap.add_argument(
        "--spdp-kernel",
        choices=["v2", "v3"],
        default="v2",
        help="SPDP kernel variant metadata to store in config.json (used only with --format spdp).",
    )
    args = ap.parse_args()

    format_info = FORMAT_INFOS[args.format]

    # 1) Download
    # Llama checkpoints require access grant; ensure your HF account is authorized.
    # If needed, export HUGGING_FACE_HUB_TOKEN=<YOUR_TOKEN> before running.
    allow = [
        # shard weights
        "model-*.safetensors",
        "pytorch_model-*.bin",
        # shard index
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
        # configs/tokenizer
        "*.json",
    ]
    if args.cached:
        snapshot_path = args.cache_dir
    else:
        snapshot_path = download_hf_repo(
            repo_id=args.repo,
            local_dir=args.cache_dir,
            allow_patterns=allow,
        )
    print(f"[downloaded] {snapshot_path}")

    if args.target_repo:
        target_repo_id = args.target_repo
    else:
        org, name = args.repo.split("/", 1) if "/" in args.repo else (None, args.repo)
        new_name = _append_suffix(name, format_info["suffix"])
        target_repo_id = f"{org}/{new_name}" if org else new_name

    out_model_dir = _prepare_output_dir(snapshot_path, args.out_dir, target_repo_id)

    # 2) Choose converter
    converter = hooks.dummy_convert if args.dummy else format_info["converter"]

    # 3) Edit
    # Prefer sharded layout if present; otherwise handle single-file safetensors/bin.
    index_json = os.path.join(out_model_dir, "model.safetensors.index.json")
    if os.path.exists(index_json):
        process_sharded_dir(out_model_dir, out_model_dir, drop_bias=args.drop_bias, converter=converter)
    else:
        # search for single-file safetensors first, then .bin
        single_candidates = []
        for name in os.listdir(out_model_dir):
            if name.endswith(".safetensors") or name.endswith(".bin"):
                single_candidates.append(os.path.join(out_model_dir, name))
        if not single_candidates:
            raise FileNotFoundError("No checkpoint file(s) found in the snapshot directory.")

        for infile in single_candidates:
            process_single_file(infile, infile, drop_bias=args.drop_bias, converter=converter)

    config_path = os.path.join(out_model_dir, "config.json")
    if os.path.exists(config_path):
        _update_config(config_path, target_repo_id, args.format, args.spdp_kernel)
        print(f"[updated-config] {config_path}")
    else:
        print(f"[warning] config.json not found under {out_model_dir}")

    print(f"[output-model] {out_model_dir}")

    print("[done]")


if __name__ == "__main__":
    main()

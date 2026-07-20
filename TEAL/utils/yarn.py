from __future__ import annotations

import argparse
from typing import Any, Dict, Optional


YARN_DEFAULT_FACTOR = 4.0
YARN_DEFAULT_ORIGINAL_MAX_POS = 32768
YARN_DEFAULT_MAX_POS = 131072


def add_yarn_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--use-yarn", action="store_true", help="Enable YaRN RoPE scaling overrides.")
    parser.add_argument("--yarn-factor", type=float, default=YARN_DEFAULT_FACTOR, help="YaRN scaling factor.")
    parser.add_argument(
        "--yarn-original-max-pos",
        type=int,
        default=YARN_DEFAULT_ORIGINAL_MAX_POS,
        help="Original max_position_embeddings before YaRN scaling.",
    )
    parser.add_argument(
        "--yarn-max-pos",
        type=int,
        default=YARN_DEFAULT_MAX_POS,
        help="Target max_position_embeddings when YaRN is enabled.",
    )


def build_yarn_config_overrides(args) -> Optional[Dict[str, Any]]:
    if not getattr(args, "use_yarn", False):
        return None

    factor = float(args.yarn_factor)
    original_max_pos = int(args.yarn_original_max_pos)
    max_pos = int(args.yarn_max_pos)

    if factor <= 0:
        raise ValueError(f"Invalid --yarn-factor={factor}; expected > 0.")
    if original_max_pos <= 0:
        raise ValueError(f"Invalid --yarn-original-max-pos={original_max_pos}; expected > 0.")
    if max_pos < original_max_pos:
        raise ValueError(
            f"Invalid --yarn-max-pos={max_pos}; expected >= --yarn-original-max-pos={original_max_pos}."
        )

    return {
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": factor,
            "original_max_position_embeddings": original_max_pos,
        },
        "max_position_embeddings": max_pos,
    }


def apply_config_overrides(config, overrides: Optional[Dict[str, Any]]):
    if not overrides:
        return config
    for key, value in overrides.items():
        setattr(config, key, value)
    return config


def format_yarn_suffix(args) -> Optional[str]:
    if not getattr(args, "use_yarn", False):
        return None
    factor = _float_to_tag(float(args.yarn_factor))
    original_max_pos = int(args.yarn_original_max_pos)
    max_pos = int(args.yarn_max_pos)
    return f"yarn_f{factor}_o{original_max_pos}_m{max_pos}"


def resolve_model_tag(base_slug: str, args) -> str:
    tag = str(getattr(args, "model_tag", None) or base_slug)
    suffix = format_yarn_suffix(args)
    if suffix and not tag.endswith(f"_{suffix}") and tag != suffix:
        tag = f"{tag}_{suffix}"
    return tag


def resolve_pruning_seqlen(args, requested_seq_len: Optional[int], max_seq_len: Optional[int]) -> Optional[int]:
    if max_seq_len is None:
        return int(requested_seq_len) if requested_seq_len is not None else None

    resolved_max = int(max_seq_len)
    if requested_seq_len is not None:
        return min(int(requested_seq_len), resolved_max)

    if getattr(args, "use_yarn", False):
        original_max_pos = int(getattr(args, "yarn_original_max_pos", resolved_max))
        return min(original_max_pos, resolved_max)

    return resolved_max


def _float_to_tag(value: float) -> str:
    text = str(float(value))
    if "e" in text.lower():
        text = f"{float(value):.6f}".rstrip("0").rstrip(".")
    return text.replace("-", "m").replace(".", "p")

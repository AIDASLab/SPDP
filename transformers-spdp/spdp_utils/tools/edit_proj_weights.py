# -*- coding: utf-8 -*-
"""
Edit HF checkpoints by replacing dense projector weights with sparse (compressed) entries.
Supports single-file (.safetensors/.bin) and sharded checkpoints (index.json + *.safetensors).

The following projections are currently detected:

* Attention: ``q_proj``, ``k_proj``, ``v_proj``, ``o_proj``
* MLP: ``gate_proj``, ``up_proj``, ``down_proj``
"""

import os
import re
import json
from typing import Dict, Tuple, Callable, Optional

import torch
from safetensors.torch import load_file as st_load, save_file as st_save


# Regex: prefix.(self_attn|attention|attn|mlp).(proj_names).(weight|bias)
PROJ_RE = re.compile(
    r"^(?P<prefix>.*\.(?:self_attn|attention|attn|mlp))\.(?P<proj>q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)\.(?P<what>weight|bias)$"
)


def parse_projection_key(key: str) -> Optional[Tuple[str, str, str]]:
    """
    Parse a projection key. Return ``(prefix, proj, what)`` or ``None`` if not matched.

    Examples
    --------
    key = "model.layers.0.self_attn.q_proj.weight"
    -> ("model.layers.0.self_attn", "q_proj", "weight")
    """
    m = PROJ_RE.match(key)
    if not m:
        return None
    return m.group("prefix"), m.group("proj"), m.group("what")


def is_safetensors(path: str) -> bool:
    return path.endswith(".safetensors")


def load_state_dict_any(path: str) -> Dict[str, torch.Tensor]:
    """
    Load a state_dict from .safetensors or .bin.
    """
    if is_safetensors(path):
        return dict(st_load(path))
    else:
        return torch.load(path, map_location="cpu")


def save_state_dict_any(sd: Dict[str, torch.Tensor], path: str):
    """
    Save a state_dict to .safetensors or .bin.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if is_safetensors(path):
        st_save(sd, path)
    else:
        torch.save(sd, path)


def add_compressed_entries(
    out_dict: Dict[str, torch.Tensor],
    base_prefix: str,
    proj: str,
    conv_result: Dict[str, torch.Tensor],
):
    """
    Insert compressed entries under base_prefix.proj.<suffix>.
    """
    for suffix, tensor in conv_result.items():
        new_key = f"{base_prefix}.{proj}.{suffix}"
        out_dict[new_key] = tensor.detach().cpu()


def process_single_file(
    infile: str,
    outfile: str,
    drop_bias: bool,
    converter: Callable[[str, torch.Tensor], Dict[str, torch.Tensor]],
    *,
    device: Optional[torch.device] = None,
):
    """
    Replace projector weights in a single-file checkpoint.
    """
    sd = load_state_dict_any(infile)
    new_sd: Dict[str, torch.Tensor] = {}

    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required to compress weights")
        device = torch.device("cuda")

    for k, v in sd.items():
        parsed = parse_projection_key(k)
        if parsed is None:
            new_sd[k] = v
            continue

        prefix, proj, what = parsed
        if what == "weight":
            conv = converter(k, v.to(device))
            add_compressed_entries(new_sd, prefix, proj, conv)
            # dense weight dropped
        elif what == "bias":
            if not drop_bias:
                new_sd[k] = v  # keep bias unless instructed to drop

    save_state_dict_any(new_sd, outfile)
    print(f"[single] Wrote: {outfile}  (keys={len(new_sd)})")


def process_sharded_dir(
    in_dir: str,
    out_dir: str,
    drop_bias: bool,
    converter: Callable[[str, torch.Tensor], Dict[str, torch.Tensor]],
    *,
    device: Optional[torch.device] = None,
):
    """
    Replace projector weights in a sharded HF checkpoint directory.
    """
    os.makedirs(out_dir, exist_ok=True)
    index_path = os.path.join(in_dir, "model.safetensors.index.json")
    if not os.path.exists(index_path):
        raise FileNotFoundError(f"index json not found: {index_path}")

    with open(index_path, "r") as f:
        index = json.load(f)
    weight_map: Dict[str, str] = index["weight_map"]  # key -> filename

    shard_names = sorted(set(weight_map.values()))
    out_shard_names = [f"model-{i:05d}-of-{len(shard_names):05d}.safetensors" for i in range(len(shard_names))]

    new_weight_map: Dict[str, str] = {}
    if device is None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required to compress weights")
        device = torch.device("cuda")

    for idx, in_shard in enumerate(shard_names):
        in_path = os.path.join(in_dir, in_shard)
        # HF shards are safetensors
        shard_sd = st_load(in_path)
        out_sd: Dict[str, torch.Tensor] = {}

        for k, v in shard_sd.items():
            parsed = parse_projection_key(k)
            if parsed is None:
                out_sd[k] = v
                continue

            prefix, proj, what = parsed
            if what == "weight":
                conv = converter(k, v.to(device))
                add_compressed_entries(out_sd, prefix, proj, conv)
            elif what == "bias":
                if not drop_bias:
                    out_sd[k] = v

        out_path = os.path.join(out_dir, out_shard_names[idx])
        st_save(out_sd, out_path)

        for k2 in out_sd.keys():
            new_weight_map[k2] = out_shard_names[idx]

        print(f"[sharded] {in_shard} -> {out_shard_names[idx]}  (keys={len(out_sd)})")

    new_index = {
        "metadata": index.get("metadata", {}),
        "weight_map": new_weight_map,
    }
    with open(os.path.join(out_dir, "model.safetensors.index.json"), "w") as f:
        json.dump(new_index, f, indent=2)
    print(f"[sharded] Wrote index: {os.path.join(out_dir, 'model.safetensors.index.json')}")

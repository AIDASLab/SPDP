from __future__ import annotations

import glob
import os
import re
import time
from typing import Any, Dict, Iterator, Optional, Tuple

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer


_MASK_BASENAME = "pruning_mask"
_MASK_EXT = ".pt"
_WAIT_TIMEOUT_SEC = 6 * 60 * 60
_WAIT_POLL_SEC = 2.0


def _dist_rank_world() -> Tuple[int, int]:
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, world_size


def _mask_common_path(model_dir: str) -> str:
    return os.path.join(model_dir, f"{_MASK_BASENAME}{_MASK_EXT}")


def _mask_rank_path(model_dir: str, rank: int) -> str:
    return os.path.join(model_dir, f"{_MASK_BASENAME}.rank{rank}{_MASK_EXT}")


def _wait_for_file(path: str, timeout_sec: int = _WAIT_TIMEOUT_SEC, poll_sec: float = _WAIT_POLL_SEC) -> bool:
    deadline = time.time() + timeout_sec
    while True:
        if os.path.isfile(path):
            return True
        if time.time() >= deadline:
            return False
        time.sleep(poll_sec)


def _list_rank_mask_files(model_dir: str) -> Dict[int, str]:
    pattern = os.path.join(model_dir, f"{_MASK_BASENAME}.rank*{_MASK_EXT}")
    files: Dict[int, str] = {}
    for path in glob.glob(pattern):
        match = re.search(r"\.rank(\d+)\.pt$", os.path.basename(path))
        if not match:
            continue
        files[int(match.group(1))] = path
    return files


def _select_rank_payload(payload: Dict[str, Any]) -> Dict[str, Any]:
    rank_payloads = payload.get("rank_payloads")
    if not isinstance(rank_payloads, dict):
        return payload

    rank, _ = _dist_rank_world()
    if str(rank) in rank_payloads:
        local = dict(rank_payloads[str(rank)])
    elif rank in rank_payloads:
        local = dict(rank_payloads[rank])
    elif "0" in rank_payloads:
        local = dict(rank_payloads["0"])
    elif 0 in rank_payloads:
        local = dict(rank_payloads[0])
    else:
        raise KeyError("Merged pruning mask does not contain rank-specific payloads.")

    # Inherit common metadata for downstream code.
    for meta_key in ("version", "mask_format", "base_model", "method", "sparsity_ratio", "sparsity_type"):
        if meta_key in payload and meta_key not in local:
            local[meta_key] = payload[meta_key]
    return local


def consolidate_pruning_mask(
    model_dir: str,
    *,
    expected_world_size: Optional[int] = None,
    wait: bool = False,
    timeout_sec: int = _WAIT_TIMEOUT_SEC,
    poll_sec: float = _WAIT_POLL_SEC,
) -> Optional[str]:
    common_path = _mask_common_path(model_dir)
    if os.path.isfile(common_path):
        return common_path

    if not os.path.isdir(model_dir):
        return None

    rank_files = _list_rank_mask_files(model_dir)
    if not rank_files:
        return None

    if expected_world_size is not None:
        needed_ranks = list(range(expected_world_size))
        if wait:
            deadline = time.time() + timeout_sec
            while True:
                rank_files = _list_rank_mask_files(model_dir)
                if all(r in rank_files for r in needed_ranks):
                    break
                if time.time() >= deadline:
                    missing = [r for r in needed_ranks if r not in rank_files]
                    raise TimeoutError(
                        f"Timed out waiting rank pruning masks in {model_dir}. missing={missing}"
                    )
                time.sleep(poll_sec)
        elif not all(r in rank_files for r in needed_ranks):
            return None
        rank_files = {r: rank_files[r] for r in needed_ranks}
    else:
        # Best-effort consolidation from whatever rank files are present.
        rank_files = dict(sorted(rank_files.items()))

    merged_rank_payloads: Dict[str, Dict[str, Any]] = {}
    exemplar: Optional[Dict[str, Any]] = None
    for rank, path in sorted(rank_files.items()):
        payload = torch.load(path, map_location="cpu")
        if not isinstance(payload, dict) or "masks" not in payload:
            raise ValueError(f"Invalid rank pruning mask payload: {path}")
        if exemplar is None:
            exemplar = payload
        merged_rank_payloads[str(rank)] = {
            "total_params": int(payload.get("total_params", 0)),
            "total_pruned": int(payload.get("total_pruned", 0)),
            "masks": payload["masks"],
        }

    if exemplar is None:
        return None

    merged_payload: Dict[str, Any] = {
        "version": 2,
        "mask_format": exemplar.get("mask_format", "packed_uint8_little_endian"),
        "base_model": exemplar.get("base_model"),
        "method": exemplar.get("method"),
        "sparsity_ratio": exemplar.get("sparsity_ratio"),
        "sparsity_type": exemplar.get("sparsity_type"),
        "world_size": len(merged_rank_payloads),
        "rank_payloads": merged_rank_payloads,
    }
    torch.save(merged_payload, common_path)
    return common_path


def find_mask_artifact(model_dir: str, *, wait_for_merge: bool = True) -> Optional[str]:
    common_path = _mask_common_path(model_dir)
    if os.path.isfile(common_path):
        return common_path

    rank, world_size = _dist_rank_world()
    if world_size > 1:
        if rank == 0:
            return consolidate_pruning_mask(
                model_dir,
                expected_world_size=world_size,
                wait=wait_for_merge,
            )
        if wait_for_merge and _wait_for_file(common_path):
            return common_path
        return common_path if os.path.isfile(common_path) else None

    return consolidate_pruning_mask(model_dir, expected_world_size=None, wait=False)


def has_full_checkpoint(model_dir: str) -> bool:
    if not os.path.isdir(model_dir):
        return False

    direct_files = {
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
    for filename in direct_files:
        if os.path.isfile(os.path.join(model_dir, filename)):
            return True

    try:
        with os.scandir(model_dir) as entries:
            for entry in entries:
                if not entry.is_file():
                    continue
                name = entry.name
                if name.startswith("model-") and name.endswith(".safetensors"):
                    return True
    except FileNotFoundError:
        return False
    return False


def find_pruning_artifact(
    model_dir: str,
    *,
    wait_for_mask_merge: bool = False,
) -> Tuple[str, Optional[str]]:
    if not os.path.isdir(model_dir):
        return "none", None

    mask_path = find_mask_artifact(model_dir, wait_for_merge=wait_for_mask_merge)
    if mask_path is not None:
        return "mask", mask_path

    if has_full_checkpoint(model_dir):
        return "legacy", model_dir

    return "none", None


def pruning_artifacts_ready(model_dir: str) -> bool:
    kind, _ = find_pruning_artifact(model_dir, wait_for_mask_merge=False)
    return kind != "none"


def _find_linear_layers(module: nn.Module, prefix: str = "") -> Iterator[Tuple[str, nn.Linear]]:
    if isinstance(module, nn.Linear):
        yield prefix, module
        return

    for child_name, child_module in module.named_children():
        child_prefix = f"{prefix}.{child_name}" if prefix else child_name
        yield from _find_linear_layers(child_module, child_prefix)


def iter_prunable_linear_layers(model: nn.Module) -> Iterator[Tuple[str, nn.Linear]]:
    root = getattr(model, "model", None)
    layers = getattr(root, "layers", None)
    if layers is None:
        raise ValueError("Model does not expose model.layers; cannot build pruning mask mapping.")

    for layer_idx, layer in enumerate(layers):
        for rel_name, linear in _find_linear_layers(layer):
            full_name = f"model.layers.{layer_idx}.{rel_name}" if rel_name else f"model.layers.{layer_idx}"
            yield full_name, linear


def _pack_bool_tensor(mask: torch.Tensor) -> Tuple[torch.Tensor, int]:
    flat = mask.reshape(-1).to(dtype=torch.uint8, device="cpu")
    numel = int(flat.numel())

    pad = (-numel) % 8
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.uint8)], dim=0)

    bits = flat.view(-1, 8).to(torch.int16)
    weights = (1 << torch.arange(8, dtype=torch.int16)).view(1, 8)
    packed = (bits * weights).sum(dim=1).to(torch.uint8)
    return packed, numel


def _unpack_bool_tensor(packed: torch.Tensor, numel: int, shape: Tuple[int, ...]) -> torch.Tensor:
    packed = packed.to(dtype=torch.uint8, device="cpu").view(-1)
    shifts = torch.arange(8, dtype=torch.uint8).view(1, 8)
    bits = ((packed.unsqueeze(1) >> shifts) & 1).reshape(-1)
    flat = bits[:numel].to(torch.bool)
    return flat.view(shape)


def save_pruning_mask_artifacts(
    model: nn.Module,
    tokenizer,
    model_dir: str,
    *,
    base_model: str,
    prune_method: str,
    sparsity_ratio: float,
    sparsity_type: str,
    distributed_save: Optional[bool] = None,
) -> str:
    os.makedirs(model_dir, exist_ok=True)

    if hasattr(model, "config"):
        model.config.save_pretrained(model_dir)
    if tokenizer is not None:
        tokenizer.save_pretrained(model_dir)

    masks: Dict[str, Dict[str, Any]] = {}
    total_params = 0
    total_pruned = 0

    for name, linear in iter_prunable_linear_layers(model):
        weight = linear.weight.detach().to(device="cpu")
        keep_mask = weight.ne(0)
        packed, numel = _pack_bool_tensor(keep_mask)
        masks[name] = {
            "shape": list(keep_mask.shape),
            "numel": int(numel),
            "packed": packed,
        }
        total_params += int(numel)
        total_pruned += int((~keep_mask).sum().item())

    payload: Dict[str, Any] = {
        "version": 1,
        "mask_format": "packed_uint8_little_endian",
        "base_model": base_model,
        "method": prune_method,
        "sparsity_ratio": float(sparsity_ratio),
        "sparsity_type": sparsity_type,
        "total_params": int(total_params),
        "total_pruned": int(total_pruned),
        "masks": masks,
    }

    rank, world_size = _dist_rank_world()
    use_distributed_save = (world_size > 1) if distributed_save is None else bool(distributed_save)
    if use_distributed_save and world_size > 1:
        rank_path = _mask_rank_path(model_dir, rank)
        torch.save(payload, rank_path)

        common_path = _mask_common_path(model_dir)
        if rank == 0:
            consolidated = consolidate_pruning_mask(
                model_dir,
                expected_world_size=world_size,
                wait=True,
            )
            if consolidated is None:
                raise RuntimeError(f"Failed to consolidate rank masks into {common_path}")
            return consolidated

        if not _wait_for_file(common_path):
            raise TimeoutError(f"Timed out waiting for consolidated pruning mask: {common_path}")
        return common_path

    common_path = _mask_common_path(model_dir)
    torch.save(payload, common_path)
    return common_path


def load_mask_payload(model_dir: str, mask_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    if mask_path is None:
        mask_path = find_mask_artifact(model_dir, wait_for_merge=True)
    if mask_path is None:
        return None
    payload = torch.load(mask_path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid pruning mask payload at {mask_path}: expected dict.")
    if "masks" not in payload and "rank_payloads" not in payload:
        raise ValueError(
            f"Invalid pruning mask payload at {mask_path}: missing 'masks' or 'rank_payloads'."
        )
    return payload


def resolve_pruned_model_source(model_name_or_dir: str, base_model: Optional[str] = None) -> Tuple[str, Optional[Dict[str, Any]]]:
    if not os.path.isdir(model_name_or_dir):
        return model_name_or_dir, None

    def _resolve_from_mask(mask_path: str) -> Tuple[str, Optional[Dict[str, Any]]]:
        payload = load_mask_payload(model_name_or_dir, mask_path=mask_path)
        if payload is None:
            return model_name_or_dir, None

        resolved_base = base_model or payload.get("base_model")
        if not resolved_base:
            raise ValueError(
                f"Found mask artifact in {model_name_or_dir}, but no base model was provided and payload has no base_model."
            )
        return resolved_base, payload

    artifact_kind, artifact_path = find_pruning_artifact(model_name_or_dir, wait_for_mask_merge=False)
    if artifact_kind == "mask":
        if artifact_path is None:
            return model_name_or_dir, None
        return _resolve_from_mask(artifact_path)
    if artifact_kind == "legacy":
        return model_name_or_dir, None

    # In distributed loading, give rank merge a chance before declaring no artifact.
    _, world_size = _dist_rank_world()
    if world_size > 1:
        artifact_kind, artifact_path = find_pruning_artifact(model_name_or_dir, wait_for_mask_merge=True)
        if artifact_kind == "mask":
            if artifact_path is None:
                return model_name_or_dir, None
            return _resolve_from_mask(artifact_path)
        if artifact_kind == "legacy":
            return model_name_or_dir, None

    return model_name_or_dir, None


def _adapt_keep_mask(keep_mask: torch.Tensor, target_shape: Tuple[int, ...], name: str) -> torch.Tensor:
    if tuple(keep_mask.shape) == tuple(target_shape):
        return keep_mask

    rank, world_size = _dist_rank_world()
    if world_size > 1 and keep_mask.ndim == 2 and len(target_shape) == 2:
        rows, cols = keep_mask.shape
        tgt_rows, tgt_cols = target_shape

        if rows == tgt_rows and cols % tgt_cols == 0 and (cols // tgt_cols) == world_size:
            start = rank * tgt_cols
            return keep_mask[:, start:start + tgt_cols]

        if cols == tgt_cols and rows % tgt_rows == 0 and (rows // tgt_rows) == world_size:
            start = rank * tgt_rows
            return keep_mask[start:start + tgt_rows, :]

    raise ValueError(
        f"Mask shape mismatch for {name}: mask={tuple(keep_mask.shape)} target={tuple(target_shape)}"
    )


def apply_pruning_mask(model: nn.Module, payload: Dict[str, Any], strict: bool = True) -> Dict[str, int]:
    payload = _select_rank_payload(payload)
    masks = payload.get("masks", {})
    if not isinstance(masks, dict):
        raise ValueError("Mask payload is malformed: 'masks' must be a dict.")

    applied = 0
    missing = []
    visited = set()

    for name, linear in iter_prunable_linear_layers(model):
        entry = masks.get(name)
        if entry is None:
            missing.append(name)
            continue

        shape = tuple(int(x) for x in entry["shape"])
        numel = int(entry.get("numel", int(torch.tensor(shape).prod().item())))
        packed = entry["packed"]
        keep_mask = _unpack_bool_tensor(packed, numel=numel, shape=shape)

        weight = linear.weight.data
        keep_mask = _adapt_keep_mask(keep_mask, tuple(weight.shape), name=name)
        weight.mul_(keep_mask.to(device=weight.device, dtype=weight.dtype))

        applied += 1
        visited.add(name)

    unexpected = [name for name in masks.keys() if name not in visited]

    if strict and (missing or unexpected):
        details = []
        if missing:
            details.append(f"missing={len(missing)}")
        if unexpected:
            details.append(f"unexpected={len(unexpected)}")
        raise KeyError(f"Pruning mask does not match model modules ({', '.join(details)}).")

    return {
        "applied": applied,
        "missing": len(missing),
        "unexpected": len(unexpected),
    }


def _has_tokenizer_artifacts(model_dir: str) -> bool:
    if not os.path.isdir(model_dir):
        return False
    candidates = (
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
    )
    return any(os.path.isfile(os.path.join(model_dir, filename)) for filename in candidates)


def load_pruned_tokenizer(
    model_name_or_dir: str,
    *,
    base_model: Optional[str] = None,
    use_fast: bool = False,
    trust_remote_code: bool = True,
):
    source = model_name_or_dir
    if os.path.isdir(model_name_or_dir) and not _has_tokenizer_artifacts(model_name_or_dir):
        source, _ = resolve_pruned_model_source(model_name_or_dir, base_model=base_model)
        if source == model_name_or_dir and base_model is not None:
            source = base_model
    return AutoTokenizer.from_pretrained(source, use_fast=use_fast, trust_remote_code=trust_remote_code)


def load_pruned_causal_lm(
    model_name_or_dir: str,
    *,
    base_model: Optional[str] = None,
    **from_pretrained_kwargs,
):
    source, payload = resolve_pruned_model_source(model_name_or_dir, base_model=base_model)
    model = AutoModelForCausalLM.from_pretrained(source, **from_pretrained_kwargs)
    if payload is not None:
        apply_pruning_mask(model, payload, strict=True)
    return model

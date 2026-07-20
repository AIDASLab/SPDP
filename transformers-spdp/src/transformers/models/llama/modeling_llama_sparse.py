# coding=utf-8
# Copyright 2022 EleutherAI and the HuggingFace Inc. team. All rights reserved.
#
# This code is based on EleutherAI's GPT-NeoX library and the GPT-NeoX
# and OPT implementations in this library. It has been modified from its
# original forms to accommodate minor architectural differences compared
# to GPT-NeoX and OPT used by the Meta AI team that trained the model.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from pathlib import Path
from typing import Callable, Optional, Union

import torch
from torch import nn

import spmm_package

from ...activations import ACT2FN
from ...cache_utils import Cache, DynamicCache
from ...generation import GenerationMixin
from ...integrations import use_kernel_forward_from_hub
from ...masking_utils import create_causal_mask
from ...modeling_layers import (
    GenericForQuestionAnswering,
    GenericForSequenceClassification,
    GenericForTokenClassification,
    GradientCheckpointingLayer,
)
from ...modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)
from ...modeling_rope_utils import ROPE_INIT_FUNCTIONS, dynamic_rope_update
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from ...processing_utils import Unpack
from ...utils import TransformersKwargs, auto_docstring, can_return_tuple, logging
from ...utils.deprecation import deprecate_kwarg
from ...utils.generic import check_model_inputs
from .configuration_llama import LlamaConfig

# TEAL specific
from .teal_utils import Distribution


logger = logging.get_logger(__name__)

_DISTRIBUTION_CACHE: dict[tuple[str, str], Distribution] = {}

SPLIT_K_TABLE_V2: dict[tuple[int, int], int] = {(4096, 4096): 7, (4096, 11008): 7, (11008, 4096): 7}
SPLIT_K_V3_MULTIPLIER = 4

# Best-safe Split-K for the SPDP-v5 decode spMspV kernel (N==1), from the workspace
# sweep (extension-pytorch/workspace/data/v5_best_config.csv, A10G sm_86). Keyed by
# (out_features, in_features). Universal robust default is 20.
SPLIT_K_TABLE_V5: dict[tuple[int, int], int] = {(4096, 4096): 20, (11008, 4096): 16, (4096, 11008): 20}
SPLIT_K_V5_DEFAULT = 20


def _normalize_spdp_kernel_name(raw_kernel: Optional[object]) -> str:
    """Resolve the requested SPDP kernel.

    SPDP ships two kernels, one per inference phase:
      * ``v5`` - CUDA-core spMspV (HAD-SMBD) for decode (N == 1),
      * ``v3`` - Tensor-Core SpMM for prefill (N > 1).
    ``v5`` is the default and automatically routes to the SpMM kernel when N > 1.
    """
    if raw_kernel is None:
        return "v5"

    kernel = str(raw_kernel).strip().lower()
    if kernel in {"v3", "3", "spdp_v3", "spdp3"}:
        return "v3"
    if kernel in {"v5", "5", "spdp_v5", "spdp5"}:
        return "v5"

    logger.warning(f"Unknown SPDP kernel '{raw_kernel}'. Falling back to v5.")
    return "v5"


def _supports_spdp_v3_shape(m: int, k: int, n: int, split_k: int) -> bool:
    if m <= 0 or k <= 0 or n <= 0 or split_k <= 0:
        return False
    if (m % 256) != 0 or (k % 16) != 0:
        return False
    if split_k > (k // 16):
        return False
    return (n in {1, 8, 16, 32, 64, 128}) or (n % 128 == 0)


def _resolve_histogram_metadata(
    config: Optional[LlamaConfig],
    layer_idx: Optional[int],
    projection_name: Optional[str],
) -> Optional[tuple[Path, str]]:
    if config is None or getattr(config, "sparse_histogram_path", None) is None:
        return None
    if layer_idx is None or projection_name is None:
        return None

    base_dir = Path(config.sparse_histogram_path)
    if "self_attn" in projection_name:
        hist_dir = base_dir / f"layer-{layer_idx}" / "self_attn"
        hidden_type = "h2" if projection_name.endswith("o") else "h1"
    else:
        hist_dir = base_dir / f"layer-{layer_idx}" / "mlp"
        hidden_type = "h2" if projection_name.endswith("down") else "h1"
    return hist_dir, hidden_type


def _compute_histogram_threshold(
    config: Optional[LlamaConfig],
    layer_idx: Optional[int],
    projection_name: Optional[str],
    sparsity: float,
) -> Optional[float]:
    metadata = _resolve_histogram_metadata(config, layer_idx, projection_name)
    if metadata is None:
        return None

    hist_dir, hidden_type = metadata
    hist_file = hist_dir / "histograms.pt"
    if not hist_file.is_file():
        logger.warning(f"Histogram file missing for {projection_name} at {hist_file}")
        return None

    cache_key = (str(hist_dir), hidden_type)
    distribution = _DISTRIBUTION_CACHE.get(cache_key)
    if distribution is None:
        try:
            distribution = Distribution(str(hist_dir), hidden_type)
        except FileNotFoundError:
            return None
        except Exception as exc:  # noqa: BLE001
            logger.warning(f"Failed to load histogram at {hist_file}: {exc}")
            return None
        _DISTRIBUTION_CACHE[cache_key] = distribution

    sparsity_clamped = max(0.0, min(0.999999, float(sparsity)))
    quantile = 0.5 + sparsity_clamped / 2.0
    try:
        threshold = float(distribution.icdf(quantile))
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"Failed to compute threshold for {projection_name} at sparsity {sparsity}: {exc}")
        return None
    return threshold


def _lookup_split_k_v2(m: int, k: int) -> int:
    """Returns the SPDP v2 Split-K configuration for the given shape."""
    if (m, k) in SPLIT_K_TABLE_V2:
        return SPLIT_K_TABLE_V2[(m, k)]

    logger.warning(f"SPDP v2 Split-K configuration for ({m}, {k}) not found. Defaulting to 1.")
    return 1


def _lookup_split_k_v3(m: int, k: int) -> int:
    """Returns the SPDP v3 Split-K configuration, scaled from v2."""
    split_k_v2 = _lookup_split_k_v2(m, k)
    split_k_v3 = split_k_v2 * SPLIT_K_V3_MULTIPLIER

    # Keep Split-K in the kernel-supported range for v3: SplitK <= K/16.
    split_k_limit = max(1, k // 16)
    if split_k_v3 > split_k_limit:
        logger.warning(
            "SPDP v3 Split-K for (%s, %s) exceeded K/16 (%s > %s); clamping.",
            m,
            k,
            split_k_v3,
            split_k_limit,
        )
        split_k_v3 = split_k_limit
    return split_k_v3


def _is_safe_v5_split_k(k: int, split_k: int) -> bool:
    """The v5 launcher only checks SplitK<=K/16 but many values cause OOB reads.
    Safe iff (SplitK-1)*ceil(NumKBlock/SplitK) <= NumKBlock (NumKBlock=K/16)."""
    if k <= 0 or split_k <= 0:
        return False
    num_k_block = k // 16
    if split_k > num_k_block:
        return False
    ceil_div = (num_k_block + split_k - 1) // split_k
    return (split_k - 1) * ceil_div <= num_k_block


def _lookup_split_k_v5(m: int, k: int) -> int:
    """Best-safe Split-K for SPDP v5, snapped to a crash-safe value."""
    split_k = SPLIT_K_TABLE_V5.get((m, k), SPLIT_K_V5_DEFAULT)
    if _is_safe_v5_split_k(k, split_k):
        return split_k
    for cand in range(split_k, 0, -1):
        if _is_safe_v5_split_k(k, cand):
            logger.warning("SPDP v5 Split-K %s unsafe for (%s,%s); snapped to %s.", split_k, m, k, cand)
            return cand
    return 1


def _lookup_split_k_for_spdp_kernel(m: int, k: int, kernel: str) -> int:
    if kernel == "v5":
        return _lookup_split_k_v5(m, k)
    if kernel == "v3":
        return _lookup_split_k_v3(m, k)
    return _lookup_split_k_v2(m, k)


# _DENSE_BITMAP_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}


# def _get_dense_bitmap(k: int, device: torch.device) -> torch.Tensor:
#     num_words = (k + 63) // 64
#     if num_words == 0:
#         return torch.empty(0, dtype=torch.int64, device=device)

#     cache_key = (device, k)
#     cached = _DENSE_BITMAP_CACHE.get(cache_key)
#     if cached is not None:
#         return cached

#     bitmap = torch.full((num_words,), -1, dtype=torch.int64, device=device)
#     remainder = k % 64
#     if remainder:
#         mask = (1 << remainder) - 1
#         bitmap[-1] = torch.tensor(mask, dtype=torch.int64, device=device)

#     _DENSE_BITMAP_CACHE[cache_key] = bitmap
#     return bitmap

@use_kernel_forward_from_hub("RMSNorm")
class LlamaRMSNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)

    def extra_repr(self):
        return f"{tuple(self.weight.shape)}, eps={self.variance_epsilon}"


class LlamaRotaryEmbedding(nn.Module):
    inv_freq: torch.Tensor  # fix linting for `register_buffer`

    def __init__(self, config: LlamaConfig, device=None):
        super().__init__()
        # BC: "rope_type" was originally "type"
        if hasattr(config, "rope_scaling") and isinstance(config.rope_scaling, dict):
            self.rope_type = config.rope_scaling.get("rope_type", config.rope_scaling.get("type"))
        else:
            self.rope_type = "default"
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings

        self.config = config
        self.rope_init_fn = ROPE_INIT_FUNCTIONS[self.rope_type]

        inv_freq, self.attention_scaling = self.rope_init_fn(self.config, device)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    @torch.no_grad()
    @dynamic_rope_update  # power user: used with advanced RoPE types (e.g. dynamic rope)
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()

        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


def rotate_half(x):
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to unsqueeze cos[position_ids] and
            sin[position_ids] so that they can be properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape [batch_size, seq_len, head_dim]. Then, if q and
            k have the shape [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1 makes
            cos[position_ids] and sin[position_ids] broadcastable to the shapes of q and k. Similarly, if q and k have
            the shape [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated using the Rotary Position Embedding.
    """
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed

class _LlamaSparseLinearBase(nn.Linear):
    """Common utilities shared by sparse linear variants."""

    SPARSE_PARAM_SPECS: dict[str, torch.dtype] = {}
    LEGACY_SUFFIX_MAPPING: dict[str, str] = {}
    REQUIRED_PARAMS: tuple[str, ...] = ()
    DEPRECATED_SUFFIXES: tuple[str, ...] = ()

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        config: Optional[LlamaConfig] = None,
        layer_idx: Optional[int] = None,
        projection_name: Optional[str] = None,
    ):
        if not self.SPARSE_PARAM_SPECS:
            raise NotImplementedError("Sparse linear variants must define SPARSE_PARAM_SPECS.")

        super().__init__(in_features, out_features, bias=bias)

        if "weight" in self._parameters:
            self._parameters.pop("weight")
        if hasattr(self, "weight"):
            delattr(self, "weight")

        if "bias" in self._parameters:
            self._parameters.pop("bias")
        if hasattr(self, "bias"):
            delattr(self, "bias")

        self.bias = None
        for name, dtype in self.SPARSE_PARAM_SPECS.items():
            self.register_parameter(name, nn.Parameter(torch.empty(0, dtype=dtype), requires_grad=False))

        self.teal_threshold: float = 0.0
        self._config_ref: Optional[LlamaConfig] = config
        self._layer_idx: Optional[int] = layer_idx
        self._projection_name: Optional[str] = projection_name
        self._current_sparsity: float = 0.0
        kernel_hint = None
        if config is not None:
            kernel_hint = getattr(config, "spdp_kernel", None)
            if kernel_hint is None:
                kernel_hint = getattr(config, "spdp_version", None)
        self._spdp_kernel: str = _normalize_spdp_kernel_name(kernel_hint)
        self._warned_spdp_v5_fallback = False
        self._colmeta_v4_cache = None

        if config is not None and config.sparse_histogram_path is not None:
            ratio = config.sparse_sparsity_ratio
            target_ratio = 0.0
            if isinstance(ratio, dict) and projection_name is not None:
                target_ratio = ratio.get(projection_name, 0.0)
                if "." in projection_name and target_ratio == 0.0:
                    group_key = projection_name.split(".")[0]
                    target_ratio = ratio.get(group_key, ratio.get("default", 0.0))
                elif target_ratio == 0.0:
                    target_ratio = ratio.get("default", 0.0)
            elif isinstance(ratio, (float, int)):
                target_ratio = float(ratio)

            try:
                ratio_value = float(target_ratio)
            except (TypeError, ValueError):
                ratio_value = 0.0

            if ratio_value > 0.0:
                self.set_sparsity(ratio_value)

    def set_sparsity(self, sparsity: Optional[float]) -> float:
        try:
            sparsity_value = float(sparsity)
        except (TypeError, ValueError):
            sparsity_value = 0.0

        if sparsity_value <= 0.0:
            self.teal_threshold = 0.0
            self._current_sparsity = 0.0
            return self.teal_threshold

        threshold = _compute_histogram_threshold(
            self._config_ref,
            self._layer_idx,
            self._projection_name,
            sparsity_value,
        )
        if threshold is None:
            self.teal_threshold = 0.0
            self._current_sparsity = 0.0
            return self.teal_threshold

        self.teal_threshold = float(threshold)
        self._current_sparsity = sparsity_value
        return self.teal_threshold

    @property
    def has_compressed_weights(self) -> bool:
        return all(self._parameters[name].numel() > 0 for name in self.REQUIRED_PARAMS)

    def assign_sparse_tensors(self, **tensors: torch.Tensor) -> None:
        for name, tensor in tensors.items():
            if name not in self.SPARSE_PARAM_SPECS:
                raise ValueError(f"Unsupported sparse tensor '{name}' for {self.__class__.__name__}")
            if tensor.dim() not in (0, 1):
                raise ValueError("Compressed tensors must be 0D or 1D")
            expected_dtype = self.SPARSE_PARAM_SPECS[name]
            if tensor.dtype != expected_dtype:
                tensor = tensor.to(expected_dtype)
            self._parameters[name] = nn.Parameter(tensor, requires_grad=False)

    def _canonicalize_state_dict(self, state_dict, prefix) -> None:
        for legacy_suffix, canonical in self.LEGACY_SUFFIX_MAPPING.items():
            legacy_key = prefix + legacy_suffix
            if legacy_key in state_dict:
                state_dict[prefix + canonical] = state_dict.pop(legacy_key)

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ):
        for k in (prefix + "weight", prefix + "bias"):
            state_dict.pop(k, None)

        self._canonicalize_state_dict(state_dict, prefix)
        for suffix in self.DEPRECATED_SUFFIXES:
            state_dict.pop(prefix + suffix, None)

        for name, dtype in self.SPARSE_PARAM_SPECS.items():
            full_key = prefix + name
            if full_key in state_dict:
                tensor = state_dict.pop(full_key)
                if tensor.dtype != dtype:
                    tensor = tensor.to(dtype)
                self._parameters[name] = nn.Parameter(tensor, requires_grad=False)

        optional_keys = {prefix + name for name in self.SPARSE_PARAM_SPECS}
        optional_keys.update({prefix + "weight", prefix + "bias"})
        if missing_keys:
            missing_keys[:] = [k for k in missing_keys if k not in optional_keys]


class LlamaSPDPLinear(_LlamaSparseLinearBase):
    """Linear layer that keeps an auxiliary compressed representation of its weight matrix.

    Integration overview for the compressed path:

    * **Weight loading** – When :meth:`~transformers.modeling_utils.PreTrainedModel.from_pretrained` is invoked it eventually
      calls :meth:`torch.nn.Module.load_state_dict`. The overridden
      :meth:`~torch.nn.Module._load_from_state_dict` in this file intercepts checkpoints that ship tensors named
      ``Compressed_Val``, ``bitmap`` and ``TileOffset`` (for example
      ``model.layers.0.self_attn.q_proj.Compressed_Val``) and remaps them onto the buffers registered below as
      ``compressed_val``, ``bitmap`` and ``tile_offset`` before delegating to :class:`torch.nn.Linear`'s loader.
    * **Weight assigning** – :meth:`assign_compressed_weights` can be used by future conversion scripts to copy tensors that
      were produced by offline compression pipelines straight into the module. The helper updates the buffers so they are saved
      in the ``state_dict`` that :func:`~transformers.PreTrainedModel.save_pretrained` produces, allowing
      ``model.layers.*.(self_attn.(q_proj|k_proj|v_proj)|mlp.(gate_proj|up_proj|down_proj)).compressed_val`` entries to persist.
    * **Computation** – The forward path is still executed from :meth:`LlamaSPDPAttention.forward` and
      :meth:`LlamaSPDPMLP.forward`. A placeholder comment highlights where a custom GEMM replacement can be inserted once the
      compressed kernel is ready; that custom function is expected to accept ``compressed_val``, ``bitmap`` and
      ``tile_offset`` alongside the input activation and optional ``bias`` tensor.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        config: Optional[LlamaConfig] = None,
        layer_idx: Optional[int] = None,
        projection_name: Optional[str] = None,
    ):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            config=config,
            layer_idx=layer_idx,
            projection_name=projection_name,
        )

    SPARSE_PARAM_SPECS = {
        "compressed_val": torch.float16,
        "bitmap": torch.int64,
        "tile_offset": torch.int32,
        "col_info": torch.int32,
    }
    LEGACY_SUFFIX_MAPPING = {
        "Compressed_Val": "compressed_val",
        "TileOffset": "tile_offset",
        "TileOffsets": "tile_offset",
        "compressed_bitmap": "bitmap",
        "compressed_tile_offset": "tile_offset",
        "ColInfo": "col_info",
        "compressed_col_info": "col_info",
    }
    REQUIRED_PARAMS = ("compressed_val", "bitmap", "tile_offset", "col_info")

    def assign_compressed_weights(
        self,
        compressed_val: torch.Tensor,
        compressed_bitmap: torch.Tensor,
        compressed_tile_offset: torch.Tensor,
        compressed_col_info: Optional[torch.Tensor],
    ) -> None:
        """Attach externally generated compressed weights to the module buffers."""

        self.assign_sparse_tensors(
            compressed_val=compressed_val,
            bitmap=compressed_bitmap,
            tile_offset=compressed_tile_offset,
            col_info=compressed_col_info,
        )

    def _get_colmeta_v4(self):
        """Lazily derive & cache the v5 column-meta (ColOffsetPacked, ColIDPacked)
        from the v3 tile_offset + col_info buffers. Built once per module."""
        if self._colmeta_v4_cache is not None:
            return self._colmeta_v4_cache
        col_offset_packed, col_id_packed = spmm_package.ops.build_colmeta_v4(
            self.tile_offset, self.col_info
        )
        dev = self.compressed_val.device
        col_offset_packed = col_offset_packed.to(dev)
        col_id_packed = col_id_packed.to(dev)
        self._colmeta_v4_cache = (col_offset_packed, col_id_packed)
        return self._colmeta_v4_cache

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if (
            self.has_compressed_weights
            and input.is_cuda
            and input.dtype == self.compressed_val.dtype
        ):
            input_dtype = input.dtype
            original_shape = input.shape[:-1]
            input_2d = input.view(-1, input.size(-1))

            M = self.out_features
            K = self.in_features
            N = input_2d.shape[0]

            split_k = _lookup_split_k_for_spdp_kernel(M, K, self._spdp_kernel)
            # threshold = self._teal_threshold
            # if threshold is None or threshold <= 0.0:
            #     bitmap_B = _get_dense_bitmap_for_batch(K, N, input.device)
            # else:
            #     bitmap_B = _activations_to_bitmap(input_2d.detach(), threshold)
            use_v5 = self._spdp_kernel == "v5"
            spdp_v5 = getattr(spmm_package.ops, "spdp_v5", None)

            # SPDP v5 (decode spMspV) supports N==1 only; fall back to v3 otherwise.
            if use_v5 and callable(spdp_v5) and N == 1:
                col_offset_packed, col_id_packed = self._get_colmeta_v4()
                output = spdp_v5(
                    self.compressed_val,
                    self.tile_offset,
                    col_offset_packed,
                    col_id_packed,
                    float(self.teal_threshold),
                    self.bitmap,
                    input,
                    M,
                    K,
                    split_k,
                )
                output = output.view(*original_shape, self.out_features)
                return output.to(input_dtype)

            if use_v5 and not self._warned_spdp_v5_fallback:
                reason = "spdp_v5 unavailable" if not callable(spdp_v5) else f"N={N} != 1"
                logger.warning("SPDP v5 not used (%s); falling back to v3 for this layer.", reason)
                self._warned_spdp_v5_fallback = True
            # v5 shares the v3 compressed format, but uses v3's Split-K on the fallback path.
            if use_v5:
                split_k = _lookup_split_k_for_spdp_kernel(M, K, "v3")
            spdp_v3 = getattr(spmm_package.ops, "spdp_v3", None)

            # Prefill (N > 1) and any non-decode shape run on the Tensor-Core SpMM
            # kernel. There is no legacy fallback: SPDP ships exactly two kernels
            # (v5 spMspV for decode, v3 SpMM for prefill).
            if not callable(spdp_v3):
                raise RuntimeError(
                    "spmm_package.ops.spdp_v3 is unavailable, but the SPDP SpMM "
                    "(prefill) kernel is required for N > 1. Rebuild extension-pytorch."
                )
            if not _supports_spdp_v3_shape(M, K, N, split_k):
                raise RuntimeError(
                    f"Unsupported SPDP SpMM shape (M={M}, K={K}, N={N}, SplitK={split_k}). "
                    "Requires M % 256 == 0, K % 16 == 0, SplitK <= K/16, and "
                    "N in {1, 8, 16, 32, 64, 128} or N % 128 == 0."
                )
            output = spdp_v3(
                self.compressed_val,
                self.tile_offset,
                self.col_info,
                float(self.teal_threshold),
                self.bitmap,
                input,
                M,
                K,
                N,
                split_k,
            )

            output = output.view(*original_shape, self.out_features)
            # if self.bias is not None:
            #     output = output + self.bias

            return output.to(input_dtype)

        return super().forward(input)


class LlamaSpinferLinear(_LlamaSparseLinearBase):
    """Sparse linear layer backed by the Spinfer kernel."""

    SPARSE_PARAM_SPECS = {
        "compressed_val": torch.float16,
        "bitmap": torch.int64,
        "tile_offset": torch.int32,
        "tile_offset_median": torch.int32,
        "max_nnz_intile": torch.int32,
    }
    LEGACY_SUFFIX_MAPPING = {
        "Compressed_Val": "compressed_val",
        "TileOffsets": "tile_offset",
        "TileOffset": "tile_offset",
        "TileOffsetsMedian": "tile_offset_median",
        "TileOffsetMedian": "tile_offset_median",
        "bitmap": "bitmap",
        "Bitmap": "bitmap",
        "MaxNNZInTile": "max_nnz_intile",
        "max_nnz_intile": "max_nnz_intile",
    }
    REQUIRED_PARAMS = ("compressed_val", "bitmap", "tile_offset", "tile_offset_median", "max_nnz_intile")
    DEPRECATED_SUFFIXES = ("DenseA", "dense_a")

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        config: Optional[LlamaConfig] = None,
        layer_idx: Optional[int] = None,
        projection_name: Optional[str] = None,
    ):
        super().__init__(
            in_features,
            out_features,
            bias=bias,
            config=config,
            layer_idx=layer_idx,
            projection_name=projection_name,
        )

    def assign_compressed_weights(
        self,
        compressed_val: torch.Tensor,
        compressed_bitmap: torch.Tensor,
        compressed_tile_offset: torch.Tensor,
        compressed_tile_offset_median: torch.Tensor,
        max_nnz_intile: torch.Tensor,
    ) -> None:
        tensors = {
            "compressed_val": compressed_val,
            "bitmap": compressed_bitmap,
            "tile_offset": compressed_tile_offset,
            "tile_offset_median": compressed_tile_offset_median,
            "max_nnz_intile": max_nnz_intile,
        }
        self.assign_sparse_tensors(**tensors)

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        if (
            self.has_compressed_weights
            and input.is_cuda
            and input.dtype == self.compressed_val.dtype
        ):
            input_dtype = input.dtype
            original_shape = input.shape[:-1]
            input_2d = input.view(-1, input.size(-1))

            M = self.out_features
            K = self.in_features
            N = input_2d.shape[0]

            split_k = _lookup_split_k_v2(M, K)

            output = spmm_package.ops.spinfer(
                self.compressed_val,
                self.compressed_val,
                self.tile_offset,
                self.tile_offset_median,
                self.bitmap,
                self.max_nnz_intile,
                input,
                M,
                N,
                K,
                split_k,
            )

            output = output.view(*original_shape, self.out_features)
            return output.to(input_dtype)

        return super().forward(input)



class LlamaSPDPMLP(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = LlamaSPDPLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.gate",
        )
        self.up_proj = LlamaSPDPLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.up",
        )
        self.down_proj = LlamaSPDPLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.down",
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        intermediate_states = self.act_fn(gate) * up
        return self.down_proj(intermediate_states)


class LlamaSpinferMLP(nn.Module):
    def __init__(self, config, layer_idx: int):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = LlamaSpinferLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.gate",
        )
        self.up_proj = LlamaSpinferLinear(
            self.hidden_size,
            self.intermediate_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.up",
        )
        self.down_proj = LlamaSpinferLinear(
            self.intermediate_size,
            self.hidden_size,
            bias=config.mlp_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="mlp.down",
        )
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        intermediate_states = self.act_fn(gate) * up
        return self.down_proj(intermediate_states)


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    This is the equivalent of torch.repeat_interleave(x, dim=1, repeats=n_rep). The hidden states go from (batch,
    num_key_value_heads, seqlen, head_dim) to (batch, num_attention_heads, seqlen, head_dim)
    """
    batch, num_key_value_heads, slen, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
    return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


def eager_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Unpack[TransformersKwargs],
):
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)

    attn_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
        attn_weights = attn_weights + causal_mask

    attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query.dtype)
    attn_weights = nn.functional.dropout(attn_weights, p=dropout, training=module.training)
    attn_output = torch.matmul(attn_weights, value_states)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, attn_weights


class LlamaSPDPAttention(nn.Module):
    """Multi-headed attention from 'Attention Is All You Need' paper"""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = LlamaSPDPLinear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.q",
        )
        self.k_proj = LlamaSPDPLinear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.k",
        )
        self.v_proj = LlamaSPDPLinear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.v",
        )
        self.o_proj = LlamaSPDPLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.o",
        )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            # sin and cos are specific to RoPE models; cache_position needed for the static cache
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


class LlamaSpinferAttention(nn.Module):
    """Spinfer-backed multi-headed attention."""

    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.num_key_value_groups = config.num_attention_heads // config.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = config.attention_dropout
        self.is_causal = True

        self.q_proj = LlamaSpinferLinear(
            config.hidden_size,
            config.num_attention_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.q",
        )
        self.k_proj = LlamaSpinferLinear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.k",
        )
        self.v_proj = LlamaSpinferLinear(
            config.hidden_size,
            config.num_key_value_heads * self.head_dim,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.v",
        )
        self.o_proj = LlamaSpinferLinear(
            config.num_attention_heads * self.head_dim,
            config.hidden_size,
            bias=config.attention_bias,
            config=config,
            layer_idx=layer_idx,
            projection_name="self_attn.o",
        )

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

        attention_interface: Callable = eager_attention_forward
        if self.config._attn_implementation != "eager":
            attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]

        attn_output, attn_weights = attention_interface(
            self,
            query_states,
            key_states,
            value_states,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            **kwargs,
        )

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = self.o_proj(attn_output)

        return attn_output, attn_weights


class LlamaSparseDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaSPDPAttention(config=config, layer_idx=layer_idx)

        self.mlp = LlamaSPDPMLP(config, layer_idx=layer_idx)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,  # necessary, but kept here for BC
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        # Self Attention
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


class LlamaSpinferDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config: LlamaConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size

        self.self_attn = LlamaSpinferAttention(config=config, layer_idx=layer_idx)
        self.mlp = LlamaSpinferMLP(config, layer_idx=layer_idx)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    @deprecate_kwarg("past_key_value", new_name="past_key_values", version="4.58")
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        return hidden_states


@auto_docstring
class LlamaSparsePreTrainedModel(PreTrainedModel):
    config: LlamaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["LlamaSparseDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True

    _can_compile_fullgraph = True
    _supports_attention_backend = True
    _can_record_outputs = {
        "hidden_states": LlamaSparseDecoderLayer,
        "attentions": LlamaSPDPAttention,
    }


class LlamaSpinferPreTrainedModel(LlamaSparsePreTrainedModel):
    _no_split_modules = ["LlamaSpinferDecoderLayer"]
    _can_record_outputs = {
        "hidden_states": LlamaSpinferDecoderLayer,
        "attentions": LlamaSpinferAttention,
    }


@auto_docstring
class LlamaSparseModel(LlamaSparsePreTrainedModel):
    def __init__(
        self,
        config: LlamaConfig,
        *,
        histogram_path: Optional[Union[str, Path]] = None,
    ):
        effective_histogram_path = histogram_path if histogram_path is not None else getattr(
            config, "sparse_histogram_path", None
        )
        if effective_histogram_path is not None:
            config.sparse_histogram_path = str(effective_histogram_path)

        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaSparseDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        # Initialize weights and apply final processing
        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position: torch.Tensor = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class LlamaSpinferModel(LlamaSpinferPreTrainedModel):
    def __init__(
        self,
        config: LlamaConfig,
        *,
        histogram_path: Optional[Union[str, Path]] = None,
    ):
        effective_histogram_path = histogram_path if histogram_path is not None else getattr(
            config, "sparse_histogram_path", None
        )
        if effective_histogram_path is not None:
            config.sparse_histogram_path = str(effective_histogram_path)

        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList(
            [LlamaSpinferDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = LlamaRotaryEmbedding(config=config)
        self.gradient_checkpointing = False

        self.post_init()

    @check_model_inputs
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )

        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        causal_mask = create_causal_mask(
            config=self.config,
            input_embeds=inputs_embeds,
            attention_mask=attention_mask,
            cache_position=cache_position,
            past_key_values=past_key_values,
            position_ids=position_ids,
        )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )

        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )


@auto_docstring
class LlamaSparseForCausalLM(LlamaSparsePreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(
        self,
        config,
        *,
        histogram_path: Optional[Union[str, Path]] = None,
    ):
        effective_histogram_path = histogram_path if histogram_path is not None else getattr(
            config, "sparse_histogram_path", None
        )
        if effective_histogram_path is not None:
            config.sparse_histogram_path = str(effective_histogram_path)

        super().__init__(config)
        self.model = LlamaSparseModel(config, histogram_path=effective_histogram_path)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Initialize weights and apply final processing
        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        r"""
        Example:

        ```python
        >>> from transformers import AutoTokenizer, LlamaSparseForCausalLM

        >>> model = LlamaSparseForCausalLM.from_pretrained("meta-llama/Llama-2-7b-hf")
        >>> tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b-hf")

        >>> prompt = "Hey, are you conscious? Can you talk to me?"
        >>> inputs = tokenizer(prompt, return_tensors="pt")

        >>> # Generate
        >>> generate_ids = model.generate(inputs.input_ids, max_length=30)
        >>> tokenizer.batch_decode(generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        "Hey, are you conscious? Can you talk to me?\nI'm not conscious, but I can talk to you."
        ```"""
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        # Only compute necessary logits, and do not upcast them to float if we are not computing the loss
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def set_uniform_sparsity(self, sparsity: float) -> None:
        """Apply the same sparsity ratio to all sparse projections."""
        sparsity_value = max(0.0, float(sparsity))
        self.config.sparse_sparsity_ratio = sparsity_value
        self.set_mlp_sparsity(sparsity_value)
        self.set_self_attn_sparsity(sparsity_value)

    def set_mlp_sparsity(self, sparsity: float) -> None:
        sparsity_value = max(0.0, float(sparsity))
        for layer in self.model.layers:
            if hasattr(layer.mlp.gate_proj, "set_sparsity"):
                layer.mlp.gate_proj.set_sparsity(sparsity_value)
            if hasattr(layer.mlp.up_proj, "set_sparsity"):
                layer.mlp.up_proj.set_sparsity(sparsity_value)
            if hasattr(layer.mlp.down_proj, "set_sparsity"):
                layer.mlp.down_proj.set_sparsity(sparsity_value)

    def set_self_attn_sparsity(self, sparsity: float) -> None:
        sparsity_value = max(0.0, float(sparsity))
        for layer in self.model.layers:
            if hasattr(layer.self_attn.q_proj, "set_sparsity"):
                layer.self_attn.q_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.k_proj, "set_sparsity"):
                layer.self_attn.k_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.v_proj, "set_sparsity"):
                layer.self_attn.v_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.o_proj, "set_sparsity"):
                layer.self_attn.o_proj.set_sparsity(sparsity_value)

    def set_sparsities(self, sparsities: dict[str, list[float]]) -> None:
        """Apply per-projection sparsity ratios."""
        attn_map = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
        mlp_map = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

        for proj, values in sparsities.items():
            if proj in attn_map:
                attr = attn_map[proj]
                for layer, value in zip(self.model.layers, values):
                    module = getattr(layer.self_attn, attr, None)
                    if module is not None and hasattr(module, "set_sparsity"):
                        module.set_sparsity(value)
            elif proj in mlp_map:
                attr = mlp_map[proj]
                for layer, value in zip(self.model.layers, values):
                    module = getattr(layer.mlp, attr, None)
                    if module is not None and hasattr(module, "set_sparsity"):
                        module.set_sparsity(value)

    def reset_sparsities(self) -> None:
        self.set_uniform_sparsity(0.0)


@auto_docstring
class LlamaSpinferForCausalLM(LlamaSpinferPreTrainedModel, GenerationMixin):
    _tied_weights_keys = ["lm_head.weight"]
    _tp_plan = {"lm_head": "colwise_rep"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(
        self,
        config,
        *,
        histogram_path: Optional[Union[str, Path]] = None,
    ):
        effective_histogram_path = histogram_path if histogram_path is not None else getattr(
            config, "sparse_histogram_path", None
        )
        if effective_histogram_path is not None:
            config.sparse_histogram_path = str(effective_histogram_path)

        super().__init__(config)
        self.model = LlamaSpinferModel(config, histogram_path=effective_histogram_path)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self.post_init()

    @can_return_tuple
    @auto_docstring
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    def set_uniform_sparsity(self, sparsity: float) -> None:
        sparsity_value = max(0.0, float(sparsity))
        self.config.sparse_sparsity_ratio = sparsity_value
        self.set_mlp_sparsity(sparsity_value)
        self.set_self_attn_sparsity(sparsity_value)

    def set_mlp_sparsity(self, sparsity: float) -> None:
        sparsity_value = max(0.0, float(sparsity))
        for layer in self.model.layers:
            if hasattr(layer.mlp.gate_proj, "set_sparsity"):
                layer.mlp.gate_proj.set_sparsity(sparsity_value)
            if hasattr(layer.mlp.up_proj, "set_sparsity"):
                layer.mlp.up_proj.set_sparsity(sparsity_value)
            if hasattr(layer.mlp.down_proj, "set_sparsity"):
                layer.mlp.down_proj.set_sparsity(sparsity_value)

    def set_self_attn_sparsity(self, sparsity: float) -> None:
        sparsity_value = max(0.0, float(sparsity))
        for layer in self.model.layers:
            if hasattr(layer.self_attn.q_proj, "set_sparsity"):
                layer.self_attn.q_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.k_proj, "set_sparsity"):
                layer.self_attn.k_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.v_proj, "set_sparsity"):
                layer.self_attn.v_proj.set_sparsity(sparsity_value)
            if hasattr(layer.self_attn.o_proj, "set_sparsity"):
                layer.self_attn.o_proj.set_sparsity(sparsity_value)

    def set_sparsities(self, sparsities: dict[str, list[float]]) -> None:
        attn_map = {"q": "q_proj", "k": "k_proj", "v": "v_proj", "o": "o_proj"}
        mlp_map = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}

        for proj, values in sparsities.items():
            if proj in attn_map:
                attr = attn_map[proj]
                for layer, value in zip(self.model.layers, values):
                    module = getattr(layer.self_attn, attr, None)
                    if module is not None and hasattr(module, "set_sparsity"):
                        module.set_sparsity(value)
            elif proj in mlp_map:
                attr = mlp_map[proj]
                for layer, value in zip(self.model.layers, values):
                    module = getattr(layer.mlp, attr, None)
                    if module is not None and hasattr(module, "set_sparsity"):
                        module.set_sparsity(value)

    def reset_sparsities(self) -> None:
        self.set_uniform_sparsity(0.0)


class LlamaSparseForSequenceClassification(GenericForSequenceClassification, LlamaSparsePreTrainedModel): ...


class LlamaSparseForQuestionAnswering(GenericForQuestionAnswering, LlamaSparsePreTrainedModel):
    base_model_prefix = "transformer"  # For BC, where `transformer` was used instead of `model`


class LlamaSparseForTokenClassification(GenericForTokenClassification, LlamaSparsePreTrainedModel): ...


__all__ = [
    "LlamaSparseForCausalLM",
    "LlamaSparseModel",
    "LlamaSparsePreTrainedModel",
    "LlamaSparseForSequenceClassification",
    "LlamaSparseForQuestionAnswering",
    "LlamaSparseForTokenClassification",
    "LlamaSpinferForCausalLM",
    "LlamaSpinferModel",
    "LlamaSpinferPreTrainedModel",
]

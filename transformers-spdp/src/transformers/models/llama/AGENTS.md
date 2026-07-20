# Agent Guide: LLaMA sparse/TEAL stack

This directory extends the standard LLaMA implementation with the TEAL sparse stack and a custom sparse GEMM kernel.

## Key architectural pieces
- `modeling_llama_sparse.py` mirrors the dense `modeling_llama.py` but routes projections through `LlamaSPDPLinear`, which wraps the SPDP CUDA kernels exposed as `spmm_package.ops.spdp_v5` (decode, N == 1) and `spmm_package.ops.spdp_v3` (prefill, N > 1).  The compressed buffers (`compressed_val`, `bitmap`, `tile_offset`, `col_info`) must stay aligned with the tensors written by `spdp_utils`.
- `teal_model.py`, `teal_self_attn.py`, and `teal_mlp.py` monkey-patch decoder blocks via `SparseModelMixin`.  They add runtime sparsification (`SparsifyFn`) that prunes activations before linear projections and optionally logs activations for histogram collection.
- `teal_utils.py` houses helper logic (distribution loading, histogram capture, `get_sparse_model`) used by the TEAL workflows and by the CLI tools under `spdp_utils`.

## Implementation guidelines
- **Do not replace the sparse matmul path.** `LlamaSPDPLinear.forward` first checks CUDA/dtype requirements and only then calls `spmm_package.ops.spdp_v5` (decode) or `spmm_package.ops.spdp_v3` (prefill).  Preserve those guards and the fallback to `nn.Linear.forward`, and keep `_lookup_split_k` / `_get_dense_bitmap` semantics in sync with the kernel.
- When changing buffer names, tensor shapes, or dtypes in `LlamaSPDPLinear`, simultaneously update the conversion utilities in `spdp_utils` that populate the same buffers.  The sparse kernel expects fp16 inputs and int64/int32 metadata exactly as currently emitted.
- The monkey-patched attention/MLP forwards assume Flash Attention / `ALL_ATTENTION_FUNCTIONS` semantics and the sparsifiers operate per-token.  If you introduce new attention implementations or sparsity schemes, update both the grab-activations (`grabbing_mode`) path and the sparse path so that thresholds and caching stay consistent.
- `SparseModelMixin.from_pretrained` injects TEAL-specific keyword arguments (`histogram_path`, sparsity knobs).  When adding new kwargs make sure they are stripped before delegating to `super().from_pretrained` and documented in the utilities that call them.
- Keep any training-time logging or filesystem writes behind the existing flags (`grab_acts`, `apply_prefill`, etc.) so that inference-only users do not incur side effects.

## Testing expectations
- CUDA/Triton kernels cannot be validated in this environment; rely on existing unit/integration tests that exercise the sparse path, or add lightweight guards that fall back to dense execution when the kernel is unavailable.

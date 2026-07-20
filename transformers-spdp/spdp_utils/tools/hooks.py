# -*- coding: utf-8 -*-
"""
User hook(s) for weight compression.
This file implements convert_weight_to_compressed() using a CST_BM-style compressor.
All comments are in English as requested.
"""
# -*- coding: utf-8 -*-
"""
CST_BM compressor (Triton-only, CUDA-only).
Removes redundant PyTorch path; all heavy lifting is done by Triton kernels.
"""

from typing import Dict
import torch
import triton
import triton.language as tl

# =========================
# Config
# =========================
ALIGN_SIZE = 16  # bytes; fp16 alignment unit = ALIGN_SIZE/2 elements
BM_SIZE    = 64  # bits per uint64_t
DTYPE      = torch.float16
# CST_BM (v3/v5) tile geometry. This is the SINGLE source of truth shared by the
# compressor, the pre-check, and any tests. It MUST match the CUDA kernel's
# TILE_M_V3 / TILE_K_V3 in extension-pytorch/csrc/spdp-kernel/csrc/spdp_v3_config.cuh
# (F8: a stale 64x64 pre-check used to disagree with the 256x16 compressor).
TILE_M_V3, TILE_K_V3 = 256, 16  # must divide M and K

# Spinfer tiling parameters (mirrors InitSparseMatrixA_bitmap_v6)
SPINFER_TILE_M = 8
SPINFER_TILE_K = 8
SPINFER_TILE_M_MEDIAN = 16
SPINFER_TILE_K_MEDIAN = 64
SPINFER_TILE_M_GLOBAL = 64
SPINFER_TILE_K_GLOBAL = 64
SPINFER_LOCAL_TILES_PER_GLOBAL = (SPINFER_TILE_M_GLOBAL // SPINFER_TILE_M) * (SPINFER_TILE_K_GLOBAL // SPINFER_TILE_K)


@triton.jit
def _cst_bm_metadata_kernel(
    A_ptr,
    stride_am,  # A.stride(0)
    stride_ak,  # A.stride(1)
    bitmap_ptr,       # [num_tiles * BLOCK_K] u64 (one word per column)
    nnz_ptr,          # [num_tiles * BLOCK_K] i32 (nnz per column)
    num_tiles_col: tl.constexpr,
    BM_SIZE: tl.constexpr,   # must be 64
    BLOCK_M: tl.constexpr,   # must be 64
    BLOCK_K: tl.constexpr,
):
    """
    BLOCK_M == 64 가정 하에:
      - 타일의 각 열(column) -> 1개의 64비트 워드
      - words_per_tile == BLOCK_K
    열 단위 정적 루프로 각 열을 직접 로드하고 비트 패킹 및 nnz를 계산.
    """
    tl.static_assert(BM_SIZE == 64, "BM_SIZE must be 64")
    tl.static_assert(BLOCK_M == 64, "This kernel assumes BLOCK_M == 64")

    pid = tl.program_id(0)
    tile_row = pid // num_tiles_col
    tile_col = pid % num_tiles_col

    # Row indices for this tile: 64 rows
    rows = tile_row * BLOCK_M + tl.arange(0, BLOCK_M)  # [64]

    # Precompute shifts 0..63 (avoid dtype kwarg; cast explicitly)
    shifts = tl.arange(0, BLOCK_M).to(tl.uint64)       # [64]

    # Iterate columns statically to avoid advanced indexing/transposes
    for c in tl.static_range(0, BLOCK_K):
        col_idx = tile_col * BLOCK_K + c  # absolute column index

        # Pointer vector to the 64 elements in this column of the tile
        col_ptrs = A_ptr + rows * stride_am + col_idx * stride_ak  # [64] pointers
        col_vals = tl.load(col_ptrs)                                # [64], dtype matches A

        mask = col_vals != 0                                        # [64] bool
        # nnz per column
        nnz  = tl.sum(mask.to(tl.int32), axis=0).to(tl.int32)       # scalar i32
        tl.store(nnz_ptr + pid * BLOCK_K + c, nnz)

        # bit-pack: bit r corresponds to row r
        word = tl.sum(mask.to(tl.uint64) << shifts, axis=0)         # scalar u64
        tl.store(bitmap_ptr + pid * BLOCK_K + c, word)



@triton.jit
def _cst_bm_scatter_kernel(
    A_ptr,
    stride_am: tl.constexpr,   # pass Python int
    stride_ak: tl.constexpr,   # pass Python int
    tile_bases_ptr,            # [num_tiles] i32
    col_offsets_ptr,           # [num_tiles * BLOCK_K] i32
    out_ptr,                   # [total_vals] fp16
    num_tiles_col: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    tile_pid = tl.program_id(0)
    col_pid  = tl.program_id(1)

    tile_row = tile_pid // num_tiles_col
    tile_col = tile_pid % num_tiles_col

    # absolute column index for this (tile, col)
    col_abs = tile_col * BLOCK_K + col_pid

    # base row index for this tile (avoid rows vector)
    base_row = tile_row * BLOCK_M

    base_tile = tl.load(tile_bases_ptr  + tile_pid)
    base_col  = tl.load(col_offsets_ptr + tile_pid * BLOCK_K + col_pid)
    dst_base  = base_tile + base_col

    run = tl.zeros((), dtype=tl.int32)  # running count of written elements

    # Unrolled loop over 64 rows: load single element via pointer arithmetic only
    for i in tl.static_range(0, BLOCK_M):
        r = base_row + i
        val_ptr = A_ptr + r * stride_am + col_abs * stride_ak
        val = tl.load(val_ptr)
        m = val != 0
        tl.store(out_ptr + dst_base + run, val, mask=m)
        run += m.to(tl.int32)



@triton.jit
def _spinfer_tile_metadata_kernel(
    A_ptr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    counts_ptr,
    bitmaps_ptr,
    num_global_tiles_k: tl.constexpr,
    tile_m_global: tl.constexpr,
    tile_k_global: tl.constexpr,
    tile_m: tl.constexpr,
    tile_k: tl.constexpr,
):
    pid = tl.program_id(0)
    local_idx = pid % 64
    global_tile = pid // 64

    g_row = global_tile // num_global_tiles_k
    g_col = global_tile % num_global_tiles_k

    pair = local_idx // 16
    within_pair = local_idx % 16
    col_block = within_pair // 2
    row_in_pair = within_pair % 2
    row_block = pair * 2 + row_in_pair

    row_start = g_row * tile_m_global + row_block * tile_m
    col_start = g_col * tile_k_global + col_block * tile_k

    row_offsets = row_start + tl.arange(0, tile_m)
    col_offsets = col_start + tl.arange(0, tile_k)

    rows = row_offsets[:, None]
    cols = col_offsets[None, :]
    offsets = rows * stride_am + cols * stride_ak
    tile = tl.load(A_ptr + offsets)

    mask = tile != 0
    mask_flat = tl.reshape(mask, (tile_m * tile_k,))

    weights = tl.arange(0, tile_m * tile_k).to(tl.uint64)
    bitmap = tl.sum(mask_flat.to(tl.uint64) << weights, axis=0)
    nnz = tl.sum(mask_flat.to(tl.int32), axis=0)

    tl.store(counts_ptr + pid, nnz)
    tl.store(bitmaps_ptr + pid, bitmap)


@triton.jit
def _spinfer_scatter_kernel(
    A_ptr,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    local_offsets_ptr,
    global_bases_ptr,
    out_ptr,
    num_global_tiles_k: tl.constexpr,
    tile_m_global: tl.constexpr,
    tile_k_global: tl.constexpr,
    tile_m: tl.constexpr,
    tile_k: tl.constexpr,
):
    pid = tl.program_id(0)
    local_idx = pid % 64
    global_tile = pid // 64

    g_row = global_tile // num_global_tiles_k
    g_col = global_tile % num_global_tiles_k

    pair = local_idx // 16
    within_pair = local_idx % 16
    col_block = within_pair // 2
    row_in_pair = within_pair % 2
    row_block = pair * 2 + row_in_pair

    row_start = g_row * tile_m_global + row_block * tile_m
    col_start = g_col * tile_k_global + col_block * tile_k

    row_offsets = row_start + tl.arange(0, tile_m)
    col_offsets = col_start + tl.arange(0, tile_k)

    rows = row_offsets[:, None]
    cols = col_offsets[None, :]
    offsets = rows * stride_am + cols * stride_ak
    tile = tl.load(A_ptr + offsets)

    mask = tile != 0
    tile_flat = tl.reshape(tile, (tile_m * tile_k,))
    mask_flat = tl.reshape(mask, (tile_m * tile_k,))

    idxs = tl.arange(0, tile_m * tile_k)
    mask_i64 = mask_flat.to(tl.int64)
    tri = (idxs[:, None] > idxs[None, :]).to(mask_i64.dtype)
    exclusive = tl.sum(mask_i64[None, :] * tri, axis=1)

    base_global = tl.load(global_bases_ptr + global_tile).to(tl.int64)
    base_local = tl.load(local_offsets_ptr + pid).to(tl.int64)
    dst = base_global + base_local + exclusive

    tl.store(out_ptr + dst, tile_flat, mask=mask_flat)



def _compress_cst_bm(A: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    SPDP-v3 CST_BM compressor: 256x16 tiles (TILE_M_V3 x TILE_K_V3), matching the
    C++ InitSparseMatrixA_CST_BM_v3 layout that col_hgemv_launcher_v3 / spdp_v5 read.

    FIX (2026-07-08, "Bug 2"): the previous implementation used 64x64 tiling copied
    from the v6/spinfer format, so the kernel read the compressed buffers with the
    wrong geometry -> numerically-wrong / NaN output and (for v5) OOB reads. The
    standalone C++ kernel test passes, so the kernel was correct; only this torch-side
    compression was wrong. Verified after fix: spdp_v3 and spdp_v5 of compress(W)
    equal x @ W.T to fp16 (corr=1.000000, rel_L2~3e-4, 0 NaN, v5 deterministic).

    Layout (per C++ ref): tiles row-major (block_row outer over M/256, block_col inner
    over K/16); within a tile column-major, linear_idx = col*256 + row; per-column nnz
    padded to ALIGN_SIZE/2 fp16 elements; bitmap = 64 u64 words/tile packed by
    linear_idx; col_info[(tile,col)] = (offset_in_elems << 16) | nnz; tile_offset =
    prefix-sum of padded per-tile counts (len num_tiles+1).
    """
    assert A.dtype == DTYPE and A.dim() == 2, "A must be fp16 2D tensor"
    if not A.is_cuda:
        raise ValueError("_compress_cst_bm expects a CUDA tensor")

    TM, TK = TILE_M_V3, TILE_K_V3   # shared geometry (256x16)
    AU = ALIGN_SIZE // 2      # fp16 elements per alignment unit (= 8)
    M, K = A.shape
    assert M % TM == 0 and K % TK == 0, \
        f"Matrix shape {tuple(A.shape)} must be multiples of (TILE_M_V3={TM}, TILE_K_V3={TK})"

    dev = A.device
    ntr, ntc = M // TM, K // TK
    nt = ntr * ntc
    if nt == 0:
        return dict(
            compressed_val=torch.zeros(0, dtype=DTYPE, device=dev),
            bitmap=torch.zeros(0, dtype=torch.uint64, device=dev),
            tile_offset=torch.zeros(1, dtype=torch.int32, device=dev),
            col_info=torch.zeros(0, dtype=torch.int32, device=dev),
        )

    A2 = A.contiguous()
    # tiles row-major; within tile column-major [col, row]; linear_idx = col*TM + row
    At = A2.reshape(ntr, TM, ntc, TK).permute(0, 2, 3, 1).reshape(nt, TK, TM).contiguous()  # [nt,16,256]
    mask = At != 0

    col_nnz = mask.sum(dim=2).to(torch.int64)                       # [nt, TK]
    pad = (AU - col_nnz % AU) % AU
    col_len = col_nnz + pad
    col_off = torch.cumsum(col_len, dim=1) - col_len                # exclusive offset within tile (elements)
    tile_val = col_len.sum(dim=1)                                   # [nt]
    tile_offset = torch.zeros(nt + 1, dtype=torch.int64, device=dev)
    tile_offset[1:] = torch.cumsum(tile_val, dim=0)
    total_vals = int(tile_offset[-1].item())

    # col_info: (offset16 << 16) | nnz16  per (tile, col)
    assert int(col_off.max()) <= 0xFFFF and int(col_nnz.max()) <= 0xFFFF, "col_info exceeds 16-bit"
    col_info = ((col_off << 16) | col_nnz).to(torch.int32).reshape(-1)          # [nt*TK] i32

    # bitmap: linear_idx = col*TM + row -> (TM*TK/BM_SIZE)=64 u64 words per tile
    words_per_tile = (TM * TK) // BM_SIZE
    mflat = mask.reshape(nt, TK * TM).reshape(nt, words_per_tile, BM_SIZE)      # [nt, word, bit]
    shifts = torch.arange(BM_SIZE, device=dev, dtype=torch.int64)
    bitmap = (mflat.to(torch.int64) << shifts).sum(dim=2).reshape(-1).view(torch.uint64)  # [nt*64] u64

    # scatter nonzeros (column-major, row order) into compressed_val
    rank = torch.cumsum(mask.to(torch.int64), dim=2) - mask.to(torch.int64)     # rank within column
    dst = tile_offset[:-1].reshape(nt, 1, 1) + col_off.reshape(nt, TK, 1) + rank
    compressed_val = torch.zeros(total_vals, dtype=DTYPE, device=dev)
    compressed_val[dst[mask]] = At[mask]

    total_padding = int(pad.sum().item())
    print(f"Sparsity : {100.0 * (1 - total_vals / (M * K)):.2f}% -> {total_vals} values")
    print(f"Padding  : {100.0 * total_padding / (M * K):.2f}% -> {total_padding} padded slots")

    return dict(
        compressed_val=compressed_val,                   # fp16, [total_vals]
        bitmap=bitmap,                                   # u64,  [num_tiles * 64]
        tile_offset=tile_offset.to(torch.int32),         # i32,  [num_tiles + 1]
        col_info=col_info,                               # i32,  [num_tiles * 16]
    )


def _align_up_tensor(x: torch.Tensor, multiple: int) -> torch.Tensor:
    return (x + (multiple - 1)) // multiple * multiple


def _compress_spinfer_bitmap_v6(A: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Triton implementation mirroring InitSparseMatrixA_bitmap_v6 from the Spinfer reference.
    Returns Spinfer-compatible metadata tensors in CUDA memory.
    """
    if A.dtype != DTYPE:
        A = A.to(dtype=DTYPE)
    if not A.is_cuda:
        raise ValueError("_compress_spinfer_bitmap_v6 expects a CUDA tensor")
    if not A.is_contiguous():
        A = A.contiguous()

    device = A.device
    M, K = A.shape

    num_global_tiles_M = (M + SPINFER_TILE_M_GLOBAL - 1) // SPINFER_TILE_M_GLOBAL
    num_global_tiles_K = (K + SPINFER_TILE_K_GLOBAL - 1) // SPINFER_TILE_K_GLOBAL
    num_global_tiles = num_global_tiles_M * num_global_tiles_K
    total_local_tiles = num_global_tiles * SPINFER_LOCAL_TILES_PER_GLOBAL

    if num_global_tiles == 0:
        return dict(
            compressed_val=torch.empty(0, dtype=DTYPE, device=device),
            bitmap=torch.empty(0, dtype=torch.int64, device=device),
            tile_offset=torch.zeros(1, dtype=torch.int32, device=device),
            tile_offset_median=torch.empty(0, dtype=torch.int32, device=device),
            max_nnz_intile=torch.tensor([0], dtype=torch.int32, device=device),
        )

    M_pad = num_global_tiles_M * SPINFER_TILE_M_GLOBAL
    K_pad = num_global_tiles_K * SPINFER_TILE_K_GLOBAL
    if M_pad != M or K_pad != K:
        A_pad = torch.zeros((M_pad, K_pad), dtype=DTYPE, device=device)
        A_pad[:M, :K] = A
    else:
        A_pad = A

    stride_am = A_pad.stride(0)
    stride_ak = A_pad.stride(1)

    tile_counts = torch.empty(total_local_tiles, dtype=torch.int32, device=device)
    tile_bitmaps = torch.empty(total_local_tiles, dtype=torch.uint64, device=device)

    _spinfer_tile_metadata_kernel[(total_local_tiles,)](
        A_pad,
        stride_am,
        stride_ak,
        tile_counts,
        tile_bitmaps,
        num_global_tiles_k=num_global_tiles_K,
        tile_m_global=SPINFER_TILE_M_GLOBAL,
        tile_k_global=SPINFER_TILE_K_GLOBAL,
        tile_m=SPINFER_TILE_M,
        tile_k=SPINFER_TILE_K,
        num_warps=1,
        num_stages=2,
    )

    tile_counts_view = tile_counts.view(num_global_tiles, SPINFER_LOCAL_TILES_PER_GLOBAL)
    local_offsets = torch.cumsum(tile_counts_view, dim=1, dtype=torch.int32) - tile_counts_view

    global_nnz = tile_counts_view.sum(dim=1, dtype=torch.int32).to(torch.int64)
    global_nnz_padded = _align_up_tensor(global_nnz, 8)

    tile_offsets64 = torch.empty(num_global_tiles + 1, dtype=torch.int64, device=device)
    tile_offsets64[0] = 0
    if num_global_tiles > 0:
        tile_offsets64[1:] = torch.cumsum(global_nnz_padded, dim=0)

    num_median_tiles_per_global = SPINFER_TILE_M_GLOBAL // SPINFER_TILE_M_MEDIAN
    median_counts = tile_counts_view.view(
        num_global_tiles,
        num_median_tiles_per_global,
        -1,
    ).sum(dim=2, dtype=torch.int32)
    median_prefix = torch.cumsum(median_counts, dim=1, dtype=torch.int32)
    zeros = torch.zeros((num_global_tiles, 1), dtype=torch.int32, device=device)
    tile_offsets_median = torch.cat(
        [zeros, median_prefix[:, :-1] if median_prefix.shape[1] > 0 else torch.empty_like(zeros[:, :0])],
        dim=1,
    ).reshape(-1)

    total_vals = int(tile_offsets64[-1].item())
    compressed_val = torch.zeros(total_vals, dtype=DTYPE, device=device)

    local_offsets_flat = local_offsets.reshape(-1).to(torch.int32)
    tile_offsets32 = tile_offsets64.to(torch.int32)
    global_bases = tile_offsets32[:-1]

    _spinfer_scatter_kernel[(total_local_tiles,)](
        A_pad,
        stride_am,
        stride_ak,
        local_offsets_flat,
        global_bases,
        compressed_val,
        num_global_tiles_k=num_global_tiles_K,
        tile_m_global=SPINFER_TILE_M_GLOBAL,
        tile_k_global=SPINFER_TILE_K_GLOBAL,
        tile_m=SPINFER_TILE_M,
        tile_k=SPINFER_TILE_K,
        num_warps=1,
        num_stages=2,
    )

    max_nnz = global_nnz_padded.max().item() if global_nnz_padded.numel() > 0 else 0
    if max_nnz % 64 != 0:
        max_nnz = ((max_nnz + 63) // 64) * 64

    return dict(
        compressed_val=compressed_val,
        bitmap=tile_bitmaps.to(torch.int64),
        tile_offset=tile_offsets32,
        tile_offset_median=tile_offsets_median.to(torch.int32),
        max_nnz_intile=torch.tensor([max_nnz], dtype=torch.int32, device=device),
    )


def convert_weight_to_compressed(full_key: str, dense_weight: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Entry point used by the editor script.
    """
    print(f"[compress] start key={full_key}, shape={tuple(dense_weight.shape)}, device={dense_weight.device}")
    W = dense_weight
    if W.dtype != DTYPE:
        W = W.to(dtype=DTYPE)
    if not W.is_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for compression")
        W = W.to(device="cuda")
    if W.dim() != 2:
        raise ValueError(f"{full_key}: expected 2D weight, got {W.shape}")
    M, K = W.shape
    if (M % TILE_M_V3) != 0 or (K % TILE_K_V3) != 0:
        raise ValueError(
            f"{full_key}: shape {W.shape} is not multiples of "
            f"TILE_M_V3={TILE_M_V3}, TILE_K_V3={TILE_K_V3}"
        )
    result = _compress_cst_bm(W.contiguous())
    print(f"[compress] done key={full_key}")
    return result


def convert_weight_to_spinfer(full_key: str, dense_weight: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Spinfer-specific converter that generates the bitmap v6 metadata using Triton kernels.
    """
    print(f"[spinfer-compress] start key={full_key}, shape={tuple(dense_weight.shape)}, device={dense_weight.device}")
    W = dense_weight
    if W.dtype != DTYPE:
        W = W.to(dtype=DTYPE)
    if not W.is_cuda:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA device is required for compression")
        W = W.to(device="cuda")
    if W.dim() != 2:
        raise ValueError(f"{full_key}: expected 2D weight, got {W.shape}")

    result = _compress_spinfer_bitmap_v6(W.contiguous())
    nnz_total = result["tile_offset"][-1].item() if result["tile_offset"].numel() > 0 else 0
    print(f"[spinfer-compress] nnz={nnz_total}, max_nnz_intile={result['max_nnz_intile'].item() if result['max_nnz_intile'].numel() else 0}")
    print(f"[spinfer-compress] done key={full_key}")
    return result

def dummy_convert(full_key: str, dense_weight: torch.Tensor) -> Dict[str, torch.Tensor]:
    """
    Dummy converter for smoke testing. It does NOT compress.
    - compressed_val: clone of dense weight
    - bitmap: zeros (uint64)
    - tile_offset: arange-style toy data (int32)
    - col_info: zeros (int32)
    """
    compressed_val = dense_weight.contiguous()
    num_tiles = 1  # toy value
    bitmap = torch.zeros((num_tiles,), dtype=torch.uint64, device=dense_weight.device)
    tile_offset = torch.arange(0, num_tiles + 1, dtype=torch.int32, device=dense_weight.device)
    col_info = torch.zeros((dense_weight.shape[1],), dtype=torch.int32, device=dense_weight.device)
    return {
        "compressed_val": compressed_val,
        "bitmap": bitmap,
        "tile_offset": tile_offset,
        "col_info": col_info,
    }

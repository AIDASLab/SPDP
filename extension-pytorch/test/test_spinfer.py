import os
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import pandas as pd
import torch
import triton
import triton.language as tl

import spmm_package

# ======================
# Configuration
# ======================
DEVICE = "cuda"
DTYPE = torch.float16
SEED = 42

# Matrix setup
M, K, N = 8192, 8192, 8
ZERO_PROB = 0.5
SplitK = 1

# Spinfer tiling
TILE_M_SMALL = 8
TILE_K_SMALL = 8
TILE_M_MEDIAN = 16
TILE_K_MEDIAN = 64
TILE_M_GLOBAL = 64
TILE_K_GLOBAL = 64
SMALL_TILES_PER_GLOBAL = (TILE_M_GLOBAL // TILE_M_SMALL) * (TILE_K_GLOBAL // TILE_K_SMALL)
WARPS_PER_TILE = TILE_M_GLOBAL // TILE_M_MEDIAN  # 4

# Output directory (mirrors test_spdp but namespaced)
OUTDIR = "./spinfer_results"
os.makedirs(OUTDIR, exist_ok=True)


@triton.jit
def _spinfer_bitmap_metadata_kernel(
    A_ptr,
    stride_am,
    stride_ak,
    bitmap_ptr,
    counts_ptr,
    warp_prefix_ptr,
    global_counts_ptr,
    num_tiles_col: tl.constexpr,
    TILE_M_GLOBAL: tl.constexpr,
    TILE_K_GLOBAL: tl.constexpr,
    TILE_M_SMALL: tl.constexpr,
    TILE_K_SMALL: tl.constexpr,
    SMALL_TILES_PER_GLOBAL: tl.constexpr,
    WARPS_PER_TILE: tl.constexpr,
):
    """Compute bitmap words and nnz statistics per 8x8 tile inside each 64x64 global tile."""
    pid = tl.program_id(0)
    tile_row = pid // num_tiles_col
    tile_col = pid % num_tiles_col
    base_row = tile_row * TILE_M_GLOBAL
    base_col = tile_col * TILE_K_GLOBAL

    total = tl.zeros((), dtype=tl.int32)

    for t in tl.static_range(0, SMALL_TILES_PER_GLOBAL):
        pair_idx = t // 16
        within = t % 16
        row_small = pair_idx * 2 + (within & 1)
        col_small = within // 2
        row_start = base_row + row_small * TILE_M_SMALL
        col_start = base_col + col_small * TILE_K_SMALL

        word = tl.zeros((), dtype=tl.int64)
        nnz = tl.zeros((), dtype=tl.int32)

        offset_bit = 0
        for r in tl.static_range(0, TILE_M_SMALL):
            row = row_start + r
            row_ptr = row * stride_am
            for c in tl.static_range(0, TILE_K_SMALL):
                col = col_start + c
                ptr = A_ptr + row_ptr + col * stride_ak
                val = tl.load(ptr)
                nz = val != 0
                nnz += nz.to(tl.int32)
                bit = tl.full((), 1, dtype=tl.int64) << offset_bit
                word = word | (nz.to(tl.int64) * bit)
                offset_bit += 1

        elem_index = pid * SMALL_TILES_PER_GLOBAL + t
        tl.store(bitmap_ptr + elem_index, word)
        tl.store(counts_ptr + elem_index, nnz)
        total += nnz

        if (within == 15) and (pair_idx < WARPS_PER_TILE):
            tl.store(warp_prefix_ptr + pid * WARPS_PER_TILE + pair_idx, total)

    tl.store(global_counts_ptr + pid, total)


@triton.jit
def _spinfer_scatter_kernel(
    A_ptr,
    stride_am,
    stride_ak,
    tile_bases_ptr,
    small_offsets_ptr,
    out_ptr,
    num_tiles_col: tl.constexpr,
    TILE_M_GLOBAL: tl.constexpr,
    TILE_K_GLOBAL: tl.constexpr,
    TILE_M_SMALL: tl.constexpr,
    TILE_K_SMALL: tl.constexpr,
    SMALL_TILES_PER_GLOBAL: tl.constexpr,
):
    """Scatter non-zero values from 8x8 tiles into the packed output buffer."""
    pid = tl.program_id(0)
    tile_idx = pid // SMALL_TILES_PER_GLOBAL
    small_idx = pid % SMALL_TILES_PER_GLOBAL

    tile_row = tile_idx // num_tiles_col
    tile_col = tile_idx % num_tiles_col
    base_row = tile_row * TILE_M_GLOBAL
    base_col = tile_col * TILE_K_GLOBAL

    pair_idx = small_idx // 16
    within = small_idx % 16
    row_small = pair_idx * 2 + (within & 1)
    col_small = within // 2
    row_start = base_row + row_small * TILE_M_SMALL
    col_start = base_col + col_small * TILE_K_SMALL

    tile_base = tl.load(tile_bases_ptr + tile_idx)
    offset_base = tl.load(small_offsets_ptr + pid)
    dst_base = tile_base + offset_base

    cursor = tl.zeros((), dtype=tl.int32)
    for r in tl.static_range(0, TILE_M_SMALL):
        row = row_start + r
        row_ptr = row * stride_am
        for c in tl.static_range(0, TILE_K_SMALL):
            col = col_start + c
            ptr = A_ptr + row_ptr + col * stride_ak
            val = tl.load(ptr)
            nz = val != 0
            tl.store(out_ptr + dst_base + cursor, val, mask=nz)
            cursor += nz.to(tl.int32)


def compress_spinfer_bitmap_v6(A: torch.Tensor) -> Dict[str, torch.Tensor]:
    """GPU compressor mirroring InitSparseMatrixA_bitmap_v6."""
    if A.dtype != torch.float16 or A.dim() != 2:
        raise ValueError("A must be a 2D tensor with dtype=float16")
    if not A.is_cuda:
        raise ValueError("A must be on CUDA device")

    M_cur, K_cur = A.shape
    if (M_cur % TILE_M_GLOBAL) != 0 or (K_cur % TILE_K_GLOBAL) != 0:
        raise ValueError("Matrix dimensions must be multiples of 64 for Spinfer compression")

    A_contig = A.contiguous()
    tiles_row = M_cur // TILE_M_GLOBAL
    tiles_col = K_cur // TILE_K_GLOBAL
    num_tiles = tiles_row * tiles_col

    if num_tiles == 0:
        zero32 = torch.zeros(1, dtype=torch.int32, device=A.device)
        return dict(
            Compressed_Val=torch.empty(0, dtype=DTYPE, device=A.device),
            TileOffsets=torch.zeros(1, dtype=torch.int32, device=A.device),
            TileOffsetsMedian=torch.empty(0, dtype=torch.int32, device=A.device),
            bitmap=torch.empty(0, dtype=torch.int64, device=A.device),
            max_nnz_intile=zero32,
        )

    bitmap = torch.empty(num_tiles * SMALL_TILES_PER_GLOBAL, dtype=torch.int64, device=A.device)
    counts_small = torch.empty(num_tiles * SMALL_TILES_PER_GLOBAL, dtype=torch.int32, device=A.device)
    warp_prefix = torch.empty(num_tiles * WARPS_PER_TILE, dtype=torch.int32, device=A.device)
    global_counts = torch.empty(num_tiles, dtype=torch.int32, device=A.device)

    _spinfer_bitmap_metadata_kernel[(num_tiles,)](
        A_contig,
        A_contig.stride(0),
        A_contig.stride(1),
        bitmap,
        counts_small,
        warp_prefix,
        global_counts,
        num_tiles_col=tiles_col,
        TILE_M_GLOBAL=TILE_M_GLOBAL,
        TILE_K_GLOBAL=TILE_K_GLOBAL,
        TILE_M_SMALL=TILE_M_SMALL,
        TILE_K_SMALL=TILE_K_SMALL,
        SMALL_TILES_PER_GLOBAL=SMALL_TILES_PER_GLOBAL,
        WARPS_PER_TILE=WARPS_PER_TILE,
        num_warps=4,
        num_stages=2,
    )

    counts_small_matrix = counts_small.view(num_tiles, SMALL_TILES_PER_GLOBAL)
    prefix_small = torch.cumsum(counts_small_matrix, dim=1, dtype=torch.int32)
    exclusive_small = prefix_small - counts_small_matrix

    global_counts_int = global_counts.to(torch.int32)
    padding = (8 - (global_counts_int % 8)) % 8
    padded_counts = global_counts_int + padding

    tile_offsets = torch.zeros(num_tiles + 1, dtype=torch.int32, device=A.device)
    tile_offsets[1:] = torch.cumsum(padded_counts, dim=0, dtype=torch.int32)
    tile_bases = tile_offsets[:-1]

    abs_offsets = exclusive_small.to(torch.int64) + tile_bases.to(torch.int64).unsqueeze(1)
    small_offsets = abs_offsets.to(torch.int32).contiguous().view(-1)

    warp_prefix_matrix = warp_prefix.view(num_tiles, WARPS_PER_TILE)
    tile_offsets_median = torch.zeros(num_tiles, WARPS_PER_TILE, dtype=torch.int32, device=A.device)
    if WARPS_PER_TILE > 1:
        tile_offsets_median[:, 1:] = warp_prefix_matrix[:, : WARPS_PER_TILE - 1]
    tile_offsets_median_flat = tile_offsets_median.contiguous().view(-1)

    total_values = int(tile_offsets[-1].item())
    compressed_val = torch.zeros(total_values, dtype=DTYPE, device=A.device)

    _spinfer_scatter_kernel[(num_tiles * SMALL_TILES_PER_GLOBAL,)](
        A_contig,
        A_contig.stride(0),
        A_contig.stride(1),
        tile_bases,
        small_offsets,
        compressed_val,
        num_tiles_col=tiles_col,
        TILE_M_GLOBAL=TILE_M_GLOBAL,
        TILE_K_GLOBAL=TILE_K_GLOBAL,
        TILE_M_SMALL=TILE_M_SMALL,
        TILE_K_SMALL=TILE_K_SMALL,
        SMALL_TILES_PER_GLOBAL=SMALL_TILES_PER_GLOBAL,
        num_warps=2,
        num_stages=2,
    )

    max_nnz = padded_counts.max()
    max_nnz_rounded = ((max_nnz + torch.tensor(63, dtype=torch.int32, device=A.device)) // 64) * 64
    max_nnz_tensor = max_nnz_rounded.unsqueeze(0).contiguous()

    return dict(
        Compressed_Val=compressed_val,
        TileOffsets=tile_offsets,
        TileOffsetsMedian=tile_offsets_median_flat,
        bitmap=bitmap,
        max_nnz_intile=max_nnz_tensor,
    )


def compress_spinfer_bitmap_v6_ref(A_cpu: torch.Tensor) -> Dict[str, torch.Tensor]:
    """Reference CPU implementation mirroring InitSparseMatrixA_bitmap_v6 for validation."""
    if A_cpu.device.type != "cpu" or A_cpu.dtype != torch.float16:
        raise ValueError("Reference compressor expects a CPU fp16 tensor")

    M_cur, K_cur = A_cpu.shape
    tiles_row = M_cur // TILE_M_GLOBAL
    tiles_col = K_cur // TILE_K_GLOBAL
    num_tiles = tiles_row * tiles_col

    compressed_vals: List[float] = []
    bitmap_vals: List[int] = []
    tile_offsets_median: List[int] = []
    global_counts = [0] * (num_tiles + 1)
    max_nnz = 0

    for gt_m in range(tiles_row):
        for gt_k in range(tiles_col):
            global_row_start = gt_m * TILE_M_GLOBAL
            global_col_start = gt_k * TILE_K_GLOBAL

            global_val_count = 0
            median_val_count = 0
            tile_offsets_median.append(0)

            for mt_m in range(TILE_M_GLOBAL // TILE_M_MEDIAN):
                for mt_k in range(TILE_K_GLOBAL // TILE_K_MEDIAN):
                    for local_m_group in range(0, TILE_M_MEDIAN // TILE_M_SMALL, 2):
                        for local_k_group in range(0, TILE_K_MEDIAN // TILE_K_SMALL, 2):
                            for j in range(2):
                                for i in range(2):
                                    local_tile_k = local_k_group + j
                                    local_tile_m = local_m_group + i

                                    row_start = global_row_start + mt_m * TILE_M_MEDIAN + local_tile_m * TILE_M_SMALL
                                    col_start = global_col_start + mt_k * TILE_K_MEDIAN + local_tile_k * TILE_K_SMALL

                                    word = 0
                                    for r in range(TILE_M_SMALL):
                                        for c in range(TILE_K_SMALL):
                                            row = row_start + r
                                            col = col_start + c
                                            val = A_cpu[row, col]
                                            if val != 0:
                                                word |= 1 << (r * TILE_K_SMALL + c)
                                                compressed_vals.append(float(val))
                                                median_val_count += 1
                                                global_val_count += 1

                                    bitmap_vals.append(word)

                    if (mt_m < TILE_M_GLOBAL // TILE_M_MEDIAN - 1) or (
                        mt_k < TILE_K_GLOBAL // TILE_K_MEDIAN - 1
                    ):
                        tile_offsets_median.append(median_val_count)

            pad = (8 - (global_val_count % 8)) % 8
            compressed_vals.extend([0.0] * pad)
            global_val_count += pad
            max_nnz = max(max_nnz, global_val_count)

            tile_idx = gt_m * tiles_col + gt_k + 1
            global_counts[tile_idx] = global_val_count

    for i in range(1, num_tiles + 1):
        global_counts[i] += global_counts[i - 1]

    if max_nnz % 64 != 0:
        max_nnz = ((max_nnz + 63) // 64) * 64

    return dict(
        Compressed_Val=torch.tensor(compressed_vals, dtype=torch.float16),
        TileOffsets=torch.tensor(global_counts, dtype=torch.int32),
        TileOffsetsMedian=torch.tensor(tile_offsets_median, dtype=torch.int32),
        bitmap=torch.tensor(bitmap_vals, dtype=torch.int64),
        max_nnz_intile=torch.tensor([max_nnz], dtype=torch.int32),
    )


def make_dense_inputs(
    M_size: int, K_size: int, N_size: int, zero_prob: float, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(SEED)
    A = torch.randn((M_size, K_size), dtype=DTYPE, device=device)
    if zero_prob > 0:
        keep = torch.rand((M_size, K_size), device=device, dtype=torch.float32) > zero_prob
        A = A * keep.to(dtype=DTYPE)
    B = torch.randn((N_size, K_size), dtype=DTYPE, device=device)
    return A, B


def validate_compression(A: torch.Tensor, gpu_meta: Dict[str, torch.Tensor]) -> None:
    enable = os.environ.get("SPINFER_VALIDATE_REF", "0") == "1"
    if not enable:
        return
    A_cpu = A.detach().cpu()
    ref = compress_spinfer_bitmap_v6_ref(A_cpu)
    for key in ("Compressed_Val", "TileOffsets", "TileOffsetsMedian", "bitmap", "max_nnz_intile"):
        lhs = gpu_meta[key].detach().cpu()
        rhs = ref[key]
        if not torch.equal(lhs, rhs):
            raise AssertionError(f"Mismatch in {key}: GPU vs reference differ")


def plot_errors(D_dense: torch.Tensor, D_spmm: torch.Tensor, outdir: str, prefix: str, bins: int = 200) -> None:
    """Identical reporting flow to test_spdp, with Spinfer-specific filenames."""
    err = (D_dense - D_spmm).to(torch.float32)
    abs_err = err.abs()
    rel_err = abs_err / (D_dense.abs().clamp_min(1e-6).to(torch.float32))

    abs_err_np = abs_err.detach().cpu().numpy()
    rel_err_np = rel_err.detach().cpu().numpy()

    summary_path = os.path.join(outdir, f"{prefix}_spmm_error_summary.txt")
    with open(summary_path, "w") as f:
        f.write(f"Max |D_dense-D_spmm|: {abs_err.max().item():.6e}\n")
        f.write(f"Mean |D_dense-D_spmm|: {abs_err.mean().item():.6e}\n")
        f.write(f"Median |D_dense-D_spmm|: {abs_err.median().item():.6e}\n")
        f.write(f"Max rel err: {rel_err.max().item():.6e}\n")
        f.write(f"Mean rel err: {rel_err.mean().item():.6e}\n")
        f.write(f"Median rel err: {rel_err.median().item():.6e}\n")

    fig, ax = plt.subplots(figsize=(7, 5), dpi=150)
    im = ax.imshow(abs_err_np, aspect="auto")
    ax.set_title("|D_dense - D_spmm| (absolute error)")
    ax.set_xlabel("M (columns)")
    ax.set_ylabel("N (rows)")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("abs error")
    heatmap_path = os.path.join(outdir, f"{prefix}_abs_error_heatmap.png")
    plt.tight_layout()
    plt.savefig(heatmap_path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.hist(abs_err_np.ravel(), bins=bins, log=True)
    ax.set_title("Histogram of |D_dense - D_spmm|")
    ax.set_xlabel("absolute error")
    ax.set_ylabel("count (log)")
    hist_abs_path = os.path.join(outdir, f"{prefix}_abs_error_hist.png")
    plt.tight_layout()
    plt.savefig(hist_abs_path)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    ax.hist(rel_err_np.ravel(), bins=bins, log=True)
    ax.set_title("Histogram of relative error = |Δ| / |D_dense|")
    ax.set_xlabel("relative error")
    ax.set_ylabel("count (log)")
    hist_rel_path = os.path.join(outdir, f"{prefix}_relative_error_hist.png")
    plt.tight_layout()
    plt.savefig(hist_rel_path)
    plt.close(fig)

    print(
        "[Info] Saved:\n"
        f" - {summary_path}\n"
        f" - {heatmap_path}\n"
        f" - {hist_abs_path}\n"
        f" - {hist_rel_path}"
    )


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA device is required to run Spinfer test")

    device = torch.device(DEVICE)

    print("[Info] Dense matmul init...")
    A, B = make_dense_inputs(M, K, N, ZERO_PROB, device)

    print("[Info] Compressing A (Spinfer bitmap v6)...")
    meta = compress_spinfer_bitmap_v6(A)
    validate_compression(A, meta)

    print("[Info] Dense baseline (D = B @ A^T) ...")
    D_dense = (B @ A.transpose(0, 1)).to(torch.float16)

    print("[Info] SpMM matmul (spinfer) ...")
    D_spinfer = spmm_package.ops.spinfer(
        A,
        meta["Compressed_Val"],
        meta["TileOffsets"],
        meta["TileOffsetsMedian"],
        meta["bitmap"],
        meta["max_nnz_intile"],
        B,
        M,
        N,
        K,
        SplitK,
    ).to(torch.float16)

    torch.cuda.synchronize()

    pd.DataFrame(D_dense.detach().cpu().numpy()).to_csv(
        os.path.join(OUTDIR, "D_dense_spinfer.csv"), index=False, header=False
    )
    pd.DataFrame(D_spinfer.detach().cpu().numpy()).to_csv(
        os.path.join(OUTDIR, "D_spinfer.csv"), index=False, header=False
    )

    print("[Info] Check error (D_dense vs D_spinfer) ...")
    max_abs_err = (D_dense - D_spinfer).abs().max().item()
    print(f"[Info] Max absolute error: {max_abs_err:.6f}")

    plot_errors(D_dense, D_spinfer, OUTDIR, prefix="spinfer")


if __name__ == "__main__":
    main()

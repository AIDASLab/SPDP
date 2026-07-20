/*
 * SPDP - Unified Static-Dynamic Pruning for Efficient LLM Inference
 * Copyright (c) 2026 Jinhyeok Kim, Yejoon Lee, Jaeyoung Do
 * (Seoul National University). All rights reserved.
 *
 * Portions of this file are derived from FastGEMV
 *   https://github.com/wangsiping97/FastGEMV  (MIT License)
 * Copyright (c) the FastGEMV authors.
 *
 * SPDP extends the original half-precision GEMV kernels with the Tiled-CBC
 * sparse format, bitmap-based dynamic pruning (HAD-SMBD), and Split-K
 * reduction. Tensor-Core data-movement primitives used by the SpMM (prefill)
 * path additionally derive from SpInfer (Apache-2.0), which itself derives
 * from Flash-LLM (Apache-2.0).
 *
 * See the top-level NOTICE file for the complete attribution list.
 */

#ifndef SPDP_KERNEL_CUH_
#define SPDP_KERNEL_CUH_

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <stdint.h>

#include "spdp_v3_config.cuh"
#include "utility.cuh"

__global__ void SplitK_Reduction_v3_half2(half* C,
                                           const half* Reduction_Workspace,
                                           const int TotalElements,
                                           const int SplitK) {
    const int idx_half2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_half2 = TotalElements >> 1;

    if (idx_half2 < total_half2) {
        const half2* workspace_half2 = reinterpret_cast<const half2*>(Reduction_Workspace);
        const int half2_stride = total_half2;
        float2 acc = make_float2(0.0f, 0.0f);
#pragma unroll 1
        for (int split = 0; split < SplitK; ++split) {
            const half2 v = workspace_half2[idx_half2 + split * half2_stride];
            const float2 fv = __half22float2(v);
            acc.x += fv.x;
            acc.y += fv.y;
        }
        reinterpret_cast<half2*>(C)[idx_half2] = __float22half2_rn(acc);
    }

    if ((TotalElements & 1) && idx_half2 == 0) {
        const int tail_idx = TotalElements - 1;
        float acc_tail = 0.0f;
#pragma unroll 1
        for (int split = 0; split < SplitK; ++split) {
            acc_tail += __half2float(Reduction_Workspace[split * TotalElements + tail_idx]);
        }
        C[tail_idx] = __float2half_rn(acc_tail);
    }
}



// Builds per-(K/16) online bitmap for N==1 path.
// bit j in bitmap_B[tile] indicates whether |B[tile*16 + j]| >= threshold.
__global__ void build_bitmap_B_v5(const half* B,
                                  uint16_t* bitmap_B,
                                  const int K_GLOBAL,
                                  const half threshold) {
    const int tile_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int num_tiles = K_GLOBAL / TILE_K_V3;
    if (tile_idx >= num_tiles) {
        return;
    }

    const int base = tile_idx * TILE_K_V3;
    uint16_t mask = 0u;
#pragma unroll
    for (int j = 0; j < TILE_K_V3; ++j) {
        const bool pred = half_abs(B[base + j]) >= threshold;
        mask |= static_cast<uint16_t>(pred ? (1u << j) : 0u);
    }
    bitmap_B[tile_idx] = mask;
}

__device__ __forceinline__ void ComputeSplitKPartitionV3(const int num_k_block,
                                                          const unsigned int split_k_u,
                                                          const unsigned int batch_id_u,
                                                          int* batch_start_kblock,
                                                          int* num_iter) {
    const int split_k = static_cast<int>(split_k_u);
    const int batch_id = static_cast<int>(batch_id_u);
    const int base = num_k_block / split_k;
    const int rem = num_k_block % split_k;
    *num_iter = base + ((batch_id < rem) ? 1 : 0);
    *batch_start_kblock = batch_id * base + ((batch_id < rem) ? batch_id : rem);
}

// Using SplitK, (M, K_GLOBAL / SplitK) GEMV for v3 tile shape (256x16).
// Pipeline structure intentionally mirrors col_hgemv_v2:
// prologue -> overlapped prefetch/compute loop -> epilogue reduction.
__global__ void col_hgemv_v3(const half* Compressed_A,
                             const int* TileOffsets,
                             const uint32_t* ColInfo,
                             const half threshold,
                             const uint64_t* bitmap,
                             const half* B,
                             half* res,  // same as Reduction_Workspace
                             const unsigned int M_GLOBAL,
                             const unsigned int K_GLOBAL,
                             const unsigned int SplitK
) {
    float sum[TILE_M_V3 / BM_SIZE * 2];
    half2 a[TILE_K_V3 * TILE_M_V3 / (BLOCK_DIM * 2)];
    const unsigned int BatchID = blockIdx.x;

    const int NumKBlock = K_GLOBAL / TILE_K_V3;
    int BatchStartKBlock = 0;
    int NumIter = 0;
    ComputeSplitKPartitionV3(NumKBlock, SplitK, BatchID, &BatchStartKBlock, &NumIter);

    const int BlockOffset = K_GLOBAL / TILE_K_V3 * blockIdx.y + BatchStartKBlock;

    const uint64_t* BitmapTileGlobalPTR = bitmap + BlockOffset * (TILE_M_V3 * TILE_K_V3 / BM_SIZE);
    const int* TileOffsets_ThisBlock = TileOffsets + BlockOffset;
    const half* BTileGlobalPTR = B + BatchStartKBlock * TILE_K_V3;

    const int ColOffset = BlockOffset * TILE_K_V3;
    const uint32_t* ColInfo_ThisCol = ColInfo + ColOffset;

    __shared__ __align__(128) half smem[TILE_K_V3 * TILE_M_V3];
    __shared__ __align__(128) uint64_t smem_Bitmap[TILE_K_V3 * TILE_M_V3 / BM_SIZE];
    __shared__ __align__(128) half smem_B[TILE_K_V3 * 2];
    __shared__ __align__(128) uint32_t smem_ColInfo_ThisCol[TILE_K_V3 * 2];

    int WarpBlocks = TILE_M_V3 * TILE_K_V3 / (blockDim.x / 32);
    uint64_t* smem_BitmapWarp = smem_Bitmap + (threadIdx.x / WARP_SIZE) * (WarpBlocks / BM_SIZE);

    int NNZ_ThisTile = TileOffsets_ThisBlock[1] - TileOffsets_ThisBlock[0];

    bool GlobalCopy_COL = threadIdx.x < WARP_SIZE;

    half* smem_write_B_PTR = smem_B + TILE_K_V3;
    half* smem_read_B_PTR = smem_B;
    uint32_t* smem_write_ColInfo_PTR = smem_ColInfo_ThisCol + TILE_K_V3;
    uint32_t* smem_read_ColInfo_PTR = smem_ColInfo_ThisCol;

    bool GlobalCopy_BM = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
    bool GlobalCopy_X = threadIdx.x < TILE_K_V3 * 2 / X_ASYNC_SIZE;

    CopyTileFromGlobalToShared_X_Vec_v3(smem_read_B_PTR, BTileGlobalPTR, GlobalCopy_X);
    CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(smem_read_ColInfo_PTR, ColInfo_ThisCol, GlobalCopy_COL);
    cp_async_group_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM);
    CopyTileFromGlobalToShared_Sparse_wDP_v3_256x16(smem,
                                                     Compressed_A + TileOffsets_ThisBlock[0],
                                                     NNZ_ThisTile,
                                                     smem_read_B_PTR,
                                                     threshold,
                                                     smem_read_ColInfo_PTR);
    cp_async_group_commit();

#pragma unroll
    for (int i = 0; i < TILE_M_V3 / 64 * 2; i++) {
        sum[i] = 0.0f;
    }

    ColInfo_ThisCol = ColInfo_ThisCol + TILE_K_V3;
    BTileGlobalPTR = BTileGlobalPTR + TILE_K_V3;

    GlobalCopy_COL = threadIdx.x < WARP_SIZE;
    CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(smem_write_ColInfo_PTR, ColInfo_ThisCol, GlobalCopy_COL);
    cp_async_group_commit();

    CopyTileFromGlobalToShared_X_Vec_v3(smem_write_B_PTR, BTileGlobalPTR, GlobalCopy_X);
    cp_async_group_commit();

    cp_async_wait_group<2>();
    __syncthreads();

    SpMV_LoadFragAwithBitmapFromShem_v3_256x16(
        a, smem, smem_BitmapWarp, smem_read_B_PTR, threshold, smem_read_ColInfo_PTR);
    cp_async_wait_group<0>();
    __syncthreads();

    int StartIndex_SparseTiles;

    int StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[1];
    int NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[2] - TileOffsets_ThisBlock[1];

#pragma unroll(1)
    for (unsigned int iter = 1; iter < (NumIter + 1); iter++) {
        half* smem_write_B_PTR = smem_B + TILE_K_V3 * ((iter + 1) % 2);
        uint32_t* smem_write_ColInfo_PTR = smem_ColInfo_ThisCol + TILE_K_V3 * ((iter + 1) % 2);
        uint32_t* smem_read_ColInfo_PTR = smem_ColInfo_ThisCol + TILE_K_V3 * (iter % 2);
        half* smem_active_B_PTR = smem_B + TILE_K_V3 * (iter % 2);
        bool GlobalCopy_X_Iter = false;

        if (iter < NumIter) {
            StartIndex_SparseTiles = StartIndex_SparseTiles_Prefetch;
            NNZ_ThisTile = NNZ_ThisTile_Prefetch;
            if (iter < NumIter - 1) {
                StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[iter + 1];
                NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[iter + 2] - TileOffsets_ThisBlock[iter + 1];
            }

            BTileGlobalPTR = BTileGlobalPTR + TILE_K_V3;
            BitmapTileGlobalPTR = BitmapTileGlobalPTR + TILE_K_V3 * TILE_M_V3 / BM_SIZE;
            ColInfo_ThisCol = ColInfo_ThisCol + TILE_K_V3;

            bool GlobalCopy_BM = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
            GlobalCopy_X_Iter = (threadIdx.x < TILE_K_V3 * 2 / X_ASYNC_SIZE) && (iter < NumIter - 1);
            CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM);
            CopyTileFromGlobalToShared_Sparse_wDP_v3_256x16(smem,
                                                             Compressed_A + StartIndex_SparseTiles,
                                                             NNZ_ThisTile,
                                                             smem_active_B_PTR,
                                                             threshold,
                                                             smem_read_ColInfo_PTR);
            cp_async_group_commit();
            bool GlobalCopy_COL = (threadIdx.x < WARP_SIZE) && (iter < NumIter - 1);
            CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(smem_write_ColInfo_PTR, ColInfo_ThisCol, GlobalCopy_COL);
            cp_async_group_commit();

        }

        GEMVComputationsBitmap_v3_256x16(sum, a, smem_write_B_PTR);
        if (iter < NumIter) {
            cp_async_wait_group<1>();
            __syncthreads();
            CopyTileFromGlobalToShared_X_Vec_v3(smem_write_B_PTR, BTileGlobalPTR, GlobalCopy_X_Iter);
            cp_async_group_commit();
            SpMV_LoadFragAwithBitmapFromShem_v3_256x16(
                a, smem, smem_BitmapWarp, smem_active_B_PTR, threshold, smem_read_ColInfo_PTR);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }
    constexpr int chunks_per_col = (TILE_M_V3 - 1) / 64 + 1;
    constexpr int lanes_per_warp = WARP_SIZE;
    constexpr int reduce_stride = NUM_WARPS * lanes_per_warp;
    constexpr int required_floats = chunks_per_col * 2 * reduce_stride;
    constexpr int available_floats = (TILE_M_V3 * TILE_K_V3) / 2;
    static_assert(required_floats <= available_floats, "v3 reduction scratch exceeds smem capacity");
    // Reuse sparse shared tile as epilogue reduction scratch (v2 style).
    float* sreduce = reinterpret_cast<float*>(smem);
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

#pragma unroll
    for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
        int base = chunk * 2;
        int offset = chunk * 2 * reduce_stride + warp_id * lanes_per_warp + lane_id;
        sreduce[offset] = sum[base];
        sreduce[offset + reduce_stride] = sum[base + 1];
    }

    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        half* BlockGlobalPTR = res + BatchID * M_GLOBAL;
        const int rows_per_chunk = TILE_M_V3 / chunks_per_col;
#pragma unroll
        for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
            int base = chunk * 2;
            float acc0 = sum[base];
            float acc1 = sum[base + 1];
#pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                int idx = chunk * 2 * reduce_stride + w * lanes_per_warp + lane_id;
                acc0 += sreduce[idx];
                acc1 += sreduce[idx + reduce_stride];
            }
            int row_base = blockIdx.y * TILE_M_V3 + chunk * rows_per_chunk;
            int row = row_base + (threadIdx.x * 2) % rows_per_chunk;
            half2 sum_vec = __halves2half2(__float2half(acc0), __float2half(acc1));
            *reinterpret_cast<half2*>(BlockGlobalPTR + row) = sum_vec;
        }
    }
}

// SPDP_V3_NODP_FLAT_EXPERIMENT:
// N==1 v3 kernel variant that keeps the same pipeline but disables DP.

// SPDP_v3_flat:
// N==1 v3 kernel variant with flat contiguous copy and DP enabled.
// Copy-stage col_id is precomputed during SMBD stage and kept in registers.

// SPDP_v4:
// N==1 v4 kernel variant with v3-like pipeline and flat contiguous sparse copy.
// Metadata is split into ColOffsetPacked(32B/tile, smem staged) +
// ColIDPacked(256B/tile, thread-major register-direct load).

// SPDP_v5:
// N==1 v5 kernel variant with online bitmap_B (K/8 bytes).
// Threshold comparison is replaced by bitmap_B predicates in sparse copy + SMBD.
__global__ void col_hgemv_v5(const half* Compressed_A,
                             const int* TileOffsets,
                             const uint32_t* ColOffsetPacked,
                             const uint32_t* ColIDPacked,
                             const uint64_t* bitmap,
                             const uint16_t* bitmap_B,
                             const half* B,
                             half* res,
                             const unsigned int M_GLOBAL,
                             const unsigned int K_GLOBAL,
                             const unsigned int SplitK
                             )
{
    float sum[TILE_M_V3 / BM_SIZE * 2];
    half2 a[TILE_K_V3 * TILE_M_V3 / (BLOCK_DIM * 2)];
    const unsigned int BatchID = blockIdx.x;

    const int NumKBlock = K_GLOBAL / TILE_K_V3;
    int BatchStartKBlock = 0;
    int NumIter = 0;
    ComputeSplitKPartitionV3(NumKBlock, SplitK, BatchID, &BatchStartKBlock, &NumIter);

    const int BlockOffset = K_GLOBAL / TILE_K_V3 * blockIdx.y + BatchStartKBlock;
    const uint64_t* BitmapTileGlobalPTR = bitmap + BlockOffset * (TILE_M_V3 * TILE_K_V3 / BM_SIZE);
    const int* TileOffsets_ThisBlock = TileOffsets + BlockOffset;
    const half* BTileGlobalPTR = B + BatchStartKBlock * TILE_K_V3;
    const uint16_t* BitmapBGlobalPTR = bitmap_B + BatchStartKBlock;
    const int ColOffsetMeta = BlockOffset * V4_COL_OFFSET_WORDS;
    const int ColIDMeta = BlockOffset * V4_COLID_WORDS_PER_TILE;
    const uint32_t* ColOffsetPacked_ThisTile = ColOffsetPacked + ColOffsetMeta;
    const uint32_t* ColIDPacked_ThisTile = ColIDPacked + ColIDMeta;

    __shared__ __align__(128) half smem[TILE_K_V3 * TILE_M_V3];
    __shared__ __align__(128) uint64_t smem_Bitmap[TILE_K_V3 * TILE_M_V3 / BM_SIZE];
    __shared__ __align__(128) half smem_B[TILE_K_V3 * 2];
    __shared__ __align__(128) uint32_t smem_ColOffset_V4[V4_COL_OFFSET_WORDS * 2];

    int WarpBlocks = TILE_M_V3 * TILE_K_V3 / (blockDim.x / 32);
    uint64_t* smem_BitmapWarp = smem_Bitmap + (threadIdx.x / WARP_SIZE) * (WarpBlocks / BM_SIZE);

    int NNZ_ThisTile = TileOffsets_ThisBlock[1] - TileOffsets_ThisBlock[0];

    bool GlobalCopy_COL = threadIdx.x < WARP_SIZE;

    half* smem_write_B_PTR = smem_B + TILE_K_V3;
    half* smem_read_B_PTR = smem_B;
    uint32_t* smem_write_ColOffset_PTR = smem_ColOffset_V4 + V4_COL_OFFSET_WORDS;
    uint32_t* smem_read_ColOffset_PTR = smem_ColOffset_V4;

    bool GlobalCopy_BM = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
    bool GlobalCopy_X = threadIdx.x < TILE_K_V3 * 2 / X_ASYNC_SIZE;

    CopyTileFromGlobalToShared_X_Vec_v3(smem_read_B_PTR, BTileGlobalPTR, GlobalCopy_X);
    CopyTileFromGlobalToShared_ColOffset_v4(smem_read_ColOffset_PTR, ColOffsetPacked_ThisTile, GlobalCopy_COL);
    cp_async_group_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    constexpr int kFlatCopySlotsPerThread = ((TILE_V3_ELEMS / (SP_ASYNC_SIZE / static_cast<int>(sizeof(half))))
                                             + BLOCK_DIM - 1) / BLOCK_DIM;  // 4
    const uint32_t colid_word_curr = ColIDPacked_ThisTile[threadIdx.x >> 1];
    uint32_t colid_word_prefetch = 0u;
    uint16_t bitmap_b_prefetch = 0u;
    const uint16_t bitmap_b_curr = BitmapBGlobalPTR[0];

    CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM);
    CopyTileFromGlobalToShared_Sparse_wDP_flat_v5_256x16_precomputed<kFlatCopySlotsPerThread>(
        smem,
        Compressed_A + TileOffsets_ThisBlock[0],
        NNZ_ThisTile,
        bitmap_b_curr,
        colid_word_curr);
    cp_async_group_commit();

#pragma unroll
    for (int i = 0; i < TILE_M_V3 / 64 * 2; i++) {
        sum[i] = 0.0f;
    }

    if (NumIter > 1) {
        ColOffsetPacked_ThisTile = ColOffsetPacked_ThisTile + V4_COL_OFFSET_WORDS;
        ColIDPacked_ThisTile = ColIDPacked_ThisTile + V4_COLID_WORDS_PER_TILE;
        BTileGlobalPTR = BTileGlobalPTR + TILE_K_V3;
        colid_word_prefetch = ColIDPacked_ThisTile[threadIdx.x >> 1];
        bitmap_b_prefetch = BitmapBGlobalPTR[1];

        GlobalCopy_COL = threadIdx.x < WARP_SIZE;
        CopyTileFromGlobalToShared_ColOffset_v4(smem_write_ColOffset_PTR, ColOffsetPacked_ThisTile, GlobalCopy_COL);
        cp_async_group_commit();

        CopyTileFromGlobalToShared_X_Vec_v3(smem_write_B_PTR, BTileGlobalPTR, GlobalCopy_X);
        cp_async_group_commit();

        cp_async_wait_group<2>();
    } else {
        cp_async_wait_group<0>();
    }
    __syncthreads();

    SpMV_LoadFragAwithBitmapFromShem_v5_256x16(
        a, smem, smem_BitmapWarp, bitmap_b_curr, smem_read_ColOffset_PTR);
    cp_async_wait_group<0>();
    __syncthreads();

    int StartIndex_SparseTiles;
    int StartIndex_SparseTiles_Prefetch = 0;
    int NNZ_ThisTile_Prefetch = 0;
    if (NumIter > 1) {
        StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[1];
        NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[2] - TileOffsets_ThisBlock[1];
    }

#pragma unroll(1)
    for (unsigned int iter = 1; iter < (NumIter + 1); iter++) {
        half* smem_write_B_PTR = smem_B + TILE_K_V3 * ((iter + 1) % 2);
        uint32_t* smem_write_ColOffset_PTR = smem_ColOffset_V4 + V4_COL_OFFSET_WORDS * ((iter + 1) % 2);
        uint32_t* smem_read_ColOffset_PTR = smem_ColOffset_V4 + V4_COL_OFFSET_WORDS * (iter % 2);
        bool GlobalCopy_X_Iter = false;
        uint16_t bitmap_b_iter = 0u;

        if (iter < NumIter) {
            StartIndex_SparseTiles = StartIndex_SparseTiles_Prefetch;
            NNZ_ThisTile = NNZ_ThisTile_Prefetch;
            const uint32_t colid_word_iter = colid_word_prefetch;
            bitmap_b_iter = bitmap_b_prefetch;
            if (iter < NumIter - 1) {
                StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[iter + 1];
                NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[iter + 2] - TileOffsets_ThisBlock[iter + 1];
                const uint32_t* ColIDPacked_ThisTile_Next = ColIDPacked_ThisTile + V4_COLID_WORDS_PER_TILE;
                colid_word_prefetch = ColIDPacked_ThisTile_Next[threadIdx.x >> 1];
                bitmap_b_prefetch = BitmapBGlobalPTR[iter + 1];
            }

            BTileGlobalPTR = BTileGlobalPTR + TILE_K_V3;
            BitmapTileGlobalPTR = BitmapTileGlobalPTR + TILE_K_V3 * TILE_M_V3 / BM_SIZE;
            ColOffsetPacked_ThisTile = ColOffsetPacked_ThisTile + V4_COL_OFFSET_WORDS;
            ColIDPacked_ThisTile = ColIDPacked_ThisTile + V4_COLID_WORDS_PER_TILE;

            bool GlobalCopy_BM = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
            GlobalCopy_X_Iter = (threadIdx.x < TILE_K_V3 * 2 / X_ASYNC_SIZE) && (iter < NumIter - 1);
            CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM);
            CopyTileFromGlobalToShared_Sparse_wDP_flat_v5_256x16_precomputed<kFlatCopySlotsPerThread>(
                smem,
                Compressed_A + StartIndex_SparseTiles,
                NNZ_ThisTile,
                bitmap_b_iter,
                colid_word_iter);
            cp_async_group_commit();
            bool GlobalCopy_COL = (threadIdx.x < WARP_SIZE) && (iter < NumIter - 1);
            CopyTileFromGlobalToShared_ColOffset_v4(
                smem_write_ColOffset_PTR, ColOffsetPacked_ThisTile, GlobalCopy_COL);
            cp_async_group_commit();
        }

        GEMVComputationsBitmap_v3_256x16(sum, a, smem_write_B_PTR);
        if (iter < NumIter) {
            cp_async_wait_group<1>();
            __syncthreads();
            CopyTileFromGlobalToShared_X_Vec_v3(smem_write_B_PTR, BTileGlobalPTR, GlobalCopy_X_Iter);
            cp_async_group_commit();
            SpMV_LoadFragAwithBitmapFromShem_v5_256x16(
                a, smem, smem_BitmapWarp, bitmap_b_iter, smem_read_ColOffset_PTR);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }
    constexpr int chunks_per_col = (TILE_M_V3 - 1) / 64 + 1;
    constexpr int lanes_per_warp = WARP_SIZE;
    constexpr int reduce_stride = NUM_WARPS * lanes_per_warp;
    constexpr int required_floats = chunks_per_col * 2 * reduce_stride;
    constexpr int available_floats = (TILE_M_V3 * TILE_K_V3) / 2;
    static_assert(required_floats <= available_floats, "v5 reduction scratch exceeds smem capacity");
    float* sreduce = reinterpret_cast<float*>(smem);
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;

#pragma unroll
    for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
        int base = chunk * 2;
        int offset = chunk * 2 * reduce_stride + warp_id * lanes_per_warp + lane_id;
        sreduce[offset] = sum[base];
        sreduce[offset + reduce_stride] = sum[base + 1];
    }

    __syncthreads();
    if (threadIdx.x < WARP_SIZE) {
        half* BlockGlobalPTR = res + BatchID * M_GLOBAL;
        const int rows_per_chunk = TILE_M_V3 / chunks_per_col;
#pragma unroll
        for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
            int base = chunk * 2;
            float acc0 = sum[base];
            float acc1 = sum[base + 1];
#pragma unroll
            for (int w = 1; w < NUM_WARPS; ++w) {
                int idx = chunk * 2 * reduce_stride + w * lanes_per_warp + lane_id;
                acc0 += sreduce[idx];
                acc1 += sreduce[idx + reduce_stride];
            }
            int row_base = blockIdx.y * TILE_M_V3 + chunk * rows_per_chunk;
            int row = row_base + (threadIdx.x * 2) % rows_per_chunk;
            half2 sum_vec = __halves2half2(__float2half(acc0), __float2half(acc1));
            *reinterpret_cast<half2*>(BlockGlobalPTR + row) = sum_vec;
        }
    }
}

template<typename TilingConfig>
// SPDP prefill kernel: Tensor-Core SpMM over the Tiled-CBC format (N > 1).
//
// Software-pipelined over K-tiles: each iteration issues the cp.async copies for
// tile i+1 while the MMAs for tile i run.
//
// cp.async GROUP ACCOUNTING - the wait_group<N> literals below are only correct
// for the exact number of committed groups, and the prologue and the loop differ:
//   prologue commits 4 groups : ColInfo | bitmap+sparse | B | ColInfo(prefetch)
//   loop body commits 3 groups:          bitmap+sparse | B | ColInfo(prefetch)
// wait_group<2> then leaves the 2 most recent groups (B, ColInfo) in flight while
// the A tile is decoded; wait_group<0> drains the rest before the MMAs.
// If you add or remove a cp_async_group_commit(), update BOTH sites.
//
// SHARED-MEMORY BUDGET - B and ColInfo are double-buffered, but sparse/bitmap/
// A_dense are single-buffered and reused in place (the trailing __syncthreads()
// makes this safe). The A side already costs 2 x TILE_V3_ELEMS halves (~16 KB);
// double-buffering it too would break the 3-blocks-per-SM target requested by
// __launch_bounds__(BLOCK_DIM, 3) below.
__launch_bounds__(BLOCK_DIM, 3)
__global__ void col_hgemm_v3(const half* Compressed_A,
                             const int* TileOffsets,
                             const uint32_t* ColInfo,
                             const uint64_t* bitmap,
                             const half* B,
                             half* Reduction_Workspace,
                             const unsigned int M_GLOBAL,
                             const unsigned int K_GLOBAL,
                             const unsigned int N_GLOBAL,
                             const unsigned int SplitK
)
{
    constexpr int kWarpRowTensors = TILE_M_V3 / (NUM_WARPS * MMA_M);  // 4 for 256x16.

    const int num_m_tiles = M_GLOBAL / TILE_M_V3;
    const int BatchID = blockIdx.y / num_m_tiles;
    const int y = blockIdx.y % num_m_tiles;
    const int x = blockIdx.x;

    const int NumKBlock = K_GLOBAL / TILE_K_V3;
    int BatchStartKBlock = 0;
    int NumIter = 0;
    ComputeSplitKPartitionV3(NumKBlock,
                             SplitK,
                             static_cast<unsigned int>(BatchID),
                             &BatchStartKBlock,
                             &NumIter);
    if (NumIter <= 0) {
        return;
    }

    const int BlockOffset = NumKBlock * y + BatchStartKBlock;
    const int* TileOffsets_ThisBlock = TileOffsets + BlockOffset;
    int NNZ_ThisTile = TileOffsets_ThisBlock[1] - TileOffsets_ThisBlock[0];

    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const int Tile_Start_M = y * TILE_M_V3;
    const int Tile_Start_N = x * TilingConfig::TILE_N;
    const int Warp_i = warpId / TilingConfig::BLOCK_COL_WARPS;
    const int Warp_j = warpId % TilingConfig::BLOCK_COL_WARPS;
    const int warp_start_row = kWarpRowTensors * MMA_M * Warp_i;
    const int warp_start_col = TilingConfig::WARP_COL_TENSORS * MMA_N * Warp_j;

    uint32_t __restrict__ a[kWarpRowTensors][4];
    // NOTE: `b` is scratch, not an input - MMAComputationsBitmap_v3_256x16 fills it
    // from smem_read_B_PTR via B_FragLoadFromSharedToRegisters_v3_mma each iteration.
    uint32_t __restrict__ b[TilingConfig::WARP_COL_TENSORS][4];
    float c[kWarpRowTensors * TilingConfig::WARP_COL_TENSORS][REG_PER_C_TENSOR_16_16];
#pragma unroll
    for (int i = 0; i < kWarpRowTensors * TilingConfig::WARP_COL_TENSORS; ++i) {
#pragma unroll
        for (int j = 0; j < REG_PER_C_TENSOR_16_16; ++j) {
            c[i][j] = 0.0f;
        }
    }

    const half* BTileGlobalPTR =
        B + Tile_Start_N * K_GLOBAL + BatchStartKBlock * TILE_K_V3;
    const uint64_t* BitmapTileGlobalPTR =
        bitmap + BlockOffset * TILE_V3_BITMAP_WORDS;
    const int ColOffset = BlockOffset * TILE_K_V3;
    const uint32_t* ColInfo_ThisCol = ColInfo + ColOffset;

    __shared__ __align__(128) half smem_sparse[TILE_V3_ELEMS];
    __shared__ __align__(128) uint64_t smem_Bitmap[TILE_V3_BITMAP_WORDS];
    __shared__ __align__(128) half smem_B[TILE_K_V3 * TilingConfig::TILE_N * 2];
    __shared__ __align__(128) uint32_t smem_ColInfo_ThisCol[TILE_K_V3 * 2];
    __shared__ __align__(128) half smem_A_dense[TILE_V3_ELEMS];

    // ----- Prologue -----
    bool GlobalCopy_COL = threadIdx.x < WARP_SIZE;
    CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(smem_ColInfo_ThisCol, ColInfo_ThisCol, GlobalCopy_COL);
    cp_async_group_commit();
    cp_async_wait_group<0>();
    __syncthreads();

    bool GlobalCopy_BM = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
    CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM);
    CopyTileFromGlobalToShared_Sparse_v3_256x16(
        smem_sparse, Compressed_A + TileOffsets_ThisBlock[0], NNZ_ThisTile, smem_ColInfo_ThisCol);
    cp_async_group_commit();

    CopyTileFromGlobalToShared_X_Mat_v3<TilingConfig>(smem_B, BTileGlobalPTR, K_GLOBAL);
    cp_async_group_commit();

    ColInfo_ThisCol = ColInfo_ThisCol + TILE_K_V3;
    uint32_t* smem_write_ColInfo_PTR = smem_ColInfo_ThisCol + TILE_K_V3;
    GlobalCopy_COL = (threadIdx.x < WARP_SIZE) && (NumIter > 1);
    CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(smem_write_ColInfo_PTR, ColInfo_ThisCol, GlobalCopy_COL);
    cp_async_group_commit();

    cp_async_wait_group<2>();
    DecodeSparseTileToDenseRowMajor_v3_mma(smem_A_dense, smem_sparse, smem_Bitmap, smem_ColInfo_ThisCol);
    A_FragLoadFromSharedToRegisters_v3_mma<kWarpRowTensors>(a, smem_A_dense, warp_start_row, 0);
    cp_async_wait_group<0>();
    __syncthreads();

    int StartIndex_SparseTiles = 0;
    int StartIndex_SparseTiles_Prefetch = 0;
    int NNZ_ThisTile_Prefetch = 0;
    if (NumIter > 1) {
        StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[1];
        NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[2] - TileOffsets_ThisBlock[1];
    }

#pragma unroll(1)
    // 1-based: runs NumIter times. Parity follows that base, so iteration 1 writes
    // buffer 1 and reads buffer 0 - the one the prologue filled.
    for (int iter = 1; iter < (NumIter + 1); ++iter) {
        half* smem_write_B_PTR = smem_B + (TILE_K_V3 * TilingConfig::TILE_N) * (iter % 2);
        half* smem_read_B_PTR = smem_B + (TILE_K_V3 * TilingConfig::TILE_N) * ((iter + 1) % 2);

        if (iter < NumIter) {
            StartIndex_SparseTiles = StartIndex_SparseTiles_Prefetch;
            NNZ_ThisTile = NNZ_ThisTile_Prefetch;
            if (iter < NumIter - 1) {
                StartIndex_SparseTiles_Prefetch = TileOffsets_ThisBlock[iter + 1];
                NNZ_ThisTile_Prefetch = TileOffsets_ThisBlock[iter + 2] - TileOffsets_ThisBlock[iter + 1];
            }

            BTileGlobalPTR = BTileGlobalPTR + TILE_K_V3;
            BitmapTileGlobalPTR = BitmapTileGlobalPTR + TILE_V3_BITMAP_WORDS;
            ColInfo_ThisCol = ColInfo_ThisCol + TILE_K_V3;

            const bool GlobalCopy_BM_Iter = threadIdx.x < TILE_K_V3 * TILE_M_V3 / (BM_ASYNC_SIZE * 8);
            CopyTileFromGlobalToShared_Bitmap_1_64(smem_Bitmap, BitmapTileGlobalPTR, GlobalCopy_BM_Iter);
            CopyTileFromGlobalToShared_Sparse_v3_256x16(
                smem_sparse,
                Compressed_A + StartIndex_SparseTiles,
                NNZ_ThisTile,
                smem_ColInfo_ThisCol + TILE_K_V3 * (iter % 2));
            cp_async_group_commit();

            CopyTileFromGlobalToShared_X_Mat_v3<TilingConfig>(smem_write_B_PTR, BTileGlobalPTR, K_GLOBAL);
            cp_async_group_commit();

            const bool GlobalCopy_COL_Iter = (threadIdx.x < WARP_SIZE) && (iter < NumIter - 1);
            CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(
                smem_ColInfo_ThisCol + TILE_K_V3 * ((iter + 1) % 2), ColInfo_ThisCol, GlobalCopy_COL_Iter);
            cp_async_group_commit();
        }

        MMAComputationsBitmap_v3_256x16<TilingConfig>(c, a, b, smem_read_B_PTR, warp_start_col);

        if (iter < NumIter) {
            cp_async_wait_group<2>();
            DecodeSparseTileToDenseRowMajor_v3_mma(
                smem_A_dense, smem_sparse, smem_Bitmap, smem_ColInfo_ThisCol + TILE_K_V3 * (iter % 2));
            A_FragLoadFromSharedToRegisters_v3_mma<kWarpRowTensors>(a, smem_A_dense, warp_start_row, 0);
            cp_async_wait_group<0>();
            __syncthreads();
        }
    }

    half* BlockGlobalPTR =
        Reduction_Workspace + BatchID * (M_GLOBAL * N_GLOBAL) + Tile_Start_M + Tile_Start_N * M_GLOBAL;
    StoreToGlobalFromRegisterBitmapV3_256x16<TilingConfig>(BlockGlobalPTR, c, M_GLOBAL);
}





#endif  // SPDP_KERNEL_CUH_

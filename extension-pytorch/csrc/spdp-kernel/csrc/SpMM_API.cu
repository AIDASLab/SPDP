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

#include <curand.h>
#include <curand_kernel.h>
#include <driver_functions.h>
#include <math.h>
#include <stdio.h>

#include <cassert>
#include <chrono>

#include "spdp_kernel.cuh"
#include "utility.cuh"
// #include "SpMM_API.cuh"
#define MODE 1
#define DIM_M 128
#define WARP_SIZE 32
#define CEIL_DIV(x, y) ((x)+(y)-1)/(y)




template<typename TilingConfig>
static void SpMM_SplitK_Kernel_SPDP_v3(cudaStream_t stream,
                                       const half* Compressed_A,
                                       const int* TileOffsets,
                                       const uint32_t* ColInfo,
                                       const uint64_t* bitmap,
                                       const half* B,
                                       half* SpMM_SplitK_OutputPTR,
                                       const unsigned int M_GLOBAL,
                                       const unsigned int K_GLOBAL,
                                       const unsigned int N_GLOBAL,
                                       const unsigned int SplitK
                                       )
{
    int dimN = max(N_GLOBAL / TilingConfig::TILE_N, 1);
    int dimM = M_GLOBAL * SplitK / TilingConfig::TILE_M;
    dim3 GridDim(dimN, dimM, 1);
    dim3 BlockDim(WARP_SIZE * TilingConfig::BLOCK_WARPS, 1, 1);

    static bool prefer_shared_set = false;
    if (!prefer_shared_set) {
      cudaFuncSetAttribute(
        col_hgemm_v3<TilingConfig>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        100);
      prefer_shared_set = true;
    }

    col_hgemm_v3<TilingConfig><<<GridDim, BlockDim, 0, stream>>>(
        Compressed_A,
        TileOffsets,
        ColInfo,
        bitmap,
        B,
        SpMM_SplitK_OutputPTR,
        M_GLOBAL,
        K_GLOBAL,
        N_GLOBAL,
        SplitK
        );
}
///////////////////////////// SOLVER //////////////////////////////







void col_hgemv_launcher_v3(cudaStream_t stream,
                                    const half* Compressed_A,
                                    const int* TileOffsets,
                                    const uint32_t* ColInfo,
                                    const half threshold,
                                    const uint64_t* bitmap,
                                    const half* B,
                                    half* res,
                                    half* Reduction_Workspace,
                                    const unsigned int M_GLOBAL,
                                    const unsigned int K_GLOBAL,
                                    const unsigned int N_GLOBAL,
                                    const unsigned int SplitK
                                    ) {
    if ((M_GLOBAL % TILE_M_V3) != 0) {
      printf("col_hgemv_launcher_v3 Error: M_GLOBAL(%u) must be multiple of TILE_M_V3(%d).\n",
             M_GLOBAL,
             TILE_M_V3);
      return;
    }
    if ((K_GLOBAL % TILE_K_V3) != 0) {
      printf("col_hgemv_launcher_v3 Error: K_GLOBAL(%u) must be multiple of TILE_K_V3(%d).\n",
             K_GLOBAL,
             TILE_K_V3);
      return;
    }
    if (N_GLOBAL == 0) {
      printf("col_hgemv_launcher_v3 Error: N_GLOBAL must be positive.\n");
      return;
    }
    const unsigned int NumKBlock = K_GLOBAL / TILE_K_V3;
    if (SplitK == 0 || SplitK > NumKBlock) {
      printf("col_hgemv_launcher_v3 Error: SplitK(%u) must satisfy 1 <= SplitK <= NumKBlock(%u).\n",
             SplitK,
             NumKBlock);
      return;
    }

    unsigned int EffectiveSplitK = SplitK;
    if (N_GLOBAL > 1) {
      if (N_GLOBAL <= 128) {
        if (EffectiveSplitK > 18) EffectiveSplitK = 18;
      } else if (N_GLOBAL <= 512) {
        if (EffectiveSplitK > 8) EffectiveSplitK = 8;
      } else {
        if (EffectiveSplitK > 7) EffectiveSplitK = 7;
      }
    }

    half* SpMM_SplitK_OutputPTR = (EffectiveSplitK > 1) ? Reduction_Workspace : res;

    if (N_GLOBAL == 1) {
      dim3 grid(EffectiveSplitK, CEIL_DIV(M_GLOBAL, TILE_M_V3));
      dim3 threads(DIM_M, 1);
      col_hgemv_v3<<<grid, threads, 0, stream>>>(Compressed_A,
                                                 TileOffsets,
                                                 ColInfo,
                                                 threshold,
                                                 bitmap,
                                                 B,
                                                 SpMM_SplitK_OutputPTR,
                                                 M_GLOBAL,
                                                 K_GLOBAL,
                                                  EffectiveSplitK
                                                 );
      checkCudaErrors(cudaPeekAtLastError());
    } else {
      switch(N_GLOBAL){
        case 8:
            SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<1, 1>>(
              stream,
              Compressed_A,
              TileOffsets,
              ColInfo,
              bitmap,
              B,
              SpMM_SplitK_OutputPTR,
              M_GLOBAL,
              K_GLOBAL,
              N_GLOBAL,
              EffectiveSplitK
              );
            break;
        case 16:
            SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<1>>(
              stream,
              Compressed_A,
              TileOffsets,
              ColInfo,
              bitmap,
              B,
              SpMM_SplitK_OutputPTR,
              M_GLOBAL,
              K_GLOBAL,
              N_GLOBAL,
              EffectiveSplitK
              );
            break;
        case 32:
            SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<2>>(
              stream,
              Compressed_A,
              TileOffsets,
              ColInfo,
              bitmap,
              B,
              SpMM_SplitK_OutputPTR,
              M_GLOBAL,
              K_GLOBAL,
              N_GLOBAL,
              EffectiveSplitK
              );
            break;
        case 64:
            SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<4>>(
              stream,
              Compressed_A,
              TileOffsets,
              ColInfo,
              bitmap,
              B,
              SpMM_SplitK_OutputPTR,
              M_GLOBAL,
              K_GLOBAL,
              N_GLOBAL,
              EffectiveSplitK
              );
            break;
        case 128:
            SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<4>>(
              stream,
              Compressed_A,
              TileOffsets,
              ColInfo,
              bitmap,
              B,
              SpMM_SplitK_OutputPTR,
              M_GLOBAL,
              K_GLOBAL,
              N_GLOBAL,
              EffectiveSplitK
              );
            break;
        default:
            if (N_GLOBAL % 128 == 0) {
              SpMM_SplitK_Kernel_SPDP_v3<TilingConfigBitmapV3_256x16<4>>(
                stream,
                Compressed_A,
                TileOffsets,
                ColInfo,
                bitmap,
                B,
                SpMM_SplitK_OutputPTR,
                M_GLOBAL,
                K_GLOBAL,
                N_GLOBAL,
                EffectiveSplitK
                );
            } else {
              printf("col_hgemv_launcher_v3 Error: Unsupported N dimension %u.\n", N_GLOBAL);
              return;
            }
            break;
      }
      checkCudaErrors(cudaPeekAtLastError());
    }

    if (EffectiveSplitK > 1) {
      const int total_elements = static_cast<int>(M_GLOBAL * N_GLOBAL);
      constexpr int reduction_threads = 256;
      dim3 GridDim(CEIL_DIV((total_elements + 1) / 2, reduction_threads), 1, 1);
      dim3 BlockDim(reduction_threads, 1, 1);
      SplitK_Reduction_v3_half2<<<GridDim, BlockDim, 0, stream>>>(
        res, SpMM_SplitK_OutputPTR, total_elements, static_cast<int>(EffectiveSplitK));
      checkCudaErrors(cudaPeekAtLastError());
    }
    return;
}

void col_hgemv_launcher_v3(cudaStream_t stream,
                                    const half* Compressed_A,
                                    const int* TileOffsets,
                                    const uint32_t* ColInfo,
                                    const half threshold,
                                    const uint64_t* bitmap,
                                    const half* B,
                                    half* res,
                                    half* Reduction_Workspace,
                                    const unsigned int M_GLOBAL,
                                    const unsigned int K_GLOBAL,
                                    const unsigned int SplitK
                                    ) {
    col_hgemv_launcher_v3(stream,
                          Compressed_A,
                          TileOffsets,
                          ColInfo,
                          threshold,
                          bitmap,
                          B,
                          res,
                          Reduction_Workspace,
                          M_GLOBAL,
                          K_GLOBAL,
                          1,
                          SplitK
                          );
}

// SPDP_V3_NODP_FLAT_EXPERIMENT:
// Dedicated N==1 launcher that keeps v3 pipeline but disables DP.

// SPDP_v3_flat:
// Dedicated N==1 launcher with flat payload copy and DP enabled.


void col_hgemv_launcher_v5(cudaStream_t stream,
                           const half* Compressed_A,
                           const int* TileOffsets,
                           const uint32_t* ColOffsetPacked,
                           const uint32_t* ColIDPacked,
                           const half threshold,
                           const uint64_t* bitmap,
                           const half* B,
                           uint16_t* bitmap_B_workspace,
                           half* res,
                           half* Reduction_Workspace,
                           const unsigned int M_GLOBAL,
                           const unsigned int K_GLOBAL,
                           const unsigned int SplitK
                           )
{
    if ((M_GLOBAL % TILE_M_V3) != 0) {
      printf("col_hgemv_launcher_v5 Error: M_GLOBAL(%u) must be multiple of TILE_M_V3(%d).\n",
             M_GLOBAL,
             TILE_M_V3);
      return;
    }
    if ((K_GLOBAL % TILE_K_V3) != 0) {
      printf("col_hgemv_launcher_v5 Error: K_GLOBAL(%u) must be multiple of TILE_K_V3(%d).\n",
             K_GLOBAL,
             TILE_K_V3);
      return;
    }
    const unsigned int NumKBlock = K_GLOBAL / TILE_K_V3;
    if (SplitK == 0 || SplitK > NumKBlock) {
      printf("col_hgemv_launcher_v5 Error: SplitK(%u) must satisfy 1 <= SplitK <= NumKBlock(%u).\n",
             SplitK,
             NumKBlock);
      return;
    }
    if (bitmap_B_workspace == nullptr) {
      printf("col_hgemv_launcher_v5 Error: bitmap_B_workspace must not be null.\n");
      return;
    }

    constexpr int bitmap_build_threads = 256;
    dim3 BitmapBuildGrid(CEIL_DIV(NumKBlock, bitmap_build_threads), 1, 1);
    dim3 BitmapBuildBlock(bitmap_build_threads, 1, 1);
    build_bitmap_B_v5<<<BitmapBuildGrid, BitmapBuildBlock, 0, stream>>>(
      B, bitmap_B_workspace, static_cast<int>(K_GLOBAL), threshold);
    checkCudaErrors(cudaPeekAtLastError());

    half* SpMM_SplitK_OutputPTR = (SplitK > 1) ? Reduction_Workspace : res;
    dim3 grid(SplitK, CEIL_DIV(M_GLOBAL, TILE_M_V3));
    dim3 threads(DIM_M, 1);
    col_hgemv_v5<<<grid, threads, 0, stream>>>(Compressed_A,
                                                TileOffsets,
                                                ColOffsetPacked,
                                                ColIDPacked,
                                                bitmap,
                                                bitmap_B_workspace,
                                                B,
                                                SpMM_SplitK_OutputPTR,
                                                M_GLOBAL,
                                                K_GLOBAL,
                                                SplitK
                                                );
    checkCudaErrors(cudaPeekAtLastError());

    if (SplitK > 1) {
      constexpr int reduction_threads = 256;
      dim3 GridDim(CEIL_DIV((static_cast<int>(M_GLOBAL) + 1) / 2, reduction_threads), 1, 1);
      dim3 BlockDim(reduction_threads, 1, 1);
      SplitK_Reduction_v3_half2<<<GridDim, BlockDim, 0, stream>>>(
        res, SpMM_SplitK_OutputPTR, static_cast<int>(M_GLOBAL), static_cast<int>(SplitK));
      checkCudaErrors(cudaPeekAtLastError());
    }
}





///////////////////////////// TEST //////////////////////////////








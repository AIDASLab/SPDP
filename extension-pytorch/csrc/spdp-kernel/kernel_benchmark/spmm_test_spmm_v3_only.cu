/***************************************************************************
 * Copyright 2026 The SpInfer Authors. All rights reserved.
 * Copyright 2023 The FLash-LLM Authors. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/

#include "./spmm_test_utils.h"

#include <assert.h>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>
#include <string.h>

#include "SpMM_API.cuh"

int main(int argc, char** argv)
{
    if (argc != 7) {
        printf("Wrong Inputs! Correct input format: ./spmm_test_spmm_v3_only M K N SP DP SplitK\n");
        return -1;
    }

    const int M_GLOBAL                    = atoi(argv[1]);
    const int K_GLOBAL                    = atoi(argv[2]);
    const int N_GLOBAL                    = atoi(argv[3]);
    const int MATRIX_A_PRUNING_PERCENTAGE = atoi(argv[4]);
    const int DYNAMIC_SPARSITY            = atoi(argv[5]);
    const int SPLIT_K                     = atoi(argv[6]);
    const int SPLIT_K_V3                  = SPLIT_K * 4;

    if (M_GLOBAL <= 0 || K_GLOBAL <= 0 || N_GLOBAL <= 0 || SPLIT_K <= 0) {
        printf("Invalid argument: M, K, N, SplitK must be positive.\n");
        return -1;
    }
    if ((M_GLOBAL % TILE_M_V3) != 0 || (K_GLOBAL % TILE_K_V3) != 0) {
        printf("Invalid shape for SPDP_v3: M must be multiple of %d and K must be multiple of %d. (M=%d, K=%d)\n",
               TILE_M_V3,
               TILE_K_V3,
               M_GLOBAL,
               K_GLOBAL);
        return -1;
    }
    if ((M_GLOBAL % 64) != 0 || (K_GLOBAL % 64) != 0) {
        printf("Invalid shape for SpInfer baseline: M and K must be multiples of 64. (M=%d, K=%d)\n",
               M_GLOBAL,
               K_GLOBAL);
        return -1;
    }

    const bool n_supported = (N_GLOBAL == 1 || N_GLOBAL == 8 || N_GLOBAL == 16 ||
                              N_GLOBAL == 32 || N_GLOBAL == 64 || N_GLOBAL == 128 ||
                              (N_GLOBAL % 128 == 0));
    if (!n_supported) {
        printf("Unsupported N: N=%d (supported: 1,8,16,32,64,128, or N%%128==0)\n", N_GLOBAL);
        return -1;
    }

    const int NumKBlock = K_GLOBAL / TILE_K_V3;
    if (SPLIT_K_V3 > NumKBlock) {
        printf("Invalid SplitK_v3: SplitK_v3(%d) must satisfy 1 <= SplitK_v3 <= NumKBlock(%d).\n",
               SPLIT_K_V3,
               NumKBlock);
        return -1;
    }

    printf("Now SP=%d, DP=%d, (M,N,K)=(%d, %d, %d) SK=%d, SK_v3=%d, WARM_UP=%d, BENCH=%d\n",
           MATRIX_A_PRUNING_PERCENTAGE,
           DYNAMIC_SPARSITY,
           M_GLOBAL,
           N_GLOBAL,
           K_GLOBAL,
           SPLIT_K,
           SPLIT_K_V3,
           WARM_UP_ITERATION,
           BENCHMARK_ITERATION);

    cublasStatus_t cublas_status;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    half* A_h = nullptr;             // row-major [M x K]
    half* B_h = nullptr;             // column-major [K x N_GLOBAL_ZP]
    half* B_eval_h = nullptr;        // column-major [K x N_GLOBAL]
    half* B_spinfer_eval_h = nullptr;  // column-major [K x N_GLOBAL_ZP]

    half* A = nullptr;
    half* B_eval = nullptr;
    half* B_spinfer = nullptr;
    half* D_cublas = nullptr;
    half* D_flashllm = nullptr;
    half* D_spinfer = nullptr;
    half* D_spdp_v3 = nullptr;
    half* Reduction_Workspace_flashllm = nullptr;
    half* Reduction_Workspace_spinfer = nullptr;
    half* Reduction_Workspace_spdp_v3 = nullptr;

    const int N_GLOBAL_ZP = (N_GLOBAL > 8) ? N_GLOBAL : 8;
    A_h = (half*)malloc(sizeof(half) * M_GLOBAL * K_GLOBAL);
    B_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    B_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    B_spinfer_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    if (A_h == nullptr || B_h == nullptr || B_eval_h == nullptr || B_spinfer_eval_h == nullptr) {
        printf("Error in CPU malloc.\n");
        return -1;
    }

    init_host_matrices_zp(A_h,
                          B_h,
                          M_GLOBAL,
                          K_GLOBAL,
                          N_GLOBAL,
                          N_GLOBAL_ZP,
                          MATRIX_A_PRUNING_PERCENTAGE,
                          TILE_K_V3,
                          TILE_M_V3);

    memcpy(B_eval_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL);
    memcpy(B_spinfer_eval_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);

    half threshold = __float2half(0.0f);
    uint64_t* bitmap_B_cpu = nullptr;
    if (N_GLOBAL == 1) {
        threshold = InitInputBitmap_CST_BM(&bitmap_B_cpu, B_h, K_GLOBAL, DYNAMIC_SPARSITY);
        apply_bitmap_mask_half(B_eval_h, B_h, K_GLOBAL, bitmap_B_cpu);
        memset(B_spinfer_eval_h, 0, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
        apply_bitmap_mask_half(B_spinfer_eval_h, B_h, K_GLOBAL, bitmap_B_cpu);
    }

    checkCudaError(cudaMalloc(&A, sizeof(half) * M_GLOBAL * K_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_eval, sizeof(half) * K_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_spinfer, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_cublas, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&D_flashllm, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_spinfer, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_flashllm, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spinfer, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K_V3), __LINE__);

    checkCudaMemcpy(A, A_h, sizeof(half) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_eval, B_eval_h, sizeof(half) * K_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_spinfer,
                    B_spinfer_eval_h,
                    sizeof(half) * K_GLOBAL * N_GLOBAL_ZP,
                    cudaMemcpyHostToDevice,
                    __LINE__);

    cudaMemset(D_cublas, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(D_flashllm, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    cudaMemset(D_spinfer, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    cudaMemset(D_spdp_v3, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(Reduction_Workspace_flashllm, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K);
    cudaMemset(Reduction_Workspace_spinfer, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K);
    cudaMemset(Reduction_Workspace_spdp_v3, 0, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K_V3);

    // ===== Prepare SPDP v3 metadata =====
    half* Compressed_Val_cpu = nullptr;
    uint64_t* bitmap_cpu = nullptr;
    int* TileOffsets_cpu = nullptr;
    uint32_t* ColInfo_cpu = nullptr;
    bool per_grouping = false;

    const int num_tiles = InitSparseMatrixA_CST_BM_v3(A_h,
                                                       M_GLOBAL,
                                                       K_GLOBAL,
                                                       &Compressed_Val_cpu,
                                                       &bitmap_cpu,
                                                       &TileOffsets_cpu,
                                                       &ColInfo_cpu,
                                                       &per_grouping);
    if (num_tiles <= 0) {
        printf("InitSparseMatrixA_CST_BM_v3 failed (num_tiles=%d).\n", num_tiles);
        return -1;
    }

    const int val_count = TileOffsets_cpu[num_tiles];
    const int val_count_alloc = (val_count > 0) ? val_count : 1;
    const int num_bitmap = (M_GLOBAL * K_GLOBAL) / BM_SIZE;

    printf("Prepared SPDP v3 metadata: num_tiles=%d, val_count=%d, per_grouping=%d\n",
           num_tiles,
           val_count,
           per_grouping ? 1 : 0);

    half* Compressed_Val_gpu = nullptr;
    uint64_t* bitmap_gpu = nullptr;
    int* TileOffsets_gpu = nullptr;
    uint32_t* ColInfo_gpu = nullptr;

    checkCudaError(cudaMalloc(&Compressed_Val_gpu, sizeof(half) * val_count_alloc), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_gpu, sizeof(uint64_t) * num_bitmap), __LINE__);
    checkCudaError(cudaMalloc(&TileOffsets_gpu, sizeof(int) * (num_tiles + 1)), __LINE__);
    checkCudaError(cudaMalloc(&ColInfo_gpu, sizeof(uint32_t) * num_tiles * TILE_K_V3), __LINE__);

    if (val_count > 0) {
        checkCudaMemcpy(Compressed_Val_gpu,
                        Compressed_Val_cpu,
                        sizeof(half) * val_count,
                        cudaMemcpyHostToDevice,
                        __LINE__);
    } else {
        cudaMemset(Compressed_Val_gpu, 0, sizeof(half));
    }
    checkCudaMemcpy(bitmap_gpu, bitmap_cpu, sizeof(uint64_t) * num_bitmap, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(TileOffsets_gpu, TileOffsets_cpu, sizeof(int) * (num_tiles + 1), cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(ColInfo_gpu,
                    ColInfo_cpu,
                    sizeof(uint32_t) * num_tiles * TILE_K_V3,
                    cudaMemcpyHostToDevice,
                    __LINE__);

    // ===== Prepare Flash-LLM metadata =====
    uint32_t* NZWeights_flashllm_cpu = nullptr;
    int* TileOffsets_flashllm_cpu = nullptr;
    const int num_offsets_flashllm = flash_llm_utils::InitSparseMatrixA_API_NoReorder(A_h,
                                                                                        M_GLOBAL,
                                                                                        N_GLOBAL_ZP,
                                                                                        K_GLOBAL,
                                                                                        &NZWeights_flashllm_cpu,
                                                                                        &TileOffsets_flashllm_cpu);
    if (num_offsets_flashllm <= 0 || TileOffsets_flashllm_cpu == nullptr || NZWeights_flashllm_cpu == nullptr) {
        printf("InitSparseMatrixA_API_NoReorder failed (num_offsets=%d).\n", num_offsets_flashllm);
        return -1;
    }
    const int nnz_flashllm = TileOffsets_flashllm_cpu[num_offsets_flashllm - 1] * 4;  // VectorSize = 4
    const int nnz_flashllm_alloc = (nnz_flashllm > 0) ? nnz_flashllm : 1;
    printf("Prepared Flash-LLM metadata: num_offsets=%d, nnz=%d\n",
           num_offsets_flashllm,
           nnz_flashllm);

    uint32_t* NZWeights_flashllm_gpu = nullptr;
    int* TileOffsets_flashllm_gpu = nullptr;
    checkCudaError(cudaMalloc(&TileOffsets_flashllm_gpu, sizeof(int) * num_offsets_flashllm), __LINE__);
    checkCudaError(cudaMalloc(&NZWeights_flashllm_gpu, sizeof(uint32_t) * nnz_flashllm_alloc), __LINE__);

    checkCudaMemcpy(TileOffsets_flashllm_gpu,
                    TileOffsets_flashllm_cpu,
                    sizeof(int) * num_offsets_flashllm,
                    cudaMemcpyHostToDevice,
                    __LINE__);
    if (nnz_flashllm > 0) {
        checkCudaMemcpy(NZWeights_flashllm_gpu,
                        NZWeights_flashllm_cpu,
                        sizeof(uint32_t) * nnz_flashllm,
                        cudaMemcpyHostToDevice,
                        __LINE__);
    } else {
        cudaMemset(NZWeights_flashllm_gpu, 0, sizeof(uint32_t));
    }

    // ===== Prepare SpInfer bitmap v3 metadata =====
    half* Compressed_Val_spinfer_cpu = nullptr;
    int* TileOffsets_spinfer_local_cpu = nullptr;
    int* TileOffsets_spinfer_median_cpu = nullptr;
    int* TileOffsets_spinfer_global_cpu = nullptr;
    uint64_t* bitmap_spinfer_cpu = nullptr;
    int max_nnz_intile = 0;

    const int num_gtiles = InitSparseMatrixA_bitmap_v6(A_h,
                                                        M_GLOBAL,
                                                        K_GLOBAL,
                                                        8,
                                                        16,
                                                        64,
                                                        8,
                                                        64,
                                                        64,
                                                        &Compressed_Val_spinfer_cpu,
                                                        &TileOffsets_spinfer_local_cpu,
                                                        &TileOffsets_spinfer_median_cpu,
                                                        &TileOffsets_spinfer_global_cpu,
                                                        &bitmap_spinfer_cpu,
                                                        max_nnz_intile);
    if (num_gtiles <= 0) {
        printf("InitSparseMatrixA_bitmap_v6 failed (num_gtiles=%d).\n", num_gtiles);
        return -1;
    }

    const int spinfer_local_tiles = num_gtiles * 64;
    const int spinfer_median_tiles = num_gtiles * 4;
    const int spinfer_val_count = TileOffsets_spinfer_global_cpu[num_gtiles];
    const int spinfer_val_count_alloc = (spinfer_val_count > 0) ? spinfer_val_count : 1;
    if (max_nnz_intile % 64 != 0) {
        max_nnz_intile = ((max_nnz_intile / 64) + 1) * 64;
    }
    printf("Prepared SpInfer metadata: num_gtiles=%d, val_count=%d, max_nnz_intile=%d\n",
           num_gtiles,
           spinfer_val_count,
           max_nnz_intile);

    half* Compressed_Val_spinfer_gpu = nullptr;
    int* TileOffsets_spinfer_global_gpu = nullptr;
    int* TileOffsets_spinfer_median_gpu = nullptr;
    uint64_t* bitmap_spinfer_gpu = nullptr;
    int* max_nnz_intile_gpu = nullptr;

    checkCudaError(cudaMalloc(&Compressed_Val_spinfer_gpu, sizeof(half) * spinfer_val_count_alloc), __LINE__);
    checkCudaError(cudaMalloc(&TileOffsets_spinfer_global_gpu, sizeof(int) * (num_gtiles + 1)), __LINE__);
    checkCudaError(cudaMalloc(&TileOffsets_spinfer_median_gpu, sizeof(int) * spinfer_median_tiles), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_spinfer_gpu, sizeof(uint64_t) * spinfer_local_tiles), __LINE__);
    checkCudaError(cudaMalloc(&max_nnz_intile_gpu, sizeof(int)), __LINE__);

    if (spinfer_val_count > 0) {
        checkCudaMemcpy(Compressed_Val_spinfer_gpu,
                        Compressed_Val_spinfer_cpu,
                        sizeof(half) * spinfer_val_count,
                        cudaMemcpyHostToDevice,
                        __LINE__);
    } else {
        cudaMemset(Compressed_Val_spinfer_gpu, 0, sizeof(half));
    }
    checkCudaMemcpy(TileOffsets_spinfer_global_gpu,
                    TileOffsets_spinfer_global_cpu,
                    sizeof(int) * (num_gtiles + 1),
                    cudaMemcpyHostToDevice,
                    __LINE__);
    checkCudaMemcpy(TileOffsets_spinfer_median_gpu,
                    TileOffsets_spinfer_median_cpu,
                    sizeof(int) * spinfer_median_tiles,
                    cudaMemcpyHostToDevice,
                    __LINE__);
    checkCudaMemcpy(bitmap_spinfer_gpu,
                    bitmap_spinfer_cpu,
                    sizeof(uint64_t) * spinfer_local_tiles,
                    cudaMemcpyHostToDevice,
                    __LINE__);
    checkCudaMemcpy(max_nnz_intile_gpu, &max_nnz_intile, sizeof(int), cudaMemcpyHostToDevice, __LINE__);

    // ===== cuBLAS baseline =====
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, 0);
    cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH);

    const int m = M_GLOBAL;
    const int n = N_GLOBAL;
    const int k = K_GLOBAL;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cublasGemmAlgo_t CuBlasALG = static_cast<cublasGemmAlgo_t>(0);

    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        cublas_status = cublasGemmEx(handle,
                                     CUBLAS_OP_T,
                                     CUBLAS_OP_N,
                                     m,
                                     n,
                                     k,
                                     &alpha,
                                     A,
                                     CUDA_R_16F,
                                     k,
                                     B_eval,
                                     CUDA_R_16F,
                                     k,
                                     &beta,
                                     D_cublas,
                                     CUDA_R_16F,
                                     m,
                                     CUDA_R_32F,
                                     CuBlasALG);
        checkCublasError(cublas_status, __LINE__);
    }
    cudaEventRecord(start);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        cublas_status = cublasGemmEx(handle,
                                     CUBLAS_OP_T,
                                     CUBLAS_OP_N,
                                     m,
                                     n,
                                     k,
                                     &alpha,
                                     A,
                                     CUDA_R_16F,
                                     k,
                                     B_eval,
                                     CUDA_R_16F,
                                     k,
                                     &beta,
                                     D_cublas,
                                     CUDA_R_16F,
                                     m,
                                     CUDA_R_32F,
                                     CuBlasALG);
        checkCublasError(cublas_status, __LINE__);
    }
    cudaEventRecord(stop);
    cudaEventSynchronize(stop);

    float milliseconds_cublas = 0.0f;
    cudaEventElapsedTime(&milliseconds_cublas, start, stop);
    milliseconds_cublas /= BENCHMARK_ITERATION;
    float tflops_cublas = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                              / (milliseconds_cublas / 1000.0))
                          / 1e12;

    // ===== Flash-LLM baseline =====
    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), __LINE__);

    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        checkCudaError(flash_llm_utils::SpMM_SplitK_API(stream,
                                                        A,
                                                        reinterpret_cast<uint4*>(NZWeights_flashllm_gpu),
                                                        TileOffsets_flashllm_gpu,
                                                        B_spinfer,
                                                        D_flashllm,
                                                        M_GLOBAL,
                                                        N_GLOBAL_ZP,
                                                        K_GLOBAL,
                                                        Reduction_Workspace_flashllm,
                                                        SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(start, stream);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        checkCudaError(flash_llm_utils::SpMM_SplitK_API(stream,
                                                        A,
                                                        reinterpret_cast<uint4*>(NZWeights_flashllm_gpu),
                                                        TileOffsets_flashllm_gpu,
                                                        B_spinfer,
                                                        D_flashllm,
                                                        M_GLOBAL,
                                                        N_GLOBAL_ZP,
                                                        K_GLOBAL,
                                                        Reduction_Workspace_flashllm,
                                                        SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    checkLastCudaError(__LINE__);

    float milliseconds_flashllm = 0.0f;
    cudaEventElapsedTime(&milliseconds_flashllm, start, stop);
    milliseconds_flashllm /= BENCHMARK_ITERATION;
    float tflops_flashllm = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                                / (milliseconds_flashllm / 1000.0))
                            / 1e12;

    // ===== SpInfer bitmap v3 =====
    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        checkCudaError(spinfer_utils::SpMM_SplitK_API_bitmap_v3(stream,
                                                                 A,
                                                                 Compressed_Val_spinfer_gpu,
                                                                 TileOffsets_spinfer_global_gpu,
                                                                 TileOffsets_spinfer_median_gpu,
                                                                 bitmap_spinfer_gpu,
                                                                 max_nnz_intile_gpu,
                                                                 B_spinfer,
                                                                 D_spinfer,
                                                                 M_GLOBAL,
                                                                 N_GLOBAL_ZP,
                                                                 K_GLOBAL,
                                                                 Reduction_Workspace_spinfer,
                                                                 SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(start, stream);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        checkCudaError(spinfer_utils::SpMM_SplitK_API_bitmap_v3(stream,
                                                                 A,
                                                                 Compressed_Val_spinfer_gpu,
                                                                 TileOffsets_spinfer_global_gpu,
                                                                 TileOffsets_spinfer_median_gpu,
                                                                 bitmap_spinfer_gpu,
                                                                 max_nnz_intile_gpu,
                                                                 B_spinfer,
                                                                 D_spinfer,
                                                                 M_GLOBAL,
                                                                 N_GLOBAL_ZP,
                                                                 K_GLOBAL,
                                                                 Reduction_Workspace_spinfer,
                                                                 SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    checkLastCudaError(__LINE__);

    float milliseconds_spinfer = 0.0f;
    cudaEventElapsedTime(&milliseconds_spinfer, start, stop);
    milliseconds_spinfer /= BENCHMARK_ITERATION;
    float tflops_spinfer = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                               / (milliseconds_spinfer / 1000.0))
                           / 1e12;

    // ===== SPDP v3 (N>1 => col_hgemm_v3 path) =====
    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        col_hgemv_launcher_v3(stream,
                              Compressed_Val_gpu,
                              TileOffsets_gpu,
                              ColInfo_gpu,
                              threshold,
                              bitmap_gpu,
                              B_eval,
                              D_spdp_v3,
                              Reduction_Workspace_spdp_v3,
                              M_GLOBAL,
                              K_GLOBAL,
                              N_GLOBAL,
                              SPLIT_K_V3,
                              A);
    }
    cudaEventRecord(start, stream);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        col_hgemv_launcher_v3(stream,
                              Compressed_Val_gpu,
                              TileOffsets_gpu,
                              ColInfo_gpu,
                              threshold,
                              bitmap_gpu,
                              B_eval,
                              D_spdp_v3,
                              Reduction_Workspace_spdp_v3,
                              M_GLOBAL,
                              K_GLOBAL,
                              N_GLOBAL,
                              SPLIT_K_V3,
                              A);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    checkLastCudaError(__LINE__);

    float milliseconds_spdp_v3 = 0.0f;
    cudaEventElapsedTime(&milliseconds_spdp_v3, start, stop);
    milliseconds_spdp_v3 /= BENCHMARK_ITERATION;
    float tflops_spdp_v3 = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                               / (milliseconds_spdp_v3 / 1000.0))
                           / 1e12;

    half* D_cublas_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_flashllm_zp_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    half* D_flashllm_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_spinfer_zp_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    half* D_spinfer_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_spdp_v3_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    if (D_cublas_h == nullptr || D_flashllm_zp_h == nullptr || D_flashllm_h == nullptr ||
        D_spinfer_zp_h == nullptr || D_spinfer_h == nullptr || D_spdp_v3_h == nullptr) {
        printf("Error in CPU malloc for outputs.\n");
        return -1;
    }

    checkCudaMemcpy(D_cublas_h, D_cublas, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);
    checkCudaMemcpy(D_flashllm_zp_h,
                    D_flashllm,
                    sizeof(half) * M_GLOBAL * N_GLOBAL_ZP,
                    cudaMemcpyDeviceToHost,
                    __LINE__);
    checkCudaMemcpy(D_spinfer_zp_h,
                    D_spinfer,
                    sizeof(half) * M_GLOBAL * N_GLOBAL_ZP,
                    cudaMemcpyDeviceToHost,
                    __LINE__);
    checkCudaMemcpy(D_spdp_v3_h, D_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);

    for (int col = 0; col < N_GLOBAL; ++col) {
        memcpy(D_flashllm_h + (size_t)col * M_GLOBAL,
               D_flashllm_zp_h + (size_t)col * M_GLOBAL,
               sizeof(half) * M_GLOBAL);
        memcpy(D_spinfer_h + (size_t)col * M_GLOBAL,
               D_spinfer_zp_h + (size_t)col * M_GLOBAL,
               sizeof(half) * M_GLOBAL);
    }

    double totalError_flashllm = ComputeTotalError(D_cublas_h, D_flashllm_h, M_GLOBAL, N_GLOBAL);
    double totalError_spinfer = ComputeTotalError(D_cublas_h, D_spinfer_h, M_GLOBAL, N_GLOBAL);
    double totalError_spdp_v3 = ComputeTotalError(D_cublas_h, D_spdp_v3_h, M_GLOBAL, N_GLOBAL);
    PrintPerformance("cuBLAS", milliseconds_cublas, tflops_cublas, 0.0);
    PrintPerformance("Flash-LLM", milliseconds_flashllm, tflops_flashllm, totalError_flashllm);
    PrintPerformance("SpInfer", milliseconds_spinfer, tflops_spinfer, totalError_spinfer);
    PrintPerformance("SPDP_v3", milliseconds_spdp_v3, tflops_spdp_v3, totalError_spdp_v3);
    SavePerformanceData_prefill("main_res_prefill.csv",
                                M_GLOBAL,
                                K_GLOBAL,
                                N_GLOBAL,
                                SPLIT_K,
                                MATRIX_A_PRUNING_PERCENTAGE,
                                milliseconds_cublas,
                                tflops_cublas,
                                milliseconds_flashllm,
                                tflops_flashllm,
                                milliseconds_spinfer,
                                tflops_spinfer,
                                milliseconds_spdp_v3,
                                tflops_spdp_v3);

    save_half_array_to_csv(D_cublas_h, M_GLOBAL, N_GLOBAL, "Y_cublas_spmm_v3_only.csv");
    save_half_array_to_csv(D_flashllm_h, M_GLOBAL, N_GLOBAL, "Y_flashllm_spmm_v3_only.csv");
    save_half_array_to_csv(D_spinfer_h, M_GLOBAL, N_GLOBAL, "Y_spinfer_spmm_v3_only.csv");
    save_half_array_to_csv(D_spdp_v3_h, M_GLOBAL, N_GLOBAL, "Y_spdp_v3_spmm_only.csv");

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    free(D_cublas_h);
    free(D_flashllm_zp_h);
    free(D_flashllm_h);
    free(D_spinfer_zp_h);
    free(D_spinfer_h);
    free(D_spdp_v3_h);
    free(A_h);
    free(B_h);
    free(B_eval_h);
    free(B_spinfer_eval_h);
    free(bitmap_B_cpu);
    free(Compressed_Val_cpu);
    free(bitmap_cpu);
    free(TileOffsets_cpu);
    free(ColInfo_cpu);
    free(NZWeights_flashllm_cpu);
    free(TileOffsets_flashllm_cpu);
    free(Compressed_Val_spinfer_cpu);
    free(TileOffsets_spinfer_local_cpu);
    free(TileOffsets_spinfer_median_cpu);
    free(TileOffsets_spinfer_global_cpu);
    free(bitmap_spinfer_cpu);

    cudaFree(A);
    cudaFree(B_eval);
    cudaFree(B_spinfer);
    cudaFree(D_cublas);
    cudaFree(D_flashllm);
    cudaFree(D_spinfer);
    cudaFree(D_spdp_v3);
    cudaFree(Reduction_Workspace_flashllm);
    cudaFree(Reduction_Workspace_spinfer);
    cudaFree(Reduction_Workspace_spdp_v3);
    cudaFree(Compressed_Val_gpu);
    cudaFree(bitmap_gpu);
    cudaFree(TileOffsets_gpu);
    cudaFree(ColInfo_gpu);
    cudaFree(NZWeights_flashllm_gpu);
    cudaFree(TileOffsets_flashllm_gpu);
    cudaFree(Compressed_Val_spinfer_gpu);
    cudaFree(TileOffsets_spinfer_global_gpu);
    cudaFree(TileOffsets_spinfer_median_gpu);
    cudaFree(bitmap_spinfer_gpu);
    cudaFree(max_nnz_intile_gpu);

    return 0;
}

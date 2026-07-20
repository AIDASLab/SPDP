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

static void apply_threshold_mask_half_ge(__half* output,
                                         const __half* input,
                                         int N,
                                         __half threshold) {
    for (int i = 0; i < N; ++i) {
        const __half abs_val = __float2half(fabsf(__half2float(input[i])));
        output[i] = (abs_val >= threshold) ? input[i] : __float2half(0.0f);
    }
}

static void SavePerformanceData_spdp_v5(const char* filename,
                                        int M,
                                        int K,
                                        int N,
                                        int SplitK,
                                        int SP,
                                        float duration_cublas_tc,
                                        float tflops_cublas_tc,
                                        float duration_spinfer,
                                        float tflops_spinfer,
                                        float duration_spdp_v3,
                                        float tflops_spdp_v3,
                                        float duration_spdp_v5,
                                        float tflops_spdp_v5)
{
    FILE* fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);

    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,SP,Kernel,Role,Duration(ns),TFLOPS\n");
    }

    const float duration_cublas_tc_ns = duration_cublas_tc * 1000000.0f;
    const float duration_spinfer_ns = duration_spinfer * 1000000.0f;
    const float duration_spdp_v3_ns = duration_spdp_v3 * 1000000.0f;
    const float duration_spdp_v5_ns = duration_spdp_v5 * 1000000.0f;

    fprintf(fp, "%d,%d,%d,%d,%d,%s,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            "cuBLAS_TC",
            "baseline",
            duration_cublas_tc_ns,
            tflops_cublas_tc);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            "SpInfer",
            "baseline",
            duration_spinfer_ns,
            tflops_spinfer);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            "SPDP_v3",
            "baseline",
            duration_spdp_v3_ns,
            tflops_spdp_v3);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            "SPDP_v5",
            "reference",
            duration_spdp_v5_ns,
            tflops_spdp_v5);

    fclose(fp);
}

int main(int argc, char** argv)
{
    if (argc != 7) {
        printf("Wrong Inputs! Correct input format: ./spmm_test_spdp_v5 M K N SP DP SplitK\n");
        return -1;
    }

    const int M_GLOBAL                    = atoi(argv[1]);
    const int K_GLOBAL                    = atoi(argv[2]);
    const int N_GLOBAL                    = atoi(argv[3]);
    const int MATRIX_A_PRUNING_PERCENTAGE = atoi(argv[4]);
    const int DYNAMIC_SPARSITY            = atoi(argv[5]);
    const int SPLIT_K                     = atoi(argv[6]);

    if (M_GLOBAL <= 0 || K_GLOBAL <= 0 || N_GLOBAL <= 0 || SPLIT_K <= 0) {
        printf("Invalid argument: M, K, N, SplitK must be positive.\n");
        return -1;
    }
    if (N_GLOBAL != 1) {
        printf("spmm_test_spdp_v5 supports N==1 only. (N=%d)\n", N_GLOBAL);
        return -1;
    }
    if ((M_GLOBAL % TILE_M_V3) != 0 || (K_GLOBAL % TILE_K_V3) != 0) {
        printf("Invalid shape for SPDP_v3/v5: M must be multiple of %d and K must be multiple of %d. (M=%d, K=%d)\n",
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

    const int NumKBlock = K_GLOBAL / TILE_K_V3;
    if (SPLIT_K > NumKBlock) {
        printf("Invalid SplitK: SplitK(%d) must satisfy 1 <= SplitK <= NumKBlock(%d).\n",
               SPLIT_K,
               NumKBlock);
        return -1;
    }

    printf("Now SP=%d, DP=%d, (M,N,K)=(%d, %d, %d) SK=%d, WARM_UP=%d, BENCH=%d\n",
           MATRIX_A_PRUNING_PERCENTAGE,
           DYNAMIC_SPARSITY,
           M_GLOBAL,
           N_GLOBAL,
           K_GLOBAL,
           SPLIT_K,
           WARM_UP_ITERATION,
           BENCHMARK_ITERATION);
    printf("Baseline kernels: cuBLAS_TC, SpInfer, SPDP_v3 (SPDP_v5 is reference-only)\n");

    cublasStatus_t cublas_status;
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    half* A_h = nullptr;               // row-major [M x K]
    half* B_h = nullptr;               // column-major [K x N_GLOBAL_ZP]
    half* B_raw_h = nullptr;           // column-major [K x N]
    half* B_eval_h = nullptr;          // column-major [K x N]
    half* B_spinfer_eval_h = nullptr;  // column-major [K x N_GLOBAL_ZP]

    half* A = nullptr;
    half* B_raw = nullptr;
    half* B_eval = nullptr;
    half* B_spinfer = nullptr;
    half* D_cublas = nullptr;
    half* D_spinfer = nullptr;
    half* D_spdp_v3 = nullptr;
    half* D_spdp_v5 = nullptr;
    half* Reduction_Workspace_spinfer = nullptr;
    half* Reduction_Workspace_spdp_v3 = nullptr;
    half* Reduction_Workspace_spdp_v5 = nullptr;
    uint16_t* bitmap_B_workspace_v5 = nullptr;

    const int N_GLOBAL_ZP = (N_GLOBAL > 8) ? N_GLOBAL : 8;
    A_h = (half*)malloc(sizeof(half) * M_GLOBAL * K_GLOBAL);
    B_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    B_raw_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    B_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    B_spinfer_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    if (A_h == nullptr || B_h == nullptr || B_raw_h == nullptr
        || B_eval_h == nullptr || B_spinfer_eval_h == nullptr) {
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

    memcpy(B_raw_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL);
    memcpy(B_eval_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL);
    memcpy(B_spinfer_eval_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);

    half threshold = __float2half(0.0f);
    uint64_t* bitmap_B_cpu = nullptr;
    threshold = InitInputBitmap_CST_BM(&bitmap_B_cpu, B_h, K_GLOBAL, DYNAMIC_SPARSITY);
    apply_threshold_mask_half_ge(B_eval_h, B_h, K_GLOBAL, threshold);
    apply_threshold_mask_half_ge(B_spinfer_eval_h, B_h, K_GLOBAL, threshold);

    checkCudaError(cudaMalloc(&A, sizeof(half) * M_GLOBAL * K_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_raw, sizeof(half) * K_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_eval, sizeof(half) * K_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_spinfer, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_cublas, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&D_spinfer, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&D_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spinfer, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_B_workspace_v5, sizeof(uint16_t) * NumKBlock), __LINE__);

    checkCudaMemcpy(A, A_h, sizeof(half) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_raw, B_raw_h, sizeof(half) * K_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_eval, B_eval_h, sizeof(half) * K_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_spinfer,
                    B_spinfer_eval_h,
                    sizeof(half) * K_GLOBAL * N_GLOBAL_ZP,
                    cudaMemcpyHostToDevice,
                    __LINE__);

    cudaMemset(D_cublas, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(D_spinfer, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    cudaMemset(D_spdp_v3, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(D_spdp_v5, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(Reduction_Workspace_spinfer, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K);
    cudaMemset(Reduction_Workspace_spdp_v3, 0, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K);
    cudaMemset(Reduction_Workspace_spdp_v5, 0, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K);
    cudaMemset(bitmap_B_workspace_v5, 0, sizeof(uint16_t) * NumKBlock);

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

    uint32_t* ColOffsetPacked_cpu = nullptr;
    uint32_t* ColIDPacked_cpu = nullptr;
    if (BuildColMetaV4FromV3ColInfo(TileOffsets_cpu,
                                    ColInfo_cpu,
                                    num_tiles,
                                    &ColOffsetPacked_cpu,
                                    &ColIDPacked_cpu)
        != 0) {
        printf("BuildColMetaV4FromV3ColInfo failed.\n");
        return -1;
    }

    const int val_count = TileOffsets_cpu[num_tiles];
    const int val_count_alloc = (val_count > 0) ? val_count : 1;
    const int num_bitmap = (M_GLOBAL * K_GLOBAL) / BM_SIZE;

    printf("Prepared SPDP v3/v5 metadata: num_tiles=%d, val_count=%d, per_grouping=%d\n",
           num_tiles,
           val_count,
           per_grouping ? 1 : 0);

    half* Compressed_Val_gpu = nullptr;
    uint64_t* bitmap_gpu = nullptr;
    int* TileOffsets_gpu = nullptr;
    uint32_t* ColInfo_gpu = nullptr;
    uint32_t* ColOffsetPacked_gpu = nullptr;
    uint32_t* ColIDPacked_gpu = nullptr;

    checkCudaError(cudaMalloc(&Compressed_Val_gpu, sizeof(half) * val_count_alloc), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_gpu, sizeof(uint64_t) * num_bitmap), __LINE__);
    checkCudaError(cudaMalloc(&TileOffsets_gpu, sizeof(int) * (num_tiles + 1)), __LINE__);
    checkCudaError(cudaMalloc(&ColInfo_gpu, sizeof(uint32_t) * num_tiles * TILE_K_V3), __LINE__);
    checkCudaError(cudaMalloc(&ColOffsetPacked_gpu, sizeof(uint32_t) * num_tiles * (TILE_K_V3 / 2)), __LINE__);
    checkCudaError(cudaMalloc(&ColIDPacked_gpu, sizeof(uint32_t) * num_tiles * 64), __LINE__);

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
    checkCudaMemcpy(ColOffsetPacked_gpu,
                    ColOffsetPacked_cpu,
                    sizeof(uint32_t) * num_tiles * (TILE_K_V3 / 2),
                    cudaMemcpyHostToDevice,
                    __LINE__);
    checkCudaMemcpy(ColIDPacked_gpu,
                    ColIDPacked_cpu,
                    sizeof(uint32_t) * num_tiles * 64,
                    cudaMemcpyHostToDevice,
                    __LINE__);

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

    // ===== cuBLAS_TC baseline =====
    cublasHandle_t handle;
    cublasCreate(&handle);
    cublasSetStream(handle, 0);
    cublas_status = cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH);
    checkCublasError(cublas_status, __LINE__);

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

    float milliseconds_cublas_tc = 0.0f;
    cudaEventElapsedTime(&milliseconds_cublas_tc, start, stop);
    milliseconds_cublas_tc /= BENCHMARK_ITERATION;
    float tflops_cublas_tc = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                                 / (milliseconds_cublas_tc / 1000.0))
                             / 1e12;

    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), __LINE__);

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

    // ===== SPDP_v3 =====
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
                              SPLIT_K,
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
                              SPLIT_K,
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

    // ===== SPDP_v5 (reference-only row) =====
    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        col_hgemv_launcher_v5(stream,
                              Compressed_Val_gpu,
                              TileOffsets_gpu,
                              ColOffsetPacked_gpu,
                              ColIDPacked_gpu,
                              threshold,
                              bitmap_gpu,
                              B_raw,
                              bitmap_B_workspace_v5,
                              D_spdp_v5,
                              Reduction_Workspace_spdp_v5,
                              M_GLOBAL,
                              K_GLOBAL,
                              SPLIT_K,
                              A);
    }
    cudaEventRecord(start, stream);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        col_hgemv_launcher_v5(stream,
                              Compressed_Val_gpu,
                              TileOffsets_gpu,
                              ColOffsetPacked_gpu,
                              ColIDPacked_gpu,
                              threshold,
                              bitmap_gpu,
                              B_raw,
                              bitmap_B_workspace_v5,
                              D_spdp_v5,
                              Reduction_Workspace_spdp_v5,
                              M_GLOBAL,
                              K_GLOBAL,
                              SPLIT_K,
                              A);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    checkLastCudaError(__LINE__);

    float milliseconds_spdp_v5 = 0.0f;
    cudaEventElapsedTime(&milliseconds_spdp_v5, start, stop);
    milliseconds_spdp_v5 /= BENCHMARK_ITERATION;
    float tflops_spdp_v5 = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                               / (milliseconds_spdp_v5 / 1000.0))
                           / 1e12;

    half* D_cublas_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_spinfer_zp_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    half* D_spinfer_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_spdp_v3_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    half* D_spdp_v5_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    if (D_cublas_h == nullptr || D_spinfer_zp_h == nullptr || D_spinfer_h == nullptr ||
        D_spdp_v3_h == nullptr || D_spdp_v5_h == nullptr) {
        printf("Error in CPU malloc for outputs.\n");
        return -1;
    }

    checkCudaMemcpy(D_cublas_h, D_cublas, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);
    checkCudaMemcpy(D_spinfer_zp_h,
                    D_spinfer,
                    sizeof(half) * M_GLOBAL * N_GLOBAL_ZP,
                    cudaMemcpyDeviceToHost,
                    __LINE__);
    checkCudaMemcpy(D_spdp_v3_h, D_spdp_v3, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);
    checkCudaMemcpy(D_spdp_v5_h, D_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);

    for (int col = 0; col < N_GLOBAL; ++col) {
        memcpy(D_spinfer_h + (size_t)col * M_GLOBAL,
               D_spinfer_zp_h + (size_t)col * M_GLOBAL,
               sizeof(half) * M_GLOBAL);
    }

    double totalError_spinfer = ComputeTotalError(D_cublas_h, D_spinfer_h, M_GLOBAL, N_GLOBAL);
    double totalError_spdp_v3 = ComputeTotalError(D_cublas_h, D_spdp_v3_h, M_GLOBAL, N_GLOBAL);
    double totalError_spdp_v5 = ComputeTotalError(D_cublas_h, D_spdp_v5_h, M_GLOBAL, N_GLOBAL);

    PrintPerformance("cuBLAS_TC", milliseconds_cublas_tc, tflops_cublas_tc, 0.0);
    PrintPerformance("SpInfer", milliseconds_spinfer, tflops_spinfer, totalError_spinfer);
    PrintPerformance("SPDP_v3", milliseconds_spdp_v3, tflops_spdp_v3, totalError_spdp_v3);
    PrintPerformance("SPDP_v5_ref", milliseconds_spdp_v5, tflops_spdp_v5, totalError_spdp_v5);

    SavePerformanceData_spdp_v5("main_res_spdp_v5.csv",
                                M_GLOBAL,
                                K_GLOBAL,
                                N_GLOBAL,
                                SPLIT_K,
                                MATRIX_A_PRUNING_PERCENTAGE,
                                milliseconds_cublas_tc,
                                tflops_cublas_tc,
                                milliseconds_spinfer,
                                tflops_spinfer,
                                milliseconds_spdp_v3,
                                tflops_spdp_v3,
                                milliseconds_spdp_v5,
                                tflops_spdp_v5);

    save_half_array_to_csv(D_cublas_h, M_GLOBAL, N_GLOBAL, "Y_cublas_spdp_v5.csv");
    save_half_array_to_csv(D_spinfer_h, M_GLOBAL, N_GLOBAL, "Y_spinfer_spdp_v5.csv");
    save_half_array_to_csv(D_spdp_v3_h, M_GLOBAL, N_GLOBAL, "Y_spdp_v3_spdp_v5.csv");
    save_half_array_to_csv(D_spdp_v5_h, M_GLOBAL, N_GLOBAL, "Y_spdp_v5.csv");

    cublasDestroy(handle);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    free(D_cublas_h);
    free(D_spinfer_zp_h);
    free(D_spinfer_h);
    free(D_spdp_v3_h);
    free(D_spdp_v5_h);
    free(A_h);
    free(B_h);
    free(B_raw_h);
    free(B_eval_h);
    free(B_spinfer_eval_h);
    free(bitmap_B_cpu);
    free(Compressed_Val_cpu);
    free(bitmap_cpu);
    free(TileOffsets_cpu);
    free(ColInfo_cpu);
    free(ColOffsetPacked_cpu);
    free(ColIDPacked_cpu);
    free(Compressed_Val_spinfer_cpu);
    free(TileOffsets_spinfer_local_cpu);
    free(TileOffsets_spinfer_median_cpu);
    free(TileOffsets_spinfer_global_cpu);
    free(bitmap_spinfer_cpu);

    cudaFree(A);
    cudaFree(B_raw);
    cudaFree(B_eval);
    cudaFree(B_spinfer);
    cudaFree(D_cublas);
    cudaFree(D_spinfer);
    cudaFree(D_spdp_v3);
    cudaFree(D_spdp_v5);
    cudaFree(Reduction_Workspace_spinfer);
    cudaFree(Reduction_Workspace_spdp_v3);
    cudaFree(Reduction_Workspace_spdp_v5);
    cudaFree(bitmap_B_workspace_v5);
    cudaFree(Compressed_Val_gpu);
    cudaFree(bitmap_gpu);
    cudaFree(TileOffsets_gpu);
    cudaFree(ColInfo_gpu);
    cudaFree(ColOffsetPacked_gpu);
    cudaFree(ColIDPacked_gpu);
    cudaFree(Compressed_Val_spinfer_gpu);
    cudaFree(TileOffsets_spinfer_global_gpu);
    cudaFree(TileOffsets_spinfer_median_gpu);
    cudaFree(bitmap_spinfer_gpu);
    cudaFree(max_nnz_intile_gpu);

    return 0;
}

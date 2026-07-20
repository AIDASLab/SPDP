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

static void SavePerformanceData_spdp_v5_only(const char* filename,
                                             int M,
                                             int K,
                                             int N,
                                             int SplitK,
                                             int SP,
                                             int DP,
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
        fprintf(fp, "M,K,N,SplitK,SP,DP,Kernel,Duration(ns),TFLOPS\n");
    }

    const float duration_spdp_v5_ns = duration_spdp_v5 * 1000000.0f;
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            DP,
            "SPDP_v5",
            duration_spdp_v5_ns,
            tflops_spdp_v5);

    fclose(fp);
}

int main(int argc, char** argv)
{
    if (argc != 7) {
        printf("Wrong Inputs! Correct input format: ./spmm_test_spdp_v5_only M K N SP DP SplitK\n");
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
        printf("spmm_test_spdp_v5_only supports N==1 only. (N=%d)\n", N_GLOBAL);
        return -1;
    }
    if ((M_GLOBAL % TILE_M_V3) != 0 || (K_GLOBAL % TILE_K_V3) != 0) {
        printf("Invalid shape for SPDP_v5: M must be multiple of %d and K must be multiple of %d. (M=%d, K=%d)\n",
               TILE_M_V3,
               TILE_K_V3,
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
    printf("Kernel under test: SPDP_v5 only\n");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    half* A_h = nullptr;
    half* B_h = nullptr;
    half* B_raw_h = nullptr;
    half* B_eval_h = nullptr;

    half* A = nullptr;
    half* B_raw = nullptr;
    half* D_spdp_v5 = nullptr;
    half* Reduction_Workspace_spdp_v5 = nullptr;
    uint16_t* bitmap_B_workspace = nullptr;

    const int N_GLOBAL_ZP = (N_GLOBAL > 8) ? N_GLOBAL : 8;
    A_h = (half*)malloc(sizeof(half) * M_GLOBAL * K_GLOBAL);
    B_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    B_raw_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    B_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL);
    if (A_h == nullptr || B_h == nullptr || B_raw_h == nullptr || B_eval_h == nullptr) {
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

    half threshold = __float2half(0.0f);
    uint64_t* bitmap_B_cpu = nullptr;
    threshold = InitInputBitmap_CST_BM(&bitmap_B_cpu, B_h, K_GLOBAL, DYNAMIC_SPARSITY);
    apply_threshold_mask_half_ge(B_eval_h, B_raw_h, K_GLOBAL, threshold);

    checkCudaError(cudaMalloc(&A, sizeof(half) * M_GLOBAL * K_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_raw, sizeof(half) * K_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&D_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_B_workspace, sizeof(uint16_t) * NumKBlock), __LINE__);

    checkCudaMemcpy(A, A_h, sizeof(half) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_raw, B_raw_h, sizeof(half) * K_GLOBAL * N_GLOBAL, cudaMemcpyHostToDevice, __LINE__);

    cudaMemset(D_spdp_v5, 0, sizeof(half) * M_GLOBAL * N_GLOBAL);
    cudaMemset(Reduction_Workspace_spdp_v5, 0, sizeof(half) * M_GLOBAL * N_GLOBAL * SPLIT_K);
    cudaMemset(bitmap_B_workspace, 0, sizeof(uint16_t) * NumKBlock);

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

    printf("Prepared SPDP v5 metadata: num_tiles=%d, val_count=%d, per_grouping=%d\n",
           num_tiles,
           val_count,
           per_grouping ? 1 : 0);

    half* Compressed_Val_gpu = nullptr;
    uint64_t* bitmap_gpu = nullptr;
    int* TileOffsets_gpu = nullptr;
    uint32_t* ColOffsetPacked_gpu = nullptr;
    uint32_t* ColIDPacked_gpu = nullptr;

    checkCudaError(cudaMalloc(&Compressed_Val_gpu, sizeof(half) * val_count_alloc), __LINE__);
    checkCudaError(cudaMalloc(&bitmap_gpu, sizeof(uint64_t) * num_bitmap), __LINE__);
    checkCudaError(cudaMalloc(&TileOffsets_gpu, sizeof(int) * (num_tiles + 1)), __LINE__);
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

    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), __LINE__);

    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        col_hgemv_launcher_v5(stream,
                              Compressed_Val_gpu,
                              TileOffsets_gpu,
                              ColOffsetPacked_gpu,
                              ColIDPacked_gpu,
                              threshold,
                              bitmap_gpu,
                              B_raw,
                              bitmap_B_workspace,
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
                              bitmap_B_workspace,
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

    PrintPerformance("SPDP_v5", milliseconds_spdp_v5, tflops_spdp_v5, 0.0);

    SavePerformanceData_spdp_v5_only("main_res_spdp_v5_only.csv",
                                     M_GLOBAL,
                                     K_GLOBAL,
                                     N_GLOBAL,
                                     SPLIT_K,
                                     MATRIX_A_PRUNING_PERCENTAGE,
                                     DYNAMIC_SPARSITY,
                                     milliseconds_spdp_v5,
                                     tflops_spdp_v5);

    half* D_spdp_v5_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    if (D_spdp_v5_h != nullptr) {
        checkCudaMemcpy(D_spdp_v5_h, D_spdp_v5, sizeof(half) * M_GLOBAL * N_GLOBAL, cudaMemcpyDeviceToHost, __LINE__);
        save_half_array_to_csv(D_spdp_v5_h, M_GLOBAL, N_GLOBAL, "Y_spdp_v5_only.csv");
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    free(A_h);
    free(B_h);
    free(B_raw_h);
    free(B_eval_h);
    free(bitmap_B_cpu);
    free(Compressed_Val_cpu);
    free(bitmap_cpu);
    free(TileOffsets_cpu);
    free(ColInfo_cpu);
    free(ColOffsetPacked_cpu);
    free(ColIDPacked_cpu);
    free(D_spdp_v5_h);

    cudaFree(A);
    cudaFree(B_raw);
    cudaFree(D_spdp_v5);
    cudaFree(Reduction_Workspace_spdp_v5);
    cudaFree(bitmap_B_workspace);
    cudaFree(Compressed_Val_gpu);
    cudaFree(bitmap_gpu);
    cudaFree(TileOffsets_gpu);
    cudaFree(ColOffsetPacked_gpu);
    cudaFree(ColIDPacked_gpu);

    return 0;
}

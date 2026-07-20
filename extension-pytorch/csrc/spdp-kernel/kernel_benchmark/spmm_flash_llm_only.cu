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
#include <stdlib.h>
#include <string.h>

#include "SpMM_API.cuh"

static void SavePerformanceData_flash_llm_only(const char* filename,
                                               int M,
                                               int K,
                                               int N,
                                               int SplitK,
                                               int SP,
                                               float duration_flash_llm,
                                               float tflops_flash_llm)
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
        fprintf(fp, "M,K,N,SplitK,SP,Kernel,Duration(ns),TFLOPS\n");
    }

    const float duration_flash_llm_ns = duration_flash_llm * 1000000.0f;
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M,
            K,
            N,
            SplitK,
            SP,
            "Flash-LLM",
            duration_flash_llm_ns,
            tflops_flash_llm);

    fclose(fp);
}

int main(int argc, char** argv)
{
    if (argc != 7) {
        printf("Wrong Inputs! Correct input format: ./spmm_flash_llm_only M K N SP DP SplitK\n");
        return -1;
    }

    const int M_GLOBAL                    = atoi(argv[1]);
    const int K_GLOBAL                    = atoi(argv[2]);
    const int N_GLOBAL                    = atoi(argv[3]);
    const int MATRIX_A_PRUNING_PERCENTAGE = atoi(argv[4]);
    const int DYNAMIC_SPARSITY            = atoi(argv[5]);
    const int SPLIT_K                     = atoi(argv[6]);

    constexpr int FLASH_TILE_M = 128;
    constexpr int FLASH_TILE_K = 64;

    if (M_GLOBAL <= 0 || K_GLOBAL <= 0 || N_GLOBAL <= 0 || SPLIT_K <= 0) {
        printf("Invalid argument: M, K, N, SplitK must be positive.\n");
        return -1;
    }
    if (N_GLOBAL != 1) {
        printf("spmm_flash_llm_only supports N==1 only. (N=%d)\n", N_GLOBAL);
        return -1;
    }
    if ((M_GLOBAL % FLASH_TILE_M) != 0 || (K_GLOBAL % FLASH_TILE_K) != 0) {
        printf("Invalid shape for Flash-LLM: M must be multiple of %d and K must be multiple of %d. (M=%d, K=%d)\n",
               FLASH_TILE_M,
               FLASH_TILE_K,
               M_GLOBAL,
               K_GLOBAL);
        return -1;
    }

    const int NumKBlock = K_GLOBAL / FLASH_TILE_K;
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
    printf("Kernel under test: Flash-LLM only\n");

    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    half* A_h = nullptr;
    half* B_h = nullptr;
    half* B_eval_h = nullptr;

    half* A = nullptr;
    half* B_eval = nullptr;
    half* D_flash_llm = nullptr;
    half* Reduction_Workspace_flash_llm = nullptr;

    const int N_GLOBAL_ZP = (N_GLOBAL > 8) ? N_GLOBAL : 8;
    A_h = (half*)malloc(sizeof(half) * M_GLOBAL * K_GLOBAL);
    B_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    B_eval_h = (half*)malloc(sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
    if (A_h == nullptr || B_h == nullptr || B_eval_h == nullptr) {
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

    memcpy(B_eval_h, B_h, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);

    uint64_t* bitmap_B_cpu = nullptr;
    if (N_GLOBAL == 1) {
        InitInputBitmap_CST_BM(&bitmap_B_cpu, B_h, K_GLOBAL, DYNAMIC_SPARSITY);
        memset(B_eval_h, 0, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP);
        apply_bitmap_mask_half(B_eval_h, B_h, K_GLOBAL, bitmap_B_cpu);
    }

    checkCudaError(cudaMalloc(&A, sizeof(half) * M_GLOBAL * K_GLOBAL), __LINE__);
    checkCudaError(cudaMalloc(&B_eval, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&D_flash_llm, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP), __LINE__);
    checkCudaError(cudaMalloc(&Reduction_Workspace_flash_llm, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K), __LINE__);

    checkCudaMemcpy(A, A_h, sizeof(half) * M_GLOBAL * K_GLOBAL, cudaMemcpyHostToDevice, __LINE__);
    checkCudaMemcpy(B_eval, B_eval_h, sizeof(half) * K_GLOBAL * N_GLOBAL_ZP, cudaMemcpyHostToDevice, __LINE__);

    cudaMemset(D_flash_llm, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    cudaMemset(Reduction_Workspace_flash_llm, 0, sizeof(half) * M_GLOBAL * N_GLOBAL_ZP * SPLIT_K);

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
    const int nnz_flashllm = TileOffsets_flashllm_cpu[num_offsets_flashllm - 1] * 4;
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

    cudaStream_t stream;
    checkCudaError(cudaStreamCreate(&stream), __LINE__);

    for (int i = 0; i < WARM_UP_ITERATION; i++) {
        checkCudaError(flash_llm_utils::SpMM_SplitK_API(stream,
                                                        A,
                                                        reinterpret_cast<uint4*>(NZWeights_flashllm_gpu),
                                                        TileOffsets_flashllm_gpu,
                                                        B_eval,
                                                        D_flash_llm,
                                                        M_GLOBAL,
                                                        N_GLOBAL_ZP,
                                                        K_GLOBAL,
                                                        Reduction_Workspace_flash_llm,
                                                        SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(start, stream);
    for (int i = 0; i < BENCHMARK_ITERATION; i++) {
        checkCudaError(flash_llm_utils::SpMM_SplitK_API(stream,
                                                        A,
                                                        reinterpret_cast<uint4*>(NZWeights_flashllm_gpu),
                                                        TileOffsets_flashllm_gpu,
                                                        B_eval,
                                                        D_flash_llm,
                                                        M_GLOBAL,
                                                        N_GLOBAL_ZP,
                                                        K_GLOBAL,
                                                        Reduction_Workspace_flash_llm,
                                                        SPLIT_K),
                       __LINE__);
    }
    cudaEventRecord(stop, stream);
    cudaEventSynchronize(stop);
    checkLastCudaError(__LINE__);

    float milliseconds_flash_llm = 0.0f;
    cudaEventElapsedTime(&milliseconds_flash_llm, start, stop);
    milliseconds_flash_llm /= BENCHMARK_ITERATION;
    float tflops_flash_llm = static_cast<double>((static_cast<double>(M_GLOBAL) * N_GLOBAL * K_GLOBAL * 2)
                                                 / (milliseconds_flash_llm / 1000.0))
                             / 1e12;

    PrintPerformance("Flash-LLM", milliseconds_flash_llm, tflops_flash_llm, 0.0);

    SavePerformanceData_flash_llm_only("main_res_flash_llm_only.csv",
                                       M_GLOBAL,
                                       K_GLOBAL,
                                       N_GLOBAL,
                                       SPLIT_K,
                                       MATRIX_A_PRUNING_PERCENTAGE,
                                       milliseconds_flash_llm,
                                       tflops_flash_llm);

    half* D_flash_llm_zp_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL_ZP);
    half* D_flash_llm_h = (half*)malloc(sizeof(half) * M_GLOBAL * N_GLOBAL);
    if (D_flash_llm_zp_h != nullptr && D_flash_llm_h != nullptr) {
        checkCudaMemcpy(D_flash_llm_zp_h,
                        D_flash_llm,
                        sizeof(half) * M_GLOBAL * N_GLOBAL_ZP,
                        cudaMemcpyDeviceToHost,
                        __LINE__);
        for (int col = 0; col < N_GLOBAL; ++col) {
            memcpy(D_flash_llm_h + (size_t)col * M_GLOBAL,
                   D_flash_llm_zp_h + (size_t)col * M_GLOBAL,
                   sizeof(half) * M_GLOBAL);
        }
        save_half_array_to_csv(D_flash_llm_h, M_GLOBAL, N_GLOBAL, "Y_flash_llm_only.csv");
    }

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaStreamDestroy(stream);

    free(A_h);
    free(B_h);
    free(B_eval_h);
    free(bitmap_B_cpu);
    free(NZWeights_flashllm_cpu);
    free(TileOffsets_flashllm_cpu);
    free(D_flash_llm_zp_h);
    free(D_flash_llm_h);

    cudaFree(A);
    cudaFree(B_eval);
    cudaFree(D_flash_llm);
    cudaFree(Reduction_Workspace_flash_llm);
    cudaFree(NZWeights_flashllm_gpu);
    cudaFree(TileOffsets_flashllm_gpu);

    return 0;
}

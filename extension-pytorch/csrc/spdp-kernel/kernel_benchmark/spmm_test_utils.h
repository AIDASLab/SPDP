/***************************************************************************
 * Copyright 2025 The SpInfer Authors. All rights reserved.
 * Copyright 2023 The FLash-LLM Authors. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required tile_m applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/
#include <iostream>
#include <vector>
#include <tuple>
#include <set>
#include <iomanip>
#include <algorithm> 
#include <fstream>
#include <cublas_v2.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cusparse_v2.h>

#include <assert.h>
#include <random>
#include <unordered_set>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <numeric>

// Performance Benchmark
#ifndef WARM_UP_ITERATION
#define WARM_UP_ITERATION 10
#endif

#ifndef BENCHMARK_ITERATION
#define BENCHMARK_ITERATION 100
#endif

#ifdef USE_CUSPARSE
#define CUSPARSE_ITERATION 10
#endif
//spdp macro
#define BM_SIZE 64
#define ALIGN_SIZE 16
#define TILE_M_V3 256
#define TILE_K_V3 16

void checkCublasError(cublasStatus_t status, int line)
{
    if (status != CUBLAS_STATUS_SUCCESS) {
        printf("Cublas Error at line %d, Error Code: %d\n", line, status);
        exit(EXIT_FAILURE);
    }
}

#define CHECK_CUSPARSE(func)                                                                                           \
    {                                                                                                                  \
        cusparseStatus_t status = (func);                                                                              \
        if (status != CUSPARSE_STATUS_SUCCESS) {                                                                       \
            printf("CUSPARSE API failed at line %d with error: %s (%d)\n",                                             \
                   __LINE__,                                                                                           \
                   cusparseGetErrorString(status),                                                                     \
                   status);                                                                                            \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    }
#define CHECK_CUDA(func)                                                                                               \
    {                                                                                                                  \
        cudaError_t status = (func);                                                                                   \
        if (status != cudaSuccess) {                                                                                   \
            printf("CUDA API failed at line %d with error: %s (%d)\n", __LINE__, cudaGetErrorString(status), status);  \
            exit(EXIT_FAILURE);                                                                                        \
        }                                                                                                              \
    }


#define CUDA_CALL(code)                                                                                                \
    do {                                                                                                               \
        cudaError_t status = code;                                                                                     \
        std::string err    = cudaGetErrorString(status);                                                               \
        CHECK_EQ(status, cudaSuccess) << "CUDA Error: " << err;                                                        \
    } while (0)

void checkCudaError(cudaError_t error, int line)
{
    if (error != cudaSuccess) {
        printf("Cuda Error at line %d, Error Code: %d\n", line, error);
        exit(EXIT_FAILURE);
    }
}

void checkLastCudaError(int line)
{
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("Last Cuda Error Detected at line: %d, Error: %s.\n", line, cudaGetErrorString(error));
        exit(EXIT_FAILURE);
    }
}

__host__ void
init_host_matrices(half* a, half* b, int M_GLOBAL, int K_GLOBAL, int N_GLOBAL, int MATRIX_A_PRUNING_PERCENTAGE)
{
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < K_GLOBAL; j++) {
            int r = rand() % 100;
            if (r >= MATRIX_A_PRUNING_PERCENTAGE)
                a[j + i * K_GLOBAL] = __float2half_rn(static_cast<float>((rand() % 5)) / 5 - 0.5f);
            else
                a[j + i * K_GLOBAL] = __float2half_rn(0.0f);
        }
    }
    for (int i = 0; i < N_GLOBAL * K_GLOBAL; i++)
        b[i] = __float2half_rn(static_cast<float>((rand() % 5)) / 5 - 0.5f);
}

__host__ void
init_host_matrices_zp(
    half* a, half* b,
    int M_GLOBAL, int K_GLOBAL, int N_GLOBAL, int N_GLOBAL_ZP,
    int MATRIX_A_PRUNING_PERCENTAGE,
    const unsigned int /*tile_k*/,
    const unsigned int /*tile_m*/)
{
#ifdef FIXED_SEED
    printf("[Warning] Fixed seed enabled\n");
    unsigned int seed = 42; 
    std::mt19937 gen(seed);
#else
    std::random_device rd;
    std::mt19937 gen(rd());
#endif

    // Value distribution for non-zero entries in A and for B initialization
    std::uniform_real_distribution<float> val_dist(-0.5f, 0.5f);
    // Bernoulli-like selector for sparsity in A (keep with probability p_keep)
    const float p_keep = (100.0f - (float)MATRIX_A_PRUNING_PERCENTAGE) / 100.0f;
    std::uniform_real_distribution<float> keep_dist(0.0f, 1.0f);

    // ===== Initialize matrix A (row-major MxK) with global uniform sparsity =====
    // Each element is independently set to non-zero with probability p_keep.
    int zeros = 0;
    for (int r = 0; r < M_GLOBAL; ++r) {
        half* row_base = a + (size_t)r * K_GLOBAL;
        for (int c = 0; c < K_GLOBAL; ++c) {
            if (keep_dist(gen) < p_keep) {
                float v = val_dist(gen);
                row_base[c] = __float2half_rn(v);
            } else {
                row_base[c] = __float2half_rn(0.0f);
                ++zeros;
            }
        }
    }

    // ===== Initialize matrix B (column-major KxN_GLOBAL_ZP) =====
    // Step 1: zero-fill entire buffer (this also zeroes padding columns)
    memset(b, 0, (size_t)N_GLOBAL_ZP * K_GLOBAL * sizeof(half));

    // Step 2: fill only the first N_GLOBAL columns with random values
    // - If N_GLOBAL == 1: only column 0 is filled; columns 1..7 remain zero (padding).
    // - If N_GLOBAL >= 8: N_GLOBAL_ZP == N_GLOBAL; all columns are filled.
    for (int n = 0; n < N_GLOBAL; ++n) {
        half* col_base = b + (size_t)n * K_GLOBAL;  // column-major stride
        for (int k = 0; k < K_GLOBAL; ++k) {
            float v = val_dist(gen);
            col_base[k] = __float2half_rn(v);
        }
    }

    // Report exact sparsity for A
    const float exact_sparsity = (float)zeros / (float)(M_GLOBAL * K_GLOBAL);
    printf("Exact sparsity (A): %f, Target sparsity: %d%%, zeros: %d\n",
           exact_sparsity, MATRIX_A_PRUNING_PERCENTAGE, zeros);
}


// //v2 : Tile per-grouping(uncompleted, TODO)
// __host__ void
// init_host_matrices_csc_b(
//     half* a, half* b,
//     int M_GLOBAL, int K_GLOBAL, int N_GLOBAL, int N_GLOBAL_ZP,
//     int MATRIX_A_PRUNING_PERCENTAGE,
//     const unsigned int tile_k,
//     const unsigned int tile_m)
// {
// #ifdef FIXED_SEED
//     printf("[Warning]Fixed seed enabled");
//     unsigned int seed = 42; 
//     std::mt19937 gen(seed);
// #else
//     std::random_device rd;
//     std::mt19937 gen(rd());
// #endif

//     std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

//     const int tile_rows = M_GLOBAL / tile_m;
//     const int tile_cols = K_GLOBAL / tile_k;

//     int tile_nnz_baseline = -1;
//     int zeros = 0;
//     bool per_grouping = true;

//     // MIN-CHANGE: Reuse buffers for partial shuffle and O(1) mask lookup
//     const int TILE_ELEMS = (int)(tile_k * tile_m);
//     std::vector<int> idx(TILE_ELEMS);              // indices 0..TILE_ELEMS-1
//     std::vector<uint8_t> mask(TILE_ELEMS, 0);      // binary mask
//     std::iota(idx.begin(), idx.end(), 0);

//     for (int block_row = 0; block_row < tile_rows; block_row++) {
//         for (int block_col = 0; block_col < tile_cols; block_col++) {
//             // target nnz per tile
//             const int tile_nnz_target = (int)(TILE_ELEMS * (100 - MATRIX_A_PRUNING_PERCENTAGE) / 100);

//             // MIN-CHANGE: partial shuffle to select only k indices (O(k))
//             const int k = tile_nnz_target;
//             for (int i = 0; i < k; ++i) {
//                 std::uniform_int_distribution<int> dis(i, TILE_ELEMS - 1);
//                 int j = dis(gen);
//                 std::swap(idx[i], idx[j]);
//             }
//             // Reset mask and set the chosen k indices
//             if (!mask.empty()) memset(mask.data(), 0, (size_t)TILE_ELEMS * sizeof(uint8_t));
//             for (int i = 0; i < k; ++i) mask[(size_t)idx[i]] = 1;

//             if (tile_nnz_baseline == -1) tile_nnz_baseline = k;
//             if (k != tile_nnz_baseline) {
//                 printf("Tile per-grouping failed! pos=(%d, %d), current_nnz=%d, baseline_nnz=%d\n",
//                        block_row, block_col, k, tile_nnz_baseline);
//                 per_grouping = false;
//             }

//             // pointer to the start of this tile
//             half* tile_base = a + (size_t)block_row * tile_m * K_GLOBAL + (size_t)block_col * tile_k;

//             // MIN-CHANGE (a): Fill the tile region with zeros in one pass
//             for (int r = 0; r < (int)tile_m; ++r) {
//                 memset(tile_base + (size_t)r * K_GLOBAL, 0, (size_t)tile_k * sizeof(half));
//             }

//             // MIN-CHANGE (b): Write only the k non-zero positions
//             for (int i = 0; i < k; ++i) {
//                 int local = idx[i];                 // local index within the tile
//                 int r = local / (int)tile_k;
//                 int c = local - r * (int)tile_k;
//                 float rf = dist(gen);
//                 half h = __float2half_rn(rf);
//                 // Optional: if zero avoidance is strictly required
//                 // if (__half2float(h) == 0.0f) h = __float2half_rn(1.0e-7f);
//                 tile_base[(size_t)r * K_GLOBAL + (size_t)c] = h;
//             }

//             // update zero counter (tile size - nnz)
//             zeros += (TILE_ELEMS - k);

//             // No need to restore idx: the next partial shuffle overwrites indices
//         }
//     }

//     // MIN-CHANGE: Optimized initialization of B
//     // Fill everything with zeros, then randomize only the first row
//     memset(b, 0, (size_t)N_GLOBAL_ZP * K_GLOBAL * sizeof(half));
//     if (N_GLOBAL_ZP > 0) {
//         for (int j = 0; j < K_GLOBAL; ++j) {
//             float r = dist(gen);
//             b[j] = __float2half_rn(r);
//         }
//     }

//     if (!per_grouping) {
//         printf("Warning: Some tiles have different nnz count. per-grouping = false\n");
//     } else {
//         printf("All tiles passed per-grouping check.\n");
//     }
//     printf("Exact sparsity : %f, Target sparsity : %d, zeros : %d\n",
//            (float)zeros / (M_GLOBAL * K_GLOBAL), MATRIX_A_PRUNING_PERCENTAGE, zeros);
// }




double ComputeTotalError(half* CuBlas, half* Other, int m, int n)
{
    double totalError = 0.0;
    for (int i = 0; i < m * n; i++){
        // printf("Debugging : %f, %f\n", __half2float(CuBlas[i]), __half2float(Other[i]));
        totalError += fabs(__half2float(CuBlas[i]) - __half2float(Other[i]));
    }
    return totalError;
}

void PrintMismatch_deprecated(const char* KernelName,
                   int         MaxNumMismatch,
                   float       ErrorThreshold,
                   half*       CuBlas,
                   half*       Other,
                   int         M_GLOBAL,
                   int         N_GLOBAL)
{
    printf("First 10 Mismatches between Cublas and %s:\n", KernelName);
    int count = 0;
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < N_GLOBAL; j++) {
            if (fabs(__half2float(CuBlas[i + j * M_GLOBAL]) - __half2float(Other[i + j * M_GLOBAL])) > ErrorThreshold) {
                count++;
                printf("(%d,%d) CuBlas=%f %s=%f\n",
                       i,
                       j,
                       __half2float(CuBlas[i + j * M_GLOBAL]),
                       KernelName,
                       __half2float(Other[i + j * M_GLOBAL]));
            }
            if (count == MaxNumMismatch)
                break;
        }
        if (count == MaxNumMismatch)
            break;
    }
}

void PrintMismatch(const char* KernelName,
    size_t      MaxNumMismatch,
    float       RelativeErrorThreshold,
    half*       CuBlas,
    half*       Other,
    size_t      M_Global,
    size_t      N_Global)
{
printf("Mismatches between Cublas and %s (showing up to %zu):\n", KernelName, MaxNumMismatch);
size_t count            = 0;
size_t total_mismatches = 0;

// First pass: count mismatches and compute variance
for (size_t i = 0; i < M_Global; i++) {
for (size_t j = 0; j < N_Global; j++) {
float cublas_val = __half2float(CuBlas[i + j * M_Global]);
float other_val  = __half2float(Other[i + j * M_Global]);
float abs_cublas = fabs(cublas_val);

if (abs_cublas > 0 && (fabs(cublas_val - other_val) / abs_cublas > RelativeErrorThreshold)) {
 total_mismatches++;

 // Print only up to MaxNumMismatch examples
 if (count < MaxNumMismatch) {
     printf("(%zu,%zu) CuBlas=%f %s=%f, Diff=%f\n",
            i,
            j,
            cublas_val,
            KernelName,
            other_val,
            cublas_val - other_val);
     count++;
 }
}
}
}

printf("Total mismatches: %zu\n", total_mismatches);
}


void PrintMismatchV1(const char* KernelName,
                   int         MaxNumMismatch,
                   float       ErrorThreshold,
                   half*       CuBlas,
                   half*       Other,
                   int         M_GLOBAL,
                   int         N_GLOBAL)
{
    printf("First 10 Mismatches between Cublas and %s:\n", KernelName);
    int count = 0;
    for (int i = 0; i < M_GLOBAL; i++) {
        for (int j = 0; j < N_GLOBAL; j++) {
            if (fabs(__half2float(CuBlas[i*N_GLOBAL + j]) - __half2float(Other[i*N_GLOBAL + j])) > ErrorThreshold) {
                count++;
                printf("(%d,%d) CuBlas=%f %s=%f\n",
                       i,
                       j,
                       __half2float(CuBlas[i*N_GLOBAL + j]),
                       KernelName,
                       __half2float(Other[i*N_GLOBAL + j]));
            }
            if (count == MaxNumMismatch)
                break;
        }
        if (count == MaxNumMismatch)
            break;
    }
}

void PrintMatrix(const char* MatrixName,
                 half*       Matrix,
                 int         M_GLOBAL,
                 int         N_GLOBAL,
                 int         MaxRows,
                 int         MaxCols,
                 int         start_row,
                 int         start_col)
{
    printf("Printing Matrix %s (showing up to %d rows and %d columns, starting from row %d and column %d):\n", 
           MatrixName, MaxRows, MaxCols, start_row, start_col);

    // Determine the number of rows and columns to print
    int rows_to_print = std::min(MaxRows, M_GLOBAL - start_row);
    int cols_to_print = std::min(MaxCols, N_GLOBAL - start_col);
    
    // Print row indices
    printf("     ");
    for (int j = start_col; j < start_col + cols_to_print; j++) {
        printf("%8d ", j);
    }
    printf("\n");

    for (int i = start_row; i < start_row + rows_to_print; i++) {
        // Print row index
        printf("%3d: ", i);
        for (int j = start_col; j < start_col + cols_to_print; j++) {
            printf("%8.4f ", __half2float(Matrix[i*N_GLOBAL + j]));
        }
        if (start_col + cols_to_print < N_GLOBAL) {
            printf("...");  // Indicate there are more columns
        }
        printf("\n");
    }
    
    if (start_row + rows_to_print < M_GLOBAL) {
        printf("...\n");  // Indicate there are more rows
    }
    
    printf("\n");
}
void PrintMatrixVec(const char* MatrixName,
                 half*       Matrix,
                 int         M_GLOBAL,
                 int         N_GLOBAL,
                 int         MaxRows,
                 int         MaxCols)
{
    printf("Printing Matrix %s (showing up to %d rows and %d columns):\n", MatrixName, MaxRows, MaxCols);
    
    // Determine the number of rows and columns to print
    int rows_to_print = (MaxRows < M_GLOBAL) ? MaxRows : M_GLOBAL;
    int cols_to_print = (MaxCols < N_GLOBAL) ? MaxCols : N_GLOBAL;
    
    for (int i = 0; i < rows_to_print; i++) {
        for (int j = 0; j < cols_to_print; j++) {
            printf("%8.4f ", __half2float(Matrix[i + j*M_GLOBAL]));
        }
        if (cols_to_print < N_GLOBAL) {
            printf("...");  // Indicate there are more columns
        }
        printf("\n");
    }
    
    if (rows_to_print < M_GLOBAL) {
        printf("...\n");  // Indicate there are more rows
    }
    
    printf("\n");
}

void PrintPerformance(const char* KernelName, float milliseconds, float tflops, double error)
{
    printf("%-10s \t -> \t\t Time/ms: %5.3f \t Performance/TFLOPs: %4.2f \t TotalError: %.2lf\n",
           KernelName,
           milliseconds,
           tflops,
           error);
}

void SavePerformanceData(const char* filename, int M, int K, int N, int SplitK, int Sparsity, 
                        float duration_cublas_tc, float tflops_cublas_tc,
                        float duration_SpMM2, float tflops_SpMM2,
                        float duration_SpMM_bitmapv3, float tflops_SpMM_bitmapv3) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,Sparsity,Kernel,Duration(ns),TFLOPS\n");
    }

    // Convert milliseconds to nanoseconds
    float duration_cublas_tc_ns = duration_cublas_tc * 1000000;
    float duration_SpMM2_ns = duration_SpMM2 * 1000000;
    float duration_SpMM_bitmapv3_ns = duration_SpMM_bitmapv3 * 1000000;

    // Write data for each kernel
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "SpInfer", 
            duration_SpMM_bitmapv3_ns, tflops_SpMM_bitmapv3);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "cuBLAS_TC", 
            duration_cublas_tc_ns, tflops_cublas_tc);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "Flash-LLM", 
            duration_SpMM2_ns, tflops_SpMM2);

    fclose(fp);
}


void SavePerformanceData_v2(const char* filename, int M, int K, int N, int SplitK, int Sparsity, 
                        float duration_cublas_tc, float tflops_cublas_tc,
                        float duration_cublas, float tflops_cublas,
                        float duration_SpMM2, float tflops_SpMM2,
                        float duration_SpMM_bitmapv3, float tflops_SpMM_bitmapv3) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,Sparsity,Kernel,Duration(ns),TFLOPS\n");
    }

    // Convert milliseconds to nanoseconds
    float duration_cublas_tc_ns = duration_cublas_tc * 1000000;
    float duration_cublas_ns = duration_cublas * 1000000;
    float duration_SpMM2_ns = duration_SpMM2 * 1000000;
    float duration_SpMM_bitmapv3_ns = duration_SpMM_bitmapv3 * 1000000;

    // Write data for each kernel
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "SpInfer", 
            duration_SpMM_bitmapv3_ns, tflops_SpMM_bitmapv3);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "cuBLAS_TC", 
            duration_cublas_tc_ns, tflops_cublas_tc);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "cuBLAS", 
            duration_cublas_ns, tflops_cublas);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "Flash-LLM", 
            duration_SpMM2_ns, tflops_SpMM2);

    fclose(fp);
}

void SavePerformanceData_spdp_v2(const char* filename, int M, int K, int N, int SplitK, int StaticSparsity, int DynamicSparsity, 
                        float duration_cublas_tc, float tflops_cublas_tc,
                        float duration_cublas, float tflops_cublas,
                        float duration_gt, float tflops_gt,
                        float duration_spdp_v2, float tflops_spdp_v2,
                        float duration_spdp, float tflops_spdp,
                        float duration_SpMM_bitmapv3, float tflops_SpMM_bitmapv3,
                        float duration_spdp_v3, float tflops_spdp_v3) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,SP,DP,Kernel,Duration(ns),TFLOPS\n");
    }

    // // Convert milliseconds to nanoseconds
    // float duration_cublas_tc_ns = duration_cublas_tc * 1000000;
    // float duration_cublas_ns = duration_cublas * 1000000;
    // float duration_spdp_ns = duration_spdp * 1000000;
    // float duration_SpMM_bitmapv3_ns = duration_SpMM_bitmapv3 * 1000000;
    // // float duration_SpMM_bitmapv3_ns = duration_SpMM_bitmapv3 * 1000000;


    // Write data for each kernel
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
            M, K, N, SplitK, StaticSparsity, DynamicSparsity, "cuBLAS", 
            duration_cublas, tflops_cublas);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
            M, K, N, SplitK, StaticSparsity, DynamicSparsity, "cuBLAS_TC", 
            duration_cublas_tc, tflops_cublas_tc);

    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
            M, K, N, SplitK, StaticSparsity, DynamicSparsity, "FastGEMV", 
            duration_gt, tflops_gt);

    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
            M, K, N, SplitK, StaticSparsity, DynamicSparsity, "SpInfer", 
            duration_SpMM_bitmapv3, tflops_SpMM_bitmapv3);
    
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
            M, K, N, SplitK, StaticSparsity, DynamicSparsity, "SPDP", 
            duration_spdp, tflops_spdp);
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n", 
        M, K, N, SplitK, StaticSparsity, DynamicSparsity, "SPDP_v2", 
        duration_spdp_v2, tflops_spdp_v2);
    fprintf(fp, "%d,%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
        M, K, N, SplitK, StaticSparsity, DynamicSparsity, "SPDP_v3",
        duration_spdp_v3, tflops_spdp_v3);

    fclose(fp);
}

void SavePerformanceData_prefill(const char* filename,
                                 int M,
                                 int K,
                                 int N,
                                 int SplitK,
                                 int SP,
                                 float duration_cublas,
                                 float tflops_cublas,
                                 float duration_flashllm,
                                 float tflops_flashllm,
                                 float duration_spinfer,
                                 float tflops_spinfer,
                                 float duration_spdp_v3,
                                 float tflops_spdp_v3)
{
    FILE* fp;
    fp = fopen(filename, "r");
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

    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "cuBLAS",
            duration_cublas, tflops_cublas);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "Flash-LLM",
            duration_flashllm, tflops_flashllm);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "SpInfer",
            duration_spinfer, tflops_spinfer);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "SPDP_v3",
            duration_spdp_v3, tflops_spdp_v3);

    fclose(fp);
}

void SavePerformanceData_prefill_v3(const char* filename,
                                    int M,
                                    int K,
                                    int N,
                                    int SplitK,
                                    int SP,
                                    float duration_cublas,
                                    float tflops_cublas,
                                    float duration_flashllm,
                                    float tflops_flashllm,
                                    float duration_spinfer,
                                    float tflops_spinfer,
                                    float duration_spdp_v3,
                                    float tflops_spdp_v3,
                                    float duration_spdp_v2,
                                    float tflops_spdp_v2)
{
    FILE* fp;
    fp = fopen(filename, "r");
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

    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "cuBLAS",
            duration_cublas, tflops_cublas);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "Flash-LLM",
            duration_flashllm, tflops_flashllm);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "SpInfer",
            duration_spinfer, tflops_spinfer);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "SPDP_v3",
            duration_spdp_v3, tflops_spdp_v3);
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.3f,%.5f\n",
            M, K, N, SplitK, SP, "SPDP_v2",
            duration_spdp_v2, tflops_spdp_v2);

    fclose(fp);
}

void SaveCuSparsePerformanceData(const char* filename, int M, int K, int N, int SplitK, int Sparsity, 
                                float duration_CuSparse_ColMajor, float tflops_CuSparse_ColMajor) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,Sparsity,Kernel,Duration(ns),TFLOPS\n");
    }

    // Select the better performance between CuSparse Row and Col Major
    float cusparse_duration_ns, cusparse_tflops;
    cusparse_duration_ns = duration_CuSparse_ColMajor * 1000000; // convert to nanoseconds
    cusparse_tflops = tflops_CuSparse_ColMajor;

    // Write data for cuSPARSE
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "cuSPARSE", 
            cusparse_duration_ns, cusparse_tflops);

    fclose(fp);
}
void SaveSputnikPerformanceData(const char* filename, int M, int K, int N, int SplitK, int Sparsity, 
                               float duration_Sputnik, float tflops_Sputnik) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,Sparsity,Kernel,Duration(ns),TFLOPS\n");
    }

    // Convert milliseconds to nanoseconds
    float sputnik_duration_ns = duration_Sputnik * 1000000;

    // Write data for Sputnik
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "Sputnik", 
            sputnik_duration_ns, tflops_Sputnik);

    fclose(fp);
}
void SaveSparTAPerformanceData(const char* filename, int M, int K, int N, int SplitK, int Sparsity, 
                              float duration_sparTA, float tflops_sparTA) {
    FILE* fp;
    // Try to open file to check if it exists
    fp = fopen(filename, "r");
    bool fileExists = (fp != NULL);
    if (fp) fclose(fp);
    
    // Open file in append mode
    fp = fopen(filename, "a");
    if (!fp) {
        printf("Error opening file for writing!\n");
        return;
    }

    // Write header if file is new
    if (!fileExists) {
        fprintf(fp, "M,K,N,SplitK,Sparsity,Kernel,Duration(ns),TFLOPS\n");
    }

    // Convert milliseconds to nanoseconds
    float sparta_duration_ns = duration_sparTA * 1000000;

    // Write data for sparTA
    fprintf(fp, "%d,%d,%d,%d,%d,%s,%.1f,%.5f\n", 
            M, K, N, SplitK, Sparsity, "SparTA", 
            sparta_duration_ns, tflops_sparTA);

    fclose(fp);
}
std::vector<int> findRemainingValues(int first, int second) {
    std::vector<int> allValues = {3, 2, 1, 0};
    std::vector<int> remainingValues;

    for (int val : allValues) {
        if (val != first && val != second) {
            remainingValues.push_back(val);
        }
    }

    return remainingValues;
}
void printMatrix(const half* mat, int M, int K, int StartRow, int EndRow, int StartCol, int EndCol, const std::string& name) {
    std::cout << name << ":\n";
    for (int i = StartRow; i < EndRow; ++i) {
        for (int j = StartCol; j < EndCol; ++j) {
            std::cout << std::setw(4) << __half2float(mat[i * K + j]) << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}
void printMatrixColumnMajor(const half* mat, int M, int K, int StartRow, int EndRow, 
                            int StartCol, int EndCol, const std::string& name) {
    std::cout << name << " (Column Major):\n";
    for (int i = StartRow; i < EndRow; ++i) {
        for (int j = StartCol; j < EndCol; ++j) {
            std::cout << std::setw(4) << __half2float(mat[j * M + i]) << " ";
        }
        std::cout << std::endl;
    }
    std::cout << std::endl;
}

// v1 : Row-bitmap
void InitSparseMatrixA_spdp_v1(
    half* A_h,
    int M,
    int K,
    //
    half** Compressed_Val, 
    uint64_t** bitmap, 
    int** RowOffset //TODO: support for general(not per-grouped) pruning
    )
{
    *Compressed_Val = (half*)malloc(M * K * sizeof(half));
    *bitmap = (uint64_t*)malloc(M * K / 64 * sizeof(uint64_t));
    *RowOffset = (int*)malloc(sizeof(int));
    
    if (*Compressed_Val == nullptr || *bitmap == nullptr || *RowOffset == nullptr){
        printf("malloc error in InitSparseMatrixA\n");
        return;
    }
    int val_count = 0;
    int local_val_count = 0;
    int bitmap_idx = 0;
    bool per_grouping = true;
    // Traverse all rows
    for(int row_idx = 0; row_idx < M; row_idx++){
        int local_rowval_count = 0;
        for(int col_idx = 0; col_idx < K / BM_SIZE; col_idx++){
            uint64_t row_bitmap = 0;
            for(int bm_offset = 0; bm_offset < BM_SIZE; bm_offset++){
                half val = A_h[row_idx * K + col_idx * BM_SIZE + bm_offset];
                if (__half2float(val) != 0.0f) {
                    row_bitmap |= (1ULL << bm_offset);
                    (*Compressed_Val)[val_count++] = val;
                    local_rowval_count++;
                }
            }
            (*bitmap)[bitmap_idx++] = row_bitmap;
        }
        //checking per-grouping
        if(local_val_count==0){
            local_val_count = local_rowval_count;
        }
        else if(local_val_count!=local_rowval_count){
            printf("Per-grouping failed! prev : %d, %.3f, current : %d, %.3f\n", 
                local_val_count, (float)local_val_count / K, 
                local_rowval_count, (float)local_rowval_count / K);
            local_val_count = local_rowval_count;
            per_grouping = false;
        }
    }
    assert(per_grouping == true);
    assert(bitmap_idx == (M * K / BM_SIZE));
    **RowOffset = local_val_count;
}

int InitSparseMatrixA_CST_BM(
    half* A_h,
    int M,
    int K,
    half** Compressed_Val,
    uint64_t** bitmap,
    int** TileOffsets,
    int** TileOffsets_Median,
    int** TileOffsets_Col,
    int** Colnum_array,
    bool* per_grouping,
    const unsigned int tile_k,
    const unsigned int tile_m
) {
    if (tile_m < 64) {
        printf("Only for tile_m >= 64, currently tile_m=%u\n", tile_m);
        return -1;
    }

    // Global counters and indices initialization
    int val_count = 0;
    int sum_tile_val_count = 0;
    int global_tile_val_count = 0;
    int bitmap_idx = 0;
    int median_offset_idx = 0;
    int global_offset_idx = 0;
    int col_idx = 0;
    // Padding overhead calculation
    int total_nnz = 0;
    int total_padding = 0;

    const int tile_size = tile_k * tile_m;
    const int num_tiles = M * K / tile_size;
    const int num_median_tiles = num_tiles * tile_k;

    *Compressed_Val = (half*)malloc(M * K * sizeof(half));
    *bitmap = (uint64_t*)malloc(M * K / BM_SIZE * sizeof(uint64_t));
    *TileOffsets = (int*)malloc((num_tiles + 1) * sizeof(int));
    *TileOffsets_Median = (int*)malloc(num_median_tiles * sizeof(int));
    *TileOffsets_Col = (int*)malloc(tile_k * num_tiles * sizeof(int));
    *Colnum_array = (int*)malloc(tile_k * num_tiles * sizeof(int));
    *per_grouping = true;

    // Traverse all tiles(row-major)
    for (int block_row_idx = 0; block_row_idx < M / tile_m; block_row_idx++) {
        for (int block_col_idx = 0; block_col_idx < K / tile_k; block_col_idx++) {
            unsigned int tile_bitmap_length = tile_size / BM_SIZE;
            uint64_t* tile_bitmap = (uint64_t*)malloc(sizeof(uint64_t) * tile_bitmap_length);
            for (int i = 0; i < tile_bitmap_length; i++)
                tile_bitmap[i] = 0;

            // Use one variable to accumulate padded size within the tile.
            int lag_col_val_count = 0;
            // Helper variable to calculate staggered median offsets.
            int lag_median_offset = 0;

            // **Column-major traversal within tile**
            for (int col_offset = 0; col_offset < tile_k; col_offset++) {
                // [1] Process actual non-zero values for the current column
                int col_val_count = 0;
                for (int row_offset = 0; row_offset < tile_m; row_offset++) {
                    int linear_idx = col_offset * tile_m + row_offset;
                    int global_row = block_row_idx * tile_m + row_offset;
                    int global_col = block_col_idx * tile_k + col_offset;
                    int addr = global_row * K + global_col;

                    half val = A_h[addr];
                    if (__half2float(val) != 0.0f) {
                        tile_bitmap[linear_idx / BM_SIZE] |= (1ULL << (linear_idx % BM_SIZE));
                        (*Compressed_Val)[val_count++] = val;
                        col_val_count++;
                        total_nnz++; //padding overhead calculation
                    }
                }

                // [2] Calculate and add padding for alignment
                const int align_unit = ALIGN_SIZE / sizeof(half);// For 16-byte alignment with half type
                int padding = 0;
                int rem = col_val_count % align_unit;
                if (rem != 0) {
                    padding = align_unit - rem;
                    for (int i = 0; i < padding; i++) {
                        (*Compressed_Val)[val_count++] = __float2half(0.0f);
                    }
                    total_padding += padding;   // padding overhead calculation
                }

                // [3] Update metadata arrays
                (*Colnum_array)[col_idx] = col_val_count;
                (*TileOffsets_Col)[col_idx] = lag_col_val_count;
                if(lag_col_val_count % align_unit !=0)
                    printf("Wrong alignment!\n");

                // The checkpoint for median tiles is at the end of each quarter.
                if (col_offset > 0 && col_offset % (tile_k / 4) == (tile_k / 4 - 1)) {
                    (*TileOffsets_Median)[median_offset_idx++] = lag_median_offset;
                    lag_median_offset = lag_col_val_count;
                }
                
                // [4] Update the cumulative size for the current tile
                lag_col_val_count += col_val_count + padding;
                col_idx++;
            } // Column loop ends

            // After the column loop, assign the final accumulated size for clarity.
            int tile_val_count = lag_col_val_count;

            // Copy local tile bitmap to the global bitmap array
            for (int i = 0; i < tile_bitmap_length; i++) {
                (*bitmap)[bitmap_idx++] = tile_bitmap[i];
            }
            free(tile_bitmap);

            // Update the global tile offset array
            (*TileOffsets)[global_offset_idx++] = sum_tile_val_count;
            sum_tile_val_count += tile_val_count;

            // Check for tile grouping possibility
            if (global_tile_val_count == 0) {
                global_tile_val_count = tile_val_count;
            } else if (global_tile_val_count != tile_val_count && *per_grouping) {
                printf("Tile per-grouping failed! prev: %d, current: %d\n",
                    global_tile_val_count, tile_val_count);
                global_tile_val_count = tile_val_count;
                *per_grouping = false;
            }
        } // Tile loop (col) ends
    } // Tile loop (row) ends

    (*TileOffsets)[global_offset_idx] = sum_tile_val_count;

       // ===== Padding overhead, Alignment 검증, bitmap index mismatch 추가 =====
    {
        const int align_unit = ALIGN_SIZE / sizeof(half); // e.g., 16B / 2B = 8
        int errors = 0;

        // 1) TileOffsets: 각 타일의 전역 시작 오프셋(half 개수 단위)이 align_unit 배수인지 확인
        for (int t = 0; t < (num_tiles + 1); ++t) {
            int off = (*TileOffsets)[t];
            if ((off % align_unit) != 0) {
                printf("[ALIGN-ERR] TileOffsets[%d]=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                       t, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                ++errors;
            }
        }

        // 2) TileOffsets_Col: 타일 내부 컬럼 시작 오프셋(half 개수 단위)이 align_unit 배수인지 확인
        for (int t = 0; t < num_tiles; ++t) {
            for (int c = 0; c < (int)tile_k; ++c) {
                int idx = t * (int)tile_k + c;
                int off = (*TileOffsets_Col)[idx];
                if ((off % align_unit) != 0) {
                    printf("[ALIGN-ERR] TileOffsets_Col[tile=%d, col=%d](idx=%d)=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                           t, c, idx, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                    ++errors;
                }
            }
        }

        // (선택) Median 오프셋도 같은 기준으로 확인하고 싶으면 주석 해제
        /*
        for (int i = 0; i < num_median_tiles; ++i) {
            int off = (*TileOffsets_Median)[i];
            if ((off % align_unit) != 0) {
                printf("[ALIGN-ERR] TileOffsets_Median[%d]=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                       i, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                ++errors;
            }
        }
        */

        // if (errors == 0) {
        //     // 필요시 조용히 통과하거나, 아래 로그 유지
        //     printf("[ALIGN-OK] All TileOffsets and TileOffsets_Col are %d(half) aligned (%d bytes).\n",
        //            align_unit, ALIGN_SIZE);
        // }
        // ===== Padding overhead 계산 =====
        int total_val = total_nnz + total_padding;
        if (total_val > 0) {
            double overhead = 100.0 * (double)total_padding / (double)total_val;
            double overhead_matrix = 100.0 * (double)total_padding / (double)(M * K);
            printf("[PADDING] nnz=%d, padding=%d, total=%d, overhead(relative to value)=%.2f%%, overhead(relative to matrix)=%.2f%%\n",
                total_nnz, total_padding, total_val, overhead, overhead_matrix);
        } else {
            printf("[PADDING] Matrix empty, no overhead.\n");
        }
        if (bitmap_idx != (M * K / BM_SIZE))
            printf("bitmap_idx mismatch! bitmap_idx: %d, expected: %d\n", bitmap_idx, M * K / BM_SIZE);
    }
    // ===== Alignment 검증 끝 =====



    return M * K / (tile_k * tile_m);
}


int InitSparseMatrixA_CST_BM_v2(
    half* A_h,
    int M,
    int K,
    half** Compressed_Val,
    uint64_t** bitmap,
    int** TileOffsets,
    int** TileOffsets_Median,
    int** TileOffsets_Col,
    int** Colnum_array,
    uint32_t** ColInfo,
    bool* per_grouping,
    const unsigned int tile_k,
    const unsigned int tile_m
) {
    if (tile_m < 64) {
        printf("Only for tile_m >= 64, currently tile_m=%u\n", tile_m);
        return -1;
    }

    // Global counters and indices initialization
    int val_count = 0;
    int sum_tile_val_count = 0;
    int global_tile_val_count = 0;
    int bitmap_idx = 0;
    int median_offset_idx = 0;
    int global_offset_idx = 0;
    int col_idx = 0;
    // Padding overhead calculation
    int total_nnz = 0;
    int total_padding = 0;

    const int tile_size = tile_k * tile_m;
    const int num_tiles = M * K / tile_size;
    const int num_median_tiles = num_tiles * tile_k;

    //Packing element

    *Compressed_Val = (half*)malloc(M * K * sizeof(half));
    *bitmap = (uint64_t*)malloc(M * K / BM_SIZE * sizeof(uint64_t));
    *TileOffsets = (int*)malloc((num_tiles + 1) * sizeof(int));
    *TileOffsets_Median = (int*)malloc(num_median_tiles * sizeof(int));
    *TileOffsets_Col = (int*)malloc(tile_k * num_tiles * sizeof(int));
    *Colnum_array = (int*)malloc(tile_k * num_tiles * sizeof(int));
    *ColInfo = (uint32_t*)malloc(tile_k * num_tiles * sizeof(uint32_t));
    *per_grouping = true;

    // Traverse all tiles(row-major)
    for (int block_row_idx = 0; block_row_idx < M / tile_m; block_row_idx++) {
        for (int block_col_idx = 0; block_col_idx < K / tile_k; block_col_idx++) {
            unsigned int tile_bitmap_length = tile_size / BM_SIZE;
            uint64_t* tile_bitmap = (uint64_t*)malloc(sizeof(uint64_t) * tile_bitmap_length);
            for (int i = 0; i < tile_bitmap_length; i++)
                tile_bitmap[i] = 0;

            // Use one variable to accumulate padded size within the tile.
            int lag_col_val_count = 0;
            // Helper variable to calculate staggered median offsets.
            int lag_median_offset = 0;

            // **Column-major traversal within tile**
            for (int col_offset = 0; col_offset < tile_k; col_offset++) {
                // [1] Process actual non-zero values for the current column
                int col_val_count = 0;
                for (int row_offset = 0; row_offset < tile_m; row_offset++) {
                    int linear_idx = col_offset * tile_m + row_offset;
                    int global_row = block_row_idx * tile_m + row_offset;
                    int global_col = block_col_idx * tile_k + col_offset;
                    int addr = global_row * K + global_col;

                    half val = A_h[addr];
                    if (__half2float(val) != 0.0f) {
                        tile_bitmap[linear_idx / BM_SIZE] |= (1ULL << (linear_idx % BM_SIZE));
                        (*Compressed_Val)[val_count++] = val;
                        col_val_count++;
                        total_nnz++; //padding overhead calculation
                    }
                }

                // [2] Calculate and add padding for alignment
                const int align_unit = ALIGN_SIZE / sizeof(half);// For 16-byte alignment with half type
                int padding = 0;
                int rem = col_val_count % align_unit;
                if (rem != 0) {
                    padding = align_unit - rem;
                    for (int i = 0; i < padding; i++) {
                        (*Compressed_Val)[val_count++] = __float2half(0.0f);
                    }
                    total_padding += padding;   // padding overhead calculation
                }

                // Update metadata arrays
                uint16_t offset16 = static_cast<uint16_t>(lag_col_val_count);
                uint16_t colnum16 = static_cast<uint16_t>(col_val_count);
                (*ColInfo)[col_idx] = (static_cast<uint32_t>(offset16) << 16) | colnum16;
                (*Colnum_array)[col_idx] = col_val_count;
                (*TileOffsets_Col)[col_idx] = lag_col_val_count;
                if(lag_col_val_count % align_unit !=0)
                    printf("Wrong alignment!\n");

                // The checkpoint for median tiles is at the end of each quarter.
                if (col_offset > 0 && col_offset % (tile_k / 4) == (tile_k / 4 - 1)) {
                    (*TileOffsets_Median)[median_offset_idx++] = lag_median_offset;
                    lag_median_offset = lag_col_val_count;
                }
                
                // [4] Update the cumulative size for the current tile
                lag_col_val_count += col_val_count + padding;
                col_idx++;
            } // Column loop ends

            // After the column loop, assign the final accumulated size for clarity.
            int tile_val_count = lag_col_val_count;

            // Copy local tile bitmap to the global bitmap array
            for (int i = 0; i < tile_bitmap_length; i++) {
                (*bitmap)[bitmap_idx++] = tile_bitmap[i];
            }
            free(tile_bitmap);

            // Update the global tile offset array
            (*TileOffsets)[global_offset_idx++] = sum_tile_val_count;
            sum_tile_val_count += tile_val_count;

            // Check for tile grouping possibility
            if (global_tile_val_count == 0) {
                global_tile_val_count = tile_val_count;
            } else if (global_tile_val_count != tile_val_count && *per_grouping) {
                printf("Tile per-grouping failed! prev: %d, current: %d\n",
                    global_tile_val_count, tile_val_count);
                global_tile_val_count = tile_val_count;
                *per_grouping = false;
            }
        } // Tile loop (col) ends
    } // Tile loop (row) ends

    (*TileOffsets)[global_offset_idx] = sum_tile_val_count;

       // ===== Padding overhead, Alignment 검증, bitmap index mismatch 추가 =====
    {
        const int align_unit = ALIGN_SIZE / sizeof(half); // e.g., 16B / 2B = 8
        int errors = 0;

        // 1) TileOffsets: 각 타일의 전역 시작 오프셋(half 개수 단위)이 align_unit 배수인지 확인
        for (int t = 0; t < (num_tiles + 1); ++t) {
            int off = (*TileOffsets)[t];
            if ((off % align_unit) != 0) {
                printf("[ALIGN-ERR] TileOffsets[%d]=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                       t, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                ++errors;
            }
        }

        // 2) TileOffsets_Col: 타일 내부 컬럼 시작 오프셋(half 개수 단위)이 align_unit 배수인지 확인
        for (int t = 0; t < num_tiles; ++t) {
            for (int c = 0; c < (int)tile_k; ++c) {
                int idx = t * (int)tile_k + c;
                int off = (*TileOffsets_Col)[idx];
                if ((off % align_unit) != 0) {
                    printf("[ALIGN-ERR] TileOffsets_Col[tile=%d, col=%d](idx=%d)=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                           t, c, idx, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                    ++errors;
                }
            }
        }

        // (선택) Median 오프셋도 같은 기준으로 확인하고 싶으면 주석 해제
        /*
        for (int i = 0; i < num_median_tiles; ++i) {
            int off = (*TileOffsets_Median)[i];
            if ((off % align_unit) != 0) {
                printf("[ALIGN-ERR] TileOffsets_Median[%d]=%d (bytes=%d) not aligned to %d (bytes=%d)\n",
                       i, off, off * (int)sizeof(half), align_unit, ALIGN_SIZE);
                ++errors;
            }
        }
        */

        // if (errors == 0) {
        //     // 필요시 조용히 통과하거나, 아래 로그 유지
        //     printf("[ALIGN-OK] All TileOffsets and TileOffsets_Col are %d(half) aligned (%d bytes).\n",
        //            align_unit, ALIGN_SIZE);
        // }
        // ===== Padding overhead 계산 =====
        int total_val = total_nnz + total_padding;
        if (total_val > 0) {
            double overhead = 100.0 * (double)total_padding / (double)total_val;
            double overhead_matrix = 100.0 * (double)total_padding / (double)(M * K);
            printf("[PADDING] nnz=%d, padding=%d, total=%d, overhead(relative to value)=%.2f%%, overhead(relative to matrix)=%.2f%%\n",
                total_nnz, total_padding, total_val, overhead, overhead_matrix);
        } else {
            printf("[PADDING] Matrix empty, no overhead.\n");
        }
        if (bitmap_idx != (M * K / BM_SIZE))
            printf("bitmap_idx mismatch! bitmap_idx: %d, expected: %d\n", bitmap_idx, M * K / BM_SIZE);
    }
    // ===== Alignment 검증 끝 =====



    return M * K / (tile_k * tile_m);
}

int InitSparseMatrixA_CST_BM_v3(
    half* A_h,
    int M,
    int K,
    half** Compressed_Val,
    uint64_t** bitmap,
    int** TileOffsets,
    uint32_t** ColInfo,
    bool* per_grouping
) {
    if (A_h == nullptr || Compressed_Val == nullptr || bitmap == nullptr || TileOffsets == nullptr || ColInfo == nullptr) {
        printf("InitSparseMatrixA_CST_BM_v3: invalid null pointer.\n");
        return -1;
    }
    if ((M % TILE_M_V3) != 0 || (K % TILE_K_V3) != 0) {
        printf("InitSparseMatrixA_CST_BM_v3: M(%d) must be multiple of %d and K(%d) must be multiple of %d.\n",
               M,
               TILE_M_V3,
               K,
               TILE_K_V3);
        return -1;
    }

    const int tile_size = TILE_M_V3 * TILE_K_V3;
    const int num_tiles = (M * K) / tile_size;
    const int align_unit = ALIGN_SIZE / sizeof(half);  // 16B aligned payload

    int val_count = 0;
    int sum_tile_val_count = 0;
    int global_tile_val_count = 0;
    int bitmap_idx = 0;
    int global_offset_idx = 0;
    int col_idx = 0;
    int total_nnz = 0;
    int total_padding = 0;
    int align_errors = 0;

    *Compressed_Val = (half*)malloc(M * K * sizeof(half));
    *bitmap = (uint64_t*)malloc((M * K / BM_SIZE) * sizeof(uint64_t));
    *TileOffsets = (int*)malloc((num_tiles + 1) * sizeof(int));
    *ColInfo = (uint32_t*)malloc((size_t)num_tiles * TILE_K_V3 * sizeof(uint32_t));
    if (per_grouping != nullptr) {
        *per_grouping = true;
    }

    if (*Compressed_Val == nullptr || *bitmap == nullptr || *TileOffsets == nullptr || *ColInfo == nullptr) {
        printf("InitSparseMatrixA_CST_BM_v3: malloc failed.\n");
        return -1;
    }

    const int num_tile_rows = M / TILE_M_V3;
    const int num_tile_cols = K / TILE_K_V3;
    const int words_per_tile = tile_size / BM_SIZE;  // 64 words for 256x16

    for (int block_row_idx = 0; block_row_idx < num_tile_rows; ++block_row_idx) {
        for (int block_col_idx = 0; block_col_idx < num_tile_cols; ++block_col_idx) {
            uint64_t tile_bitmap[words_per_tile];
#pragma unroll
            for (int i = 0; i < words_per_tile; ++i) {
                tile_bitmap[i] = 0ULL;
            }

            int lag_col_val_count = 0;
            for (int col_offset = 0; col_offset < TILE_K_V3; ++col_offset) {
                int col_val_count = 0;
                for (int row_offset = 0; row_offset < TILE_M_V3; ++row_offset) {
                    const int linear_idx = col_offset * TILE_M_V3 + row_offset;
                    const int global_row = block_row_idx * TILE_M_V3 + row_offset;
                    const int global_col = block_col_idx * TILE_K_V3 + col_offset;
                    const int addr = global_row * K + global_col;

                    half val = A_h[addr];
                    if (__half2float(val) != 0.0f) {
                        tile_bitmap[linear_idx / BM_SIZE] |= (1ULL << (linear_idx % BM_SIZE));
                        (*Compressed_Val)[val_count++] = val;
                        ++col_val_count;
                        ++total_nnz;
                    }
                }

                int padding = 0;
                const int rem = col_val_count % align_unit;
                if (rem != 0) {
                    padding = align_unit - rem;
                    for (int i = 0; i < padding; ++i) {
                        (*Compressed_Val)[val_count++] = __float2half(0.0f);
                    }
                    total_padding += padding;
                }

                const uint16_t offset16 = static_cast<uint16_t>(lag_col_val_count);
                const uint16_t colnum16 = static_cast<uint16_t>(col_val_count);
                (*ColInfo)[col_idx++] = (static_cast<uint32_t>(offset16) << 16) | colnum16;
                if ((lag_col_val_count % align_unit) != 0) {
                    ++align_errors;
                }
                lag_col_val_count += col_val_count + padding;
            }

            for (int i = 0; i < words_per_tile; ++i) {
                (*bitmap)[bitmap_idx++] = tile_bitmap[i];
            }

            const int tile_val_count = lag_col_val_count;
            (*TileOffsets)[global_offset_idx++] = sum_tile_val_count;
            sum_tile_val_count += tile_val_count;

            if (per_grouping != nullptr) {
                if (global_tile_val_count == 0) {
                    global_tile_val_count = tile_val_count;
                } else if (global_tile_val_count != tile_val_count && *per_grouping) {
                    printf("Tile per-grouping failed(v3)! prev: %d, current: %d\n",
                           global_tile_val_count,
                           tile_val_count);
                    global_tile_val_count = tile_val_count;
                    *per_grouping = false;
                }
            }
        }
    }
    (*TileOffsets)[global_offset_idx] = sum_tile_val_count;

    for (int t = 0; t < (num_tiles + 1); ++t) {
        const int off = (*TileOffsets)[t];
        if ((off % align_unit) != 0) {
            printf("[ALIGN-ERR-v3] TileOffsets[%d]=%d not aligned to %d(half)\n", t, off, align_unit);
            ++align_errors;
        }
    }
    for (int t = 0; t < num_tiles; ++t) {
        for (int c = 0; c < TILE_K_V3; ++c) {
            const int idx = t * TILE_K_V3 + c;
            const int off = static_cast<int>((*ColInfo)[idx] >> 16);
            if ((off % align_unit) != 0) {
                printf("[ALIGN-ERR-v3] ColInfo offset[tile=%d,col=%d]=%d not aligned to %d(half)\n",
                       t,
                       c,
                       off,
                       align_unit);
                ++align_errors;
            }
        }
    }

    const int total_val = total_nnz + total_padding;
    if (total_val > 0) {
        const double overhead = 100.0 * (double)total_padding / (double)total_val;
        const double overhead_matrix = 100.0 * (double)total_padding / (double)(M * K);
        printf("[PADDING-v3] nnz=%d, padding=%d, total=%d, overhead(value)=%.2f%%, overhead(matrix)=%.2f%%\n",
               total_nnz,
               total_padding,
               total_val,
               overhead,
               overhead_matrix);
    } else {
        printf("[PADDING-v3] Matrix empty, no overhead.\n");
    }
    if (bitmap_idx != (M * K / BM_SIZE)) {
        printf("bitmap_idx mismatch(v3)! bitmap_idx: %d, expected: %d\n", bitmap_idx, M * K / BM_SIZE);
    }
    if (align_errors > 0) {
        printf("[ALIGN-v3] total alignment errors: %d\n", align_errors);
    }

    return num_tiles;
}

int BuildColMetaV4FromV3ColInfo(const int* TileOffsets,
                                const uint32_t* ColInfo,
                                int num_tiles,
                                uint32_t** ColOffsetPacked,
                                uint32_t** ColIDPacked)
{
    if (TileOffsets == nullptr || ColInfo == nullptr || ColOffsetPacked == nullptr || ColIDPacked == nullptr) {
        printf("BuildColMetaV4FromV3ColInfo: invalid null pointer.\n");
        return -1;
    }
    if (num_tiles <= 0) {
        printf("BuildColMetaV4FromV3ColInfo: invalid num_tiles=%d.\n", num_tiles);
        return -1;
    }

    constexpr int kColsPerTile = TILE_K_V3;           // 16
    constexpr int kOffsetWordsPerTile = TILE_K_V3 / 2;  // 8
    constexpr int kCopyBytes = 16;
    constexpr int kElemBytes = static_cast<int>(sizeof(half));
    constexpr int kElemsPerCopy = kCopyBytes / kElemBytes;  // 8
    constexpr int kCopyUnitsPerTile = (TILE_M_V3 * TILE_K_V3 * kElemBytes) / kCopyBytes;  // 512
    constexpr int kColIdWordsPerTile = kCopyUnitsPerTile / 8;  // 64
    constexpr int kThreadsPerBlock = 128;
    constexpr int kSlotsPerThread = 4;
    static_assert(kThreadsPerBlock * kSlotsPerThread == kCopyUnitsPerTile, "v4 thread-major layout mismatch");

    *ColOffsetPacked = (uint32_t*)malloc((size_t)num_tiles * kOffsetWordsPerTile * sizeof(uint32_t));
    *ColIDPacked = (uint32_t*)malloc((size_t)num_tiles * kColIdWordsPerTile * sizeof(uint32_t));
    if (*ColOffsetPacked == nullptr || *ColIDPacked == nullptr) {
        printf("BuildColMetaV4FromV3ColInfo: malloc failed.\n");
        return -1;
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int col_base = tile * kColsPerTile;
        uint16_t offset16[kColsPerTile];
        int col_end_units[kColsPerTile];

        for (int col = 0; col < kColsPerTile; ++col) {
            const uint32_t col_info = ColInfo[col_base + col];
            const int col_offset = static_cast<int>(col_info >> 16);
            const int nnz_col = static_cast<int>(col_info & 0xFFFF);
            offset16[col] = static_cast<uint16_t>(col_offset);
            const int col_span = (nnz_col + (kElemsPerCopy - 1)) & ~(kElemsPerCopy - 1);
            col_end_units[col] = (col_offset + col_span) / kElemsPerCopy;
        }

        uint32_t* offset_dst = *ColOffsetPacked + tile * kOffsetWordsPerTile;
        for (int word = 0; word < kOffsetWordsPerTile; ++word) {
            const int col0 = word * 2;
            const int col1 = col0 + 1;
            offset_dst[word] = static_cast<uint32_t>(offset16[col0])
                               | (static_cast<uint32_t>(offset16[col1]) << 16);
        }

        const int tile_nnz = TileOffsets[tile + 1] - TileOffsets[tile];
        if (tile_nnz < 0) {
            printf("BuildColMetaV4FromV3ColInfo: negative tile nnz at tile=%d.\n", tile);
            return -1;
        }
        const int copy_units_this_tile = tile_nnz / kElemsPerCopy;
        if (copy_units_this_tile > kCopyUnitsPerTile) {
            printf("BuildColMetaV4FromV3ColInfo: copy_units overflow at tile=%d (%d > %d).\n",
                   tile,
                   copy_units_this_tile,
                   kCopyUnitsPerTile);
            return -1;
        }

        uint8_t unit_col_id[kCopyUnitsPerTile];
        int running_col = 0;
        for (int unit_idx = 0; unit_idx < kCopyUnitsPerTile; ++unit_idx) {
            uint32_t col_id = 15u;  // filler for out-of-range slots
            if (unit_idx < copy_units_this_tile) {
                while (running_col < (kColsPerTile - 1) && unit_idx >= col_end_units[running_col]) {
                    ++running_col;
                }
                col_id = static_cast<uint32_t>(running_col);
            }
            unit_col_id[unit_idx] = static_cast<uint8_t>(col_id);
        }

        // Thread-major packing:
        // ColID[word_idx] stores two threads.
        // lower 16b  : tid=2*word_idx,   slot0..3
        // upper 16b  : tid=2*word_idx+1, slot0..3
        uint32_t* colid_dst = *ColIDPacked + tile * kColIdWordsPerTile;
        for (int word_idx = 0; word_idx < kColIdWordsPerTile; ++word_idx) {
            const int tid0 = word_idx * 2;
            const int tid1 = tid0 + 1;
            uint32_t word = 0u;
#pragma unroll
            for (int slot = 0; slot < kSlotsPerThread; ++slot) {
                const int unit_idx0 = tid0 + slot * kThreadsPerBlock;
                const int unit_idx1 = tid1 + slot * kThreadsPerBlock;
                word |= (static_cast<uint32_t>(unit_col_id[unit_idx0]) & 0xFu) << (slot << 2);
                word |= (static_cast<uint32_t>(unit_col_id[unit_idx1]) & 0xFu) << (16 + (slot << 2));
            }
            colid_dst[word_idx] = word;
        }
    }

    return 0;
}

int BuildColMetaV4Int4FromV3ColInfoQ4(const int* TileOffsets_q4_bytes,
                                      const uint32_t* ColInfo_q4,
                                      int num_tiles,
                                      uint32_t** ColOffsetPacked_q4,
                                      uint32_t** ColIDPacked_q4)
{
    if (TileOffsets_q4_bytes == nullptr || ColInfo_q4 == nullptr
        || ColOffsetPacked_q4 == nullptr || ColIDPacked_q4 == nullptr) {
        printf("BuildColMetaV4Int4FromV3ColInfoQ4: invalid null pointer.\n");
        return -1;
    }
    if (num_tiles <= 0) {
        printf("BuildColMetaV4Int4FromV3ColInfoQ4: invalid num_tiles=%d.\n", num_tiles);
        return -1;
    }

    constexpr int kColsPerTile = TILE_K_V3;              // 16
    constexpr int kOffsetWordsPerTile = TILE_K_V3 / 2;   // 8
    constexpr int kCopyBytes = 16;
    constexpr int kCopyUnitsPerTile = (TILE_M_V3 * TILE_K_V3 / 2) / kCopyBytes;  // 128
    constexpr int kColIdWordsPerTile = kCopyUnitsPerTile / 8;  // 16
    static_assert(kCopyUnitsPerTile == 128, "v4 int4 expects 128 copy units per tile");

    *ColOffsetPacked_q4 = (uint32_t*)malloc((size_t)num_tiles * kOffsetWordsPerTile * sizeof(uint32_t));
    *ColIDPacked_q4 = (uint32_t*)malloc((size_t)num_tiles * kColIdWordsPerTile * sizeof(uint32_t));
    if (*ColOffsetPacked_q4 == nullptr || *ColIDPacked_q4 == nullptr) {
        printf("BuildColMetaV4Int4FromV3ColInfoQ4: malloc failed.\n");
        return -1;
    }

    for (int tile = 0; tile < num_tiles; ++tile) {
        const int col_base = tile * kColsPerTile;
        uint16_t offset16[kColsPerTile];
        int col_end_units[kColsPerTile];

        for (int col = 0; col < kColsPerTile; ++col) {
            const uint32_t col_info = ColInfo_q4[col_base + col];
            const int col_offset_bytes = static_cast<int>(col_info >> 16);
            const int nnz_col = static_cast<int>(col_info & 0xFFFF);
            const int packed_bytes = (nnz_col + 1) / 2;
            const int col_span_bytes = (packed_bytes + (kCopyBytes - 1)) & ~(kCopyBytes - 1);
            offset16[col] = static_cast<uint16_t>(col_offset_bytes);
            col_end_units[col] = (col_offset_bytes + col_span_bytes) / kCopyBytes;
        }

        uint32_t* offset_dst = *ColOffsetPacked_q4 + tile * kOffsetWordsPerTile;
        for (int word = 0; word < kOffsetWordsPerTile; ++word) {
            const int col0 = word * 2;
            const int col1 = col0 + 1;
            offset_dst[word] = static_cast<uint32_t>(offset16[col0])
                               | (static_cast<uint32_t>(offset16[col1]) << 16);
        }

        const int tile_bytes = TileOffsets_q4_bytes[tile + 1] - TileOffsets_q4_bytes[tile];
        if (tile_bytes < 0) {
            printf("BuildColMetaV4Int4FromV3ColInfoQ4: negative tile bytes at tile=%d.\n", tile);
            return -1;
        }
        const int copy_units_this_tile = tile_bytes / kCopyBytes;
        if (copy_units_this_tile > kCopyUnitsPerTile) {
            printf("BuildColMetaV4Int4FromV3ColInfoQ4: copy_units overflow at tile=%d (%d > %d).\n",
                   tile,
                   copy_units_this_tile,
                   kCopyUnitsPerTile);
            return -1;
        }

        uint8_t unit_col_id[kCopyUnitsPerTile];
        int running_col = 0;
        for (int unit_idx = 0; unit_idx < kCopyUnitsPerTile; ++unit_idx) {
            uint32_t col_id = 15u;  // filler for out-of-range slots
            if (unit_idx < copy_units_this_tile) {
                while (running_col < (kColsPerTile - 1) && unit_idx >= col_end_units[running_col]) {
                    ++running_col;
                }
                col_id = static_cast<uint32_t>(running_col);
            }
            unit_col_id[unit_idx] = static_cast<uint8_t>(col_id);
        }

        // Thread-major packing for 1 iter/thread:
        // ColID[word_idx] stores tid=(8*word_idx) ... tid=(8*word_idx+7)
        uint32_t* colid_dst = *ColIDPacked_q4 + tile * kColIdWordsPerTile;
        for (int word_idx = 0; word_idx < kColIdWordsPerTile; ++word_idx) {
            uint32_t word = 0u;
            for (int nib = 0; nib < 8; ++nib) {
                const int tid = word_idx * 8 + nib;
                word |= (static_cast<uint32_t>(unit_col_id[tid]) & 0xFu) << (nib << 2);
            }
            colid_dst[word_idx] = word;
        }
    }

    return 0;
}

static inline int8_t quantize_symmetric_int4(float value, float scale)
{
    if (scale <= 0.0f) return 0;
    float q = std::round(value / scale);
    if (q > 7.0f) q = 7.0f;
    if (q < -8.0f) q = -8.0f;
    return static_cast<int8_t>(q);
}

int InitSparseMatrixA_CST_BM_v3_int4(
    const half* A_h,
    int M,
    int K,
    uint8_t** Compressed_Val_q4,
    uint64_t** bitmap,
    int** TileOffsets_bytes,
    uint32_t** ColInfo_q4,
    half** RowScale,
    bool* per_grouping)
{
    if (A_h == nullptr || Compressed_Val_q4 == nullptr || bitmap == nullptr || TileOffsets_bytes == nullptr
        || ColInfo_q4 == nullptr || RowScale == nullptr) {
        printf("InitSparseMatrixA_CST_BM_v3_int4: invalid null pointer.\n");
        return -1;
    }
    if ((M % TILE_M_V3) != 0 || (K % TILE_K_V3) != 0) {
        printf("InitSparseMatrixA_CST_BM_v3_int4: M(%d) must be multiple of %d and K(%d) must be multiple of %d.\n",
               M,
               TILE_M_V3,
               K,
               TILE_K_V3);
        return -1;
    }

    const int tile_size = TILE_M_V3 * TILE_K_V3;
    const int num_tiles = (M * K) / tile_size;
    const int words_per_tile = tile_size / BM_SIZE;

    int byte_count = 0;
    int sum_tile_bytes = 0;
    int global_tile_bytes = 0;
    int bitmap_idx = 0;
    int global_offset_idx = 0;
    int col_idx = 0;
    int total_nnz = 0;
    int total_padding_bytes = 0;
    int align_errors = 0;

    *Compressed_Val_q4 = (uint8_t*)malloc((size_t)M * K / 2 * sizeof(uint8_t));
    *bitmap = (uint64_t*)malloc((size_t)M * K / BM_SIZE * sizeof(uint64_t));
    *TileOffsets_bytes = (int*)malloc((size_t)(num_tiles + 1) * sizeof(int));
    *ColInfo_q4 = (uint32_t*)malloc((size_t)num_tiles * TILE_K_V3 * sizeof(uint32_t));
    *RowScale = (half*)malloc((size_t)M * sizeof(half));
    if (per_grouping != nullptr) {
        *per_grouping = true;
    }

    if (*Compressed_Val_q4 == nullptr || *bitmap == nullptr || *TileOffsets_bytes == nullptr || *ColInfo_q4 == nullptr
        || *RowScale == nullptr) {
        printf("InitSparseMatrixA_CST_BM_v3_int4: malloc failed.\n");
        return -1;
    }

    // Per-row symmetric scale: max(abs(row))/7.0, default 1.0 for all-zero rows.
    for (int row = 0; row < M; ++row) {
        float max_abs = 0.0f;
        const half* row_ptr = A_h + (size_t)row * K;
        for (int col = 0; col < K; ++col) {
            const float v = fabsf(__half2float(row_ptr[col]));
            if (v > max_abs) {
                max_abs = v;
            }
        }
        const float scale = (max_abs > 0.0f) ? (max_abs / 7.0f) : 1.0f;
        (*RowScale)[row] = __float2half(scale);
    }

    const int num_tile_rows = M / TILE_M_V3;
    const int num_tile_cols = K / TILE_K_V3;
    for (int block_row_idx = 0; block_row_idx < num_tile_rows; ++block_row_idx) {
        for (int block_col_idx = 0; block_col_idx < num_tile_cols; ++block_col_idx) {
            uint64_t tile_bitmap[words_per_tile];
#pragma unroll
            for (int i = 0; i < words_per_tile; ++i) {
                tile_bitmap[i] = 0ULL;
            }

            int lag_col_byte_count = 0;
            for (int col_offset = 0; col_offset < TILE_K_V3; ++col_offset) {
                const int col_byte_offset = lag_col_byte_count;
                int nnz_this_col = 0;
                uint8_t packed_byte = 0;
                bool has_low_nibble = false;
                const int byte_count_before_col = byte_count;

                for (int row_offset = 0; row_offset < TILE_M_V3; ++row_offset) {
                    const int linear_idx = col_offset * TILE_M_V3 + row_offset;
                    const int global_row = block_row_idx * TILE_M_V3 + row_offset;
                    const int global_col = block_col_idx * TILE_K_V3 + col_offset;
                    const int addr = global_row * K + global_col;
                    const half val = A_h[addr];
                    const float val_f = __half2float(val);
                    if (val_f != 0.0f) {
                        tile_bitmap[linear_idx / BM_SIZE] |= (1ULL << (linear_idx % BM_SIZE));
                        const float scale = __half2float((*RowScale)[global_row]);
                        const int8_t q = quantize_symmetric_int4(val_f, scale);
                        const uint8_t nibble = static_cast<uint8_t>(q) & 0x0F;  // 2's-complement nibble
                        if (!has_low_nibble) {
                            packed_byte = nibble;
                            has_low_nibble = true;
                        } else {
                            (*Compressed_Val_q4)[byte_count++] = static_cast<uint8_t>(packed_byte | (nibble << 4));
                            has_low_nibble = false;
                        }
                        ++nnz_this_col;
                        ++total_nnz;
                    }
                }

                if (has_low_nibble) {
                    (*Compressed_Val_q4)[byte_count++] = packed_byte;
                }

                const int packed_bytes = (nnz_this_col + 1) / 2;
                const int padding_bytes = (ALIGN_SIZE - (packed_bytes % ALIGN_SIZE)) % ALIGN_SIZE;
                for (int i = 0; i < padding_bytes; ++i) {
                    (*Compressed_Val_q4)[byte_count++] = 0;
                }
                total_padding_bytes += padding_bytes;

                const int col_written_bytes = byte_count - byte_count_before_col;
                if (col_written_bytes != (packed_bytes + padding_bytes)) {
                    printf("InitSparseMatrixA_CST_BM_v3_int4: internal byte packing mismatch at tile(%d,%d), col=%d.\n",
                           block_row_idx,
                           block_col_idx,
                           col_offset);
                    return -1;
                }

                const uint16_t offset16 = static_cast<uint16_t>(col_byte_offset);
                const uint16_t nnz16 = static_cast<uint16_t>(nnz_this_col);
                (*ColInfo_q4)[col_idx++] = (static_cast<uint32_t>(offset16) << 16) | nnz16;
                if ((col_byte_offset % ALIGN_SIZE) != 0) {
                    ++align_errors;
                }
                lag_col_byte_count += packed_bytes + padding_bytes;
            }

            for (int i = 0; i < words_per_tile; ++i) {
                (*bitmap)[bitmap_idx++] = tile_bitmap[i];
            }

            const int tile_bytes = lag_col_byte_count;
            (*TileOffsets_bytes)[global_offset_idx++] = sum_tile_bytes;
            sum_tile_bytes += tile_bytes;

            if (per_grouping != nullptr) {
                if (global_tile_bytes == 0) {
                    global_tile_bytes = tile_bytes;
                } else if (global_tile_bytes != tile_bytes && *per_grouping) {
                    printf("Tile per-grouping failed(v3-int4)! prev: %d, current: %d\n",
                           global_tile_bytes,
                           tile_bytes);
                    global_tile_bytes = tile_bytes;
                    *per_grouping = false;
                }
            }
        }
    }
    (*TileOffsets_bytes)[global_offset_idx] = sum_tile_bytes;

    for (int t = 0; t < (num_tiles + 1); ++t) {
        const int off = (*TileOffsets_bytes)[t];
        if ((off % ALIGN_SIZE) != 0) {
            printf("[ALIGN-ERR-v3-int4] TileOffsets_bytes[%d]=%d not aligned to %d(bytes)\n", t, off, ALIGN_SIZE);
            ++align_errors;
        }
    }
    for (int t = 0; t < num_tiles; ++t) {
        for (int c = 0; c < TILE_K_V3; ++c) {
            const int idx = t * TILE_K_V3 + c;
            const int off = static_cast<int>((*ColInfo_q4)[idx] >> 16);
            if ((off % ALIGN_SIZE) != 0) {
                printf("[ALIGN-ERR-v3-int4] ColInfo offset[tile=%d,col=%d]=%d not aligned to %d(bytes)\n",
                       t,
                       c,
                       off,
                       ALIGN_SIZE);
                ++align_errors;
            }
        }
    }

    const int total_bytes = total_nnz / 2 + (total_nnz % 2) + total_padding_bytes;
    if (total_bytes > 0) {
        const double overhead = 100.0 * (double)total_padding_bytes / (double)total_bytes;
        const double overhead_matrix = 100.0 * (double)total_padding_bytes / (double)((M * K) / 2);
        printf("[PADDING-v3-int4] nnz=%d, padding(bytes)=%d, total(bytes)=%d, overhead(value)=%.2f%%, overhead(matrix)=%.2f%%\n",
               total_nnz,
               total_padding_bytes,
               total_bytes,
               overhead,
               overhead_matrix);
    } else {
        printf("[PADDING-v3-int4] Matrix empty, no overhead.\n");
    }
    if (bitmap_idx != (M * K / BM_SIZE)) {
        printf("bitmap_idx mismatch(v3-int4)! bitmap_idx: %d, expected: %d\n", bitmap_idx, M * K / BM_SIZE);
    }
    if (align_errors > 0) {
        printf("[ALIGN-v3-int4] total alignment errors: %d\n", align_errors);
    }

    return num_tiles;
}

static inline uint64_t popcnt64(uint64_t x) {
    // Use builtin if available; fallback otherwise.
    #if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint64_t>(__builtin_popcountll(x));
    #else
    // Kernighan's method
    uint64_t c = 0;
    while (x) { x &= (x - 1); ++c; }
    return c;
    #endif
}

__half InitInputBitmap_CST_BM(uint64_t** bitmap_B,
                                             const __half* B,
                                             int K_GLOBAL,
                                             int s_dp) {
    // Validate pointers and sizes
    if (bitmap_B == nullptr || B == nullptr || K_GLOBAL <= 0) {
        if (bitmap_B) *bitmap_B = nullptr;
        return __float2half(nanf(""));  // return NaN half
    }

    // Clamp sparsity to [0, 100]
    if (s_dp < 0) s_dp = 0;
    if (s_dp > 100) s_dp = 100;

    const int bitmap_size = (K_GLOBAL + 63) / 64;
    *bitmap_B = (uint64_t*)malloc(sizeof(uint64_t) * bitmap_size);
    if (*bitmap_B == nullptr) {
        return __float2half(nanf(""));
    }
    memset(*bitmap_B, 0, sizeof(uint64_t) * bitmap_size);

    const float zero_ratio    = static_cast<float>(s_dp) / 100.0f;
    const float nonzero_ratio = 1.0f - zero_ratio;

    // Decide number of nonzeros to keep (round to nearest for best ratio fidelity)
    int target_nonzeros = static_cast<int>(std::round(nonzero_ratio * static_cast<float>(K_GLOBAL)));
    if (target_nonzeros < 0) target_nonzeros = 0;
    if (target_nonzeros > K_GLOBAL) target_nonzeros = K_GLOBAL;

    // Edge case: keep none
    if (target_nonzeros == 0) {
        // All zeros; define threshold as +inf, so |x| > τ is false for finite |x|
        __half tau_half = __float2half(std::numeric_limits<float>::infinity());
        return tau_half;
    }

    // Edge case: keep all
    if (target_nonzeros == K_GLOBAL) {
        for (int i = 0; i < bitmap_size; ++i) (*bitmap_B)[i] = ~0ULL;
        const int rem = K_GLOBAL % 64;
        if (rem > 0) {
            const uint64_t mask = (1ULL << rem) - 1ULL;
            (*bitmap_B)[bitmap_size - 1] &= mask;
        }
        // Threshold = min |B[i]| in half precision (so that |x| >= τ holds for all kept elements)
        float min_abs_f = std::numeric_limits<float>::infinity();
        for (int i = 0; i < K_GLOBAL; ++i) {
            float v = fabsf(__half2float(B[i]));
            if (v < min_abs_f) min_abs_f = v;
        }
        return __float2half(min_abs_f);
    }

    // Build magnitudes (float) for selection
    std::vector<float> mags_f(K_GLOBAL);
    for (int i = 0; i < K_GLOBAL; ++i) mags_f[i] = fabsf(__half2float(B[i]));

    // Use nth_element to find the cutoff at rank (K - k) in ascending order
    const int k   = target_nonzeros;
    const int nth = K_GLOBAL - k;  // 0-based index
    std::vector<float> mags_copy = mags_f;   // nth_element mutates
    std::nth_element(mags_copy.begin(), mags_copy.begin() + nth, mags_copy.end());
    const float tau_f = mags_copy[nth];

    // Quantize cutoff to half precision; tie-handling will use half comparisons
    const __half tau_half = __float2half(tau_f);

    // First pass: select all with |B[i]| (half) strictly greater than tau_half
    // Ties at the cutoff are pruned (not filled) to avoid host/kernel mismatch on tie handling.
    int selected = 0;
    for (int i = 0; i < K_GLOBAL; ++i) {
        // Compare in half domain for deterministic tie behavior
        __half a = __float2half(fabsf(__half2float(B[i])));
        // Strictly greater than tau_half
        if (a > tau_half) {
            const int wi = i / 64, bi = i % 64;
            (*bitmap_B)[wi] |= (1ULL << bi);
            ++selected;
        }
    }

    // Mask tail invalid bits in the last word
    const int rem = K_GLOBAL % 64;
    if (rem > 0) {
        const uint64_t mask = (1ULL << rem) - 1ULL;
        (*bitmap_B)[bitmap_size - 1] &= mask;
    }

    // --- Optional verification (can be removed in production) ---
    {
        long long total_set_bits = 0;
        for (int i = 0; i < bitmap_size; ++i) {
            total_set_bits += static_cast<long long>(popcnt64((*bitmap_B)[i]));
        }
        const float actual_nonzero_ratio = static_cast<float>(total_set_bits) / static_cast<float>(K_GLOBAL);
        const float actual_zero_ratio    = 1.0f - actual_nonzero_ratio;
        std::printf("\n--- Bitmap Verification (half) ---\n");
        std::printf("Target sparsity (zero ratio): %.4f (s_dp=%d)\n", zero_ratio, s_dp);
        std::printf("Target density (nonzero):     %.4f\n", nonzero_ratio);
        std::printf("Actual Nonzero Ratio:         %.4f (%lld / %d bits set)\n",
                    actual_nonzero_ratio, total_set_bits, K_GLOBAL);
        std::printf("Actual Zero Ratio:            %.4f\n", actual_zero_ratio);
        std::printf("Threshold tau (|x| cutoff):   %.8g (float view)\n", tau_f);
        std::printf("-----------------------------------\n");
    }

    return tau_half;
}


void apply_bitmap_mask_half(
    __half* output,
    const __half* input,
    int N,
    const uint64_t* bitmap_B)
{
    for (int i = 0; i < N; i++) {
        int word_idx = i / 64;       // 해당 비트맵 워드 index
        int bit_idx  = i % 64;       // 워드 내 bit 위치
        uint64_t mask = (uint64_t)1 << bit_idx;

        if (bitmap_B[word_idx] & mask) {
            // bit == 1 → 값 유지
            output[i] = input[i];
        } else {
            // bit == 0 → zero
            output[i] = __float2half(0.0f);
        }
    }
}


int InitSparseMatrixA_bitmap_v6(
    half* A_h,
    int M,
    int K,
    int tile_M,  // 8 elements, bitmap tile
    int tile_M_median,  // 16 elements(2 bitmaps), TCTile
    int tile_M_global,  // 64, GroupTiile
    int tile_K,  // 8 elements, bitmap tile
    int tile_K_median,  // 64, ?
    int tile_K_global,  // 64, ?r
    half** Compressed_Val,
    int** TileOffsets,
    int** TileOffsets_median,
    int** TileOffsets_global,
    uint64_t** bitmap,
    int& max_nnz_count)
{
    // Calc tile counts
    int num_tiles_M = M / tile_M;
    int num_tiles_K = K / tile_K;
    int num_tiles = num_tiles_M * num_tiles_K;
    
    int num_median_tiles_M = M / tile_M_median;
    int num_median_tiles_K = K / tile_K_median;
    int num_median_tiles = num_median_tiles_M * num_median_tiles_K;

    int num_global_tiles_M = M / tile_M_global;
    int num_global_tiles_K = K / tile_K_global;
    int num_global_tiles = num_global_tiles_M * num_global_tiles_K;

    // malloc
    *Compressed_Val = (half*)malloc(M * K * sizeof(half));
    *TileOffsets = (int*)malloc(num_tiles * sizeof(int));
    *TileOffsets_median = (int*)malloc(num_median_tiles * (tile_M_median / tile_M * tile_K_median / tile_K) * sizeof(int));
    *TileOffsets_global = (int*)malloc((num_global_tiles + 1) * sizeof(int));
    *bitmap = (uint64_t*)malloc(num_tiles * sizeof(uint64_t));

    if (*Compressed_Val == nullptr || *TileOffsets == nullptr || 
        *TileOffsets_median == nullptr || *TileOffsets_global == nullptr || *bitmap == nullptr) {
        return -1;
    }

    int val_count = 0;
    int tile_idx = 0;
    int median_offset_idx = 0;
    // vector_name(element_nums, init_value)
    std::vector<int> global_val_counts(num_global_tiles + 1, 0);
    max_nnz_count = 0;

    /*
    TileOffsets : offset per bitmap(i.e. bitmap offset)
    TileOffsets_median : 

    */
    // Traverse all global tiles
    for (int global_tile_m = 0; global_tile_m < num_global_tiles_M; ++global_tile_m) {
        for (int global_tile_k = 0; global_tile_k < num_global_tiles_K; ++global_tile_k) {
            int global_row_start = global_tile_m * tile_M_global;
            int global_col_start = global_tile_k * tile_K_global;
            int global_val_count = 0;
            
            int median_val_count = 0;
            (*TileOffsets_median)[median_offset_idx++] = 0;  // The starting offset of each median tile is 0
            // Traverse the median tiles within the global tile (in row-major, but column form because of iterator)
            for (int median_tile_m = 0; median_tile_m < tile_M_global / tile_M_median; ++median_tile_m) {
                for (int median_tile_k = 0; median_tile_k < tile_K_global / tile_K_median; ++median_tile_k) {
                    int median_row_start = global_row_start + median_tile_m * tile_M_median;
                    int median_col_start = global_col_start + median_tile_k * tile_K_median;
                    // Process the 2x2 small tile groups within the median tile(MedianTile) in row-major
                    for (int local_tile_m_group = 0; local_tile_m_group < tile_M_median / tile_M; local_tile_m_group += 2) {    //1 itrs
                        for (int local_tile_k_group = 0; local_tile_k_group < tile_K_median / tile_K; local_tile_k_group += 2) {    //4 itrs
                            // Process the 2x2 small tile groups in column-major order(TCTile)
                            for (int j = 0; j < 2; ++j)  {  // col
                                for (int i = 0; i < 2; ++i) {   // row
                                    int local_tile_k = local_tile_k_group + j;
                                    int local_tile_m = local_tile_m_group + i;

                                    int col_start = median_col_start + local_tile_k * tile_K;
                                    int row_start = median_row_start + local_tile_m * tile_M;

                                    uint64_t tile_bitmap = 0;
                                    int local_val_count = 0;

                                    // handle small tile(BitmapTile) in row-major
                                    for (int row_offset = 0; row_offset < tile_M; ++row_offset) {
                                        for (int col_offset = 0; col_offset < tile_K; ++col_offset) {
                                            int row = row_start + row_offset;
                                            int col = col_start + col_offset;

                                            if (row < M && col < K) {
                                                half val = A_h[row * K + col];
                                                if (__half2float(val) != 0.0f) {
                                                    tile_bitmap |= (1ULL << (row_offset * tile_K + col_offset));
                                                    (*Compressed_Val)[val_count++] = val;
                                                    local_val_count++;
                                                    median_val_count++;
                                                    global_val_count++;
                                                }
                                            }
                                        }
                                    }

                                    (*bitmap)[tile_idx] = tile_bitmap;
                                    (*TileOffsets)[tile_idx] = local_val_count; //(nonzeros within bitmap)
                                    ++tile_idx; //bitmap tile index
                                }
                            }
                        }
                    }
                    if(median_tile_m < (tile_M_global / tile_M_median - 1) or median_tile_k < (tile_K_global / tile_K_median - 1)){
                        // Update TileOffsets_median
                        (*TileOffsets_median)[median_offset_idx] = median_val_count;
                        median_offset_idx++;
                    } 

                }
            }

            // Additional padding for global tiles (if necessary)
            // Q: Why global_padding is included in val_count? Isn't zero?
            int global_padding = (8 - (global_val_count % 8)) % 8;
            for (int p = 0; p < global_padding; ++p) {
                (*Compressed_Val)[val_count++] = __float2half(0.0f);
            }
            global_val_count += global_padding;

            // Update global_val_counts and max_nnz_count
            global_val_counts[global_tile_m * num_global_tiles_K + global_tile_k + 1] = global_val_count;
            if (global_val_count > max_nnz_count) {
                max_nnz_count = global_val_count;
            }
        }
    }

    // Calculate offsets for global tiles
    (*TileOffsets_global)[0] = 0;
    for (int i = 1; i <= num_global_tiles; ++i) {
        global_val_counts[i] += global_val_counts[i - 1];
        (*TileOffsets_global)[i] = global_val_counts[i];
    }

    // Reduce the size of Compressed_Val to the actually required size
    *Compressed_Val = (half*)realloc(*Compressed_Val, val_count * sizeof(half));

    return num_global_tiles;
}
void printBinary(uint64_t number) {
    for (int bit = 63; bit >= 0; --bit) {
        std::cout << ((number >> bit) & 1);
    }
}
void print_bitmap_results(half* Compressed_Val, int* TileOffsets, uint64_t* bitmap, int num_tiles, int val_count) {
    std::cout << "Compressed_Val: ";
    for (int i = 0; i < val_count; ++i) {
        std::cout << __half2float(Compressed_Val[i]) << " ";
    }
    std::cout << std::endl;
    std::cout << "TileOffsets: ";
    for (int i = 0; i < num_tiles+1; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "Bitmaps: ";
    for (int i = 0; i < num_tiles; ++i) {
        std::cout << i << " " << std::hex << bitmap[i] << " " << std::dec << bitmap[i] << " ";
        printBinary(bitmap[i]);
        std::cout << std::endl;
    }
    std::cout << std::dec << std::endl;
}
void print_bitmap_v3_results(half* Compressed_Val, int* TileOffsets, int* TileOffsets_global, uint64_t* bitmap, 
                            int num_tiles, int num_global_tiles, int val_count) {

    std::cout << "Compressed_Val: ";
    for (int i = 0; i < val_count; ++i) {
        std::cout << __half2float(Compressed_Val[i]) << " ";
    }
    std::cout << std::endl;
    std::cout << "TileOffsets: ";
    for (int i = 0; i < num_tiles; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "TileOffsets_global: ";
    for (int i = 0; i <= num_global_tiles; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets_global[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "Bitmaps: ";
    for (int i = 0; i < num_tiles; ++i) {
        std::cout << i << " " << std::hex << bitmap[i] << " " << std::dec << bitmap[i] << " ";
        printBinary(bitmap[i]);
        std::cout << std::endl;
    }
    std::cout << std::dec << std::endl;
}
void print_bitmap_v6_results(half* Compressed_Val, int* TileOffsets, 
                             int* TileOffsets_median, int* TileOffsets_global, 
                             uint64_t* bitmap, int num_tiles, 
                             int num_median_tiles, int num_global_tiles, 
                             int val_count) {
    std::cout << "TileOffsets: ";
    for (int i = 0; i < num_tiles; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "TileOffsets_median: ";
    for (int i = 0; i < num_median_tiles; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets_median[i] << " ";
    }
    std::cout << std::endl;

    std::cout << "TileOffsets_global: ";
    for (int i = 0; i <= num_global_tiles; ++i) {
        std::cout << "-i: " << i << " " << TileOffsets_global[i] << " ";
    }
    std::cout << std::endl;
    std::cout << "Bitmaps: ";
    for (int i = 0; i < num_tiles; ++i) {
        std::cout << i << " " << std::hex << bitmap[i] << " " << std::dec << bitmap[i] << " ";
        printBinary(bitmap[i]);
        std::cout << std::endl;
    }
    std::cout << std::dec << std::endl;
}

__host__ void
checkCudaMemcpy(void* dst, const void* src, size_t size, cudaMemcpyKind kind, int line) {
    if (!dst || !src || size == 0) {
        fprintf(stderr, "Invalid memcpy args at line %d: dst=%p, src=%p, size=%lu\n", line, dst, src, size);
        exit(EXIT_FAILURE);
    }
    cudaError_t err = cudaMemcpy(dst, src, size, kind);
    if (err != cudaSuccess) {
        fprintf(stderr, "cudaMemcpy failed at line %d: %s\n", line, cudaGetErrorString(err));
        exit(EXIT_FAILURE);
    }
}

// Column-major CSV 저장
void save_half_matrix_to_csv(const __half* data,
                                      size_t M_GLOBAL,
                                      size_t N_GLOBAL,
                                      const char* filename) {
    // 1) 파일 오픈
    std::ofstream file_out(filename);
    if (!file_out.is_open()) {
        std::fprintf(stderr, "Error: cannot open file: %s\n", filename);
        return;
    }

    // 2) 입력 포인터 검증
    if (data == nullptr) {
        std::fprintf(stderr, "Error: input data pointer is null.\n");
        file_out.close();
        return;
    }

    // 3) column-major로 CSV 저장 (각 행을 한 줄로, 열 사이 콤마)
    //    즉, data[j * M_GLOBAL + i] 순서로 접근
    for (size_t i = 0; i < M_GLOBAL; ++i) {
        for (size_t j = 0; j < N_GLOBAL; ++j) {
            float v = __half2float(data[j * M_GLOBAL + i]);
            file_out << v;
            if (j + 1 < N_GLOBAL) file_out << ',';
        }
        file_out << '\n';
    }

    file_out.close();
    std::printf("[Info] Data has been successfully saved (col-major) to '%s'.\n", filename);
}


// For column-major
void save_half_array_to_csv(const __half* data,
                            size_t M_GLOBAL,
                            size_t N_GLOBAL,
                            const char* filename) {
    if (N_GLOBAL == 0 || data == nullptr) {
        std::fprintf(stderr, "Error: invalid input (N_GLOBAL==0 or data==nullptr).\n");
        return;
    }
    save_half_matrix_to_csv(data, M_GLOBAL, N_GLOBAL, filename);
}

// ================= CSV save helpers =================

// Row-major matrix (A: [M x K], row-major)
static inline void save_half_matrix_rowmajor_to_csv(const __half* data,
                                                    size_t rows, size_t cols,
                                                    const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            float v = __half2float(data[i * cols + j]);
            std::fprintf(fp, (j + 1 < cols) ? "%g," : "%g", v);
        }
        std::fprintf(fp, "\n");
    }
    fclose(fp);
    std::printf("[Info] Saved row-major half matrix to '%s'\n", filename);
}

// Col-major matrix (B or device results, leading dim = rows)
static inline void save_half_matrix_colmajor_to_csv(const __half* data,
                                                    size_t rows, size_t cols,
                                                    const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            float v = __half2float(data[j * rows + i]);
            std::fprintf(fp, (j + 1 < cols) ? "%g," : "%g", v);
        }
        std::fprintf(fp, "\n");
    }
    fclose(fp);
    std::printf("[Info] Saved col-major half matrix to '%s'\n", filename);
}

// 1D vectors
static inline void save_half_vector_to_csv(const __half* data, size_t n, const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(fp, "%g\n", __half2float(data[i]));
    }
    fclose(fp);
    std::printf("[Info] Saved half vector to '%s' (n=%zu)\n", filename, n);
}

static inline void save_u64_vector_to_csv(const uint64_t* data, size_t n, const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(fp, "%llu\n", static_cast<unsigned long long>(data[i]));
    }
    fclose(fp);
    std::printf("[Info] Saved u64 vector to '%s' (n=%zu)\n", filename, n);
}

static inline void save_i32_vector_to_csv(const int* data, size_t n, const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(fp, "%d\n", data[i]);
    }
    fclose(fp);
    std::printf("[Info] Saved i32 vector to '%s' (n=%zu)\n", filename, n);
}

static inline void save_u32_vector_to_csv(const uint32_t* data, size_t n, const char* filename) {
    FILE* fp = fopen(filename, "w");
    if (!fp) { std::fprintf(stderr, "open failed: %s\n", filename); return; }
    for (size_t i = 0; i < n; ++i) {
        std::fprintf(fp, "%u\n", data[i]);
    }
    fclose(fp);
    std::printf("[Info] Saved u32 vector to '%s' (n=%zu)\n", filename, n);
}
// ====================================================

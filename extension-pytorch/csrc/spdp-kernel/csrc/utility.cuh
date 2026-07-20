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

#ifndef UTILITY_H_
#define UTILITY_H_

#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdio.h>

#include <cstdint>

#include <curand_kernel.h>
#include <driver_functions.h>

#include "utility.cuh"
#include "AsyncCopy_PTX.cuh"
#include "TilingConfig.h"
#include "MMA_PTX.cuh"
#include "spdp_v3_config.cuh"

#define UINT64_PER_128B 2 

#define WARP_SIZE 32
#define BLOCK_DIM_X 32
#define BLOCK_DIM_Y 4

#define VEC_OFFSET BLOCK_DIM_X
#define MAT_OFFSET BLOCK_DIM_X * BLOCK_DIM_Y

#define BLOCK_DIM 128
#define WARPBLOCK (TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM / 32))
#define NUM_WARPS (BLOCK_DIM / WARP_SIZE)

#define TILE_M_SPMV 64
#define TILE_K_SPMV 64

#define TILE_M_SPMM 64

#define TILE_PER_MEDTILE 4
#define MMA_PER_ITR (TILE_K_SPMV / WARP_SIZE)

#define COL_ASYNC_SIZE 16
#define BM_ASYNC_SIZE 16
#define SP_ASYNC_SIZE 16
#define X_ASYNC_SIZE 16

#define PAD_HALF 2
#define TILE_K_PAD_SPMV (TILE_K_SPMV+PAD_HALF)

// V4 metadata packing for TILE_M_V3 x TILE_K_V3 (256x16):
// - ColOffsetPacked: 16 offset16 packed into 8 u32 words (32B)
// - ColIDPacked: thread-major col_id (4-bit), 64 u32 words (256B)
//   word_idx = tid >> 1
//   shift = ((tid & 1) << 4) + (slot << 2), slot in [0,3]
#define V4_COL_OFFSET_WORDS (TILE_K_V3 / 2)
#define V4_COPY_UNITS_PER_TILE (TILE_V3_ELEMS * static_cast<int>(sizeof(half)) / SP_ASYNC_SIZE)
#define V4_COLID_WORDS_PER_TILE (V4_COPY_UNITS_PER_TILE / 8)
#define V4_COLMETA_WORDS_PER_TILE (V4_COL_OFFSET_WORDS + V4_COLID_WORDS_PER_TILE)
// Int4 v4 metadata:
// - ColOffsetPacked_q4: same 8 u32 words (32B)
// - ColIDPacked_q4: thread-major col_id (4-bit), one copy-unit per thread
//   word_idx = tid >> 3, shift = (tid & 7) << 2
#define V4_INT4_COPY_UNITS_PER_TILE ((TILE_V3_ELEMS / 2) / SP_ASYNC_SIZE)
#define V4_INT4_COLID_WORDS_PER_TILE (V4_INT4_COPY_UNITS_PER_TILE / 8)
///////////////////////////// DATA TYPES //////////////////////////////

struct uint4_2 {
  uint8_t data;

  uint4_2(uint8_t x = 0, uint8_t y = 0) {
    setX(x);
    setY(y);
  }

  __host__ __device__ uint8_t getX() const {
    return data & 0x0F;  // get the lower 4 bits
  }

  __host__ __device__ uint8_t getY() const {
    return (data >> 4) & 0x0F;  // get the upper 4 bits
  }

  __host__ __device__ void setX(uint8_t x) {
    data = (data & 0xF0) | (x & 0x0F);  // set the lower 4 bits
  }

  __host__ __device__ void setY(uint8_t y) {
    data = (data & 0x0F) | ((y & 0x0F) << 4);  // set the upper 4 bits
  }
};

struct half4 {
  half x, y, z, w;
};
struct int8_2 {
  int8_t x, y;
};
struct uint4_2_4 {
  uint4_2 x, y, z, w;
};

///////////////////////////// CUDA UTILITIES //////////////////////////////

// Define the error checking function
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)



void print_cuda_info() {
  // for fun, just print out some stats on the machine

  int deviceCount = 0;
  cudaError_t err = cudaGetDeviceCount(&deviceCount);

  printf("---------------------------------------------------------\n");
  printf("Found %d CUDA devices\n", deviceCount);

  for (int i = 0; i < deviceCount; i++) {
    cudaDeviceProp deviceProps;
    cudaGetDeviceProperties(&deviceProps, i);
    printf("Device %d: %s\n", i, deviceProps.name);
    printf("   SMs:        %d\n", deviceProps.multiProcessorCount);
    printf("   Global mem: %.0f MB\n",
           static_cast<float>(deviceProps.totalGlobalMem) / (1024 * 1024));
    printf("   CUDA Cap:   %d.%d\n", deviceProps.major, deviceProps.minor);
  }
  printf("---------------------------------------------------------\n");
}

void check(cudaError_t result, char const* const func, const char* const file,
           int const line) {
  if (result) {
    fprintf(stderr, "CUDA error = %s at %s:%d '%s'\n",
            cudaGetErrorString(result), file, line, func);
    exit(1);
  }
}

__global__ void generate_random_numbers(half* numbers, int Np) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < Np) {
    curandState state;
    curand_init(clock64(), i, 0, &state);
    numbers[i] = __float2half(curand_uniform(&state));
  }
}

__global__ void generate_random_int8_numbers(int8_t* numbers, int Np) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < Np) {
    curandState state;
    curand_init(clock64(), i, 0, &state);
    numbers[i] = static_cast<int8_t>(curand(&state) % 256 -
                                     128);  // Random int8 number [-128, 127]
  }
}

__global__ void generate_random_int4_numbers(uint4_2* numbers, int Np) {
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  if (i < Np) {
    curandState state;
    curand_init(clock64(), i, 0, &state);
    numbers[i].setX(
        static_cast<uint8_t>(curand(&state) % 16));  // Random number [0, 15]
    curand_init(clock64(), i, 0, &state);
    numbers[i].setY(
        static_cast<uint8_t>(curand(&state) % 16));  // Random number [0, 15]
  }
}
__device__ inline __half half_abs(__half h) {
    // IEEE 754 half: 1 sign bit + 5 exp bits + 10 mantissa bits
    unsigned short bits = *(unsigned short*)&h;
    bits &= 0x7FFF;  // clear sign bit
    return *(__half*)&bits;
}




// New features: Copy size is X * 64 Uint64, X can be  1 // for BitmapV2
// Loading size : TILE_K_SPMV * TILE_M_SPMV / 8 B
// Generally loading size ls small, therefore SP_ASYNC_SIZE=4(update : cp.async.cg, which bypass L2 cache only supports 16B)
// Warning : Works only for TILE_K_SPMV>=1024
__device__ __forceinline__ void CopyTileFromGlobalToShared_Bitmap_1_64(uint64_t* __restrict__ SharedPTR,
                                                               const uint64_t* GlobalPTR,
                                                               bool        Pred = true)
{
    //
    int lane_id       = threadIdx.x % 32;

    int       warp_id            = threadIdx.x / 32;
    int       TotalNumOfCopyUnit = (TILE_M_SPMV * TILE_K_SPMV - 1) / (8 * BM_ASYNC_SIZE * WARP_SIZE) + 1;  // per warp. ceil considering the padding
    bool AsyncCopyPredictor = warp_id < TotalNumOfCopyUnit && Pred;  
    const uint64_t* GlobalPTR_Unit        = GlobalPTR;  
    uint64_t* __restrict__ SharedPTR_Unit = SharedPTR; 
    cp_async<BM_ASYNC_SIZE>(SharedPTR_Unit + warp_id * WARP_SIZE * (BM_ASYNC_SIZE/8) + lane_id * BM_ASYNC_SIZE / 8,
                     GlobalPTR_Unit + warp_id * WARP_SIZE * (BM_ASYNC_SIZE/8) + lane_id * BM_ASYNC_SIZE / 8,   
                     AsyncCopyPredictor); 
    //TODO: size support
}

// Loading size : NNZ * 2B
// Generally loading size is huge, therefore SP_ASYNC_SIZE=16
// With other SP_ASYNC_SIZE, NNZ_8, iteration implementation may differ
// TODO: Optimization opportunity remains for iterations(not many iterations might be needed)




__device__ __forceinline__ void CopyTileFromGlobalToShared_Sparse_wDP_v3_256x16(half* __restrict__ SharedPTR,
                                                                                  const half* GlobalPTR,
                                                                                  const int NNZ,
                                                                                  const half* __restrict__ smem_B,
                                                                                  const half threshold,
                                                                                  const uint32_t* ColInfo_ThisCol,
                                                                                  bool Pred = true)
{
    (void)NNZ;
    const int MAX_TILE_NNZ = TILE_M_V3 * TILE_K_V3 * 2 / SP_ASYNC_SIZE;  // 512
    const int units_per_col = TILE_M_V3 * 2 / SP_ASYNC_SIZE;              // 32
#pragma unroll(1)
    for (int i = threadIdx.x; i < MAX_TILE_NNZ; i += BLOCK_DIM) {
        const int col_id = i / units_per_col;
        const int col_lane_id = i % units_per_col;
        const uint32_t colinfo = ColInfo_ThisCol[col_id];
        const int TileOffsets_ThisCol = static_cast<int>(colinfo >> 16);
        const int NNZ_ThisCol = static_cast<int>(colinfo & 0xFFFF);
        Pred = (col_lane_id < (NNZ_ThisCol + SP_ASYNC_SIZE / 2 - 1) / (SP_ASYNC_SIZE / 2))
               && (half_abs(smem_B[col_id]) >= threshold);
        const half* GlobalPTR_Unit = GlobalPTR + TileOffsets_ThisCol + col_lane_id * SP_ASYNC_SIZE / 2;
        half* __restrict__ SharedPTR_Unit = SharedPTR + TileOffsets_ThisCol + col_lane_id * SP_ASYNC_SIZE / 2;
        cp_async<SP_ASYNC_SIZE>(SharedPTR_Unit, GlobalPTR_Unit, Pred);
    }
}

// N>1 SpMM v3 path does not use dynamic column pruning; keep a dedicated copy helper
// without ColActive dependency to reduce extra shared-memory reads/branches.
__device__ __forceinline__ void CopyTileFromGlobalToShared_Sparse_v3_256x16(
    half* __restrict__ SharedPTR,
    const half* GlobalPTR,
    const int NNZ,
    const uint32_t* ColInfo_ThisCol,
    bool Pred = true)
{
    (void)NNZ;
    const int MAX_TILE_NNZ = TILE_M_V3 * TILE_K_V3 * 2 / SP_ASYNC_SIZE;  // 512
    const int units_per_col = TILE_M_V3 * 2 / SP_ASYNC_SIZE;              // 32
#pragma unroll(1)
    for (int i = threadIdx.x; i < MAX_TILE_NNZ; i += BLOCK_DIM) {
        const int col_id = i / units_per_col;
        const int col_lane_id = i % units_per_col;
        const uint32_t colinfo = ColInfo_ThisCol[col_id];
        const int TileOffsets_ThisCol = static_cast<int>(colinfo >> 16);
        const int NNZ_ThisCol = static_cast<int>(colinfo & 0xFFFF);
        Pred = (col_lane_id < (NNZ_ThisCol + SP_ASYNC_SIZE / 2 - 1) / (SP_ASYNC_SIZE / 2));
        const half* GlobalPTR_Unit = GlobalPTR + TileOffsets_ThisCol + col_lane_id * SP_ASYNC_SIZE / 2;
        half* __restrict__ SharedPTR_Unit = SharedPTR + TileOffsets_ThisCol + col_lane_id * SP_ASYNC_SIZE / 2;
        cp_async<SP_ASYNC_SIZE>(SharedPTR_Unit, GlobalPTR_Unit, Pred);
    }
}

// SPDP_V3_NODP_FLAT_EXPERIMENT:
// Flat contiguous copy for v3 N==1 path. It preserves SPDP payload layout
// and does not apply any dynamic-pruning predicate in the copy stage.

// Flat-copy DP helper: precompute unit->col mapping per thread (register-resident).
__device__ __forceinline__ int ColEndUnitFromColInfo_v3_fp16(uint32_t col_info)
{
    constexpr int elems_per_copy = SP_ASYNC_SIZE / static_cast<int>(sizeof(half));  // 8
    const int col_base = static_cast<int>(col_info >> 16);
    const int nnz_col = static_cast<int>(col_info & 0xFFFF);
    const int col_span = (nnz_col + (elems_per_copy - 1)) & ~(elems_per_copy - 1);
    return (col_base + col_span) / elems_per_copy;
}

__device__ __forceinline__ int UnpackColOffset16_v4(int col, const uint32_t* __restrict__ ColOffsetPacked_ThisTile)
{
    const uint32_t word = ColOffsetPacked_ThisTile[col >> 1];
    const int shift = (col & 1) << 4;  // 0 or 16
    return static_cast<int>((word >> shift) & 0xFFFFu);
}

__device__ __forceinline__ int UnpackColId4_v4_threadmajor(uint32_t colid_word, int tid, int slot)
{
    const int shift = ((tid & 1) << 4) + (slot << 2);
    return static_cast<int>((colid_word >> shift) & 0xFu);
}

__device__ __forceinline__ int UnpackColId4_v4_int4_threadmajor(uint32_t colid_word, int tid)
{
    const int shift = (tid & 7) << 2;
    return static_cast<int>((colid_word >> shift) & 0xFu);
}

__device__ __forceinline__ void CopyTileFromGlobalToShared_ColOffset_v4(
    uint32_t* __restrict__ SharedPTR,
    const uint32_t* __restrict__ GlobalColOffsetPTR,
    bool Pred = true)
{
    constexpr int kU32PerCopy = COL_ASYNC_SIZE / static_cast<int>(sizeof(uint32_t));  // 4
    constexpr int kOffsetCopyUnits = V4_COL_OFFSET_WORDS / kU32PerCopy;                // 2
    const int unit = threadIdx.x;
    if (Pred && unit < kOffsetCopyUnits) {
        cp_async<COL_ASYNC_SIZE>(SharedPTR + unit * kU32PerCopy,
                                 GlobalColOffsetPTR + unit * kU32PerCopy,
                                 true);
    }
}




template<int kSlotsPerThread>
__device__ __forceinline__ void CopyTileFromGlobalToShared_Sparse_wDP_flat_v5_256x16_precomputed(
    half* __restrict__ SharedPTR,
    const half* __restrict__ GlobalPTR,
    const int NNZ,
    const uint16_t bitmap_b_tile,
    const uint32_t colid_word_this_thread,
    bool Pred = true)
{
    const int copy_units = NNZ / (SP_ASYNC_SIZE / static_cast<int>(sizeof(half)));  // NNZ / 8
    constexpr int elems_per_copy = SP_ASYNC_SIZE / static_cast<int>(sizeof(half));   // 8
    static_assert(kSlotsPerThread <= 4, "v5 flat copy expects <=4 slots per thread");
    const int tid = threadIdx.x;

#pragma unroll(1)
    for (int slot = 0; slot < kSlotsPerThread; ++slot) {
        const int unit_idx = tid + slot * BLOCK_DIM;
        const int elem_offset = unit_idx * elems_per_copy;
        const int col_id = UnpackColId4_v4_threadmajor(colid_word_this_thread, tid, slot);
        const bool col_pred = ((bitmap_b_tile >> col_id) & 0x1u) != 0u;
        const bool pred_slot = Pred && (unit_idx < copy_units) && col_pred;
        const half* global_ptr_unit = GlobalPTR + elem_offset;
        half* __restrict__ shared_ptr_unit = SharedPTR + elem_offset;
        cp_async<SP_ASYNC_SIZE>(shared_ptr_unit, global_ptr_unit, pred_slot);
    }
}





// Keep the legacy nonflat-kernel entrypoint name for backward compatibility.
// This path currently performs contiguous tile payload copy.

// // //debugging
// // //hardcoded with NNZ 123004628
// __device__ __forceinline__ void CopyTileFromGlobalToShared_Sparse_wDP_debug(
//     half* __restrict__ SharedPTR,
//     const half* GlobalPTR,
//     const half* GlobalPTR_Original,      // 1. 글로벌 버퍼의 '바이트' 단위 전체 크기
//     const int NNZ,
//     uint64_t BitmapB_ThisTile,
//     const int* TileOffsets_ThisCol,
//     const int* NNZ_ThisCol,
//     bool Pred = true)
// {
//     int GlobalPTR_BufferSize = 123004628 * 2;
//     int MAX_TILE_NNZ = TILE_M_SPMV * TILE_K_SPMV * 2 / SP_ASYNC_SIZE;
//     for (int i = threadIdx.x; i < MAX_TILE_NNZ; i += BLOCK_DIM) {
//         int col_id = i / (TILE_M_SPMV * 2 / SP_ASYNC_SIZE);
//         int col_lane_id = i % (TILE_M_SPMV * 2 / SP_ASYNC_SIZE);

//         Pred = (col_lane_id < (NNZ_ThisCol[col_id] + SP_ASYNC_SIZE / 2 - 1) / (SP_ASYNC_SIZE / 2)) && (BitmapB_ThisTile & (1ULL << col_id));

//         // 2. 오프셋과 최종 주소를 계산합니다.
//         uintptr_t tileoffset_col =  reinterpret_cast<uintptr_t>(TileOffsets_ThisCol);
//         size_t tileoffset_col_value = TileOffsets_ThisCol[col_id];
//         size_t offset_elements = (size_t)tileoffset_col_value + (size_t)col_lane_id * SP_ASYNC_SIZE / 2;
//         const half* final_address = GlobalPTR + offset_elements;
        
//         // C++에서 포인터 주소 값 자체를 다루기 위해 uintptr_t로 캐스팅합니다.
//         uintptr_t final_address_val = reinterpret_cast<uintptr_t>(final_address);

//         // 3. 💥 범위 및 정렬 오류를 확인합니다.
//         // If Pred is true and out-of-range occurs, error message occurs
//         bool is_out_of_range = (GlobalPTR + offset_elements * sizeof(half)) >= (GlobalPTR_Original + GlobalPTR_BufferSize) && Pred;
//         bool is_misaligned = (final_address_val % SP_ASYNC_SIZE) != 0;

//         if (is_out_of_range || is_misaligned) {
//             printf("!!! KERNEL MEMORY ERROR !!! Thread=(%d,%d)\n", blockIdx.x, threadIdx.x);

//             if (is_out_of_range) {
//                  printf("  - TYPE: Out-of-Range Address\n"
//                         "  - Buffer Size: %llu bytes | Access Attempt: %llu bytes\n",
//                         (unsigned long long)GlobalPTR_BufferSize,
//                         (unsigned long long)(offset_elements * sizeof(half)));
//             }
//             if (is_misaligned) {
//                 printf("  - TYPE: Misaligned Address\n"
//                        "  - Address: %p | Required Alignment: %d bytes\n",
//                        final_address, SP_ASYNC_SIZE);
//             }
//             // 디버깅에 유용한 추가 정보 출력
//             printf("  - Details: i=%d, col_id=%d, offset_elements=%llu, col_lane_id=%d, TileOffsets_ThisCol=%p, TileOffsets_ThisCol(updated)=%p, TileOffsets_ThisCol[col_id]=%d\n", 
//                    i, col_id, (unsigned long long)offset_elements, col_lane_id, tileoffset_col, (uintptr_t)TileOffsets_ThisCol, tileoffset_col_value);
            
//             // assert(0);
//             // return;
//         }

//         // 4. 모든 검사를 통과한 경우에만 메모리 복사 수행
//         half* __restrict__ SharedPTR_Unit = SharedPTR + offset_elements;
//         cp_async<SP_ASYNC_SIZE>(SharedPTR_Unit, final_address, Pred);
//     }
// }


__device__ __forceinline__ void CopyTileFromGlobalToShared_X_Vec_v3(half* __restrict__ SharedPTR,
                                                                     const half* GlobalPTR,
                                                                     bool Pred = true)
{
    const int TotalNumOfCopyUnit = TILE_K_V3 * 2 / X_ASYNC_SIZE;
#pragma unroll
    for (int i = threadIdx.x; i < TotalNumOfCopyUnit; i += BLOCK_DIM) {
        const half* GlobalPTR_Unit = GlobalPTR + i * X_ASYNC_SIZE / 2;
        half* __restrict__ SharedPTR_Unit = SharedPTR + i * X_ASYNC_SIZE / 2;
        cp_async<X_ASYNC_SIZE>(SharedPTR_Unit, GlobalPTR_Unit, Pred);
    }
}

template<typename TilingConfig>
__device__ __forceinline__ void CopyTileFromGlobalToShared_X_Mat_v3(
    half* __restrict__ SharedPTR,
    const half* __restrict__ GlobalPTR,
    const int GlobalStride,
    bool Pred = true)
{
    constexpr int kHalfsPerCopy = X_ASYNC_SIZE / 2;
    const int copy_units_per_col = TILE_K_V3 / kHalfsPerCopy;
    const int total_copy_units = copy_units_per_col * TilingConfig::TILE_N2;
#pragma unroll
    for (int i = threadIdx.x; i < total_copy_units; i += BLOCK_DIM) {
        const int n_local = i / copy_units_per_col;
        const int unit_in_col = i % copy_units_per_col;
        const int k_local = unit_in_col * kHalfsPerCopy;
        const half* global_ptr_unit = GlobalPTR + n_local * GlobalStride + k_local;
        half* __restrict__ shared_ptr_unit = SharedPTR + n_local * TILE_K_V3 + k_local;
        cp_async<X_ASYNC_SIZE>(shared_ptr_unit, global_ptr_unit, Pred);
    }
}


__device__ __forceinline__ int unpack_signed_int4(const uint8_t* packed_ptr, int index)
{
    const uint8_t packed = packed_ptr[index >> 1];
    const int shift = (index & 1) << 2;
    const int nibble = (static_cast<int>(packed) >> shift) & 0x0F;
    return (nibble ^ 0x08) - 0x08;
}


__device__ __forceinline__ int xform_signed_int4(uint8_t packed, int index)
{
    const int shift = (index & 1) << 2;
    const int nibble = (static_cast<int>(packed) >> shift) & 0x0F;
    return (nibble ^ 0x08) - 0x08;
}


__device__ __forceinline__ half2 maskloadingv1(uint64_t bitmap, const half* __restrict__ startpos, int lane_id, bool Pred) {
    int lid_offset = lane_id << 1;
    uint64_t bit1 = 1ULL << lid_offset;
    uint64_t bit2 = 2ULL << lid_offset;
    // Calculate the number of ones before lane_id * 2
    int num_ones_before = Pred ? __popcll(bitmap & ((1ULL << lid_offset) - 1)) : 0;
    // Load A_val1 and adjust the offset for A_val2
    half A_val1 = (Pred && bitmap & bit1) ? startpos[num_ones_before++] : __float2half(0.0f);
    half A_val2 = (Pred && bitmap & bit2) ? startpos[num_ones_before] : __float2half(0.0f);
    // Combine two half values into a half2
    return __halves2half2(A_val1, A_val2);
}


__device__ __forceinline__ int8_2 maskloadingv1_int4_raw_i8(uint64_t bitmap,
                                                             const uint8_t* __restrict__ startpos,
                                                             int start_elem,
                                                             int lane_id,
                                                             bool Pred)
{
    const int lid_offset = lane_id << 1;
    const uint64_t lower_mask = (1ULL << lid_offset) - 1ULL;
    const int pair_bits_tmp = static_cast<int>((bitmap >> lid_offset) & 0x3ULL);
    int num_ones_before = Pred ? __popcll(bitmap & lower_mask) : 0;
    const int pair_bits = Pred ? pair_bits_tmp : 0;

    const int8_t zero_i8 = static_cast<int8_t>(0);
    // const int8_t a_val0 = (pair_bits & 0x1)
    //                           ? static_cast<int8_t>(unpack_signed_int4(startpos,
    //                                                                    start_elem + num_ones_before++))
    //                           : zero_i8;
    // const int8_t a_val1 = (pair_bits & 0x2)
    //                           ? static_cast<int8_t>(unpack_signed_int4(startpos,
    //                                                                    start_elem + num_ones_before))
    //                           : zero_i8;
    int8_t a_val0 = (pair_bits & 0x1)
                              ? startpos[(start_elem + num_ones_before) >> 1]
                              : zero_i8;
    a_val0 = xform_signed_int4(a_val0, start_elem + num_ones_before);
    num_ones_before += pair_bits & 0x1;
    int8_t a_val1 = (pair_bits & 0x2)
                              ? startpos[(start_elem + num_ones_before) >> 1]
                              : zero_i8;
    a_val1 = xform_signed_int4(a_val1, start_elem + num_ones_before);
    return int8_2{a_val0, a_val1};
}

__device__ __forceinline__ void CopyTileFromGlobalToShared_ColInfo_ThisCol_v3(uint32_t* __restrict__ SharedPTR,
                                                                                const uint32_t* GlobalPTR,
                                                                                const bool Pred)
{
    const int TotalNumOfCopyUnit = TILE_K_V3 * 4 / COL_ASYNC_SIZE;
    bool AsyncPredictor = threadIdx.x < TotalNumOfCopyUnit && Pred;
    const uint32_t* GlobalPTR_Unit = GlobalPTR;
    uint32_t* __restrict__ SharedPTR_Unit = SharedPTR;
    cp_async<COL_ASYNC_SIZE>(SharedPTR_Unit + threadIdx.x * COL_ASYNC_SIZE / 4,
                             GlobalPTR_Unit + threadIdx.x * COL_ASYNC_SIZE / 4,
                             AsyncPredictor);
}




__device__ __forceinline__ void SpMV_LoadFragAwithBitmapFromShem_v3_256x16(half2* __restrict__ a,
                                                                            const half* __restrict__ ShemVal,
                                                                            const uint64_t* __restrict__ SharedBitmap,
                                                                            const half* __restrict__ smem_B,
                                                                            const half threshold,
                                                                            const uint32_t* ColInfo_ThisCol,
                                                                            bool Pred = true)
{
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;
    if (Pred) {
        const int cols_per_warp = TILE_K_V3 / NUM_WARPS;          // 4
        const int chunks_per_col = (TILE_M_V3 - 1) / 64 + 1;      // 4

#pragma unroll
        for (int i = 0; i < (TILE_M_V3 * TILE_K_V3 / (BLOCK_DIM * 2)); i += chunks_per_col) {
            const int col_idx = i / chunks_per_col;
            const int col_in_tile = warp_id * cols_per_warp + col_idx;
            const uint32_t col_info = ColInfo_ThisCol[col_in_tile];
            int col_base_offset = static_cast<int>(col_info >> 16);
            const bool Col_Pred = half_abs(smem_B[col_in_tile]) >= threshold;

#pragma unroll
            for (int j = 0; j < chunks_per_col; ++j) {
                const int chunk_idx = i + j;
                const uint64_t bitmap = SharedBitmap[chunk_idx];
                a[chunk_idx] = maskloadingv1(bitmap, ShemVal + col_base_offset, lane_id, Col_Pred);
                col_base_offset += __popcll(bitmap);
            }
            col_base_offset = (col_base_offset + 7) & ~7;
        }
    }
}

// Flat-copy DP path: keep decode math identical to v3 loader, but make value-smem
// indexing explicit (value_smem_idx) to match flat payload addressing.


__device__ __forceinline__ void SpMV_LoadFragAwithBitmapFromShem_v5_256x16(
    half2* __restrict__ a,
    const half* __restrict__ ShemVal,
    const uint64_t* __restrict__ SharedBitmap,
    const uint16_t bitmap_b_tile,
    const uint32_t* __restrict__ ColOffsetPacked_ThisTile,
    bool Pred = true)
{
    const int warp_id = threadIdx.x / 32;
    const int lane_id = threadIdx.x % 32;
    if (Pred) {
        constexpr int cols_per_warp = TILE_K_V3 / NUM_WARPS;      // 4
        constexpr int chunks_per_col = (TILE_M_V3 - 1) / 64 + 1;  // 4
        const int warp_col_base = warp_id * cols_per_warp;
        int value_smem_idx = UnpackColOffset16_v4(warp_col_base, ColOffsetPacked_ThisTile);

#pragma unroll
        for (int i = 0; i < (TILE_M_V3 * TILE_K_V3 / (BLOCK_DIM * 2)); i += chunks_per_col) {
            const int local_col = i / chunks_per_col;
            const int col_in_tile = warp_col_base + local_col;
            const bool col_pred = ((bitmap_b_tile >> col_in_tile) & 0x1u) != 0u;

#pragma unroll
            for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
                const int frag_idx = i + chunk;
                const uint64_t bitmap = SharedBitmap[frag_idx];
                a[frag_idx] = maskloadingv1(bitmap, ShemVal + value_smem_idx, lane_id, col_pred);
                value_smem_idx += __popcll(bitmap);
            }
            value_smem_idx = (value_smem_idx + 7) & ~7;
        }
    }
}


// SPDP_V3_NODP_FLAT_EXPERIMENT:
// Keep ColInfo/bitmap based decoding but remove dynamic-pruning predicate.


// Flat-copy DP path for int4 payload: value index is maintained as element index
// within the packed column payload reconstructed from ColInfo+bitmap.

// SPDP_V3_NODP_FLAT_EXPERIMENT:
// Int4 decode path without dynamic-pruning predicate on B.




__device__ __forceinline__ void GEMVComputationsBitmap(float* sum,
                                                          half2* __restrict__ a,
                                                          half* __restrict__ smem_B
                                                          )
{
  int warp_id = threadIdx.x / 32;
  // intra-warp shift + warp shift
  // int col_id = threadIdx.x * 2 / TILE_M_SPMV + warp_id * WarpBlock;
  const int chunks_per_col = (TILE_M_SPMV - 1) / 64 + 1;     //2
#pragma unroll
  for(int i=0; i < (TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM * 2)); i++){  // 32
    int col_id = warp_id * (TILE_K_SPMV / NUM_WARPS) + i / chunks_per_col;  // warp_id * 16 + i
    int row_id = (i % chunks_per_col) * 2; // 0 for this case
    half b = smem_B[col_id];
    half2 a_vec = a[i];
    const float b_f = __half2float(b);
    float2 a_f = __half22float2(a_vec);
    sum[row_id] += a_f.x * b_f;
    sum[row_id+1] += a_f.y * b_f;
  }
}

__device__ __forceinline__ void GEMVComputationsBitmap_v3_256x16(float* sum,
                                                                  half2* __restrict__ a,
                                                                  half* __restrict__ smem_B)
{
  constexpr int cols_per_warp = TILE_K_V3 / NUM_WARPS;            // 4
  constexpr int chunks_per_col = (TILE_M_V3 - 1) / 64 + 1;       // 4
  const int warp_col_base = (threadIdx.x / 32) * cols_per_warp;
#pragma unroll
  for (int local_col = 0; local_col < cols_per_warp; ++local_col) {
    const float b_f = __half2float(smem_B[warp_col_base + local_col]);
#pragma unroll
    for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
      const int frag_idx = local_col * chunks_per_col + chunk;
      const int row_id = chunk * 2;
      const float2 a_f = __half22float2(a[frag_idx]);
      sum[row_id] += a_f.x * b_f;
      sum[row_id + 1] += a_f.y * b_f;
    }
  }
}


// ----------SPDP v3 SpMM helpers (256x16)----------



// ----------SPDP v3 SpMM MMA helpers (256x16)----------
__device__ void DecodeSparseTileToDenseRowMajor_v3_mma(
    half* __restrict__ dense_tile_row_major,
    const half* __restrict__ compressed_tile,
    const uint64_t* __restrict__ bitmap_tile,
    const uint32_t* __restrict__ col_info_tile)
{
    static_assert((TILE_V3_ELEMS % 8) == 0, "TILE_V3_ELEMS must be divisible by 8");
    uint4* __restrict__ dense_tile_u128 = reinterpret_cast<uint4*>(dense_tile_row_major);
    constexpr int kDenseU128Elems = TILE_V3_ELEMS / 8;
    for (int i = threadIdx.x; i < kDenseU128Elems; i += BLOCK_DIM) {
        dense_tile_u128[i] = make_uint4(0U, 0U, 0U, 0U);
    }
    __syncthreads();

    constexpr int kChunksPerCol = TILE_M_V3 / 64;            // 4
    constexpr int kWorkersPerChunk = 2;                      // lower/upper 32 bits
    constexpr int kWorkersPerCol = kChunksPerCol * kWorkersPerChunk;
    constexpr int kTotalWorkers = TILE_K_V3 * kWorkersPerCol;  // 128

    if (threadIdx.x < kTotalWorkers) {
        const int col = threadIdx.x / kWorkersPerCol;
        const int worker = threadIdx.x % kWorkersPerCol;
        const int chunk = worker / kWorkersPerChunk;
        const int half_sel = worker % kWorkersPerChunk;

        const uint32_t col_info = col_info_tile[col];
        const int col_base_offset = static_cast<int>(col_info >> 16);
        (void)(col_info & 0xFFFF);

        const uint64_t bits0 = bitmap_tile[col * kChunksPerCol + 0];
        const uint64_t bits1 = bitmap_tile[col * kChunksPerCol + 1];
        const uint64_t bits2 = bitmap_tile[col * kChunksPerCol + 2];
        const uint64_t bits3 = bitmap_tile[col * kChunksPerCol + 3];

        int prefix = 0;
        if (chunk >= 1) prefix += __popcll(bits0);
        if (chunk >= 2) prefix += __popcll(bits1);
        if (chunk >= 3) prefix += __popcll(bits2);

        const uint64_t bits64 = (chunk == 0) ? bits0 : ((chunk == 1) ? bits1 : ((chunk == 2) ? bits2 : bits3));
        int row_base = chunk * 64;
        uint32_t bits32 = static_cast<uint32_t>(bits64);
        if (half_sel == 1) {
            bits32 = static_cast<uint32_t>(bits64 >> 32);
            prefix += __popc(static_cast<uint32_t>(bits64));
            row_base += 32;
        }

        int local_rank = 0;
        while (bits32 != 0U) {
            const int bit = __ffs(bits32) - 1;
            const int row = row_base + bit;
            const int read_idx = prefix + local_rank;
            dense_tile_row_major[row * TILE_K_V3 + col] =
                compressed_tile[col_base_offset + read_idx];
            ++local_rank;
            bits32 &= (bits32 - 1U);
        }
    }
    __syncthreads();
}

template<int NumOfTensors>
__device__ __forceinline__ void A_FragLoadFromSharedToRegisters_v3_mma(
    uint32_t __restrict__ Registers[][4],
    half* __restrict__ smem,
    int warp_start_row,
    int k_offset)
{
    const int lane_id = threadIdx.x % 32;
    const int i = lane_id % MMA_M;
    const int j = lane_id / MMA_M;

    smem += TILE_K_V3 * (warp_start_row + i) + (k_offset + j * HALF_PER_128B);
    uint32_t __restrict__ smem_local_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

#pragma unroll
    for (int t = 0; t < NumOfTensors; ++t) {
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(Registers[t][0]), "=r"(Registers[t][1]), "=r"(Registers[t][2]), "=r"(Registers[t][3])
                     : "r"(smem_local_ptr));
        smem_local_ptr += TILE_K_V3 * MMA_M * sizeof(half);
    }
}

template<int NumOfTensors>
__device__ __forceinline__ void B_FragLoadFromSharedToRegisters_v3_mma(
    uint32_t __restrict__ Registers[][4],
    half* __restrict__ smem,
    int warp_start_col,
    int k_offset)
{
    const int lane_id = threadIdx.x % 32;
    int i = lane_id % 8;
    if (lane_id > 15) {
        i += 8;
    }
    const int j = (lane_id % 16) >= 8 ? 1 : 0;

    smem += TILE_K_V3 * (warp_start_col + i) + (k_offset + j * HALF_PER_128B);
    uint32_t __restrict__ smem_local_ptr = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

#pragma unroll
    for (int t = 0; t < NumOfTensors; ++t) {
        asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                     : "=r"(Registers[t][0]), "=r"(Registers[t][1]), "=r"(Registers[t][2]), "=r"(Registers[t][3])
                     : "r"(smem_local_ptr));
        smem_local_ptr += TILE_K_V3 * MMA_N * sizeof(half);
    }
}

template<typename TilingConfig>
__device__ __forceinline__ void MMAComputationsBitmap_v3_256x16(
    float c[][REG_PER_C_TENSOR_16_16],
    uint32_t __restrict__ a[][4],
    uint32_t __restrict__ b[][4],
    half* __restrict__ SharedMemoryPTR,
    int warp_start_col)
{
    constexpr int kWarpRowTensors = TILE_M_V3 / (NUM_WARPS * MMA_M);  // 4 for 256x16 tile.
    uint32_t(*c_uint32_t)[REG_PER_C_TENSOR_16_16] = reinterpret_cast<uint32_t(*)[REG_PER_C_TENSOR_16_16]>(c);

    B_FragLoadFromSharedToRegisters_v3_mma<TilingConfig::WARP_COL_TENSORS>(
        b, SharedMemoryPTR, warp_start_col, 0);

#pragma unroll
    for (int i = 0; i < kWarpRowTensors; ++i) {
#pragma unroll
        for (int j = 0; j < TilingConfig::WARP_COL_TENSORS; ++j) {
            const int reg_set = i + j * kWarpRowTensors;
            MMA_FP16_M16N8K16(c_uint32_t[reg_set], a[i], b[j]);
            if (!TilingConfig::N8) {
                MMA_FP16_M16N8K16(c_uint32_t[reg_set] + 4, a[i], b[j] + 2);
            }
        }
    }
}


template<typename TilingConfig>
__device__ __forceinline__ void StoreToGlobalFromRegisterBitmapV3_256x16(
    half* __restrict__ BlockGlobalPTR,
    float c[][REG_PER_C_TENSOR_16_16],
    const unsigned int M_GLOBAL)
{
    constexpr int kWarpRowTensors = TILE_M_V3 / (NUM_WARPS * MMA_M);  // 4 for 256x16 tile.
    const unsigned int warpId = threadIdx.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int Warp_i = warpId / TilingConfig::BLOCK_COL_WARPS;
    const int Warp_j = warpId % TilingConfig::BLOCK_COL_WARPS;
    const int Warp_i_offset = Warp_i * (MMA_M * kWarpRowTensors);
    const int Warp_j_offset = Warp_j * (MMA_N * TilingConfig::WARP_COL_TENSORS);

#pragma unroll
    for (int i = 0; i < kWarpRowTensors; ++i) {
#pragma unroll
        for (int j = 0; j < TilingConfig::WARP_COL_TENSORS; ++j) {
            const int RegSetID = i + j * kWarpRowTensors;
            const int Tensor_i_offset = Warp_i_offset + i * MMA_M;
            const int Tensor_j_offset = Warp_j_offset + j * MMA_N;
#pragma unroll
            for (int r = 0; r < REG_PER_C_TENSOR_16_16; ++r) {
                int row_offset = lane_id / 4;
                int col_offset = (lane_id % 4) * 2;
                if (r % 2 > 0)
                    col_offset += 1;
                if (r % 4 >= 2)
                    row_offset += 8;
                if (r >= 4)
                    col_offset += 8;

                const int col_out = Tensor_j_offset + col_offset;
                if (col_out < TilingConfig::TILE_N2) {
                    const int row_out = Tensor_i_offset + row_offset;
                    BlockGlobalPTR[row_out + col_out * M_GLOBAL] = __float2half_rn(c[RegSetID][r]);
                }
            }
        }
    }
}

// __device__ __forceinline__ void GEMVComputationsBitmap(float* sum,
//                                                           half2* __restrict__ a,
//                                                           half* __restrict__ smem_B,
//                                                           int iter, //debugging
//                                                           const half* A   //debugging
//                                                           )
// {
//   (void)iter;
//   (void)A;

//   const int chunks_per_col = (TILE_M_SPMV - 1) / 64 + 1;

// #pragma unroll
//   for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
//     int base = chunk * 2;
//     sum[base] = 0.0f;
//     sum[base + 1] = 0.0f;
//   }

//   uint32_t c_frag[REG_PER_C_TENSOR_16_16];
// #pragma unroll
//   for (int i = 0; i < REG_PER_C_TENSOR_16_16; ++i) {
//     c_frag[i] = 0u;
//   }

//   const int total_a_regs = TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM * 2);
//   uint32_t* a_u32 = reinterpret_cast<uint32_t*>(a);
//   uint32_t* b_u32 = reinterpret_cast<uint32_t*>(smem_B);
//   const uint32_t zero_reg = __float_as_uint(0.0f);

// #pragma unroll
//   for (int k = 0; k < BLOCK_K_TENSORS; ++k) {
//     uint32_t a_regs[4];
//     uint32_t b_regs[4];
// #pragma unroll
//     for (int reg = 0; reg < 4; ++reg) {
//       int a_idx = k * 4 + reg;
//       a_regs[reg] = (a_idx < total_a_regs) ? a_u32[a_idx] : zero_reg;
//       int b_idx = k * 2 + reg;
//       b_regs[reg] = (b_idx < (TILE_K_SPMV / 2)) ? b_u32[b_idx] : zero_reg;
//     }
//     MMA_FP16_M16N8K16(c_frag, a_regs, b_regs);
//     MMA_FP16_M16N8K16(c_frag + 4, a_regs, b_regs + 2);
//   }

//   float* c_float = reinterpret_cast<float*>(c_frag);
// #pragma unroll
//   for (int chunk = 0; chunk < chunks_per_col; ++chunk) {
//     int base = chunk * 2;
//     sum[base] = c_float[base % REG_PER_C_TENSOR_16_16];
//     sum[base + 1] = c_float[(base + 1) % REG_PER_C_TENSOR_16_16];
//   }
// }

// ----------SPDP Prefill kernel-------------------

// NumOfRowsToCopy must be multiple to COPY_UNIT_FP16_ROWS
template<int NumOfRowsToCopy, typename TilingConfig>  // NumOfRowsToCopy must be multiple to COPY_UNIT_FP16_ROWS
__device__ __forceinline__ void CopyTileFromGlobalToShared_X_64(half* __restrict__ SharedPTR,
                                                                const half* GlobalPTR,
                                                                const int   GlobalStride,
                                                                bool        Pred = true)
{
    //
    int lane_id       = threadIdx.x % 32;
    int col           = lane_id % 8;
    int row1          = lane_id / 8;
    int row2          = lane_id / 8 + 4;
    int store_column1 = col ^ row1;
    int store_column2 = col ^ row2;
    //
    int       warp_id            = threadIdx.x / 32;
    int       TotalNumOfCopyUnit = NumOfRowsToCopy / COPY_UNIT_FP16_ROWS;
    const int MaxIteration =
        (TotalNumOfCopyUnit - 1) / (TilingConfig::BLOCK_ROW_WARPS * TilingConfig::BLOCK_COL_WARPS) + 1;
//
#pragma unroll
    for (int i = 0; i < MaxIteration; i++) {
        int  COPY_UNIT_I        = (i * (TilingConfig::BLOCK_ROW_WARPS * TilingConfig::BLOCK_COL_WARPS) + warp_id);
        bool AsyncCopyPredictor = COPY_UNIT_I < TotalNumOfCopyUnit && Pred;  
        const half* GlobalPTR_Unit        = GlobalPTR + COPY_UNIT_I * COPY_UNIT_FP16_ROWS * GlobalStride;
        half* __restrict__ SharedPTR_Unit = SharedPTR + COPY_UNIT_I * COPY_UNIT_FP16_ROWS * TILE_K_SPMV;
        cp_async<16>(SharedPTR_Unit + store_column1 * HALF_PER_128B + row1 * TILE_K_SPMV,
                     GlobalPTR_Unit + col * HALF_PER_128B + row1 * GlobalStride,
                     AsyncCopyPredictor);
        cp_async<16>(SharedPTR_Unit + store_column2 * HALF_PER_128B + row2 * TILE_K_SPMV,
                     GlobalPTR_Unit + col * HALF_PER_128B + row2 * GlobalStride,
                     AsyncCopyPredictor);
    }
}


__device__ __forceinline__ void SpMM_LoadFragAwithBitmapFromShem(uint32_t __restrict__ a[][4],
                                                         const half* __restrict__ ShemVal,
                                                         const uint64_t* __restrict__ SharedBitmap,
                                                         uint64_t BitmapB_ThisTile,
                                                         const uint32_t* ColInfo_ThisCol,
                                                         int iter, //debug
                                                         const half* A,
                                                         bool Pred = true
                                                        )
{
    int warp_id = threadIdx.x / 32;
    int lane_id = threadIdx.x % 32;

    if(Pred){
      const int chunks_per_col = (TILE_K_SPMV - 1) / 64 + 1;     //1
      // const int total_cols_per_warp = blockDim.x * 2 / TILE_M_SPMV;
#pragma unroll
      for(int i = 0; i < (TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM * 2)); i++){ //16
        int current_chunk_idx = i;
        int col_idx = current_chunk_idx / chunks_per_col; //i
        uint64_t bitmap = SharedBitmap[current_chunk_idx];
        const int col_base_offset = static_cast<int>(ColInfo_ThisCol[col_idx + warp_id * (TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM * 2))] >> 16);

        // bool Col_Pred = BitmapB_ThisTile & (1ULL << (col_idx + warp_id * (TILE_M_SPMV * TILE_K_SPMV / (BLOCK_DIM * 2))));
        bool Col_Pred = true;
        half2 val = maskloadingv1(bitmap, ShemVal + col_base_offset, lane_id, Col_Pred);
        a[i/4][i%4] = *reinterpret_cast<uint32_t*>(&val);
      }
    }
}

template<typename TilingConfig>
__device__ __forceinline__ void PipelinedCoreComputationsBitmap(float c[][REG_PER_C_TENSOR_16_16],
                                                          uint32_t __restrict__ a[][4],
                                                          uint32_t __restrict__ b[][4],
                                                          half* __restrict__ SharedMemoryPTR,
                                                          int warp_start_row,
                                                          int warp_start_col)
{
    uint32_t(*c_uint32_t)[REG_PER_C_TENSOR_16_16] = reinterpret_cast<uint32_t(*)[REG_PER_C_TENSOR_16_16]>(c);
    B_FragLoadFromSharedToRegisters<TilingConfig::WARP_COL_TENSORS, TilingConfig::N8>(
        b, SharedMemoryPTR, warp_start_col, 0);
// Sencond loading & first computation, so on
#pragma unroll
    for (int k = 0; k < BLOCK_K_TENSORS; k++) { //4
        uint32_t __restrict__(*b_read)[4]  = b;
        uint32_t __restrict__(*b_write)[4] = b;
        b_read += ((k) % 2) * TilingConfig::WARP_COL_TENSORS;
        b_write += ((k + 1) % 2) * TilingConfig::WARP_COL_TENSORS;
        // data loading
        if (k + 1 < BLOCK_K_TENSORS) {
            B_FragLoadFromSharedToRegisters<TilingConfig::WARP_COL_TENSORS, TilingConfig::N8>(
                b_write, SharedMemoryPTR, warp_start_col, (k + 1) * MMA_K);
        }
#pragma unroll
            for (int j = 0; j < TilingConfig::WARP_COL_TENSORS; j++) {
                MMA_FP16_M16N8K16(c_uint32_t[j * WARP_ROW_TENSORS_BITMAP_V1], a[k], b_read[j]);
                if (!TilingConfig::N8)
                    MMA_FP16_M16N8K16(c_uint32_t[j * WARP_ROW_TENSORS_BITMAP_V1] + 4, a[k], b_read[j] + 2);  // c+4; b+2
            }
    }
}

// // 1.192
// Don't know why the naive LD is fast. Need micro-analysis about bank conflict
// // SPDP format to SpInfer format
// __device__ __forceinline__ void A_Transpose(uint32_t __restrict__ a[][4], half *smem){
//   int tid = threadIdx.x;  
//   // swizzle for efficient bank ID
//   for(int i=0; i<32; i+=4){
//     int row = (tid % 32) * 2;
//     int col = (tid / 32) * 16 + i / 2;
//     half2 left = *reinterpret_cast<half2*>(&a[i / 8][(i / 2) % 4]);
//     half2 right = *reinterpret_cast<half2*>(&a[i / 8][(i / 2) % 4 + 1]);

//     half a_x = left.x;
//     half a_y = right.x;
//     smem[row * TILE_K_PAD_SPMV + col] = a_x;
//     smem[row * TILE_K_PAD_SPMV + col + 1] = a_y;
//     row++;
//     a_x = left.y;
//     a_y = right.y;
//     smem[row * TILE_K_PAD_SPMV + col] = a_x;
//     smem[row * TILE_K_PAD_SPMV + col + 1] = a_y;
//   }
//   __syncthreads();
//   for(int i=0; i<32; i+=2){
//     int pad_idx = (tid % 32) / (PAD_HALF * 2);

//     int row_i = i / 8;
//     int col_i = i % 8;

//     int row = (tid / 32) * 16 + (tid % 32) / 4 + ((col_i / 2) % 2) * 8;
//     int col = row_i * 16 +(tid % 4)*2 + col_i % 2 + ((col_i / 4) *8);
//     col = (col + pad_idx * 8) % TILE_K_SPMV;

//     int i2 = (i + pad_idx * 4) % 32;
//     int row_reg = i2 / 8;
//     int col_reg =(i2 / 2) % 4; 
//     a[row_reg][col_reg] = *reinterpret_cast<uint32_t*>(&smem[row * TILE_K_PAD_SPMV + col]);
//   }
// }

// 0.585
// SPDP format to SpInfer format
__device__ __forceinline__ void A_Transpose(uint32_t __restrict__ a[][4], half *smem){
  int tid = threadIdx.x;  
  // swizzle for efficient bank ID
  for(int i=0; i<32; i+=4){
    int row = (tid % 32) * 2;
    int col = (tid / 32) * 16 + i / 2;
    half2 left = *reinterpret_cast<half2*>(&a[i / 8][(i / 2) % 4]);
    half2 right = *reinterpret_cast<half2*>(&a[i / 8][(i / 2) % 4 + 1]);

    half a_x = left.x;
    half a_y = right.x;
    smem[row * TILE_K_PAD_SPMV + col] = a_x;
    smem[row * TILE_K_PAD_SPMV + col + 1] = a_y;
    row++;
    a_x = left.y;
    a_y = right.y;
    smem[row * TILE_K_PAD_SPMV + col] = a_x;
    smem[row * TILE_K_PAD_SPMV + col + 1] = a_y;
  }
  __syncthreads();
  for(int i=0; i<32; i+=2){
    int row_i = i / 8;
    int col_i = i % 8;
    int row = (tid / 32) * 16 + (tid % 32) / 4 + ((col_i / 2) % 2) * 8;
    int col = row_i * 16 +(tid % 4)*2 + col_i % 2 + ((col_i / 4) *8);
    a[i / 8][(i / 2) % 4] = *reinterpret_cast<uint32_t*>(&smem[row * TILE_K_PAD_SPMV + col]);
  }
}

// 2.253
// // SPDP format to SpInfer format

template<typename TilingConfig>
__device__ __forceinline__ void
StoreToSharedMemoryFromRegisterBitmapV3(float (*smem_CFrag)[TilingConfig::TILE_M + PADDING_SHARED_MEM_FOR_C],
                                float c[][REG_PER_C_TENSOR_16_16])
{
    const unsigned int warpId        = threadIdx.x / WARP_SIZE;
    int                Warp_i        = warpId / TilingConfig::BLOCK_COL_WARPS;
    int                Warp_j        = warpId % TilingConfig::BLOCK_COL_WARPS;
    int                Warp_i_offset = Warp_i * (MMA_M * WARP_ROW_TENSORS_BITMAP_V3);
    int                Warp_j_offset = Warp_j * (MMA_N * TilingConfig::WARP_COL_TENSORS);
    //
    int lane_id = threadIdx.x % WARP_SIZE;
//
#pragma unroll
    for (int i = 0; i < WARP_ROW_TENSORS_BITMAP_V3; i++) {
#pragma unroll
        for (int j = 0; j < TilingConfig::WARP_COL_TENSORS; j++) {
            // Dealing with one 16*16 Tensor
            int RegSetID        = i + j * WARP_ROW_TENSORS_BITMAP_V3;
            int Tensor_i_offset = Warp_i_offset + i * MMA_M;
            int Tensor_j_offset = Warp_j_offset + j * MMA_N;
#pragma unroll
            for (int r = 0; r < REG_PER_C_TENSOR_16_16; r++) {
                int row_offset = lane_id / 4;
                int col_offset = (lane_id % 4) * 2;
                //
                if (r % 2 > 0)
                    col_offset += 1;
                //
                if (r % 4 >= 2)
                    row_offset += 8;
                if (r >= 4)
                    col_offset += 8;
                //
                (*(smem_CFrag + Tensor_j_offset + col_offset))[Tensor_i_offset + row_offset] = c[RegSetID][r];
            }
        }
    }
}
// -----------------------
// Debuggers
// -----------------------
__device__ __forceinline__ void
A_debug_spdp(uint32_t a_uint[][4], int offset, const half* A)
{
    //debugging argument
    int K_GLOBAL = 29568;
    //------------------
    int tid = threadIdx.x;
    const half* A_ThisTile = A+offset;
    half2 (*a)[4] = reinterpret_cast<half2 (*)[4]>(a_uint);
    for(int i=0; i<32; i+=2){
      int row_A = (tid % 32) * 2 + i % 2;
      int col_A = tid / 32 + (i / 2) * 4;
      if(A_ThisTile[row_A * K_GLOBAL + col_A] != a[i / 8][(i / 2) % 4].x)
        printf("A mismatch! %f %f\n", __half2float(A_ThisTile[row_A * K_GLOBAL + col_A]), __half2float(a[i / 8][(i / 2) % 4].x));
      row_A++;
      if(A_ThisTile[row_A * K_GLOBAL + col_A] != a[i / 8][(i / 2) % 4].y)
        printf("A mismatch! %f %f\n", __half2float(A_ThisTile[row_A * K_GLOBAL + col_A]), __half2float(a[i / 8][(i / 2) % 4].y));
    }
}

__device__ __forceinline__ void
A_debug(uint32_t a_uint[][4], int offset, const half* A)
{
    //debugging argument
    int K_GLOBAL = 29568;
    //------------------
    int tid = threadIdx.x;
    const half* A_ThisTile = A+offset;
    half2 (*a)[4] = reinterpret_cast<half2 (*)[4]>(a_uint);
    for(int i=0; i<32; i+=2){
      int row_i = i / 8;
      int col_i = i % 8;
      const int tid = threadIdx.x;
      int row_A = (tid / 32) * 16 + (tid % 32) / 4 + ((col_i / 2) % 2) * 8;
      int col_A = row_i * 16 +(tid % 4)*2 + col_i % 2 + ((col_i / 4) *8);
      if(A_ThisTile[row_A * K_GLOBAL + col_A] != a[i / 8][(i / 2) % 4].x)
        printf("A mismatch!\n");
      if(A_ThisTile[row_A * K_GLOBAL + col_A + 1] != a[i / 8][(i / 2) % 4].y)
        printf("A mismatch!\n");
    }
}
#endif  // UTILITY_H_

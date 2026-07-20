#include <Python.h>
#include <ATen/Operators.h>
#include <torch/all.h>
#include <torch/library.h>

#include <cuda.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_fp16.h>

#include <cstdint>
#include <cstring>
#include <tuple>

#include "SpMM_API.cuh"

extern "C" {
  /* Creates a dummy empty spmm_module module that can be imported from Python.
     The import from Python will load the .so consisting of this file
     in this extension, so that the TORCH_LIBRARY static initializers
     below are run. */
  PyObject* PyInit_spmm_module(void)
  {
      static struct PyModuleDef module_def = {
          PyModuleDef_HEAD_INIT,
          "spmm_module",   /* name of module */
          NULL,   /* module documentation, may be NULL */
          -1,     /* size of per-interpreter state of the module,
                     or -1 if the module keeps state in global variables. */
          NULL,   /* methods */
      };
      return PyModule_Create(&module_def);
  }
}

namespace spmm_package {


at::Tensor spdp_v3(const at::Tensor& Compressed_Val,
                   const at::Tensor& TileOffsets,
                   const at::Tensor& ColInfo,
                   const c10::Scalar& threshold,
                   const at::Tensor& bitmap,
                   const at::Tensor& B,
                   const int64_t M64,
                   const int64_t K64,
                   const int64_t N64,
                   const int64_t SplitK64,
                   const at::Tensor& Reduction_workspace) {
  constexpr unsigned int kTileMV3 = 256;
  constexpr unsigned int kTileKV3 = 16;

  TORCH_INTERNAL_ASSERT(Compressed_Val.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(TileOffsets.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(ColInfo.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(bitmap.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(B.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(Reduction_workspace.device().type() == at::DeviceType::CUDA);

  TORCH_CHECK(Compressed_Val.scalar_type() == at::kHalf, "Compressed_Val must be float16");
  TORCH_CHECK(TileOffsets.scalar_type() == at::kInt, "TileOffsets must be int32");
  TORCH_CHECK(ColInfo.scalar_type() == at::kInt, "ColInfo must be int32");
  TORCH_CHECK(bitmap.scalar_type() == at::kLong, "bitmap must be int64");
  TORCH_CHECK(B.scalar_type() == at::kHalf, "B must be float16");
  TORCH_CHECK(Reduction_workspace.scalar_type() == at::kHalf, "Reduction_workspace must be float16");
  TORCH_CHECK(Reduction_workspace.is_contiguous(), "Reduction_workspace must be contiguous");

  TORCH_CHECK(M64 > 0, "M must be positive, but got ", M64);
  TORCH_CHECK(K64 > 0, "K must be positive, but got ", K64);
  TORCH_CHECK(N64 > 0, "N must be positive, but got ", N64);
  TORCH_CHECK(SplitK64 > 0, "SplitK must be positive, but got ", SplitK64);

  const unsigned int M = static_cast<unsigned int>(M64);
  const unsigned int K = static_cast<unsigned int>(K64);
  const unsigned int N = static_cast<unsigned int>(N64);
  const unsigned int SplitK = static_cast<unsigned int>(SplitK64);

  TORCH_CHECK((M % kTileMV3) == 0,
              "spdp_v3 requires M to be a multiple of ",
              kTileMV3,
              ", but got M=",
              M);
  TORCH_CHECK((K % kTileKV3) == 0,
              "spdp_v3 requires K to be a multiple of ",
              kTileKV3,
              ", but got K=",
              K);

  const unsigned int num_k_block = K / kTileKV3;
  TORCH_CHECK(SplitK <= num_k_block,
              "spdp_v3 requires SplitK <= K/",
              kTileKV3,
              " (",
              num_k_block,
              "), but got SplitK=",
              SplitK);

  const bool n_supported =
      (N == 1 || N == 8 || N == 16 || N == 32 || N == 64 || N == 128 || (N % 128) == 0);
  TORCH_CHECK(n_supported,
              "spdp_v3 supports N in {1,8,16,32,64,128} or multiples of 128, but got N=",
              N);

  TORCH_CHECK(Reduction_workspace.numel() >= static_cast<int64_t>(M) * N * SplitK,
              "Reduction_workspace is too small for M*N*SplitK elements");

  at::Tensor Compressed_Val_contig = Compressed_Val.contiguous();
  at::Tensor TileOffsets_contig = TileOffsets.contiguous();
  at::Tensor ColInfo_contig = ColInfo.contiguous();
  at::Tensor bitmap_contig = bitmap.contiguous();
  at::Tensor B_contig = B.contiguous();
  // NOTE: kernels ACCUMULATE into the output (SplitK_Reduction does res[m]+=...),
  // so the result MUST be zero-initialized (matches the C++ test's cudaMemset(D,0)).
  at::Tensor result = at::zeros({N, M}, B_contig.options());

  const __half* Compressed_Val_ptr =
      reinterpret_cast<const __half*>(Compressed_Val_contig.data_ptr<c10::Half>());
  const int* TileOffsets_ptr = TileOffsets_contig.data_ptr<int>();
  const uint32_t* ColInfo_ptr =
      reinterpret_cast<const uint32_t*>(ColInfo_contig.data_ptr<int>());
  const uint64_t* bitmap_ptr =
      reinterpret_cast<const uint64_t*>(bitmap_contig.data_ptr<int64_t>());
  const __half* B_ptr = reinterpret_cast<const __half*>(B_contig.data_ptr<c10::Half>());
  __half* result_ptr = reinterpret_cast<__half*>(result.data_ptr<c10::Half>());
  __half* Reduction_Workspace_ptr =
      reinterpret_cast<__half*>(Reduction_workspace.data_ptr<c10::Half>());

  const float th_f = threshold.toFloat();
  const __half threshold_half = __float2half(th_f);

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  col_hgemv_launcher_v3(stream,
                        Compressed_Val_ptr,
                        TileOffsets_ptr,
                        ColInfo_ptr,
                        threshold_half,
                        bitmap_ptr,
                        B_ptr,
                        result_ptr,
                        Reduction_Workspace_ptr,
                        M,
                        K,
                        N,
                        SplitK
                        );
  return result;
}

at::Tensor spinfer(const at::Tensor& A,
                   const at::Tensor& Compressed_Val,
                   const at::Tensor& TileOffsets,
                   const at::Tensor& TileOffsetsMedian,
                   const at::Tensor& bitmap,
                   const at::Tensor& max_nnz_intile,
                   const at::Tensor& B,
                   const int64_t M64,
                   const int64_t N64,
                   const int64_t K64,
                   const int64_t SplitK64,
                   const at::Tensor& Reduction_workspace) {
  TORCH_INTERNAL_ASSERT(A.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(Compressed_Val.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(TileOffsets.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(TileOffsetsMedian.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(bitmap.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(max_nnz_intile.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(B.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(Reduction_workspace.device().type() == at::DeviceType::CUDA);

  TORCH_CHECK(TileOffsets.scalar_type() == at::kInt, "TileOffsets must be int32");
  TORCH_CHECK(TileOffsetsMedian.scalar_type() == at::kInt, "TileOffsetsMedian must be int32");
  TORCH_CHECK(bitmap.scalar_type() == at::kLong, "bitmap must be int64");
  TORCH_CHECK(max_nnz_intile.scalar_type() == at::kInt, "max_nnz_intile must be int32");
  TORCH_CHECK(Compressed_Val.scalar_type() == at::kHalf, "Compressed_Val must be float16");
  TORCH_CHECK(A.scalar_type() == at::kHalf, "A must be float16");
  TORCH_CHECK(B.scalar_type() == at::kHalf, "B must be float16");
  TORCH_CHECK(Reduction_workspace.scalar_type() == at::kHalf, "Reduction_workspace must be float16");
  TORCH_CHECK(Reduction_workspace.is_contiguous(), "Reduction_workspace must be contiguous");

  const unsigned int M = static_cast<unsigned int>(M64);
  const unsigned int N = static_cast<unsigned int>(N64);
  const unsigned int K = static_cast<unsigned int>(K64);
  const unsigned int SplitK = static_cast<unsigned int>(SplitK64);

  auto A_contig = A.contiguous();
  auto Compressed_Val_contig = Compressed_Val.contiguous();
  auto TileOffsets_contig = TileOffsets.contiguous();
  auto TileOffsetsMedian_contig = TileOffsetsMedian.contiguous();
  auto bitmap_contig = bitmap.contiguous();
  auto max_nnz_contig = max_nnz_intile.contiguous();
  auto B_contig = B.contiguous();

  TORCH_CHECK(Reduction_workspace.numel() >= static_cast<int64_t>(M) * N * SplitK,
              "Reduction_workspace is too small for M*N*SplitK elements");

  // NOTE: kernels ACCUMULATE into the output (SplitK_Reduction does res[m]+=...),
  // so the result MUST be zero-initialized (matches the C++ test's cudaMemset(D,0)).
  at::Tensor result = at::zeros({N, M}, B_contig.options());

  const __half* A_ptr = reinterpret_cast<const __half*>(A_contig.data_ptr<c10::Half>());
  const __half* Compressed_Val_ptr = reinterpret_cast<const __half*>(Compressed_Val_contig.data_ptr<c10::Half>());
  const int* TileOffsets_ptr = TileOffsets_contig.data_ptr<int>();
  const int* TileOffsetsMedian_ptr = TileOffsetsMedian_contig.data_ptr<int>();
  const uint64_t* bitmap_ptr = reinterpret_cast<const uint64_t*>(bitmap_contig.data_ptr<int64_t>());
  const int* max_nnz_ptr = max_nnz_contig.data_ptr<int>();
  const __half* B_ptr = reinterpret_cast<const __half*>(B_contig.data_ptr<c10::Half>());
  __half* result_ptr = reinterpret_cast<__half*>(result.data_ptr<c10::Half>());
  __half* workspace_ptr = reinterpret_cast<__half*>(const_cast<c10::Half*>(Reduction_workspace.data_ptr<c10::Half>()));

  cudaStream_t stream = at::cuda::getCurrentCUDAStream();
  // cudaMemsetAsync(result_ptr, 0, sizeof(__half) * M * N, stream);

  cudaError_t status = spinfer_utils::SpMM_SplitK_API_bitmap_v3(
      stream,
      A_ptr,
      Compressed_Val_ptr,
      TileOffsets_ptr,
      TileOffsetsMedian_ptr,
      bitmap_ptr,
      max_nnz_ptr,
      B_ptr,
      result_ptr,
      static_cast<int>(M),
      static_cast<int>(N),
      static_cast<int>(K),
      workspace_ptr,
      static_cast<int>(SplitK));
  TORCH_CHECK(status == cudaSuccess,
              "SpMM_SplitK_API_bitmap_v3 failed with ",
              cudaGetErrorString(status));
  return result;
}

// // Still developing
// at::Tensor spinfer(const at::Tensor& Compressed_Val, 
//               const at::Tensor& TileOffsets,
//               const at::Tensor& ColInfo,
//               const at::Tensor& bitmap_B,
//               const at::Tensor& bitmap,
//               const at::Tensor& B,
//               const int64_t M64,
//               const int64_t K64,
//               const int64_t N64,
//               const int64_t SplitK64,
//               const at::Tensor& Reduction_workspace) {
//   // TORCH_CHECK(a.sizes() == b.sizes());
//   // TORCH_CHECK(a.dtype() == at::kFloat);
//   // TORCH_CHECK(b.dtype() == at::kFloat);
//   TORCH_INTERNAL_ASSERT(Compressed_Val.device().type() == at::DeviceType::CUDA);
//   TORCH_INTERNAL_ASSERT(bitmap.device().type() == at::DeviceType::CUDA);
//   const unsigned int M = static_cast<unsigned int>(M64);
//   const unsigned int K = static_cast<unsigned int>(K64);
//   const unsigned int N = static_cast<unsigned int>(N64);
//   const unsigned int SplitK = static_cast<unsigned int>(SplitK64);

//   at::Tensor Compressed_Val_contig = Compressed_Val.contiguous();
//   at::Tensor TileOffsets_contig = TileOffsets.contiguous();
//   at::Tensor ColInfo_contig = ColInfo.contiguous();
//   at::Tensor bitmap_B_contig = bitmap_B.contiguous();
//   at::Tensor bitmap_contig = bitmap.contiguous();
//   at::Tensor B_contig = B.contiguous();
//   // col-major [M, N] matrix or row-major [N, M] matrix
//   // From nn.linear computation, follow semantic of row-major [N, M] matrix
//   at::Tensor result = at::zeros({N, M}, B_contig.options());

//   // Pytorch does not support __half* type, so we use c10::Half(or at::Half)
//   auto* Compressed_Val_tmpptr = Compressed_Val_contig.data_ptr<c10::Half>();
//   const __half* Compressed_Val_ptr = reinterpret_cast<const __half*>(Compressed_Val_tmpptr);

//   const int* TileOffsets_ptr = TileOffsets_contig.data_ptr<int>();

//   const int* ColInfo_tmpptr = ColInfo_contig.data_ptr<int>();
//   const uint32_t* ColInfo_ptr = reinterpret_cast<const uint32_t*>(ColInfo_tmpptr);

//   const int64_t* bitmap_B_tmpptr = bitmap_B_contig.data_ptr<int64_t>();
//   const uint64_t* bitmap_B_ptr = reinterpret_cast<const uint64_t*>(bitmap_B_tmpptr);

//   const int64_t* bitmap_tmpptr = bitmap_contig.data_ptr<int64_t>();
//   const uint64_t* bitmap_ptr = reinterpret_cast<const uint64_t*>(bitmap_tmpptr);

//   auto* B_tmpptr = B_contig.data_ptr<c10::Half>();
//   const __half* B_ptr = reinterpret_cast<const __half*>(B_tmpptr);

//   auto* result_tmpptr = result.data_ptr<c10::Half>();
//   __half* result_ptr = reinterpret_cast<__half*>(result_tmpptr);

//   // __half* Reduction_Workspace_ptr;
//   // cudaMalloc(reinterpret_cast<void**>(&Reduction_Workspace_ptr), sizeof(__half) * M * N * SplitK);

//   __half* Reduction_Workspace_ptr = reinterpret_cast<__half*>(Reduction_workspace.data_ptr<c10::Half>());

  
//   cudaStream_t stream = at::cuda::getCurrentCUDAStream();
//   cudaMemsetAsync(result_ptr, 0, sizeof(__half) * M * N, stream);

//   col_hgemv_launcher_v2(stream,
//                 Compressed_Val_ptr,
//                 TileOffsets_ptr,
//                 ColInfo_ptr,
//                 bitmap_B_ptr, 
//                 bitmap_ptr, 
//                 B_ptr, 
//                 result_ptr, 
//                 Reduction_Workspace_ptr, 
//                 M, 
//                 K,
//                 N, 
//                 SplitK, 
//                 B_ptr //debugging
//                 );
//   // cudaFree(Reduction_Workspace_ptr);

//   return result;
// }

// ---------------------------------------------------------------------------
// SPDP v5 (decode-only spMspV, N==1). Reuses the v3 compressed format but
// consumes a "V4" column-meta (ColOffsetPacked / ColIDPacked) derived once from
// the v3 TileOffsets + ColInfo. Ported host builder from
// kernel_benchmark/spmm_test_utils.h:BuildColMetaV4FromV3ColInfo.
// ---------------------------------------------------------------------------
static int BuildColMetaV4FromV3ColInfo_host(const int* TileOffsets,
                                            const uint32_t* ColInfo,
                                            int num_tiles,
                                            uint32_t** ColOffsetPacked,
                                            uint32_t** ColIDPacked) {
  if (TileOffsets == nullptr || ColInfo == nullptr || ColOffsetPacked == nullptr || ColIDPacked == nullptr)
    return -1;
  if (num_tiles <= 0) return -1;

  // TILE_M_V3 (256) and TILE_K_V3 (16) come from the kernel headers (macros).
  constexpr int kColsPerTile = TILE_K_V3;            // 16
  constexpr int kOffsetWordsPerTile = TILE_K_V3 / 2; // 8
  constexpr int kCopyBytes = 16;
  constexpr int kElemBytes = static_cast<int>(sizeof(__half));
  constexpr int kElemsPerCopy = kCopyBytes / kElemBytes;                      // 8
  constexpr int kCopyUnitsPerTile = (TILE_M_V3 * TILE_K_V3 * kElemBytes) / kCopyBytes; // 512
  constexpr int kColIdWordsPerTile = kCopyUnitsPerTile / 8;                   // 64
  constexpr int kThreadsPerBlock = 128;
  constexpr int kSlotsPerThread = 4;

  *ColOffsetPacked = (uint32_t*)malloc((size_t)num_tiles * kOffsetWordsPerTile * sizeof(uint32_t));
  *ColIDPacked = (uint32_t*)malloc((size_t)num_tiles * kColIdWordsPerTile * sizeof(uint32_t));
  if (*ColOffsetPacked == nullptr || *ColIDPacked == nullptr) return -1;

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
    if (tile_nnz < 0) return -1;
    const int copy_units_this_tile = tile_nnz / kElemsPerCopy;
    if (copy_units_this_tile > kCopyUnitsPerTile) return -1;

    uint8_t unit_col_id[kCopyUnitsPerTile];
    int running_col = 0;
    for (int unit_idx = 0; unit_idx < kCopyUnitsPerTile; ++unit_idx) {
      uint32_t col_id = 15u;
      if (unit_idx < copy_units_this_tile) {
        while (running_col < (kColsPerTile - 1) && unit_idx >= col_end_units[running_col]) ++running_col;
        col_id = static_cast<uint32_t>(running_col);
      }
      unit_col_id[unit_idx] = static_cast<uint8_t>(col_id);
    }
    uint32_t* colid_dst = *ColIDPacked + tile * kColIdWordsPerTile;
    for (int word_idx = 0; word_idx < kColIdWordsPerTile; ++word_idx) {
      const int tid0 = word_idx * 2;
      const int tid1 = tid0 + 1;
      uint32_t word = 0u;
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

// Build the v5 column-meta (int32 tensors holding uint32 words) from v3 metadata.
// CPU op: inputs may be on any device; moved to CPU internally.
std::tuple<at::Tensor, at::Tensor> build_colmeta_v4(const at::Tensor& TileOffsets,
                                                    const at::Tensor& ColInfo) {
  auto TO = TileOffsets.to(at::kCPU).to(at::kInt).contiguous();
  auto CI = ColInfo.to(at::kCPU).to(at::kInt).contiguous();
  const int num_tiles = static_cast<int>(TO.numel()) - 1;
  TORCH_CHECK(num_tiles > 0, "build_colmeta_v4: TileOffsets must have >1 element");
  TORCH_CHECK(CI.numel() >= static_cast<int64_t>(num_tiles) * 16,
              "build_colmeta_v4: ColInfo too small for num_tiles*TILE_K_V3");
  const int* to_ptr = TO.data_ptr<int>();
  const uint32_t* ci_ptr = reinterpret_cast<const uint32_t*>(CI.data_ptr<int>());

  uint32_t* coloff = nullptr;
  uint32_t* colid = nullptr;
  const int rc = BuildColMetaV4FromV3ColInfo_host(to_ptr, ci_ptr, num_tiles, &coloff, &colid);
  TORCH_CHECK(rc == 0, "BuildColMetaV4FromV3ColInfo failed");

  constexpr int kOffsetWordsPerTile = 8;   // TILE_K_V3/2
  constexpr int kColIdWordsPerTile = 64;   // (TILE_M_V3*TILE_K_V3*2/16)/8
  at::Tensor OffT = at::empty({static_cast<int64_t>(num_tiles) * kOffsetWordsPerTile},
                              at::TensorOptions().dtype(at::kInt));
  at::Tensor IDT = at::empty({static_cast<int64_t>(num_tiles) * kColIdWordsPerTile},
                             at::TensorOptions().dtype(at::kInt));
  std::memcpy(OffT.data_ptr<int>(), coloff, sizeof(uint32_t) * (size_t)num_tiles * kOffsetWordsPerTile);
  std::memcpy(IDT.data_ptr<int>(), colid, sizeof(uint32_t) * (size_t)num_tiles * kColIdWordsPerTile);
  free(coloff);
  free(colid);
  return std::make_tuple(OffT, IDT);
}

at::Tensor spdp_v5(const at::Tensor& Compressed_Val,
                   const at::Tensor& TileOffsets,
                   const at::Tensor& ColOffsetPacked,
                   const at::Tensor& ColIDPacked,
                   const c10::Scalar& threshold,
                   const at::Tensor& bitmap,
                   const at::Tensor& B,
                   const int64_t M64,
                   const int64_t K64,
                   const int64_t SplitK64) {
  constexpr unsigned int kTileMV3 = 256;
  constexpr unsigned int kTileKV3 = 16;

  TORCH_INTERNAL_ASSERT(Compressed_Val.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(TileOffsets.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(ColOffsetPacked.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(ColIDPacked.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(bitmap.device().type() == at::DeviceType::CUDA);
  TORCH_INTERNAL_ASSERT(B.device().type() == at::DeviceType::CUDA);

  TORCH_CHECK(Compressed_Val.scalar_type() == at::kHalf, "Compressed_Val must be float16");
  TORCH_CHECK(TileOffsets.scalar_type() == at::kInt, "TileOffsets must be int32");
  TORCH_CHECK(ColOffsetPacked.scalar_type() == at::kInt, "ColOffsetPacked must be int32");
  TORCH_CHECK(ColIDPacked.scalar_type() == at::kInt, "ColIDPacked must be int32");
  TORCH_CHECK(bitmap.scalar_type() == at::kLong, "bitmap must be int64");
  TORCH_CHECK(B.scalar_type() == at::kHalf, "B must be float16");

  TORCH_CHECK(M64 > 0 && K64 > 0 && SplitK64 > 0, "M,K,SplitK must be positive");
  const unsigned int M = static_cast<unsigned int>(M64);
  const unsigned int K = static_cast<unsigned int>(K64);
  const unsigned int SplitK = static_cast<unsigned int>(SplitK64);
  const unsigned int N = 1u;

  TORCH_CHECK((M % kTileMV3) == 0, "spdp_v5 requires M % 256 == 0, got M=", M);
  TORCH_CHECK((K % kTileKV3) == 0, "spdp_v5 requires K % 16 == 0, got K=", K);
  const unsigned int NumKBlock = K / kTileKV3;
  TORCH_CHECK(SplitK <= NumKBlock, "spdp_v5 requires SplitK <= K/16 (", NumKBlock, "), got ", SplitK);
  // v5 launcher safety: many SplitK in [1,NumKBlock] cause OOB. Safe iff
  // (SplitK-1)*ceil(NumKBlock/SplitK) <= NumKBlock.
  const unsigned int ceil_div = (NumKBlock + SplitK - 1) / SplitK;
  TORCH_CHECK((SplitK - 1) * ceil_div <= NumKBlock,
              "spdp_v5 unsafe SplitK=", SplitK, " for NumKBlock=", NumKBlock,
              " ((SplitK-1)*ceil(NumKBlock/SplitK) > NumKBlock); pick a safe SplitK (e.g. 20).");

  at::Tensor Compressed_Val_contig = Compressed_Val.contiguous();
  at::Tensor TileOffsets_contig = TileOffsets.contiguous();
  at::Tensor ColOffsetPacked_contig = ColOffsetPacked.contiguous();
  at::Tensor ColIDPacked_contig = ColIDPacked.contiguous();
  at::Tensor bitmap_contig = bitmap.contiguous();
  at::Tensor B_contig = B.contiguous();

  // NOTE: kernels ACCUMULATE into the output (SplitK_Reduction does res[m]+=...),
  // so the result MUST be zero-initialized (matches the C++ test's cudaMemset(D,0)).
  at::Tensor result = at::zeros({N, M}, B_contig.options());
  // v5 reduction workspace is accumulated into by SplitK_Reduction -> must be zeroed.
  at::Tensor Reduction_Workspace = at::zeros({static_cast<int64_t>(SplitK) * M}, B_contig.options());
  // bitmap_B_ws is FULLY overwritten by build_bitmap_B_v5 before col_hgemv_v5 reads it:
  // that kernel writes bitmap_B[tile_idx]=mask for every tile_idx in [0, K/TILE_K_V3=NumKBlock)
  // (spdp_kernel.cuh build_bitmap_B_v5; launched with grid CEIL_DIV(NumKBlock,256) covering
  // all NumKBlock elements). So the zero-init is strictly dead work -> use empty. (Unlike
  // result/Reduction_Workspace above, which the SplitK reduction accumulates into and must stay zeroed.)
  // bitmap_B_ws is FULLY overwritten by build_bitmap_B_v5 before col_hgemv_v5 reads it:
  // that kernel writes bitmap_B[tile_idx]=mask for every tile_idx in [0, K/TILE_K_V3=NumKBlock)
  // (spdp_kernel.cuh build_bitmap_B_v5; launched with grid CEIL_DIV(NumKBlock,256) covering
  // all NumKBlock elements). So the zero-init is strictly dead work -> use empty. (Unlike
  // result/Reduction_Workspace above, which the SplitK reduction accumulates into and must stay zeroed.)
  // NOTE: runtime bit-exact validation of this is currently masked by Bug 2 (the v3/v5 col gather
  // uses wrong indices -> OOB garbage reads -> the whole v5 output is non-deterministic + partly-NaN
  // even on the unmodified `zeros` build). Safety of THIS change rests on the static write-coverage
  // proof above, not on runtime equality.
  at::Tensor bitmap_B_ws = at::empty({static_cast<int64_t>(NumKBlock)},
                                     B_contig.options().dtype(at::kShort));

  const __half* Compressed_Val_ptr = reinterpret_cast<const __half*>(Compressed_Val_contig.data_ptr<c10::Half>());
  const int* TileOffsets_ptr = TileOffsets_contig.data_ptr<int>();
  const uint32_t* ColOffsetPacked_ptr = reinterpret_cast<const uint32_t*>(ColOffsetPacked_contig.data_ptr<int>());
  const uint32_t* ColIDPacked_ptr = reinterpret_cast<const uint32_t*>(ColIDPacked_contig.data_ptr<int>());
  const uint64_t* bitmap_ptr = reinterpret_cast<const uint64_t*>(bitmap_contig.data_ptr<int64_t>());
  const __half* B_ptr = reinterpret_cast<const __half*>(B_contig.data_ptr<c10::Half>());
  __half* result_ptr = reinterpret_cast<__half*>(result.data_ptr<c10::Half>());
  __half* Reduction_Workspace_ptr = reinterpret_cast<__half*>(Reduction_Workspace.data_ptr<c10::Half>());
  uint16_t* bitmap_B_ws_ptr = reinterpret_cast<uint16_t*>(bitmap_B_ws.data_ptr<int16_t>());

  const __half threshold_half = __float2half(threshold.toFloat());
  cudaStream_t stream = at::cuda::getCurrentCUDAStream();

  col_hgemv_launcher_v5(stream,
                        Compressed_Val_ptr,
                        TileOffsets_ptr,
                        ColOffsetPacked_ptr,
                        ColIDPacked_ptr,
                        threshold_half,
                        bitmap_ptr,
                        B_ptr,
                        bitmap_B_ws_ptr,
                        result_ptr,
                        Reduction_Workspace_ptr,
                        M,
                        K,
                        SplitK
                        );
  return result;
}

// Defines the operators
// bitmap_B deleted
TORCH_LIBRARY(spmm_package, m) {
  m.def("build_colmeta_v4(Tensor tile_offsets, Tensor ColInfo) -> (Tensor, Tensor)");
  m.def("spdp_v5(Tensor Compressed_Val, Tensor tile_offsets, Tensor ColOffsetPacked, "
        "Tensor ColIDPacked, Scalar threshold, Tensor bitmap, Tensor B, "
        "int M, int K, int SplitK) -> Tensor");
  m.def("spdp_v3(Tensor Compressed_Val, Tensor tile_offsets, Tensor ColInfo, Scalar threshold, "
        "Tensor bitmap, Tensor B, "
        "int M, int K, int N, int SplitK, Tensor Reduction_workspace) -> Tensor");
  m.def("spinfer(Tensor A, Tensor Compressed_Val, Tensor tile_offsets, Tensor tile_offsets_median, "
        "Tensor bitmap, Tensor max_nnz_intile, Tensor B, "
        "int M, int N, int K, int SplitK, Tensor Reduction_workspace) -> Tensor");
}


// Registers CUDA implementations for mymuladd, mymul, myadd_out
TORCH_LIBRARY_IMPL(spmm_package, CUDA, m) {
  m.impl("spdp_v3", &spdp_v3);
  m.impl("spdp_v5", &spdp_v5);
  m.impl("spinfer", &spinfer);
}

// build_colmeta_v4 runs on host (moves inputs to CPU); backend-agnostic.
TORCH_LIBRARY_IMPL(spmm_package, CompositeExplicitAutograd, m) {
  m.impl("build_colmeta_v4", &build_colmeta_v4);
}

}

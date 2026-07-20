#ifndef SPDP_V3_CONFIG_CUH_
#define SPDP_V3_CONFIG_CUH_

// V3 tile sizes (independent from TILE_M_SPMV/TILE_K_SPMV used by v2).
#define TILE_M_V3 256
#define TILE_K_V3 16

#define TILE_V3_ELEMS (TILE_M_V3 * TILE_K_V3)
#define TILE_V3_BITMAP_WORDS (TILE_V3_ELEMS / 64)

// Decode tile row block. Relocated here from the removed fast_gemv.cuh so the
// SPDP spMspV kernel keeps its only remaining dependency on that header.
#define BM_SIZE 64

#endif  // SPDP_V3_CONFIG_CUH_

import torch
from torch import Tensor

__all__ = ["spdp_v3", "spdp_v5", "spinfer", "build_colmeta_v4"]


def spdp_v3(Compressed_Val: Tensor,
            TileOffsets: Tensor,
            ColInfo: Tensor,
            threshold: float,
            bitmap: Tensor,
            B: Tensor,
            M: int,
            K: int,
            N: int,
            SplitK: int) -> Tensor:
    """Runs SPDP v3 kernel path with strict shape constraints."""
    # Kernel accumulates into the workspace; must be zeroed (see C++ test cudaMemset).
    Reduction_workspace = torch.zeros((SplitK, M, N), device=Compressed_Val.device, dtype=torch.float16)
    return torch.ops.spmm_package.spdp_v3.default(Compressed_Val,
                                                  TileOffsets,
                                                  ColInfo,
                                                  threshold,
                                                  bitmap,
                                                  B,
                                                  M, K, N, SplitK, Reduction_workspace)


def build_colmeta_v4(TileOffsets: Tensor, ColInfo: Tensor):
    """Derive the v5 column-meta (ColOffsetPacked, ColIDPacked) from v3 metadata. Run once at load."""
    return torch.ops.spmm_package.build_colmeta_v4.default(TileOffsets, ColInfo)


def spdp_v5(Compressed_Val: Tensor,
            TileOffsets: Tensor,
            ColOffsetPacked: Tensor,
            ColIDPacked: Tensor,
            threshold: float,
            bitmap: Tensor,
            B: Tensor,
            M: int,
            K: int,
            SplitK: int) -> Tensor:
    """SPDP v5 decode spMspV kernel (N==1). Reuses v3 compressed weights + derived col-meta."""
    return torch.ops.spmm_package.spdp_v5.default(Compressed_Val,
                                                  TileOffsets,
                                                  ColOffsetPacked,
                                                  ColIDPacked,
                                                  threshold,
                                                  bitmap,
                                                  B,
                                                  M, K, SplitK)


def spinfer(A: Tensor,
            Compressed_Val: Tensor,
            TileOffsets: Tensor,
            TileOffsetsMedian: Tensor,
            bitmap: Tensor,
            max_nnz_intile: Tensor,
            B: Tensor,
            M: int,
            N: int,
            K: int,
            SplitK: int) -> Tensor:
    Reduction_workspace = torch.zeros((SplitK, M, N), device=A.device, dtype=torch.float16)
    return torch.ops.spmm_package.spinfer.default(A,
                                                  Compressed_Val,
                                                  TileOffsets,
                                                  TileOffsetsMedian,
                                                  bitmap,
                                                  max_nnz_intile,
                                                  B,
                                                  M, N, K, SplitK, Reduction_workspace)

# Registers a FakeTensor kernel (aka "meta kernel", "abstract impl")
# that describes what the properties of the output Tensor are given
# the properties of the input Tensor. The FakeTensor kernel is necessary
# for the op to work performantly with torch.compile.

@torch.library.register_fake("spmm_package::spdp_v3")
def _spdp_v3_fake(Compressed_Val: Tensor,
                  TileOffsets: Tensor,
                  ColInfo: Tensor,
                  threshold: float,
                  bitmap: Tensor,
                  B: Tensor,
                  M: int,
                  K: int,
                  N: int,
                  SplitK: int,
                  Reduction_workspace: Tensor) -> Tensor:
    torch._check(M > 0 and K > 0 and N > 0)
    torch._check((M % 256) == 0)
    torch._check((K % 16) == 0)

    N_constraint = (N == 1 or N == 8 or N == 16 or N == 32 or N == 64 or N == 128 or N % 128 == 0)
    torch._check(N_constraint)
    torch._check(SplitK > 0)
    torch._check(SplitK <= (K // 16))

    dev = Compressed_Val.device
    torch._check(TileOffsets.device == dev)
    torch._check(ColInfo.device == dev)
    torch._check(bitmap.device == dev)
    torch._check(B.device == dev)
    torch._check(Reduction_workspace.device == dev)

    torch._check(Compressed_Val.dtype == torch.float16)
    torch._check(B.dtype == torch.float16)
    torch._check(TileOffsets.dtype == torch.int32)
    torch._check(ColInfo.dtype == torch.int32)
    torch._check(bitmap.dtype == torch.int64)
    torch._check(Reduction_workspace.dtype == torch.float16)
    torch._check(Reduction_workspace.numel() >= M * N * SplitK)

    return B.new_empty((N, M))


@torch.library.register_fake("spmm_package::spdp_v5")
def _spdp_v5_fake(Compressed_Val: Tensor,
                  TileOffsets: Tensor,
                  ColOffsetPacked: Tensor,
                  ColIDPacked: Tensor,
                  threshold: float,
                  bitmap: Tensor,
                  B: Tensor,
                  M: int,
                  K: int,
                  SplitK: int) -> Tensor:
    torch._check(M > 0 and K > 0)
    torch._check((M % 256) == 0)
    torch._check((K % 16) == 0)
    torch._check(SplitK > 0)
    torch._check(SplitK <= (K // 16))
    dev = Compressed_Val.device
    torch._check(TileOffsets.device == dev)
    torch._check(ColOffsetPacked.device == dev)
    torch._check(ColIDPacked.device == dev)
    torch._check(bitmap.device == dev)
    torch._check(B.device == dev)
    torch._check(Compressed_Val.dtype == torch.float16)
    torch._check(B.dtype == torch.float16)
    torch._check(TileOffsets.dtype == torch.int32)
    torch._check(ColOffsetPacked.dtype == torch.int32)
    torch._check(ColIDPacked.dtype == torch.int32)
    torch._check(bitmap.dtype == torch.int64)
    return B.new_empty((1, M))


@torch.library.register_fake("spmm_package::build_colmeta_v4")
def _build_colmeta_v4_fake(TileOffsets: Tensor, ColInfo: Tensor):
    num_tiles = TileOffsets.shape[0] - 1
    off = TileOffsets.new_empty((num_tiles * 8,), dtype=torch.int32)
    cid = TileOffsets.new_empty((num_tiles * 64,), dtype=torch.int32)
    return off, cid


@torch.library.register_fake("spmm_package::spinfer")
def _spinfer_fake(A: Tensor,
                  Compressed_Val: Tensor,
                  TileOffsets: Tensor,
                  TileOffsetsMedian: Tensor,
                  bitmap: Tensor,
                  max_nnz_intile: Tensor,
                  B: Tensor,
                  M: int,
                  N: int,
                  K: int,
                  SplitK: int,
                  Reduction_workspace: Tensor) -> Tensor:
    torch._check(M >= 0 and N >= 0 and K >= 0)
    torch._check(SplitK > 0)
    torch._check(N == 8 or N == 16 or N == 32 or N == 64 or N == 128 or N % 128 == 0)

    dev = A.device
    torch._check(Compressed_Val.device == dev)
    torch._check(TileOffsets.device == dev)
    torch._check(TileOffsetsMedian.device == dev)
    torch._check(bitmap.device == dev)
    torch._check(max_nnz_intile.device == dev)
    torch._check(B.device == dev)
    torch._check(Reduction_workspace.device == dev)

    torch._check(A.dtype == torch.float16)
    torch._check(Compressed_Val.dtype == torch.float16)
    torch._check(B.dtype == torch.float16)
    torch._check(TileOffsets.dtype == torch.int32)
    torch._check(TileOffsetsMedian.dtype == torch.int32)
    torch._check(bitmap.dtype == torch.int64)
    torch._check(max_nnz_intile.dtype == torch.int32)
    torch._check(Reduction_workspace.dtype == torch.float16)

    torch._check(Reduction_workspace.numel() >= M * N * SplitK)

    return B.new_empty((N, M))



def _backward(ctx, grad):
    return NotImplementedError


def _setup_context(ctx, inputs, output):
    return NotImplementedError


# This adds training support for the operator. You must provide us
# the backward formula for the operator and a `setup_context` function
# to save values to be used in the backward.
# torch.library.register_autograd(
#     "extension_cpp::mymuladd", _backward, setup_context=_setup_context)


# @torch.library.register_fake("extension_cpp::mymul")
# def _(a, b):
#     torch._check(a.shape == b.shape)
#     torch._check(a.dtype == torch.float)
#     torch._check(b.dtype == torch.float)
#     torch._check(a.device == b.device)
#     return torch.empty_like(a)


# def myadd_out(a: Tensor, b: Tensor, out: Tensor) -> None:
#     """Writes a + b into out"""
#     torch.ops.extension_cpp.myadd_out.default(a, b, out)

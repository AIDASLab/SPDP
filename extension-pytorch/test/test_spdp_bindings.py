import unittest

import torch

import spmm_package


def _make_v3_inputs(M: int, K: int, N: int, SplitK: int, device: torch.device):
    tile_m_v3 = 256
    tile_k_v3 = 16
    bitmap_words_per_tile = (tile_m_v3 * tile_k_v3) // 64
    num_tiles = (M // tile_m_v3) * (K // tile_k_v3) if (M % tile_m_v3 == 0 and K % tile_k_v3 == 0) else 0

    compressed_val = torch.zeros((0,), dtype=torch.float16, device=device)
    tile_offsets = torch.zeros((num_tiles + 1,), dtype=torch.int32, device=device)
    col_info = torch.zeros((num_tiles * tile_k_v3,), dtype=torch.int32, device=device)
    bitmap = torch.zeros((num_tiles * bitmap_words_per_tile,), dtype=torch.int64, device=device)
    b = torch.randn((N, K), dtype=torch.float16, device=device)
    workspace = torch.empty((SplitK, M, N), dtype=torch.float16, device=device)
    return compressed_val, tile_offsets, col_info, bitmap, b, workspace


@unittest.skipIf(not torch.cuda.is_available(), "requires cuda")
class TestSpdpV3Bindings(unittest.TestCase):
    def setUp(self):
        self.device = torch.device("cuda")

    def test_op_registration_exists(self):
        self.assertTrue(hasattr(torch.ops, "spmm_package"))
        self.assertTrue(hasattr(torch.ops.spmm_package, "spdp_v3"))
        self.assertTrue(hasattr(torch.ops.spmm_package.spdp_v3, "default"))

    def test_python_wrapper_callable(self):
        inputs = _make_v3_inputs(M=256, K=16, N=1, SplitK=1, device=self.device)
        out = spmm_package.ops.spdp_v3(
            inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 16, 1, 1
        )
        self.assertEqual(tuple(out.shape), (1, 256))
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_invalid_m_raises(self):
        inputs = _make_v3_inputs(M=128, K=16, N=1, SplitK=1, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "multiple of 256"):
            torch.ops.spmm_package.spdp_v3.default(
                inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 128, 16, 1, 1, inputs[5]
            )

    def test_invalid_k_raises(self):
        inputs = _make_v3_inputs(M=256, K=24, N=1, SplitK=1, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "multiple of 16"):
            torch.ops.spmm_package.spdp_v3.default(
                inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 24, 1, 1, inputs[5]
            )

    def test_unsupported_n_raises(self):
        inputs = _make_v3_inputs(M=256, K=16, N=7, SplitK=1, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "supports N"):
            torch.ops.spmm_package.spdp_v3.default(
                inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 16, 7, 1, inputs[5]
            )

    def test_splitk_too_large_raises(self):
        inputs = _make_v3_inputs(M=256, K=16, N=1, SplitK=2, device=self.device)
        with self.assertRaisesRegex(RuntimeError, "SplitK <= K/16"):
            torch.ops.spmm_package.spdp_v3.default(
                inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 16, 1, 2, inputs[5]
            )

    def test_cuda_smoke_n1(self):
        inputs = _make_v3_inputs(M=256, K=16, N=1, SplitK=1, device=self.device)
        out = torch.ops.spmm_package.spdp_v3.default(
            inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 16, 1, 1, inputs[5]
        )
        self.assertEqual(tuple(out.shape), (1, 256))
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_cuda_smoke_n8(self):
        inputs = _make_v3_inputs(M=256, K=16, N=8, SplitK=1, device=self.device)
        out = torch.ops.spmm_package.spdp_v3.default(
            inputs[0], inputs[1], inputs[2], 0.0, inputs[3], inputs[4], 256, 16, 8, 1, inputs[5]
        )
        self.assertEqual(tuple(out.shape), (8, 256))
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_fake_meta_smoke(self):
        from torch._subclasses.fake_tensor import FakeTensorMode

        with FakeTensorMode() as mode:
            real_inputs = _make_v3_inputs(M=256, K=16, N=8, SplitK=1, device=self.device)
            fake_inputs = [mode.from_tensor(x) for x in real_inputs]

            out_v2 = torch.ops.spmm_package.spdp.default(
                fake_inputs[0],
                fake_inputs[1],
                fake_inputs[2],
                0.0,
                fake_inputs[3],
                fake_inputs[4],
                256,
                16,
                8,
                1,
                fake_inputs[5],
            )
            out_v3 = torch.ops.spmm_package.spdp_v3.default(
                fake_inputs[0],
                fake_inputs[1],
                fake_inputs[2],
                0.0,
                fake_inputs[3],
                fake_inputs[4],
                256,
                16,
                8,
                1,
                fake_inputs[5],
            )

        self.assertEqual(tuple(out_v2.shape), (8, 256))
        self.assertEqual(tuple(out_v3.shape), (8, 256))


if __name__ == "__main__":
    unittest.main()

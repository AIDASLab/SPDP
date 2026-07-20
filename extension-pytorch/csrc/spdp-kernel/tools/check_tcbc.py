#!/usr/bin/env python3
"""
Integrity check: compare .mtx (COO) against .tcbc (SPDP packed).
Validates nnz count and value/position match (within tolerance), ignoring padded rows/cols.
"""
import argparse
import math
import struct
from pathlib import Path
from typing import Dict, List, Tuple

TILE_M = 64
TILE_K = 64


def parse_mtx_to_dict(path: Path) -> Tuple[int, int, Dict[Tuple[int, int], float]]:
    data: Dict[Tuple[int, int], float] = {}
    with path.open("r") as f:
        header = f.readline()
        if not header.startswith("%%MatrixMarket"):
            raise ValueError("Missing MatrixMarket header")
        line = f.readline()
        while line.startswith("%"):
            line = f.readline()
        parts = line.strip().split()
        if len(parts) != 3:
            raise ValueError("Size line must have 3 fields")
        M, K, _ = map(int, parts)
        for ln in f:
            if not ln.strip() or ln.startswith("%"):
                continue
            p = ln.strip().split()
            if len(p) < 3:
                continue
            r = int(p[0]) - 1
            c = int(p[1]) - 1
            v = float(p[2])
            data[(r, c)] = v
    return M, K, data


def read_tcbc(path: Path):
    with path.open("rb") as f:
        header = f.read(4 + 4 + 8 * 7)
        magic, version, M, K, M_pad, K_pad, num_tiles, num_vals, num_bitmap_words = struct.unpack(
            "<4sIQQQQQQQ", header
        )
        if magic != b"TCBC":
            raise ValueError("Not a TCBC file")
        compressed_bytes = f.read(num_vals * 2)
        tile_offsets = list(struct.unpack("<" + "i" * (num_tiles + 1), f.read(4 * (num_tiles + 1))))
        col_info = list(struct.unpack("<" + "I" * (num_tiles * TILE_K), f.read(4 * num_tiles * TILE_K)))
        bitmap = list(struct.unpack("<" + "Q" * num_bitmap_words, f.read(8 * num_bitmap_words)))
    return {
        "M": M,
        "K": K,
        "M_pad": M_pad,
        "K_pad": K_pad,
        "num_tiles": num_tiles,
        "num_vals": num_vals,
        "compressed_bytes": compressed_bytes,
        "tile_offsets": tile_offsets,
        "col_info": col_info,
        "bitmap": bitmap,
    }


def half_bytes_to_float(b: bytes) -> float:
    return struct.unpack("<e", b)[0]


def tcbc_to_dict(tcbc: Dict) -> Dict[Tuple[int, int], float]:
    vals = tcbc["compressed_bytes"]
    tile_offsets = tcbc["tile_offsets"]
    col_info = tcbc["col_info"]
    bitmap = tcbc["bitmap"]
    M = tcbc["M"]
    K = tcbc["K"]
    tiles_per_row = tcbc["K_pad"] // TILE_K
    data: Dict[Tuple[int, int], float] = {}

    for tile_id in range(tcbc["num_tiles"]):
        tile_base = tile_offsets[tile_id]
        colinfo_base = tile_id * TILE_K
        bitmap_base = tile_id * (TILE_M * TILE_K // 64)
        tile_row = tile_id // tiles_per_row
        tile_col = tile_id % tiles_per_row
        row0 = tile_row * TILE_M
        col0 = tile_col * TILE_K

        for c in range(TILE_K):
            info = col_info[colinfo_base + c]
            offset = info >> 16
            nnz = info & 0xFFFF
            if nnz == 0:
                continue
            vals_base = (tile_base + offset) * 2  # bytes
            linear_col_offset = c * TILE_M
            taken = 0
            for r in range(TILE_M):
                linear_idx = linear_col_offset + r
                word_idx = linear_idx // 64
                bit_idx = linear_idx % 64
                if bitmap[bitmap_base + word_idx] & (1 << bit_idx):
                    if taken >= nnz:
                        break
                    v_bytes = vals[vals_base + taken * 2 : vals_base + (taken + 1) * 2]
                    taken += 1
                    abs_r = row0 + r
                    abs_c = col0 + c
                    if abs_r < M and abs_c < K:
                        data[(abs_r, abs_c)] = half_bytes_to_float(v_bytes)
    return data


def compare_dicts(ref: Dict[Tuple[int, int], float], other: Dict[Tuple[int, int], float], tol: float):
    missing = 0
    extra = 0
    max_abs_err = 0.0

    for k, v in ref.items():
        if k not in other:
            missing += 1
        else:
            err = abs(v - other[k])
            if err > max_abs_err:
                max_abs_err = err
    for k in other:
        if k not in ref:
            extra += 1
    ok = missing == 0 and extra == 0 and max_abs_err <= tol
    return ok, missing, extra, max_abs_err


def main():
    ap = argparse.ArgumentParser(description="Check TCBC vs MTX correctness")
    ap.add_argument("--mtx", required=True, help="Input .mtx")
    ap.add_argument("--tcbc", required=True, help="Input .tcbc")
    ap.add_argument("--tol", type=float, default=1e-3, help="Absolute tolerance")
    args = ap.parse_args()

    M, K, ref = parse_mtx_to_dict(Path(args.mtx))
    tcbc = read_tcbc(Path(args.tcbc))
    other = tcbc_to_dict(tcbc)

    ok, missing, extra, max_abs_err = compare_dicts(ref, other, args.tol)
    print(f"[info] mtx nnz={len(ref)}, tcbc nnz={len(other)} (padded dims {tcbc['M_pad']}x{tcbc['K_pad']})")
    if ok:
        print("[ok] datasets match within tolerance")
    else:
        print(f"[fail] mismatch: missing={missing}, extra={extra}, max_abs_err={max_abs_err}")
        exit(1)


if __name__ == "__main__":
    main()

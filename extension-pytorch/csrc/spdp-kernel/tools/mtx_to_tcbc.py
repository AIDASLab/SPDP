#!/usr/bin/env python3
"""
Convert MatrixMarket (.mtx) to SPDP v3 bitmap format (.tcbc).
Outputs:
  - <output>.tcbc : binary payload (header + Compressed_Val + TileOffsets + ColInfo + bitmap)
  - <output>.json : metadata (dims, counts, layout)

Supported MatrixMarket variants:
  - format: coordinate, array
  - field: real, integer, pattern, complex
  - symmetry: general, symmetric, skew-symmetric, Hermitian
"""
import argparse
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterator, List, Tuple

# Tile shape for SPDP v3 path
# Must match kernel-side TILE_M_V3/TILE_K_V3.
TILE_M = 256
TILE_K = 16
ALIGN_HALVES = 8  # 16B alignment => pad to multiples of 8 half elements
FP16_MAX = 65504.0


def _parse_header(header_line: str) -> Tuple[str, str, str]:
    parts = header_line.strip().split()
    if len(parts) != 5 or parts[0].lower() != "%%matrixmarket":
        raise ValueError("Invalid MatrixMarket header; expected: %%MatrixMarket matrix <format> <field> <symmetry>")
    _, obj, fmt, field, symmetry = [p.lower() for p in parts]
    if obj != "matrix":
        raise ValueError(f"Unsupported MatrixMarket object: {obj}")
    if fmt not in {"coordinate", "array"}:
        raise ValueError(f"Unsupported MatrixMarket format: {fmt}")
    if field not in {"real", "integer", "complex", "pattern"}:
        raise ValueError(f"Unsupported MatrixMarket field: {field}")
    if symmetry not in {"general", "symmetric", "skew-symmetric", "hermitian"}:
        raise ValueError(f"Unsupported MatrixMarket symmetry: {symmetry}")
    if fmt == "array" and field == "pattern":
        raise ValueError("MatrixMarket array format does not support pattern field")
    return fmt, field, symmetry


def _read_size_line(fh) -> Tuple[int, List[str]]:
    for line_no, line in enumerate(fh, start=2):
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        return line_no, stripped.split()
    raise ValueError("Missing MatrixMarket size line")


def _iter_data_tokens(fh, start_line_no: int) -> Iterator[Tuple[str, int]]:
    for line_no, line in enumerate(fh, start=start_line_no + 1):
        stripped = line.strip()
        if not stripped or stripped.startswith("%"):
            continue
        for tok in stripped.split():
            yield tok, line_no


def _complex_to_scalar(real_part: float, imag_part: float, complex_mode: str) -> float:
    if complex_mode == "real":
        return real_part
    if complex_mode == "abs":
        return math.hypot(real_part, imag_part)
    raise ValueError(f"Unsupported complex_mode: {complex_mode}")


def _accumulate_entry(
    acc: DefaultDict[Tuple[int, int], float],
    r: int,
    c: int,
    v: float,
    symmetry: str,
    skew_diag_nonzero: List[int],
) -> None:
    if symmetry == "skew-symmetric" and r == c:
        if v != 0.0:
            skew_diag_nonzero[0] += 1
        return

    if v != 0.0:
        acc[(r, c)] += v

    if symmetry == "general" or r == c:
        return
    if symmetry in {"symmetric", "hermitian"}:
        if v != 0.0:
            acc[(c, r)] += v
        return
    if symmetry == "skew-symmetric":
        if v != 0.0:
            acc[(c, r)] -= v
        return
    raise ValueError(f"Unsupported symmetry: {symmetry}")


def parse_mtx_to_coo(
    path: Path, complex_mode: str = "real"
) -> Tuple[int, int, int, List[int], List[int], List[float]]:
    """Parse MatrixMarket into deduplicated COO lists with symmetry expansion."""
    acc: DefaultDict[Tuple[int, int], float] = defaultdict(float)
    skew_diag_nonzero = [0]
    declared_nnz = None
    parsed_entries = 0

    with path.open("r") as f:
        header = f.readline()
        if not header:
            raise ValueError("Missing MatrixMarket header")
        fmt, field, symmetry = _parse_header(header)

        size_line_no, size_parts = _read_size_line(f)

        if fmt == "coordinate":
            if len(size_parts) != 3:
                raise ValueError("Size line must have 3 fields for coordinate format (M N nnz)")
            M, K, declared_nnz = map(int, size_parts)
            if symmetry != "general" and M != K:
                raise ValueError(f"{symmetry} matrix must be square: got {M}x{K}")

            for line_no, line in enumerate(f, start=size_line_no + 1):
                stripped = line.strip()
                if not stripped or stripped.startswith("%"):
                    continue
                parts = stripped.split()
                if len(parts) < 2:
                    raise ValueError(f"Malformed coordinate line at {path}:{line_no}")

                r = int(parts[0]) - 1
                c = int(parts[1]) - 1
                if not (0 <= r < M and 0 <= c < K):
                    raise ValueError(f"Index out of bounds at {path}:{line_no}: ({r+1}, {c+1}) not in [{M}, {K}]")

                if field == "pattern":
                    v = 1.0
                elif field == "real":
                    if len(parts) < 3:
                        raise ValueError(f"Missing real value at {path}:{line_no}")
                    v = float(parts[2])
                elif field == "integer":
                    if len(parts) < 3:
                        raise ValueError(f"Missing integer value at {path}:{line_no}")
                    v = float(int(parts[2]))
                elif field == "complex":
                    if len(parts) < 4:
                        raise ValueError(f"Missing complex value pair at {path}:{line_no}")
                    real_part = float(parts[2])
                    imag_part = float(parts[3])
                    v = _complex_to_scalar(real_part, imag_part, complex_mode)
                else:
                    raise ValueError(f"Unsupported field: {field}")

                parsed_entries += 1
                _accumulate_entry(acc, r, c, v, symmetry, skew_diag_nonzero)
        else:
            if len(size_parts) != 2:
                raise ValueError("Size line must have 2 fields for array format (M N)")
            M, K = map(int, size_parts)
            declared_nnz = M * K
            if symmetry != "general" and M != K:
                raise ValueError(f"{symmetry} matrix must be square: got {M}x{K}")

            toks = _iter_data_tokens(f, size_line_no)
            total = M * K
            for idx in range(total):
                if field == "complex":
                    try:
                        real_tok, line_no = next(toks)
                        imag_tok, _ = next(toks)
                    except StopIteration as e:
                        raise ValueError(f"Unexpected EOF while reading array complex value #{idx+1} in {path}") from e
                    real_part = float(real_tok)
                    imag_part = float(imag_tok)
                    v = _complex_to_scalar(real_part, imag_part, complex_mode)
                elif field == "real":
                    try:
                        tok, line_no = next(toks)
                    except StopIteration as e:
                        raise ValueError(f"Unexpected EOF while reading array real value #{idx+1} in {path}") from e
                    v = float(tok)
                elif field == "integer":
                    try:
                        tok, line_no = next(toks)
                    except StopIteration as e:
                        raise ValueError(f"Unexpected EOF while reading array integer value #{idx+1} in {path}") from e
                    v = float(int(tok))
                else:
                    raise ValueError(f"Unsupported field for array format: {field}")

                parsed_entries += 1
                r = idx % M
                c = idx // M
                _accumulate_entry(acc, r, c, v, symmetry, skew_diag_nonzero)

            try:
                extra_tok, extra_line = next(toks)
                print(f"[warn] Extra array data ignored starting at line {extra_line}: token={extra_tok}")
            except StopIteration:
                pass

    if declared_nnz is not None and parsed_entries != declared_nnz:
        print(f"[warn] Declared nnz={declared_nnz}, parsed entries={parsed_entries}")
    if skew_diag_nonzero[0] > 0:
        print(f"[warn] Ignored {skew_diag_nonzero[0]} non-zero diagonal entries in skew-symmetric matrix")

    rows: List[int] = []
    cols: List[int] = []
    vals: List[float] = []
    for (r, c), v in acc.items():
        if v != 0.0:
            rows.append(r)
            cols.append(c)
            vals.append(v)
    return M, K, len(rows), rows, cols, vals


def round_up(x: int, multiple: int) -> int:
    return ((x + multiple - 1) // multiple) * multiple


def pack_half(val: float) -> bytes:
    return struct.pack("<e", val)


def clamp_to_fp16(val: float) -> Tuple[float, bool, bool]:
    if not math.isfinite(val):
        return 0.0, False, True
    if val > FP16_MAX:
        return FP16_MAX, True, False
    if val < -FP16_MAX:
        return -FP16_MAX, True, False
    return val, False, False


def coo_to_spdp(
    M: int, K: int, rows: List[int], cols: List[int], vals: List[float]
) -> Dict[str, object]:
    M_pad = round_up(M, TILE_M)
    K_pad = round_up(K, TILE_K)
    tiles_per_row = K_pad // TILE_K
    num_tiles = (M_pad // TILE_M) * tiles_per_row

    # bucket entries by tile_id
    tiles: Dict[int, List[Tuple[int, int, float]]] = defaultdict(list)
    for r, c, v in zip(rows, cols, vals):
        tile_r = r // TILE_M
        tile_c = c // TILE_K
        tile_id = tile_r * tiles_per_row + tile_c
        tiles[tile_id].append((c % TILE_K, r % TILE_M, v))

    compressed_val = bytearray()
    tile_offsets: List[int] = []
    col_info: List[int] = []
    bitmap_words: List[int] = []

    running_val_count = 0
    tile_size_words = (TILE_M * TILE_K) // 64  # 4096 / 64 = 64
    clipped_values = 0
    non_finite_values = 0
    max_abs_val = 0.0

    for tile_id in range(num_tiles):
        tile_entries = tiles.get(tile_id, [])
        cols_bucket: List[List[Tuple[int, float]]] = [[] for _ in range(TILE_K)]
        for c, r, v in tile_entries:
            cols_bucket[c].append((r, v))
        tile_bitmap = [0] * tile_size_words
        tile_val_count = 0
        tile_col_offsets = [0] * TILE_K
        tile_col_nnz = [0] * TILE_K

        for c in range(TILE_K):
            col_entries = cols_bucket[c]
            if col_entries:
                col_entries.sort(key=lambda x: x[0])
            tile_col_offsets[c] = tile_val_count
            for r, v in col_entries:
                linear_idx = c * TILE_M + r  # column-major within the tile
                word_idx = linear_idx // 64
                bit_idx = linear_idx % 64
                tile_bitmap[word_idx] |= (1 << bit_idx)
                max_abs_val = max(max_abs_val, abs(v))
                v_packed, clipped, non_finite = clamp_to_fp16(v)
                if clipped:
                    clipped_values += 1
                if non_finite:
                    non_finite_values += 1
                compressed_val.extend(pack_half(v_packed))
                tile_val_count += 1
            tile_col_nnz[c] = len(col_entries)
            # pad for alignment
            rem = tile_col_nnz[c] % ALIGN_HALVES
            if rem != 0:
                pad = ALIGN_HALVES - rem
                compressed_val.extend(pack_half(0.0) * pad)
                tile_val_count += pad

        tile_offsets.append(running_val_count)
        running_val_count += tile_val_count

        # bitmap
        bitmap_words.extend(tile_bitmap)

        # ColInfo: offset (high 16 bits) | nnz (low 16 bits)
        for c in range(TILE_K):
            offset = tile_col_offsets[c]
            nnz = tile_col_nnz[c]
            if offset >= (1 << 16) or nnz >= (1 << 16):
                raise ValueError("offset/nnz overflow 16-bit in ColInfo")
            col_info.append((offset << 16) | nnz)

    tile_offsets.append(running_val_count)

    if non_finite_values > 0:
        print(f"[warn] Replaced {non_finite_values} non-finite values (NaN/Inf) with 0.0 for FP16 packing")
    if clipped_values > 0:
        print(f"[warn] Clipped {clipped_values} values to FP16 range (+/-{FP16_MAX}); max|v| seen={max_abs_val}")

    return {
        "M": M,
        "K": K,
        "M_pad": M_pad,
        "K_pad": K_pad,
        "num_tiles": num_tiles,
        "num_vals": running_val_count,
        "compressed_val": compressed_val,
        "tile_offsets": tile_offsets,
        "col_info": col_info,
        "bitmap_words": bitmap_words,
    }


def write_tcbc(out_path: Path, packed: Dict[str, object]) -> None:
    header = struct.pack(
        "<4sIQQQQQQQ",
        b"TCBC",
        1,  # version
        packed["M"],
        packed["K"],
        packed["M_pad"],
        packed["K_pad"],
        packed["num_tiles"],
        packed["num_vals"],
        len(packed["bitmap_words"]),
    )

    def pack_array(fmt: str, data: List[int]) -> bytes:
        return struct.pack("<" + fmt * len(data), *data) if data else b""

    payload = bytearray()
    payload.extend(packed["compressed_val"])
    payload.extend(pack_array("i", packed["tile_offsets"]))
    payload.extend(pack_array("I", packed["col_info"]))
    payload.extend(pack_array("Q", packed["bitmap_words"]))

    with out_path.open("wb") as f:
        f.write(header)
        f.write(payload)

    meta = {
        "M": packed["M"],
        "K": packed["K"],
        "M_pad": packed["M_pad"],
        "K_pad": packed["K_pad"],
        "num_tiles": packed["num_tiles"],
        "num_vals": packed["num_vals"],
        "num_bitmap_words": len(packed["bitmap_words"]),
        "tile_m": TILE_M,
        "tile_k": TILE_K,
        "align_halves": ALIGN_HALVES,
        "layout": "spdp_v3_256x16",
    }
    meta_path = out_path.with_suffix(out_path.suffix + ".json")
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[ok] wrote {out_path} ({out_path.stat().st_size/1e6:.2f} MB) and {meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Convert MatrixMarket (.mtx) to SPDP v3 .tcbc binary")
    parser.add_argument("--input", required=True, help="Input .mtx file")
    parser.add_argument("--output", required=True, help="Output .tcbc path (no meta extension)")
    parser.add_argument(
        "--complex-mode",
        choices=["real", "abs"],
        default="real",
        help="How to map complex values to scalar for FP16 storage",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    if out_path.suffix != ".tcbc":
        out_path = out_path.with_suffix(".tcbc")

    M, K, nnz, rows, cols, vals = parse_mtx_to_coo(in_path, complex_mode=args.complex_mode)
    print(f"[info] parsed {in_path.name}: M={M}, K={K}, nnz={nnz}, layout=spdp_v3_256x16")
    packed = coo_to_spdp(M, K, rows, cols, vals)
    write_tcbc(out_path, packed)


if __name__ == "__main__":
    main()

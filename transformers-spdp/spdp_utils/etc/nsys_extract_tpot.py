#!/usr/bin/env python3
"""Sum the `per_decoding` column of an analyze_nsys_repeat.py CSV and emit a
JSON that is schema-compatible with the wall-clock ttft_tpot_*.json (so the
the emitted JSON carries nsys GPU-busy-time
TPOT directly, for apples-to-apples comparison with the wall-clock figures).

nsys TPOT (ms/token) = sum over all kernel rows of `per_decoding`
              = total GPU kernel busy-time inside the decode NVTX range / token.

Usage:
  python nsys_extract_tpot.py --csv <base>.csv --out <dir>/ttft_tpot_<tag>_nsys.json \
      --kernel <v3|v5|""> --format <SPDP_V3|SPDP_V5|spinfer|dense> \
      [--sp <static>] [--dp <dynamic>] [--batch <n>]
"""
import argparse, csv, json, os


def sum_per_decoding(csv_path):
    total = 0.0
    n = 0
    with open(csv_path, newline="") as f:
        r = csv.DictReader(f, delimiter=";")
        col = None
        for cand in ("per_decoding", "Per-Decoding", "per_decoding "):
            if r.fieldnames and cand in r.fieldnames:
                col = cand
                break
        if col is None:
            # fall back to last column
            col = r.fieldnames[-1] if r.fieldnames else None
        for row in r:
            try:
                total += float(row[col])
                n += 1
            except (TypeError, ValueError):
                pass
    return total, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--kernel", default="")
    ap.add_argument("--format", required=True)
    ap.add_argument("--sp", type=float, default=None, help="static (Wanda) ratio -> model.dp_ratio")
    ap.add_argument("--dp", type=float, default=None, help="dynamic (TEAL) ratio -> model.sp_ratio")
    ap.add_argument("--batch", type=int, default=None)
    args = ap.parse_args()

    tpot, nrows = sum_per_decoding(args.csv)
    doc = {
        "model": {
            # NOTE the harness convention: model.dp_ratio holds the STATIC (SP) ratio,
            # model.sp_ratio holds the DYNAMIC (DP) ratio (matches run_spdp_model.py).
            "spdp_kernel": args.kernel or None,
            "compression_format": args.format,
            "dp_ratio": args.sp,
            "sp_ratio": args.dp,
            "batch_size": args.batch,
        },
        "metrics": {
            "TPOT_ms": {"mean": tpot},
            "source": "nsys_gpu_busy_time",
            "nsys_kernel_rows": nrows,
        },
        "nsys": {"csv": os.path.abspath(args.csv), "sum_per_decoding_ms": tpot},
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(doc, f, indent=2)
    print(f"[nsys-tpot] {args.format} kernel={args.kernel or '-'} sp={args.sp} dp={args.dp} "
          f"-> TPOT(nsys busy)={tpot:.3f} ms/token over {nrows} kernels -> {args.out}")


if __name__ == "__main__":
    main()

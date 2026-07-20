"""
Need sqlite before processing. If you don't have it, convert it first
 nsys export -t sqlite -o out.sqlite your_run.nsys-rep
Usage:
  python $SPDP_HOME/transformers-spdp/spdp_utils/etc/analyze_nsys_repeat.py --db out.sqlite \
      --nvtx-a "measurement range(Decoding)" --nvtx-b repeat --out decode_repeat_kernels.csv
"""

import argparse, sqlite3, sys, csv, collections, math

# -------------------------
# SQLite helpers
# -------------------------
def pick_table_with_cols(cur, like_name, cols):
    cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name LIKE ?", (like_name,))
    for (t,) in cur.fetchall():
        cur.execute(f"PRAGMA table_info({t})")
        have = {r[1].lower(): r[1] for r in cur.fetchall()}
        if all(c.lower() in have for c in cols):
            return t, have
    return None, None

def detect_nvtx_table(cur):
    # NVTX events table (name varies). Need start, end, text.
    for pat in ("NVTX%", "%NVTX%"):
        t, cols = pick_table_with_cols(cur, pat, ["start","end","text"])
        if t: return t, cols
    return None, None

def detect_kernel_table(cur):
    # Prefer concurrent kernel activity.
    for pat in ("CUPTI_ACTIVITY_KIND_%KERNEL%", "%KERNEL%"):
        t, cols = pick_table_with_cols(cur, pat, ["start","end"])
        if not t: 
            continue
        name_col = None
        for cand in ("demangledName","demangledShortName","name","shortName"):
            if cand.lower() in cols:
                name_col = cols[cand.lower()]
                break
        if name_col:
            # Optional IDs for filtering
            dev = cols.get("deviceid"); ctx = cols.get("contextid")
            strm = cols.get("streamid"); pid = cols.get("processid")
            return {"table": t, "name_col": name_col,
                    "dev_col": dev, "ctx_col": ctx, "strm_col": strm, "pid_col": pid}
    return None

def load_nvtx_ranges(cur, nvtx_tbl, substr):
    cur.execute(f"SELECT start, end FROM {nvtx_tbl} WHERE text LIKE ? ORDER BY start ASC",
                (f"%{substr}%",))
    out = []
    for s, e in cur.fetchall():
        s, e = int(s), int(e)
        if e > s: out.append((s, e))
    return out

def merge_intervals(intervals):
    if not intervals: return []
    intervals.sort()
    out = [list(intervals[0])]
    for s, e in intervals[1:]:
        if s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]

def intersect_interval_sets(A, B):
    i = j = 0
    out = []
    while i < len(A) and j < len(B):
        s = max(A[i][0], B[j][0])
        e = min(A[i][1], B[j][1])
        if e > s:
            out.append((s, e))
        if A[i][1] < B[j][1]:
            i += 1
        else:
            j += 1
    return out

def detect_string_tables(cur):
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    cands = []
    for (t,) in cur.fetchall():
        cur.execute(f"PRAGMA table_info({t})")
        cols = {r[1].lower(): r[1] for r in cur.fetchall()}
        id_col = next((cols[k] for k in ("id","sid","key") if k in cols), None)
        val_col = next((cols[k] for k in ("value","text","string","name") if k in cols), None)
        if id_col and val_col:
            cands.append((t, id_col, val_col))
    return cands

def build_string_map(cur):
    mapping = {}
    for t, idc, valc in detect_string_tables(cur):
        try:
            cur.execute(f"SELECT {idc}, {valc} FROM {t}")
            for _id, val in cur.fetchall():
                if isinstance(_id, int) and _id not in mapping:
                    mapping[_id] = val
        except Exception:
            pass
    return mapping

def need_id_lookup(cur, kern_tbl, name_col, n=8):
    try:
        cur.execute(f"SELECT {name_col} FROM {kern_tbl} LIMIT {n}")
        rows = cur.fetchall()
        return rows and all(isinstance(v, int) for (v,) in rows)
    except Exception:
        return False

# -------------------------
# Time-domain correlation
# -------------------------
def try_collect_correlation_pairs(cur):
    """
    Try to find tables that contain GPU<->CPU time anchors.
    We heuristically search tables whose names contain 'TIME' and columns that look like gpu/cpu timestamps.
    Returns list of (gpu_ts, cpu_ts) pairs in ns.
    """
    pairs = []
    cur.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cur.fetchall()]
    for t in tables:
        tl = t.lower()
        if not any(k in tl for k in ("time", "correl", "domain", "clock", "timestamp")):
            continue
        try:
            cur.execute(f"PRAGMA table_info({t})")
            cols = {r[1].lower(): r[1] for r in cur.fetchall()}
            # candidate column names
            gpu_keys = [k for k in cols if ("gpu" in k or "device" in k) and ("time" in k or "ts" in k or "start" in k)]
            cpu_keys = [k for k in cols if ("cpu" in k or "host" in k) and ("time" in k or "ts" in k or "start" in k)]
            if not gpu_keys or not cpu_keys:
                continue
            # pick up to a few pairs (cartesian in same row if both present)
            # try common pattern: columns in the same row map gpu->cpu
            limit = 1000
            cur.execute(f"SELECT * FROM {t} LIMIT {limit}")
            rows = cur.fetchall()
            if not rows:
                continue
            colnames = [d[0].lower() for d in cur.description]
            for row in rows:
                rd = {colnames[i]: row[i] for i in range(len(colnames))}
                # pick first numeric gpu/cpu in the row
                gv = None; cv = None
                for gk in gpu_keys:
                    v = rd.get(gk)
                    if isinstance(v, (int, float)):
                        gv = int(v)
                        break
                for ck in cpu_keys:
                    v = rd.get(ck)
                    if isinstance(v, (int, float)):
                        cv = int(v)
                        break
                if gv is not None and cv is not None:
                    pairs.append((gv, cv))
        except Exception:
            pass
    return pairs

def fit_affine_gpu_to_cpu(pairs):
    """
    Least squares fit for t_cpu ~ a * t_gpu + b.
    Returns (a, b). If degenerate, returns (1.0, 0).
    """
    if not pairs:
        return (1.0, 0)
    n = len(pairs)
    sumx = sum(p[0] for p in pairs)
    sumy = sum(p[1] for p in pairs)
    sumx2 = sum(p[0]*p[0] for p in pairs)
    sumxy = sum(p[0]*p[1] for p in pairs)
    denom = n*sumx2 - sumx*sumx
    if denom == 0:
        return (1.0, int(round((sumy/n) - (sumx/n))))
    a = (n*sumxy - sumx*sumy) / denom
    b = (sumy - a*sumx) / n
    return (float(a), int(b))

def median(xs):
    xs = sorted(xs)
    m = len(xs)
    if m == 0: return 0
    if m % 2: return xs[m//2]
    return (xs[m//2 - 1] + xs[m//2]) // 2

def infer_fallback_offset(cur, kern_tbl_name, nvtx_tbl_name):
    # a = 1.0; b = median(nvtx_start) - median(gpu_start)
    cur.execute(f"SELECT start FROM {nvtx_tbl_name} LIMIT 10000")
    nv = [int(r[0]) for r in cur.fetchall()]
    cur.execute(f"SELECT start FROM {kern_tbl_name} LIMIT 10000")
    gp = [int(r[0]) for r in cur.fetchall()]
    if not nv or not gp:
        return (1.0, 0)
    return (1.0, int(median(nv) - median(gp)))

# -------------------------
# Main
# -------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--nvtx-a", required=True)
    ap.add_argument("--nvtx-b", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--output-tokens", type=int, required=True)
    ap.add_argument("--contain", action="store_true")
    ap.add_argument("--min-ns", type=int, default=0)
    ap.add_argument("--print-corr", action="store_true")
    ap.add_argument("--pid", type=int, default=None)
    ap.add_argument("--device", type=int, default=None)
    ap.add_argument("--stream", type=int, default=None)
    ap.add_argument("--recorrelate", action="store_true",
                    help="Re-derive a GPU->CPU affine clock transform. OFF by default: nsys "
                         "already stores NVTX and CUDA events on one unified timeline, so the "
                         "identity (a=1,b=0) is correct. Enable only for traces from tools that "
                         "store host/device clocks in separate domains.")
    args = ap.parse_args()

    if args.output_tokens <= 0:
        sys.exit("--output-tokens must be a positive integer.")

    con = sqlite3.connect(args.db)
    cur = con.cursor()

    # Detect tables
    nvtx_tbl, _ = detect_nvtx_table(cur)
    kern = detect_kernel_table(cur)
    if not nvtx_tbl:
        sys.exit("NVTX table not found (need columns: start,end,text).")
    if not kern:
        sys.exit("CUDA kernel table not found (need start,end and name columns).")
    kern_tbl = kern["table"]; name_col = kern["name_col"]

    # Time correlation: nsys unifies host+device clocks at capture time -> identity is correct.
    # Re-deriving an affine only introduces a spurious offset that shifts ~28% of decode kernels
    # out of the NVTX window (see docs/debug/FIX_analyze.md). Opt in with --recorrelate for legacy.
    if args.recorrelate:
        pairs = try_collect_correlation_pairs(cur)
        if pairs:
            a, b = fit_affine_gpu_to_cpu(pairs)
            source = "correlation_table"
        else:
            a, b = infer_fallback_offset(cur, kern_tbl, nvtx_tbl)
            source = "fallback_median_offset"
    else:
        a, b = 1.0, 0
        source = "identity(unified-timeline)"
    if args.print_corr:
        # Note: argparse disallows '-', so access via getattr
        pass

    # Print inferred correlation if requested
    if getattr(args, "print_corr"):
        print(f"[time-corr] source={source}  a={a:.9f}  b={b} (ns)")

    # Load and normalize NVTX ranges
    import math as _m
    A = merge_intervals(load_nvtx_ranges(cur, nvtx_tbl, args.nvtx_a))
    B = merge_intervals(load_nvtx_ranges(cur, nvtx_tbl, args.nvtx_b))
    if not A: sys.exit(f"No NVTX ranges like '{args.nvtx_a}'.")
    if not B: sys.exit(f"No NVTX ranges like '{args.nvtx_b}'.")
    inter = merge_intervals(intersect_interval_sets(A, B))
    if not inter:
        sys.exit("No overlapping ranges (A ∩ B).")

    # Build string-id map if needed
    id_lookup = build_string_map(cur) if need_id_lookup(cur, kern_tbl, name_col) else None
    def resolve_name(v): 
        return id_lookup.get(v, f"kernel_id_{v}") if isinstance(v, int) and id_lookup else v

    # Aggregation: name -> [calls, total_ns, min_ns, max_ns]
    agg = collections.defaultdict(lambda: [0, 0, None, None])

    # Build WHERE filters
    where_extra = []
    params_extra = []
    for colkey, val in (("pid_col", args.pid), ("dev_col", args.device), ("strm_col", args.stream)):
        c = kern.get(colkey)
        if c and val is not None:
            where_extra.append(f"{c} = ?")
            params_extra.append(val)
    extra_clause = (" AND " + " AND ".join(where_extra)) if where_extra else ""

    num_fragments = len(inter)

    print(f"[progress] analyzing {args.db} -> {args.out}; fragments={num_fragments}", flush=True)
    progress_stride = max(1, num_fragments // 10)

    # Iterate each fragment; load kernels that overlap (in GPU domain), transform to CPU domain, then clip
    for frag_idx, (r_start_cpu, r_end_cpu) in enumerate(inter, 1):
        # Query: in GPU domain (original), overlapping raw events
        q = f"""
            SELECT rowid as evid, {name_col}, start, end
            FROM {kern_tbl}
            WHERE start < ? AND end > ? {extra_clause}
        """
        params = [ int(math.floor((r_end_cpu - b)/a)), int(math.ceil((r_start_cpu - b)/a)) ] + params_extra
        # Explanation:
        #   We invert t_cpu = a*t_gpu + b  =>  t_gpu = (t_cpu - b)/a
        #   To find candidate events quickly in GPU domain, transform the CPU fragment to GPU domain bounds.
        cur.execute(q, params)
        rows = cur.fetchall()

        # Per-event accumulation within this fragment
        per_event = {}  # evid -> {name, dur_full_gpu, clip_sum_cpu}
        for evid, kname, ks_gpu, ke_gpu in rows:
            ks_gpu, ke_gpu = int(ks_gpu), int(ke_gpu)
            if ke_gpu <= ks_gpu: 
                continue
            # Convert event endpoints to CPU domain
            ks_cpu = a * ks_gpu + b
            ke_cpu = a * ke_gpu + b
            if ke_cpu <= ks_cpu:
                continue
            # Clip in CPU domain against [r_start_cpu, r_end_cpu]
            s = max(int(ks_cpu), r_start_cpu)
            e = min(int(ke_cpu), r_end_cpu)
            clip = e - s
            if clip <= 0:
                continue
            # Cap later by original event duration transformed to CPU domain
            dur_full_cpu = int(round((ke_cpu - ks_cpu)))
            name = resolve_name(kname)
            rec = per_event.get(evid)
            if rec is None:
                per_event[evid] = {"name": name, "dur_cpu": dur_full_cpu, "clip_cpu": clip}
            else:
                rec["clip_cpu"] += clip

        # Roll-up with cap
        for rec in per_event.values():
            clip_capped = min(rec["clip_cpu"], rec["dur_cpu"])
            if clip_capped <= 0 or clip_capped < args.min_ns:
                continue
            name = rec["name"]
            calls, total_ns, mn, mx = agg[name]
            calls += 1
            total_ns += clip_capped
            mn = clip_capped if mn is None else min(mn, clip_capped)
            mx = clip_capped if mx is None else max(mx, clip_capped)
            agg[name] = [calls, total_ns, mn, mx]

        if frag_idx % progress_stride == 0 or frag_idx == num_fragments:
            print(f"[progress] processed {frag_idx}/{num_fragments} fragments", flush=True)

    # Output CSV (semicolon-delimited)
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow([
            "Kernel", "Calls", "Total Time (ns)",
            "Avg Time (ns)", "Min (ns)", "Max (ns)",
            "Overlapped Fragments", "Per-Fragment Avg (ns)", "per_decoding"
        ])
        for name, (calls, total_ns, mn, mx) in sorted(agg.items(), key=lambda kv: kv[1][1], reverse=True):
            avg_ns = int(total_ns / calls) if calls else 0
            per_frag = int(total_ns / num_fragments) if num_fragments > 0 else 0
            per_decoding = per_frag / 1_000_000 / args.output_tokens if num_fragments > 0 else 0.0
            w.writerow([name, calls, total_ns, avg_ns, mn or 0, mx or 0, num_fragments, per_frag, per_decoding])

    print(f"Wrote {args.out} with {len(agg)} kernels; fragments={num_fragments}; delimiter=';'. "
          f"time-corr source={source}; a={a:.9f}, b={b} ns")

if __name__ == "__main__":
    main()

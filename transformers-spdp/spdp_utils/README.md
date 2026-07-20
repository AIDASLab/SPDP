# `spdp_utils` — checkpoint conversion and model runners

Utilities that turn a **pruned** LLaMA checkpoint into the SPDP **Tiled-CBC** format and run it
through the sparse execution path in `transformers-spdp`.

All commands below assume `$SPDP_HOME` is set (`source Init_spdp.sh`) and the venv is active.

---

## 1. Convert a checkpoint into a sparse format

`run_edit_model.py` supports both **SPDP** (Tiled-CBC) and **SpInfer** (bitmap) compression via
`--format {spdp,spinfer}` (default: `spdp`).

### 1.1 SPDP

From an already-pruned Wanda checkpoint:

```bash
cd $SPDP_HOME/transformers-spdp
python -m spdp_utils.scripts.run_edit_model --format spdp --cached \
  --repo        $SPDP_HOME/wanda/out/llama2_7b/unstructured/wanda0.45 \
  --target_repo meta-llama/llama-2-7b-hf-wanda0.45 \
  --cache_dir   $SPDP_HOME/wanda/out/llama2_7b/unstructured/wanda0.45 \
  --out_dir     $SPDP_HOME/transformers-spdp/spdp_utils/
```

Straight from the Hub (add `--dummy` for a fast shape-only smoke test):

```bash
python -m spdp_utils.scripts.run_edit_model --format spdp \
  --repo      meta-llama/llama-2-7b-hf \
  --cache_dir ./spdp_utils/llama2_cache \
  --out_dir   ./spdp_utils/llama2_out
```

### 1.2 SpInfer (baseline)

```bash
python -m spdp_utils.scripts.run_edit_model --format spinfer --cached \
  --repo        $SPDP_HOME/wanda/out/llama2_7b/unstructured/wanda0.45 \
  --target_repo meta-llama/llama-2-7b-hf-wanda0.45-spinfer \
  --cache_dir   $SPDP_HOME/wanda/out/llama2_7b/unstructured/wanda0.45 \
  --out_dir     $SPDP_HOME/transformers-spdp/spdp_utils/
```

For either format the script rewrites the exported `config.json` so the HuggingFace auto classes
(`AutoModel`, `AutoModelForCausalLM`, …) resolve to the sparse implementations — `LlamaSparse*` for
SPDP, `LlamaSpinfer*` for SpInfer — and records the metadata (`spdp_format`, `spdp_model_class`)
needed at inference time.

---

## 2. Validate the conversion

```bash
python spdp_utils/etc/check_proj_conversion.py            # compressed projector tensors
python spdp_utils/etc/check_sparse_load.py \
  --model-dir $SPDP_HOME/transformers-spdp/spdp_utils/meta-llama/llama-2-7b-hf-wanda0.45
```

`check_sparse_load.py` loads the converted checkpoint through `AutoModelForCausalLM`, runs a short
generation, and prints the resolved model class — confirm it reports `LlamaSparseForCausalLM`
(SPDP) or `LlamaSpinferForCausalLM` (SpInfer). If it falls back to `LlamaForCausalLM`, the sparse
metadata is missing: re-run the converter.

---

## 3. End-to-end latency (TTFT / TPOT)

**SPDP — v5 decode kernel (default).** v5 reuses the v3-edited checkpoint and only swaps the decode
kernel; the v5 column metadata is derived lazily on the first forward. Runs at batch = 1
(v5 supports `N == 1`).

```bash
python spdp_utils/scripts/run_spdp_model_v5.py \
  --model-id $SPDP_HOME/transformers-spdp/spdp_utils/meta-llama/llama-2-7b-hf-wanda0.45 \
  --device cuda --dtype float16 --attn flash_attention_2 \
  --input-tokens 32 --max-new-tokens 256 --warmup 5 --repeat 15 \
  --dynamic-pruning True --dp-ratio 0.5 --sp-ratio 0.1 \
  --histogram-path $SPDP_HOME/TEAL/models/llama2_7b/unstructured/wanda0.45/histogram/ \
  --compression-format spdp \
  --save-per-iter 1 --outdir $SPDP_HOME/transformers-spdp/spdp_utils/results
```

`run_spdp_model_v3.py` is the same run forced onto the Tensor-Core SpMM path, and
`run_spdp_model.py` is the shared base runner.

**SpInfer baseline:**

```bash
python spdp_utils/scripts/run_sparse_model.py \
  --model-id $SPDP_HOME/transformers-spdp/spdp_utils/meta-llama/llama-2-7b-hf-wanda0.45-spinfer \
  --device cuda --dtype float16 --attn sdpa \
  --input-tokens 32 --max-new-tokens 256 --warmup 5 --repeat 15 \
  --sp-ratio 0.45 --compression-format spinfer \
  --save-per-iter 1 --outdir $SPDP_HOME/transformers-spdp/spdp_utils/results
```

**Dense baseline:**

```bash
python spdp_utils/scripts/run_dense_model.py \
  --model-id meta-llama/llama-2-7b-hf \
  --device cuda --dtype float16 --attn sdpa \
  --input-tokens 32 --max-new-tokens 256 --warmup 5 --repeat 15 \
  --save-per-iter 1 --outdir $SPDP_HOME/transformers-spdp/spdp_utils/results
```

Each runner writes a `ttft_tpot_*.json` summary into `--outdir`.

---

## 4. Profiling with Nsight Systems

Wrap any runner with `nsys profile`:

```bash
nsys profile -f true --cuda-event-trace=false -o $SPDP_HOME/e2ellm_spdp \
  python spdp_utils/scripts/run_spdp_model_v5.py --model-id <converted-model> ...
```

Then extract per-decode GPU time:

```bash
python spdp_utils/etc/nsys_extract_tpot.py   # or etc/analyze_nsys_repeat.py for repeat-aware stats
```

---

## Notes

- The sparse linear layers expect the `ColInfo` buffer alongside the compressed weights; the
  converter populates it. The v5 path additionally derives `ColOffsetPacked` / `ColIDPacked` via
  `spmm_package.ops.build_colmeta_v4`.
- Split-K is chosen from a tuned lookup table keyed by `(M, K)`, with a crash-safe fallback for v5.

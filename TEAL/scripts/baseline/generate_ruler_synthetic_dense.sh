#!/usr/bin/env bash
# Pre-generate TEAL-owned RULER synthetic samples (Qwen layout only).

if [[ -z "${SPDP_HOME}" ]]; then
  echo "SPDP_HOME is not set. Please export it before running."
  exit 1
fi

RULER_ROOT="${SPDP_HOME}/TEAL/benchmark/ruler_data"
JSON_ROOT="${RULER_ROOT}/synthetic/json"
OUT_ROOT="${RULER_ROOT}/data/qwen"
QWEN_TOK="Qwen/Qwen3-32B"
NUM_SAMPLES=500

SEQ_LENGTHS=(4096 8192 16384 32768 65536 131072)
TASKS=(
  "niah_single_1"
  "niah_single_2"
  "niah_single_3"
  "niah_multikey_1"
  "niah_multikey_2"
  "niah_multikey_3"
  "niah_multivalue"
  "niah_multiquery"
  "vt"
  "cwe"
  "fwe"
  "qa_1"
  "qa_2"
)

if [[ ! -f "${RULER_ROOT}/prepare.py" ]]; then
  echo "Missing ${RULER_ROOT}/prepare.py"
  exit 1
fi

mkdir -p "${OUT_ROOT}"

python - <<'PY'
import nltk
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
PY

if [[ ! -f "${JSON_ROOT}/PaulGrahamEssays.json" ]]; then
  echo "[INFO] Downloading Paul Graham essays..."
  pushd "${JSON_ROOT}" >/dev/null
  python download_paulgraham_essay.py
  popd >/dev/null
fi

if [[ ! -f "${JSON_ROOT}/squad.json" || ! -f "${JSON_ROOT}/hotpotqa.json" ]]; then
  echo "[INFO] Downloading QA datasets (SQuAD/HotpotQA)..."
  pushd "${JSON_ROOT}" >/dev/null
  bash download_qa_dataset.sh
  popd >/dev/null
fi

for MAX_SEQ_LENGTH in "${SEQ_LENGTHS[@]}"; do
  mkdir -p "${OUT_ROOT}/${MAX_SEQ_LENGTH}"
  for TASK in "${TASKS[@]}"; do
    OUT_FILE="${OUT_ROOT}/${MAX_SEQ_LENGTH}/${TASK}/validation.jsonl"
    if [[ -s "${OUT_FILE}" ]]; then
      echo "[SKIP] ${OUT_FILE}"
      continue
    fi
    python "${RULER_ROOT}/prepare.py" \
      --save_dir "${OUT_ROOT}/${MAX_SEQ_LENGTH}" \
      --benchmark synthetic \
      --task "${TASK}" \
      --tokenizer_path "${QWEN_TOK}" \
      --tokenizer_type hf \
      --max_seq_length "${MAX_SEQ_LENGTH}" \
      --model_template_type base \
      --num_samples "${NUM_SAMPLES}"
  done
done

echo "[DONE] Generated synthetic data at ${OUT_ROOT}"

#!/usr/bin/env bash
# ################################################################################
#                                   !!!WARNING!!!
# ################################################################################
# The "code_eval" metric executes untrusted model-generated code in Python.
# Although it is highly unlikely that model-generated code will do something
# overtly malicious in response to this test suite, model-generated code may act
# destructively due to a lack of model capability or alignment.
# Users are strongly encouraged to sandbox this evaluation suite so that it
# does not perform destructive actions on their host or network. For more
# information on how OpenAI sandboxes its code, see the paper "Evaluating Large
# Language Models Trained on Code" (https://arxiv.org/abs/2107.03374).

# Once you have read this disclaimer and taken appropriate precautions,
# set the environment variable HF_ALLOW_CODE_EVAL="1". Within Python you can to this
# with:

# >>> import os
# >>> os.environ["HF_ALLOW_CODE_EVAL"] = "1"

# ################################################################################
MODEL="Qwen/Qwen3-32B"  # Allowed: meta-llama/Llama-2-7b-hf or Qwen/Qwen3-32B
LM_TASKS="humaneval"
LM_BATCH=32
LM_DTYPE="float16"
LM_DEVICE="auto"
NUM_FEWSHOT=0
RUN_NAME="baseline_${LM_TASKS//,/}"
OUTPUT_DIR="${SPDP_HOME}/results"
LOG_FILE="${OUTPUT_DIR}/lmeval_${RUN_NAME}.log"
export HF_ALLOW_CODE_EVAL="1"

mkdir -p "${OUTPUT_DIR}"

CMD=(
  python "${SPDP_HOME}/TEAL/benchmark/run_lmeval.py"
  --model "${MODEL}"
  --lm-tasks "${LM_TASKS}"
  --lm-batch "${LM_BATCH}"
  --lm-dtype "${LM_DTYPE}"
  --lm-device "${LM_DEVICE}"
  --num-fewshot "${NUM_FEWSHOT}"
  --output-dir "${OUTPUT_DIR}"
  --log-file "${LOG_FILE}"
  --run-name "${RUN_NAME}"
)

echo ">>> Running baseline lm-eval: model=${MODEL}, tasks=${LM_TASKS}, num_fewshot=${NUM_FEWSHOT}"
"${CMD[@]}"

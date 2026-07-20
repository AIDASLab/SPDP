from transformers import AutoModelForCausalLM, AutoConfig, AutoTokenizer
import torch

# ---------------------------
# Load config / model / tokenizer
# ---------------------------
DTYPE=torch.float16
model_path = "../llama2_cache"

config = AutoConfig.from_pretrained(model_path)
print(config)

tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
# LLaMA 계열은 pad_token이 없는 경우가 있으므로 eos를 pad로 지정
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# Device selection
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 모델 로드 (기본 config 유지)
# NOTE: If the model is large and GPU is available, use device_map="auto" instead of .to(device).
# Here we keep a simple, explicit move for clarity.
model = AutoModelForCausalLM.from_pretrained(model_path, dtype=DTYPE)
model.to(device)
model.eval()

# ---------------------------
# Inspect first transformer layer and key config fields (as in your code)
# ---------------------------
first_layer = model.model.layers[0]
print(first_layer)
print("Hidden size:", config.hidden_size)
print("Num attention heads:", config.num_attention_heads)
print("Intermediate size:", config.intermediate_size)

# ---------------------------
# Text generation example
# ---------------------------
# Prompt 예시 (영어/한국어 모두 가능)
prompt = "You are a helpful assistant. Answer concisely.\nUser: Explain what attention is in transformers.\nAssistant:"

# Tokenize
inputs = tokenizer(prompt, return_tensors="pt")
inputs = {k: v.to(device) for k, v in inputs.items()}

# Generation params (keep defaults conservative)
# - max_new_tokens: number of tokens to generate
# - temperature/top_p: sampling controls; set temperature=0.0 for greedy
gen_kwargs = {
    "max_new_tokens": 128,
    "do_sample": True,      # set False for greedy decoding
    "temperature": 0.7,
    "top_p": 0.9,
    "use_cache": True,
    "pad_token_id": tokenizer.pad_token_id,
    "eos_token_id": tokenizer.eos_token_id,
}

# Generate
with torch.inference_mode():
    output_ids = model.generate(**inputs, **gen_kwargs)

# Decode
generated_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
print("\n=== Generated ===\n")
print(generated_text)

# ---------------------------
# Another short Korean prompt (optional)
# ---------------------------
prompt_kr = "사용자: 트랜스포머의 어텐션이 하는 역할을 한 줄로 설명해줘.\n어시스턴트:"
inputs_kr = tokenizer(prompt_kr, return_tensors="pt")
inputs_kr = {k: v.to(device) for k, v in inputs_kr.items()}

with torch.inference_mode():
    out_kr = model.generate(**inputs_kr, max_new_tokens=64, do_sample=False, use_cache=True,
                            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)

print("\n=== Generated (KR, greedy) ===\n")
print(tokenizer.decode(out_kr[0], skip_special_tokens=True))

# -*- coding: utf-8 -*-
import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# =========================
# Config
# =========================
# Set your local cache or HF hub model path
# e.g., MODEL_PATH = "../llama2_cache"  # if you have a local snapshot
MODEL_PATH = "../llama2_cache"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WEIGHT_DTYPE = torch.float16  # typical for Llama-2 weights; change to torch.float16 if desired
MAX_NEW_TOKENS = 3             # decode steps
MAX_LAYERS = None              # None => all layers; or set e.g. 4 to limit hooks to first N layers
USE_AUTOCast = False           # If True, wrap forward with autocast on GPU

# =========================
# Utilities
# =========================
def get_layers(model):
    # LlamaForCausalLM -> model.model.layers (LlamaDecoderLayer list)
    return model.model.layers

def register_activation_hooks(model, activations, phase, layer_limit=None):
    """
    Register forward hooks for q/k/v and FFN (gate/up/down) projections.
    Each hook records the output dtype (this is the activation precision) and shape.
    """
    handles = []
    layers = get_layers(model)
    n_layers = len(layers) if layer_limit is None else min(layer_limit, len(layers))

    # step counter will be set by outer scope for decode phase
    def make_hook(name):
        def hook(module, inp, out):
            # out: Tensor (B, S, H') for projections
            key = name
            info = {
                "dtype": str(out.dtype),
                "shape": tuple(out.shape),
                "device": str(out.device),
                "is_floating_point": out.is_floating_point()
            }
            # If this phase already has entries for this key, append; else create.
            if phase not in activations:
                activations[phase] = []
            activations[phase].append({key: info})
        return hook

    for i in range(n_layers):
        layer = layers[i]
        # Attention projections
        handles.append(layer.self_attn.q_proj.register_forward_hook(
            make_hook(f"layer{i}.self_attn.q_proj")))
        handles.append(layer.self_attn.k_proj.register_forward_hook(
            make_hook(f"layer{i}.self_attn.k_proj")))
        handles.append(layer.self_attn.v_proj.register_forward_hook(
            make_hook(f"layer{i}.self_attn.v_proj")))
        # FFN projections (gate/up/down)
        handles.append(layer.mlp.gate_proj.register_forward_hook(
            make_hook(f"layer{i}.mlp.gate_proj")))
        handles.append(layer.mlp.up_proj.register_forward_hook(
            make_hook(f"layer{i}.mlp.up_proj")))
        handles.append(layer.mlp.down_proj.register_forward_hook(
            make_hook(f"layer{i}.mlp.down_proj")))

    return handles

def print_summary(activations, title):
    print("=" * 80)
    print(title)
    print("=" * 80)
    for rec in activations:
        # rec is a dict like {"layerX.module": {dtype, shape, ...}}
        for name, info in rec.items():
            print(f"{name:35s}  dtype={info['dtype']:>12s}  shape={str(info['shape']):>18s}  device={info['device']}")

# =========================
# Load model/tokenizer
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, use_fast=False)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH,
    # dtype=WEIGHT_DTYPE,   # weights dtype (precision of parameters)
    device_map="auto"           # dispatch to available GPUs/CPU
)

# Report parameter dtype (weights precision)
# Note: In sharded/device_map mode, params may live on multiple devices but dtype is consistent.
any_param = next(model.parameters())
print(f"[Model Weights] dtype={any_param.dtype}, device={any_param.device}")

# Optional: control matmul float32 precision (not directly related to bf16/fp16)
try:
    torch.set_float32_matmul_precision("high")  # or "medium"/"highest" as needed
except Exception:
    pass

# Input text
text = "Hello, this is a test about activation precision."
inputs = tokenizer(text, return_tensors="pt")
# Move inputs to model's first device (safe for device_map='auto' models)
first_device = next(model.parameters()).device
inputs = {k: v.to(first_device) for k, v in inputs.items()}

# Storage
ACTS = {}

# =========================
# PREFILL PATH (full prompt forward)
# =========================
handles = register_activation_hooks(model, ACTS, phase="prefill", layer_limit=MAX_LAYERS)
with torch.no_grad():
    if USE_AUTOCast and DEVICE == "cuda":
        # autocast influences internal compute+outputs; the hook still records actual output dtype
        with torch.autocast(device_type="cuda", dtype=WEIGHT_DTYPE):
            _ = model(**inputs, use_cache=True)
    else:
        _ = model(**inputs, use_cache=True)
# Print prefill activations
print_summary(ACTS.get("prefill", []), title="[Prefill] Activation Precision (per projection)")

# Cleanup hooks
for h in handles:
    h.remove()

# =========================
# DECODE PATH (step-by-step)
# =========================
# We will generate MAX_NEW_TOKENS tokens; hooks will fire at each step.
# Use a tiny generation to keep output compact.
decode_acts_per_step = []
with torch.no_grad():
    # Re-register hooks for decode
    handles = register_activation_hooks(model, ACTS, phase="decode", layer_limit=MAX_LAYERS)

    gen_ids = inputs["input_ids"]
    attn_mask = inputs.get("attention_mask", None)
    past_key_values = None

    for step in range(MAX_NEW_TOKENS):
        step_inputs = {
            "input_ids": gen_ids if past_key_values is None else gen_ids[:, -1:],  # last token only after first step
            "use_cache": True,
            "past_key_values": past_key_values,
            "attention_mask": attn_mask
        }
        if USE_AUTOCast and DEVICE == "cuda":
            with torch.autocast(device_type="cuda", dtype=WEIGHT_DTYPE):
                out = model(**step_inputs)
        else:
            out = model(**step_inputs)

        logits = out.logits  # (B, S, V)
        past_key_values = out.past_key_values

        # Greedy next token (for demonstration)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        gen_ids = torch.cat([gen_ids, next_token], dim=-1)
        if attn_mask is not None:
            attn_mask = torch.cat([attn_mask, torch.ones_like(next_token)], dim=-1)

        # Collect the just-recorded hooks for this step and then flush local view
        step_records = ACTS.get("decode", [])[len(decode_acts_per_step)*0:]  # reference entire list
        # To make per-step print stable, snapshot full list then reset container for next step
        decode_acts_per_step.append(step_records.copy())
        ACTS["decode"].clear()

    # Print decode activations per step
    for s, recs in enumerate(decode_acts_per_step):
        print_summary(recs, title=f"[Decode step {s}] Activation Precision (per projection)")

    # Cleanup hooks
    for h in handles:
        h.remove()

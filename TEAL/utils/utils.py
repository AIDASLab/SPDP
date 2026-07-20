import transformers
import torch
import torch.nn as nn
from transformers import AutoConfig
from collections import defaultdict

import os
from typing import Any, Dict, Optional

from utils.yarn import apply_config_overrides

class SparsifyFn(nn.Module):
    def __init__(self, distr, init_sparsity=None,init_threshold=None, apply_prefill=True):
        super(SparsifyFn, self).__init__()

        assert init_sparsity is None or init_threshold is None, "init_sparsity and init_threshold cannot both be specified"

        if init_sparsity is not None:
            thresh = distr.icdf(0.5 + init_sparsity/2)
        elif init_threshold is not None:
            thresh = init_threshold
        else:
            init_sparsity = 0
            thresh = 0
        
        self.register_buffer("a", torch.tensor([thresh]).to(torch.float16))

        self.distr = distr
        self.apply_prefill = apply_prefill

    def set_threshold(self, sparsity):
        self.threshold = self.distr.icdf(0.5 + sparsity/2).item() if sparsity != 0.0 else 0.0
        self.sparsity_level = sparsity
        return self.threshold

    def forward(self, x):

        # NOTE: we can + should change this to sparsify 99% of tokens instead of 50%
        # I just finished the evals for the paper at 50% before I noticed the prefill sparsification phenomenon (Section 5.4.3)
        if x.size(1) > 1 and self.apply_prefill:
            half_seq_len = x.size(1) // 2
            # half_seq_len = int(0.99 * x.size(1))
            last_context = x[:, -half_seq_len:, :]
            modified_context = self.apply(last_context)
            
            x = torch.cat((x[:, :-half_seq_len, :], modified_context), dim=1)
            return x
        
        if x.size(1) > 1 and not self.apply_prefill:
            return x

        assert x.size(1) == 1, "supposedly x is decode only"
        return self.apply(x)

    def apply(self, x):
        return x.abs().gt(self.threshold) * x
    
    def get_threshold(self):
        return self.threshold


def interp(x, xp, fp):
    """Custom interpolation function for PyTorch tensors."""
    i = torch.searchsorted(xp, x)
    i = torch.clamp(i, 1, len(xp) - 1)
    
    xp_left = xp[i - 1]
    xp_right = xp[i]
    fp_left = fp[i - 1]
    fp_right = fp[i]
    
    t = (x - xp_left) / (xp_right - xp_left)
    return fp_left + t * (fp_right - fp_left)


class Distribution:
    def __init__(self, file_path, hidden_type):
        self.file_path = file_path
        self.hidden_type = hidden_type # h1 or h2
        histogram = torch.load(f"{self.file_path}/histograms.pt")

        self.bin_centers, self.counts = histogram[f"{self.hidden_type}_centers"], histogram[self.hidden_type]
        # print(f"[DEBUG]Load histogram from {self.file_path}/histograms.pt. bin_centers: {self.bin_centers}, counts: {self.counts}")

        self.total_count = self.counts.sum()
        self.cumulative_counts = torch.cumsum(self.counts, dim=0)

    # kernel smoothing
    def pdf(self, x, bandwidth=None):
        if bandwidth is None:
            bandwidth =  1.06 * torch.std(self.bin_centers[1:-1]) * (self.total_count-2)**(-1/5)
        
        bin_centers = self.bin_centers.unsqueeze(1)
        
        if isinstance(x, float) or isinstance(x, int):
            x = torch.tensor([x])
        else:
            x = x.unsqueeze(0)
        
        kernel = torch.exp(-0.5 * ((x - bin_centers) / bandwidth)**2) / (bandwidth * torch.sqrt(torch.tensor(2 * torch.pi)))
        pdf = torch.sum(kernel * self.counts.unsqueeze(1), dim=0) / self.total_count
        
        return pdf
    
    def cdf(self, x):
        return interp(x, self.bin_centers, self.cumulative_counts / self.total_count)
    
    # NOTE: Assumes distribution is zero mean unimodal
    def icdf(self, q):
        # if q < 0.01 or q > 0.99:
        #     print(f"WARNING: All outliers clip to the most extreme bin")
        target_count = q * self.total_count
        idx = torch.searchsorted(self.cumulative_counts, target_count)
        
        if idx == 0:
            # print(f"[DEBUG]Returned first case, q={q}, self.total_count={self.total_count}")
            return self.bin_centers[0]
        elif idx == len(self.bin_centers):
            # print(f"[DEBUG]Returned second case, q={q}, self.total_count={self.total_count}")
            return self.bin_centers[-1]
        else:
            lower_count = self.cumulative_counts[idx - 1]
            upper_count = self.cumulative_counts[idx]
            lower_value = self.bin_centers[idx - 1]
            upper_value = self.bin_centers[idx]
            
            fraction = (target_count - lower_count) / (upper_count - lower_count)
            # print(f"[DEBUG]q={q}, fraction={fraction}, lower_value={lower_value}, upper_value={upper_value}")
            return lower_value + fraction * (upper_value - lower_value)

class ActivationModule:
    def __init__(self, file_path):
        self.file_path = file_path
        self.activations = defaultdict(list)
        self.histograms = None
        
        # store is to store stuff like position_ids in attn (for convinience, is bad code)
        self.store = {}

    def grab_activations(self, x, key):
        if x.size(1) > 1:  # Check if seq_len > 1
            self.activations[key].append(x.detach().squeeze(0).cpu().float())
    def save_activations(self):
        self.activations = self.combine_activations()
        torch.save(self.activations, f"{self.file_path}/activations.pt")

    def load_activations(self):
        self.activations = torch.load(f"{self.file_path}/activations.pt")

    # NOTE: This doesn't store outlier activation values
    def find_histogram(self, num_bins=10000, outlier_threshold=0.01):
        if self.histograms is None:
            # for fine-grained analysis, do not combine activations
            self.activations = self.combine_activations()
            self.histograms = {}
        else:
            return self.histograms
        
        torch.cuda.empty_cache()
        for key, acts in self.activations.items():

            acts = acts.flatten().detach().to('cuda')
            acts = torch.sort(acts)[0]

            lower_bound = acts[int(outlier_threshold * len(acts))]
            upper_bound = acts[-int(outlier_threshold * len(acts))]

            acts = acts.cpu()

            main_bins = torch.linspace(lower_bound, upper_bound, num_bins - 1)
            bins = torch.cat([torch.tensor([acts[0]]), main_bins, torch.tensor([acts[-1]])])

            counts, _ = torch.histogram(acts, bins=bins)

            bin_centers = (bins[:-1] + bins[1:]) / 2

            self.histograms[key] = counts.float().cpu()
            self.histograms[f"{key}_centers"] = bin_centers.float().cpu()
        return self.histograms
    
    def save_histogram(self):
        os.makedirs(self.file_path, exist_ok=True)
        torch.save(self.histograms, f"{self.file_path}/histograms.pt")

    def combine_activations(self):
        combined_activations = {}
        for key, acts in self.activations.items():
            combined_activations[key] = torch.cat(acts, dim=0)
        return combined_activations

def get_model_class_name(model_name, config=None):
    try:
        if config is None:
            config = AutoConfig.from_pretrained(model_name)
        # Get the model class name from the config
        model_class_name = config.architectures[0] if config.architectures else None
        return model_class_name or getattr(config, "model_type", None)
    except Exception as e:
        print(f"Error fetching model class name: {e}")
        return None


def get_sparse_model(
    model_name,
    device,
    histogram_path,
    eval_sparsity,
    torch_dtype=torch.float16,
    quantized=False,
    config_overrides: Optional[Dict[str, Any]] = None,
    **kwargs,
):
    from teal.model import (
        LlamaSparseConfig,
        LlamaSparseForCausalLM,
        MistralSparseConfig,
        MistralSparseForCausalLM,
        Qwen3SparseConfig,
        Qwen3SparseForCausalLM,
    )
    from utils.pruning_mask import apply_pruning_mask, resolve_pruned_model_source

    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register("llama_sparse", LlamaSparseConfig)
    AutoModelForCausalLM.register(LlamaSparseConfig, LlamaSparseForCausalLM)
    AutoConfig.register("mistral_sparse", MistralSparseConfig)
    AutoModelForCausalLM.register(MistralSparseConfig, MistralSparseForCausalLM)
    AutoConfig.register("qwen3_sparse", Qwen3SparseConfig)
    AutoModelForCausalLM.register(Qwen3SparseConfig, Qwen3SparseForCausalLM)

    load_source, mask_payload = resolve_pruned_model_source(model_name)

    config = AutoConfig.from_pretrained(load_source, trust_remote_code=True)
    apply_config_overrides(config, config_overrides)
    class_name = get_model_class_name(load_source, config=config)
    model_type = getattr(config, "model_type", "")

    resolved_name = (class_name or model_type or config.__class__.__name__).lower()
    if "llama" in resolved_name:
        SparseModel = LlamaSparseForCausalLM
    elif "mistral" in resolved_name:
        SparseModel = MistralSparseForCausalLM
    elif "qwen3" in resolved_name:
        SparseModel = Qwen3SparseForCausalLM
    else:
        raise AssertionError(f"Model {model_name} not supported for TEAL sparsity (detected: {class_name or model_type}).")

    # Keep YaRN/runtime overrides from base config while preserving sparse-config defaults
    # (e.g., Qwen3SparseConfig.pretraining_tp=1).
    sparse_config = SparseModel.config_class.from_dict(config.to_dict())
    if not hasattr(sparse_config, "pretraining_tp"):
        sparse_config.pretraining_tp = 1

    if device == 'auto':
        # multi gpu
        model = SparseModel.from_pretrained(load_source, config=sparse_config, torch_dtype=torch_dtype, device_map="auto", attn_implementation="flash_attention_2", histogram_path=histogram_path, eval_sparsity=eval_sparsity, **kwargs)
    elif device == 'tp':
        # tp
        model = SparseModel.from_pretrained(load_source, config=sparse_config, torch_dtype=torch_dtype, tp_plan="auto", attn_implementation="flash_attention_2", histogram_path=histogram_path, eval_sparsity=eval_sparsity, **kwargs)
    else:
        model = SparseModel.from_pretrained(load_source, config=sparse_config, torch_dtype=torch_dtype, device_map=device, attn_implementation="flash_attention_2", histogram_path=histogram_path, eval_sparsity=eval_sparsity, **kwargs)

    if mask_payload is not None:
        apply_pruning_mask(model, mask_payload, strict=True)

    # Track a sensible input device for later token movement.
    model.input_device = resolve_input_device(model)
    return model

def get_tokenizer(tokenizer_name):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        tokenizer_name, use_fast=True, trust_remote_code=True
    )

    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is not None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        else:
            tokenizer.pad_token_id = 0

    return tokenizer


def get_module_device(module):
    return next(module.parameters()).device


def resolve_input_device(model, fallback: Optional[torch.device] = None) -> torch.device:
    """Return a concrete device for feeding inputs when model is sharded."""
    if hasattr(model, "hf_device_map"):
        for key in ("model.embed_tokens", "embed_tokens", "wte"):
            if key in model.hf_device_map:
                dev = model.hf_device_map[key]
                return torch.device(dev) if isinstance(dev, str) else dev
    if fallback is None:
        fallback = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return fallback




def get_layer_greedy_sparsities(layer_sparsities, results_dir):
    import pandas as pd
    num_layers = len(layer_sparsities)
    projs = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']
    sparsities = {proj: [0.0] * num_layers for proj in projs}
    
    for layer, target_sparsity in enumerate(layer_sparsities):
        file_path = os.path.join(results_dir, f'layer-{layer}', 'results.csv')
        df = pd.read_csv(file_path)
        
        # Find the row with the closest effective sparsity
        closest_row = df.iloc[(df['Effective Sparsity'] - target_sparsity).abs().argsort()[:1]]
        
        for proj in projs:
            sparsities[proj][layer] = closest_row[proj].values[0]
    
    return sparsities

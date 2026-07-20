import sys
import os
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
# sys.path.append(parent_dir)
# sys.path.append(os.path.join(parent_dir, 'utils'))



import torch
import torch.nn.functional as F
from torch import nn

# from .modeling_llama import (
#     LlamaDecoderLayer,
#     LlamaConfig,
#     LlamaForCausalLM,
# )
# from .modeling_mistral import (
#     MistralDecoderLayer,
#     MistralConfig,
#     MistralForCausalLM
# )
# from transformers.models.llama.configuration_llama import LlamaConfig

from .teal_mlp import _monkeypatch_mlp
from .teal_self_attn import _monkeypatch_self_attn

# from transformers.configuration_utils import PretrainedConfig

from .teal_utils import ActivationModule

import types

def _monkeypatch_layer(model, layer, path, grabbing_mode=False, layer_idx : int = None):
    layer.path = path
    layer.grabbing_mode = grabbing_mode
    layer.mlp = _monkeypatch_mlp(model, layer.mlp, f"{path}/mlp", grabbing_mode=grabbing_mode, layer_idx=layer_idx)
    layer.self_attn = _monkeypatch_self_attn(model, layer.self_attn, f"{path}/self_attn", grabbing_mode=grabbing_mode)
    return layer

class SparseModelMixin:
    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *model_args ,**kwargs):
        # Extract custom arguments
        eval_sparsity = kwargs.pop('eval_sparsity', None)   # SPDP-kernel doesn't support
        histogram_path = kwargs.pop('histogram_path', None)
        
        grab_acts = kwargs.pop('grab_acts', False) # SPDP-kernel doesn't support

        # greedy_sparsity_path = kwargs.pop('greedy_sparsity_path', None)
        # greedy_sparsity_level = kwargs.pop('greedy_sparsity_level', None)

        uniform_sparsity = kwargs.pop('uniform_sparsity', None)
        mlp_sparsity = kwargs.pop('mlp_sparsity', None)
        self_attn_sparsity = kwargs.pop('self_attn_sparsity', None)
        apply_prefill = kwargs.pop('apply_prefill', False)

        # Load the config
        config = kwargs.get('config', None)
        if config is None:
            config = cls.config_class.from_pretrained(pretrained_model_name_or_path, **kwargs)
        else:
            kwargs.pop('config', None)

        # Create the model
        model = super().from_pretrained(pretrained_model_name_or_path, *model_args, config=config, **kwargs)

        # Apply sparse layers if histogram_path is provided
        assert histogram_path is not None, "histogram_path must be provided"
        os.makedirs(histogram_path, exist_ok=True)

        #(Additional patch)
        model.set_eval_sparsity(eval_sparsity)

        model.set_grabbing_mode(grab_acts)
        model.build_sparse_layers(histogram_path, grab_acts)

        if False:
            pass
        # if greedy_sparsity_path is not None:
        #     assert greedy_sparsity_level is not None, "greedy_sparsity_level must be provided"
        #     model.load_greedy_sparsities(greedy_sparsity_path, greedy_sparsity_level)
        elif uniform_sparsity is not None:
            model.set_uniform_sparsity(uniform_sparsity)
        elif mlp_sparsity is not None or self_attn_sparsity is not None:
            if mlp_sparsity is not None:
                model.set_mlp_sparsity(mlp_sparsity)
            if self_attn_sparsity is not None:
                model.set_self_attn_sparsity(self_attn_sparsity)
        elif not grab_acts:
            model.reset_sparsities()

        if not grab_acts:
            model.set_apply_prefill(apply_prefill)

        return model

    #(Additional patch)
    def set_eval_sparsity(self, eval_sparsity):
        print(f"set eval sparsity to {eval_sparsity}")
        for layer in self.model.layers:
            layer.mlp.eval_sparsity = eval_sparsity
            layer.self_attn.eval_sparsity = eval_sparsity

    def set_grabbing_mode(self, mode):
        for layer in self.model.layers:
            layer.mlp.grabbing_mode = mode
            layer.self_attn.grabbing_mode = mode

    def set_apply_prefill(self, apply_prefill):
        for layer in self.model.layers:
            for proj in ['q', 'k', 'v', 'o']:
                layer.self_attn.sparse_fns[proj].apply_prefill = apply_prefill
            for proj in ['gate', 'up', 'down']:
                layer.mlp.sparse_fns[proj].apply_prefill = apply_prefill


    def build_sparse_layers(self, histogram_path, grab_acts):
        for name, param in self.model.named_parameters():
            print(name)
            param.requires_grad = False
        layers = []
        os.makedirs(histogram_path, exist_ok=True)

        for i, layer in enumerate(self.model.layers):
            layers.append(_monkeypatch_layer(self, layer, path=f"{histogram_path}/layer-{i}", grabbing_mode=grab_acts, layer_idx=i))
        
        self.model.layers = nn.ModuleList(layers)

    
    # def load_greedy_sparsities(self, greedy_sparsity_path, greedy_sparsity_level):
    #     layer_sparsity_levels = [greedy_sparsity_level] * len(self.model.layers)
    #     sparsities = get_layer_greedy_sparsities(layer_sparsity_levels, greedy_sparsity_path)
    #     self.set_sparsities(sparsities)
    
    def reset_sparsities(self):
        self.set_uniform_sparsity(0)

    def set_mlp_sparsity(self, sparsity):
        i = 0
        # print(f"[DEBUG]sparsity={sparsity}")
        for layer in self.model.layers:
            # print(layer)
            i2 = layer.mlp.sparse_fns['gate'].set_threshold(sparsity)
            i3 = layer.mlp.sparse_fns['up'].set_threshold(sparsity)
            i4 = layer.mlp.sparse_fns['down'].set_threshold(sparsity)
            # print(f"[DEBUG]Threshold={i2} on gate{i}")
            # print(f"[DEBUG]Threshold={i3} on up{i}")
            # print(f"[DEBUG]Threshold={i4} on down{i}")
            # print()
            i += 1

    def set_self_attn_sparsity(self, sparsity):
        i = 0
        # print(f"[DEBUG]sparsity={sparsity}")
        for layer in self.model.layers:
            # print(layer)
            i1 = layer.self_attn.sparse_fns['q'].set_threshold(sparsity)
            i2 = layer.self_attn.sparse_fns['k'].set_threshold(sparsity)
            i3 = layer.self_attn.sparse_fns['v'].set_threshold(sparsity)
            i4 = layer.self_attn.sparse_fns['o'].set_threshold(sparsity)
            # print(f"[DEBUG]Threshold={i1} on q{i}")
            # print(f"[DEBUG]Threshold={i2} on k{i}")
            # print(f"[DEBUG]Threshold={i3} on v{i}")
            # print(f"[DEBUG]Threshold={i4} on o{i}")
            # print()

            i += 1
    
    def set_uniform_sparsity(self, sparsity):
        self.set_mlp_sparsity(sparsity)
        self.set_self_attn_sparsity(sparsity)

    def set_sparsities(self, sparsities):
        for proj, sparses in sparsities.items():
            if proj in ['q', 'k', 'v', 'o']:
                for layer, sparsity in zip(self.model.layers, sparses):
                    layer.self_attn.sparse_fns[proj].set_threshold(sparsity)
            elif proj in ['gate', 'up', 'down']:
                for layer, sparsity in zip(self.model.layers, sparses):
                    layer.mlp.sparse_fns[proj].set_threshold(sparsity)


# class LlamaSparseConfig(LlamaConfig):
#     model_type = "llama_sparse"

# class MistralSparseConfig(MistralConfig):
#     model_type = "mistral_sparse"

# class LlamaSparseForCausalLM(SparseModelMixin, LlamaForCausalLM):
#     # config_class = LlamaSparseConfig
#     config_class = LlamaSparseConfig
#     _no_split_modules = ["LlamaDecoderLayer"]

#     def __init__(self, config):
#         super().__init__(config)

#         # Initialize weights and apply final processing
#         self.post_init()

# class MistralSparseForCausalLM(SparseModelMixin, MistralForCausalLM):
#     config_class = MistralSparseConfig
#     _no_split_modules = ["MistralDecoderLayer"]

#     def __init__(self, config):
#         super().__init__(config)

#         # Initialize weights and apply final processing
#         self.post_init()
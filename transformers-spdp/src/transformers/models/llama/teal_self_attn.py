# import sys
# import os
# import wandb
# import numpy as np
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
# sys.path.append(parent_dir)
# sys.path.append(os.path.join(parent_dir, 'utils'))

import types

import torch
import torch.nn as nn

from .modeling_llama import (
    apply_rotary_pos_emb
)
# For newer version
from ...modeling_utils import ALL_ATTENTION_FUNCTIONS


from .teal_utils import ActivationModule, Distribution, SparsifyFn, get_module_device

def _monkeypatch_self_attn(model, self_attn, file_path, grabbing_mode=False):
    self_attn.forward_old = self_attn.forward   #new

    self_attn.forward = types.MethodType(_FA2_forward, self_attn)

    self_attn.file_path = file_path
    self_attn.grabbing_mode = grabbing_mode

    if not grabbing_mode:
        self_attn.distrs = {}
        self_attn.distrs['h1'] = Distribution(file_path, hidden_type='h1')
        self_attn.distrs['h2'] = Distribution(file_path, hidden_type='h2')

        self_attn.sparse_fns = nn.ModuleDict({
            'q': SparsifyFn(self_attn.distrs['h1']).to(get_module_device(self_attn)),
            'k': SparsifyFn(self_attn.distrs['h1']).to(get_module_device(self_attn)),
            'v': SparsifyFn(self_attn.distrs['h1']).to(get_module_device(self_attn)),
            'o': SparsifyFn(self_attn.distrs['h2']).to(get_module_device(self_attn))
        })

    self_attn.activation_module = ActivationModule(file_path)

    return self_attn

# Revised for version compatiability(output_attentions deleted, position_embeddings added)
def _FA2_forward(
    self,
    hidden_states: torch.Tensor,
    position_embeddings = None,
    attention_mask = None, #: Optional[torch.LongTensor] = None,
    past_key_values = None, #: Optional[Cache] = None,
    cache_position = None, #: Optional[torch.LongTensor] = None,
    activation_module = None,
    **kwargs,
):
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    # MONKEYPATCH HERE
    
    if self.grabbing_mode:
        self.activation_module.grab_activations(hidden_states, 'h1')

        # Projection(dense)
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

    else: 
        x_q = self.sparse_fns['q'](hidden_states)
        x_k = self.sparse_fns['k'](hidden_states)
        x_v = self.sparse_fns['v'](hidden_states)
        
        # Projection(soarse)
        query_states = self.q_proj(x_q)
        key_states = self.k_proj(x_k)
        value_states = self.v_proj(x_v)

    # Changed for input_prune, grabbing logic
    # query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    # key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    # value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states = query_states.view(hidden_shape).transpose(1, 2)
    key_states = key_states.view(hidden_shape).transpose(1, 2)
    value_states = value_states.view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

    if past_key_values is not None:
        # sin and cos are specific to RoPE models; cache_position needed for the static cache
        cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx, cache_kwargs)

    ## Deprecated ##############
    # TODO: These transpose are quite inefficient but Flash Attention requires the layout [batch_size, sequence_length, num_heads, head_dim]. We would need to refactor the KV cache
    # to be able to avoid many of these transpose/reshape/view.
    # query_states = query_states.transpose(1, 2)
    # key_states = key_states.transpose(1, 2)
    # value_states = value_states.transpose(1, 2)

    # dropout_rate = self.attention_dropout if self.training else 0.0

    # # In PEFT, usually we cast the layer norms in float32 for training stability reasons
    # # therefore the input hidden states gets silently casted in float32. Hence, we need
    # # cast them back in the correct dtype just to be sure everything works as expected.
    # # This might slowdown training & inference so it is recommended to not cast the LayerNorms
    # # in fp32. (LlamaRMSNorm handles it correctly)

    # input_dtype = query_states.dtype
    # if input_dtype == torch.float32:
    #     if torch.is_autocast_enabled():
    #         target_dtype = torch.get_autocast_gpu_dtype()
    #     # Handle the case where the model is quantized
    #     elif hasattr(self.config, "_pre_quantization_dtype"):
    #         target_dtype = self.config._pre_quantization_dtype
    #     else:
    #         target_dtype = self.q_proj.weight.dtype

    #     # logger.warning_once(
    #     #     f"The input hidden states seems to be silently casted in float32, this might be related to"
    #     #     f" the fact you have upcasted embedding or layer norm layers in float32. We will cast back the input in"
    #     #     f" {target_dtype}."
    #     # )
    #     print(f"Casting input hidden states to {target_dtype} (this should not be happening)")

    #     query_states = query_states.to(target_dtype)
    #     key_states = key_states.to(target_dtype)
    #     value_states = value_states.to(target_dtype)

    # # NOTE: sliding window isn't tested for Mistral, please create an issue if something goes wrong
    # # However, we don't ever utilize sequence lengths of more than 4096 for the methodology + evals

    # q_len=query_states.shape[2] #temporal fix
    # attn_output = _flash_attention_forward(
    #     query_states, 
    #     key_states, 
    #     value_states, 
    #     attention_mask, 
    #     query_length=q_len, 
    #     position_ids=position_ids, 
    #     dropout=dropout_rate, 
    #     sliding_window=getattr(self, "sliding_window", None), 
    #     is_causal=True
    # )
    ############################################################
    if self.config._attn_implementation != "eager":
        attention_interface = ALL_ATTENTION_FUNCTIONS[self.config._attn_implementation]
    #NOTE: Since grab_acts is not needed, sdpa, eager also supported
    # assert self.config._attn_implementation=="flash_attention_2", "Only FA2 supported"

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        **kwargs,
    )   
    # attn_output = attn_output.reshape(bsz, q_len, self.hidden_size).contiguous()
    # attn_output = attn_output.reshape(bsz, q_len, -1).contiguous()
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()

    # MONKEYPATCH HERE
    if self.grabbing_mode:
        self.activation_module.grab_activations(attn_output, 'h2')
    else:
        attn_output = self.sparse_fns['o'](attn_output)

    # Projection(dense, sparse)
    attn_output = self.o_proj(attn_output)

    # if not output_attentions:
    #     attn_weights = None

    # Revised for version compatibility
    # return attn_output, attn_weights , past_key_value
    return attn_output, attn_weights

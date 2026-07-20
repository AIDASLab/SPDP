# import sys
# import os
# import wandb
# import numpy as np
# current_dir = os.path.dirname(os.path.abspath(__file__))
# parent_dir = os.path.abspath(os.path.join(current_dir, os.pardir))
# sys.path.append(parent_dir)
# sys.path.append(os.path.join(parent_dir, 'utils'))

import types
from torch import nn
import torch

from .teal_utils import ActivationModule, Distribution, SparsifyFn, get_module_device


def _monkeypatch_mlp(model, mlp, file_path, grabbing_mode=False, layer_idx : int = None):
    mlp.layer_idx = layer_idx
    
    mlp.forward_old = mlp.forward
    mlp.forward = types.MethodType(_mlp_forward, mlp)

    mlp.file_path = file_path
    mlp.grabbing_mode = grabbing_mode

    if not grabbing_mode:
        mlp.distrs = {}
        mlp.distrs['h1'] = Distribution(file_path, hidden_type='h1')
        mlp.distrs['h2'] = Distribution(file_path, hidden_type='h2')

    
        mlp.sparse_fns = nn.ModuleDict({
            'gate': SparsifyFn(mlp.distrs['h1']).to(get_module_device(mlp)),
            'up': SparsifyFn(mlp.distrs['h1']).to(get_module_device(mlp)),
            'down': SparsifyFn(mlp.distrs['h2']).to(get_module_device(mlp)),
        })

    mlp.activation_module = ActivationModule(file_path)

    return mlp

def _mlp_forward(self, x, activation_module=None):
    """
    기존 mlp.forward를 monkey-patch하여, grabbing_mode=False인 경우
    (1) input에 대한 prune(sparse_fns) 적용
    (2) 각 Linear 모듈(gate_proj, up_proj, down_proj)에 대한 Effective Sparsity 측정 & wandb 로깅
    """

    # pretraining_tp 등 다른 처리
    if hasattr(self, 'config') and self.config.pretraining_tp > 1:
        # TODO: UNTESTED
        assert 1 == 0, "Pretraining TP > 1 not implemented yet"
    else:
        if self.grabbing_mode:
            self.activation_module.grab_activations(x, 'h1')
            intermediate_states = self.act_fn(self.gate_proj(x)) * self.up_proj(x)

            self.activation_module.grab_activations(intermediate_states, 'h2')
            down_proj = self.down_proj(intermediate_states)
            
        else:
            x_gate = self.sparse_fns['gate'](x)  # e.g. element-wise threshold
            x_up = self.sparse_fns['up'](x)

            intermediate_states = self.act_fn(self.gate_proj(x_gate)) * self.up_proj(x_up)

            intermediate_states = self.sparse_fns['down'](intermediate_states)

            down_proj = self.down_proj(intermediate_states)

    return down_proj
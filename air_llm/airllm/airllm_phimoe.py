"""PhiMoE adapter exposing checkpoint experts as independently streamable modules."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F
from transformers.activations import ACT2FN

from .airllm_base import AirLLMBaseModel
from .utils import clean_memory, default_device, layer_tensor_names


class PhiMoEStreamedExpert(nn.Module):
    """Checkpoint-compatible PhiMoE gated MLP allocated entirely on ``meta``."""

    def __init__(self, config):
        super().__init__()
        hidden = config.hidden_size
        intermediate = config.intermediate_size
        self.w1 = nn.Linear(hidden, intermediate, bias=False, device='meta')
        self.w2 = nn.Linear(intermediate, hidden, bias=False, device='meta')
        self.w3 = nn.Linear(hidden, intermediate, bias=False, device='meta')
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, hidden_states):
        return self.w2(self.act_fn(self.w1(hidden_states)) * self.w3(hidden_states))


class PhiMoEStreamedExperts(nn.Module):
    """Indexed expert collection with Transformers' packed-bank calling convention.

    Numeric child names intentionally produce state-dict paths such as
    ``block_sparse_moe.experts.3.w1.weight``, matching the published checkpoint and AirLLM's
    existing per-expert discovery logic.
    """

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.num_local_experts
        self._airllm_slot_runtime = None
        self._airllm_layer_idx = None
        for expert_idx in range(self.num_experts):
            self.add_module(str(expert_idx), PhiMoEStreamedExpert(config))

    def __len__(self):
        return self.num_experts

    def __getitem__(self, expert_idx):
        return self._modules[str(int(expert_idx))]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final_hidden_states = torch.zeros_like(hidden_states)
        with torch.no_grad():
            expert_mask = torch.nn.functional.one_hot(
                top_k_index, num_classes=self.num_experts
            ).permute(2, 1, 0)
            # One device-to-host synchronization per MoE layer is required because Python module
            # hooks decide which individual expert weights to materialize.
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().flatten().tolist()

        if self._airllm_slot_runtime is None:
            for expert_idx in expert_hit:
                top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
                current_state = hidden_states[token_idx]
                current_hidden_states = self[expert_idx](current_state)
                current_hidden_states = current_hidden_states * top_k_weights[
                    token_idx, top_k_pos, None
                ]
                final_hidden_states.index_add_(
                    0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
                )
            return final_hidden_states

        # The native PhiMoE implementation flattens batch and sequence before expert dispatch.
        # The validation workload is batch one, so one flattened token is decode; larger routed
        # sets are prefill and use transient scratch slots to avoid polluting the global cache.
        admit = hidden_states.ndim == 2 and hidden_states.shape[0] == 1

        def execute_one(expert_idx, weights):
            w1, w2, w3 = weights
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            current_hidden_states = F.linear(current_state, w1)
            current_hidden_states = self[expert_idx].act_fn(current_hidden_states)
            current_hidden_states = current_hidden_states * F.linear(current_state, w3)
            current_hidden_states = F.linear(current_hidden_states, w2)
            current_hidden_states = current_hidden_states * top_k_weights[
                token_idx, top_k_pos, None
            ]
            final_hidden_states.index_add_(
                0, token_idx, current_hidden_states.to(final_hidden_states.dtype)
            )

        self._airllm_slot_runtime.execute(
            self._airllm_layer_idx,
            expert_hit,
            admit=admit,
            callback=execute_one,
        )
        return final_hidden_states


class AirLLMPhiMoE(AirLLMBaseModel):
    """AirLLM adapter for ``PhiMoEForCausalLM`` checkpoints.

    Current Transformers packs every layer's experts into two bank parameters. AirLLM instead
    needs the checkpoint's original per-expert module layout so each routed expert can be loaded
    independently. Attention, routing, KV caching, and generation remain owned by Transformers.
    """

    def __init__(self, model_local_path_or_repo_id, device=None, *args,
                 expert_cache_backend='none', expert_cache_gb=0.0, **kwargs):
        """Use ``expert_cache_backend='slot'`` and an expert-slot budget in GiB to opt in."""
        if expert_cache_backend not in ('none', 'slot'):
            raise ValueError("expert_cache_backend must be 'none' or 'slot'")
        try:
            budget_bytes = float(expert_cache_gb) * 1024 ** 3
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError('expert_cache_gb must be finite and non-negative') from exc
        if not math.isfinite(budget_bytes) or budget_bytes < 0:
            raise ValueError('expert_cache_gb must be finite and non-negative')
        self._expert_slot_runtime = None
        self._slot_budget_bytes = int(budget_bytes)
        if expert_cache_backend == 'none' and budget_bytes:
            raise ValueError("expert_cache_gb requires expert_cache_backend='slot'")
        if expert_cache_backend == 'slot':
            if not self._slot_budget_bytes:
                raise ValueError("expert_cache_backend='slot' requires expert_cache_gb > 0")
            device = default_device() if device is None else device
            if torch.device(device).type != 'cuda' or not torch.cuda.is_available():
                raise ValueError('slot backend requires a CUDA-compatible device (CUDA or ROCm)')
            if kwargs.get('compression') is not None:
                raise ValueError('slot backend does not support compressed shards')
            if not kwargs.get('install_hooks', True):
                raise ValueError('slot backend requires install_hooks=True')
        super().__init__(model_local_path_or_repo_id, device, *args, **kwargs)

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.embed_tokens',
            'layer_prefix': 'model.layers',
            'norm': 'model.norm',
            'lm_head': 'lm_head',
            'expert_prefix': 'block_sparse_moe.experts',
        }

    def _install_expert_backend(self):
        if not self._slot_budget_bytes:
            return False
        from .expert_slot_cache import install_phimoe_slots

        self._setup_expert_streaming(install_hooks=False)
        self._expert_slot_runtime = install_phimoe_slots(self, self._slot_budget_bytes)
        if self._executor is not None:
            self._executor.shutdown()
            self._executor = None
        self.prefetching = False
        return True

    def get_expert_cache_stats(self):
        runtime = self._expert_slot_runtime
        return runtime.stats() if runtime is not None else {'enabled': False, 'backend': 'none'}

    def reset_expert_cache_stats(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.reset_stats()

    def clear_expert_cache(self):
        if self._expert_slot_runtime is not None:
            self._expert_slot_runtime.clear()
        clean_memory()

    def init_model(self):
        if getattr(self, '_slot_budget_bytes', 0):
            if self.compression is not None:
                raise ValueError('slot backend does not support compressed shards')
            if getattr(self.config, 'quantization_config', None) is not None:
                raise ValueError('slot backend does not support pre-quantized checkpoints')
        super().init_model()
        # A checkpoint saved in Transformers' native packed layout already works with the ordinary
        # whole-layer streamer. Only adapt the published, numbered-expert layout.
        try:
            keys = layer_tensor_names(self.checkpoint_path, 'model.layers.0')
        except FileNotFoundError:  # non-safetensors persister
            keys = ()
        if any(key.endswith('.experts.gate_up_proj') for key in keys):
            if getattr(self, '_slot_budget_bytes', 0):
                raise ValueError('slot backend requires separate checkpoint experts, not packed tensors')
            return
        layers = self.model.model.layers
        for layer in layers:
            # Transformers 5 renamed the checkpoint's ``block_sparse_moe`` module to ``mlp`` and
            # its ``gate`` child to ``router``.  AirLLM deliberately streams the original shard
            # keys, so retain aliases for those published names while the native forward keeps
            # calling ``layer.mlp``.  Older Transformers releases already expose the old names.
            sparse_moe = getattr(layer, 'block_sparse_moe', None)
            if sparse_moe is None:
                sparse_moe = getattr(layer, 'mlp', None)
                if sparse_moe is None:
                    raise RuntimeError(
                        f"Unsupported PhiMoE decoder layout: {type(layer).__name__}"
                    )
                layer.block_sparse_moe = sparse_moe
            if not hasattr(sparse_moe, 'gate') and hasattr(sparse_moe, 'router'):
                sparse_moe.gate = sparse_moe.router

            packed = sparse_moe.experts
            if self._is_checkpoint_indexed(packed):
                if getattr(self, '_slot_budget_bytes', 0):
                    raise ValueError('slot backend requires the Transformers 5 PhiMoE expert dispatch')
                continue
            if not (hasattr(packed, 'gate_up_proj') and hasattr(packed, 'down_proj')):
                raise RuntimeError(
                    f"Unsupported PhiMoE expert representation: {type(packed).__name__}"
                )
            # The replacement owns expert dispatch. Transformers must not switch its implementation
            # to grouped_mm/batched_mm around generation and try restoring the packed implementation.
            self.config._experts_implementation = 'eager'
            replacement = PhiMoEStreamedExperts(self.config)
            replacement.train(packed.training)
            sparse_moe.experts = replacement

    @staticmethod
    def _is_checkpoint_indexed(experts):
        try:
            first = experts[0]
        except (KeyError, TypeError, IndexError):
            return False
        return all(hasattr(first, name) for name in ('w1', 'w2', 'w3'))

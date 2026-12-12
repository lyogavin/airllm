import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import save_file

from airllm.airllm_base import AirLLMBaseModel
from airllm.airllm_phimoe import AirLLMPhiMoE, PhiMoEStreamedExperts
from airllm.auto_model import AutoModel


def _config():
    return types.SimpleNamespace(
        hidden_size=4,
        intermediate_size=3,
        num_local_experts=3,
        hidden_act="silu",
    )


class TestPhiMoEStreamedExperts(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.experts = PhiMoEStreamedExperts(_config()).to_empty(device="cpu")
        with torch.no_grad():
            for parameter in self.experts.parameters():
                parameter.uniform_(-0.25, 0.25)

    def test_numeric_child_keys_match_published_checkpoint(self):
        self.assertEqual(
            set(self.experts.state_dict()),
            {
                f"{expert}.{projection}.weight"
                for expert in range(3)
                for projection in ("w1", "w2", "w3")
            },
        )

    def test_output_matches_packed_bank_equations(self):
        hidden = torch.randn(5, 4)
        top_k_index = torch.tensor([[0, 2], [1, 0], [2, 1], [0, 1], [2, 0]])
        top_k_weights = torch.softmax(torch.randn(5, 2), dim=-1)

        actual = self.experts(hidden, top_k_index, top_k_weights)

        gate_up = torch.stack([
            torch.cat((self.experts[idx].w1.weight, self.experts[idx].w3.weight), dim=0)
            for idx in range(3)
        ])
        down = torch.stack([self.experts[idx].w2.weight for idx in range(3)])
        expected = torch.zeros_like(hidden)
        expert_mask = F.one_hot(top_k_index, num_classes=3).permute(2, 1, 0)
        for expert_idx in range(3):
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current = hidden[token_idx]
            gate, up = F.linear(current, gate_up[expert_idx]).chunk(2, dim=-1)
            current = F.linear(F.silu(gate) * up, down[expert_idx])
            current = current * top_k_weights[token_idx, top_k_pos, None]
            expected.index_add_(0, token_idx, current)

        torch.testing.assert_close(actual, expected)

    def test_only_routed_expert_modules_execute(self):
        calls = [0, 0, 0]
        hooks = []
        for idx in range(3):
            hooks.append(self.experts[idx].register_forward_hook(
                lambda _module, _args, _out, expert_idx=idx: calls.__setitem__(
                    expert_idx, calls[expert_idx] + 1
                )
            ))
        try:
            self.experts(
                torch.randn(3, 4),
                torch.tensor([[0, 2], [2, 0], [0, 2]]),
                torch.full((3, 2), 0.5),
            )
        finally:
            for hook in hooks:
                hook.remove()
        self.assertEqual(calls, [1, 0, 1])

    def test_slot_runtime_uses_fixed_weight_views_without_calling_expert_modules(self):
        class FakeSlotRuntime:
            def __init__(self, experts):
                self.experts = experts
                self.calls = []

            def execute(self, layer_idx, expert_indices, *, admit, callback):
                self.calls.append((layer_idx, tuple(expert_indices), admit))
                for expert_idx in expert_indices:
                    expert = self.experts[expert_idx]
                    callback(expert_idx, (
                        expert.w1.weight,
                        expert.w2.weight,
                        expert.w3.weight,
                    ))

        hidden = torch.randn(1, 4)
        indices = torch.tensor([[0, 2]])
        weights = torch.tensor([[0.4, 0.6]])
        expected = self.experts(hidden, indices, weights)

        calls = [0, 0, 0]
        hooks = [
            self.experts[idx].register_forward_hook(
                lambda _module, _args, _out, expert_idx=idx: calls.__setitem__(
                    expert_idx, calls[expert_idx] + 1
                )
            )
            for idx in range(3)
        ]
        runtime = FakeSlotRuntime(self.experts)
        self.experts._airllm_slot_runtime = runtime
        self.experts._airllm_layer_idx = 7
        try:
            actual = self.experts(hidden, indices, weights)
        finally:
            for hook in hooks:
                hook.remove()

        torch.testing.assert_close(actual, expected)
        self.assertEqual(calls, [0, 0, 0])
        self.assertEqual(runtime.calls, [(7, (0, 2), True)])

    def test_automodel_selects_phimoe_adapter(self):
        config = types.SimpleNamespace(architectures=["PhiMoEForCausalLM"])
        with patch("airllm.auto_model.AutoConfig.from_pretrained", return_value=config):
            module, class_name = AutoModel.get_module_class("unused")
        self.assertEqual(module, "airllm")
        self.assertEqual(class_name, "AirLLMPhiMoE")

    def test_transformers_5_mlp_layout_gets_checkpoint_aliases(self):
        class PackedExperts(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_up_proj = nn.Parameter(torch.empty(3, 6, 4, device="meta"))
                self.down_proj = nn.Parameter(torch.empty(3, 4, 3, device="meta"))

        sparse_moe = nn.Module()
        sparse_moe.router = nn.Linear(4, 3, bias=False, device="meta")
        sparse_moe.experts = PackedExperts()
        layer = nn.Module()
        layer.mlp = sparse_moe
        decoder = nn.Module()
        decoder.layers = nn.ModuleList([layer])
        root = nn.Module()
        root.model = decoder

        wrapper = object.__new__(AirLLMPhiMoE)
        wrapper.model = root
        wrapper.config = _config()
        wrapper.checkpoint_path = 'unused'
        with patch.object(AirLLMBaseModel, "init_model"), patch(
                'airllm.airllm_phimoe.layer_tensor_names',
                return_value=['model.layers.0.block_sparse_moe.experts.0.w1.weight']):
            wrapper.init_model()

        self.assertIs(layer.mlp, layer.block_sparse_moe)
        self.assertIs(layer.mlp.router, layer.block_sparse_moe.gate)
        self.assertIsInstance(layer.mlp.experts, PhiMoEStreamedExperts)
        self.assertEqual(wrapper.config._experts_implementation, "eager")
        self.assertIs(
            root.get_submodule("model.layers.0.block_sparse_moe.experts.0"),
            layer.mlp.experts[0],
        )


def _make_checkpoint(path, *, packed=False):
    from transformers import AutoModelForCausalLM, PhimoeConfig

    torch.manual_seed(11)
    config = PhimoeConfig(vocab_size=32, hidden_size=16, intermediate_size=24,
                          num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2,
                          num_local_experts=3, num_experts_per_tok=2, tie_word_embeddings=False,
                          eos_token_id=None, pad_token_id=0)
    config.architectures = ['PhiMoEForCausalLM']
    ref = AutoModelForCausalLM.from_config(config).eval().half()
    config.save_pretrained(path)
    state = {}
    for key, value in ref.state_dict().items():
        if packed or '.mlp.' not in key:
            state[key] = value
        elif key.endswith('.router.weight'):
            state[key.replace('.mlp.router.', '.block_sparse_moe.gate.')] = value
        elif key.endswith('.experts.gate_up_proj'):
            prefix = key.replace('.mlp.', '.block_sparse_moe.').removesuffix('gate_up_proj')
            for idx, expert in enumerate(value):
                w1, w3 = expert.chunk(2, dim=0)
                state[f'{prefix}{idx}.w1.weight'] = w1.contiguous()
                state[f'{prefix}{idx}.w3.weight'] = w3.contiguous()
        elif key.endswith('.experts.down_proj'):
            prefix = key.replace('.mlp.', '.block_sparse_moe.').removesuffix('down_proj')
            for idx, expert in enumerate(value):
                state[f'{prefix}{idx}.w2.weight'] = expert.contiguous()
        else:
            raise AssertionError(f'unexpected fixture tensor: {key}')
    save_file(state, Path(path) / 'model.safetensors')
    return ref


class TestPhiMoECheckpoint(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(AirLLMPhiMoE, 'get_tokenizer', return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_native_packed_checkpoint_preserves_default_whole_layer_streaming(self):
        with tempfile.TemporaryDirectory() as path:
            ref = _make_checkpoint(path, packed=True)
            model = AutoModel.from_pretrained(path, device='cpu', dtype=torch.float16, prefetching=False)
            self.assertFalse(model._expert_streaming)
            tokens = torch.tensor([[1, 2, 3]])
            with torch.no_grad():
                torch.testing.assert_close(model(tokens).logits, ref(tokens).logits)

    @unittest.skipUnless(torch.cuda.is_available(), 'requires a CUDA-compatible GPU')
    def test_slot_decode_matches_default_and_does_not_read_expert_shards(self):
        with tempfile.TemporaryDirectory() as path:
            _make_checkpoint(path)
            tokens = torch.tensor([[1, 2, 3]], device='cuda:0')
            options = dict(device='cuda:0', dtype=torch.float16, prefetching=False,
                           clean_memory_per_layer=False)
            default = AutoModel.from_pretrained(path, **options)
            self.assertTrue(default._expert_streaming)
            expected = default.generate(tokens, max_new_tokens=4, do_sample=False)
            del default
            torch.cuda.empty_cache()
            slot = AutoModel.from_pretrained(path, **options, expert_cache_backend='slot',
                                             expert_cache_gb=0.000003)
            runtime = slot._expert_slot_runtime
            try:
                with patch('airllm.utils.safe_open', side_effect=AssertionError('unexpected shard read')), \
                     patch('airllm.airllm_base.load_layer', side_effect=AssertionError('unexpected layer read')), \
                     patch('airllm.expert_slot_cache.load_layer_subset', side_effect=AssertionError('unexpected dense read')):
                    actual = slot.generate(tokens, max_new_tokens=4, do_sample=False)
                torch.testing.assert_close(actual, expected)
                stats = slot.get_expert_cache_stats()
                self.assertEqual(stats['slot_count'], 1)
                self.assertGreater(stats['prefill_skips'], 0)
                self.assertGreater(stats['bypasses'], 0)
                self.assertEqual(stats['generation_disk_expert_reads'], 0)
                self.assertLessEqual(stats['resident_bytes'], stats['capacity_bytes'])
            finally:
                runtime.close()


if __name__ == "__main__":
    unittest.main()

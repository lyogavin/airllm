"""Tests for checkpoints whose decoder is nested under a wrapper module (#345, #335).

Gemma 4 (``Gemma4ForConditionalGeneration``) stores the language model under a
wrapper -- ``model.language_model.layers.N`` -- next to a vision tower
(``model.vision_tower.encoder.layers.N``) and an image projector
(``model.embed_vision``), and ties ``lm_head`` to the token embedding so the
checkpoint ships no ``lm_head`` weights at all. Qwen3.6 (``Qwen3_5ForConditionalGeneration``)
has the same nested shape plus an ``mtp.*`` head that transformers ignores on load.

The generic streaming path used a substring test (``'model.layers' in key``) plus a
fixed dot position for the layer number. ``model.layers`` is a *substring* of
``language_model.layers``, so such keys matched and the parser then tried
``int('layers')``::

    ValueError: invalid literal for int() with base 10: 'layers'

The fixtures below use the key shapes of the real ``google/gemma-4-26B-A4B-it`` and
``Qwen/Qwen3.6-27B`` safetensors indexes, and a miniature checkpoint of the same
shape is run end-to-end through ``split_and_save_layers`` and ``AirLLMBaseModel``.
"""

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file, load_file

_AIRLLM_DIR = Path(__file__).resolve().parents[1] / 'airllm'

# Bind the package without running airllm/__init__.py: that module pulls in the MLX
# backend on macOS and the full transformers stack elsewhere, which the splitter
# tests below do not need.
if 'airllm' not in sys.modules:
    _pkg = types.ModuleType('airllm')
    _pkg.__path__ = [str(_AIRLLM_DIR)]
    sys.modules['airllm'] = _pkg

from airllm.persist import model_persister as _persister_mod
from airllm.persist.safetensor_model_persister import SafetensorModelPersister

# The persister is otherwise chosen by platform, so pin the safetensors one to
# exercise the Linux/CUDA path regardless of where the test runs.
_persister_mod.model_persister = SafetensorModelPersister()

from airllm.utils import (align_layer_names, layer_ids_for_prefix,
                          split_and_save_layers)

# The layer_names dict AirLLMBaseModel passes for any architecture without a
# dedicated subclass (airllm_base.py set_layer_names_dict default).
GENERIC_LAYER_NAMES = {
    'embed': 'model.embed_tokens',
    'layer_prefix': 'model.layers',
    'norm': 'model.norm',
    'lm_head': 'lm_head',
}

# --- key shapes taken from the real model.safetensors.index.json files -------------

GEMMA4_KEYS = [
    'model.embed_vision.embedding_projection.weight',
    'model.language_model.embed_tokens.weight',
    'model.language_model.layers.0.self_attn.q_proj.weight',
    'model.language_model.layers.0.self_attn.k_proj.weight',
    'model.language_model.layers.0.experts.down_proj',
    'model.language_model.layers.0.experts.gate_up_proj',
    'model.language_model.layers.0.router.proj.weight',
    'model.language_model.layers.0.layer_scalar',
    'model.language_model.layers.0.input_layernorm.weight',
    'model.language_model.layers.0.mlp.down_proj.weight',
    'model.language_model.layers.1.self_attn.q_proj.weight',
    'model.language_model.layers.1.experts.down_proj',
    'model.language_model.layers.29.self_attn.q_proj.weight',
    'model.language_model.norm.weight',
    'model.vision_tower.encoder.layers.0.self_attn.k_proj.linear.weight',
    'model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight',
    'model.vision_tower.encoder.layers.26.mlp.up_proj.linear.weight',
    'model.vision_tower.patch_embedder.proj.weight',
    'model.vision_tower.std_bias',
    'model.vision_tower.std_scale',
    # note: no lm_head.* -- Gemma 4 ties lm_head to embed_tokens
]

QWEN36_KEYS = [
    'lm_head.weight',
    'model.language_model.embed_tokens.weight',
    'model.language_model.layers.0.input_layernorm.weight',
    'model.language_model.layers.0.linear_attn.in_proj_qkv.weight',
    'model.language_model.layers.0.mlp.down_proj.weight',
    'model.language_model.layers.1.mlp.gate_proj.weight',
    'model.language_model.layers.63.mlp.gate_proj.weight',
    'model.language_model.norm.weight',
    'model.visual.blocks.0.attn.qkv.weight',
    'model.visual.blocks.0.mlp.linear_fc1.weight',
    'model.visual.patch_embed.proj.weight',
    'model.visual.merger.linear_fc1.weight',
    'mtp.fc.weight',
    'mtp.layers.0.input_layernorm.weight',
    'mtp.layers.0.mlp.down_proj.weight',
    'mtp.norm.weight',
    'mtp.pre_fc_norm_embedding.weight',
    'mtp.pre_fc_norm_hidden.weight',
]

LLAMA_FLAT_KEYS = [
    'model.embed_tokens.weight',
    'model.layers.0.self_attn.q_proj.weight',
    'model.layers.1.self_attn.q_proj.weight',
    'model.layers.2.self_attn.q_proj.weight',
    'model.norm.weight',
    'lm_head.weight',
]


class TestLayerIdParsing(unittest.TestCase):
    """``layer_ids_for_prefix`` must match whole path components, not substrings."""

    def test_flat_prefix_does_not_match_nested_keys(self):
        # The #345 bug: 'model.layers' used to be found *inside*
        # 'model.language_model.layers...' by the substring test.
        self.assertEqual(layer_ids_for_prefix(GEMMA4_KEYS, 'model.layers'), set())

    def test_nested_prefix_matches_the_real_decoder(self):
        self.assertEqual(
            layer_ids_for_prefix(GEMMA4_KEYS, 'model.language_model.layers'),
            {0, 1, 29})

    def test_flat_layout_is_matched_at_the_start(self):
        self.assertEqual(layer_ids_for_prefix(LLAMA_FLAT_KEYS, 'model.layers'), {0, 1, 2})

    def test_prefix_matching_at_any_nesting_depth(self):
        # #335: the layer index sits right after the prefix however deeply the
        # prefix is nested; a fixed split position got this wrong.
        keys = ['wrapper.inner.model.layers.5.self_attn.q_proj.weight',
                'wrapper.inner.model.layers.7.self_attn.q_proj.weight']
        self.assertEqual(layer_ids_for_prefix(keys, 'model.layers'), {5, 7})

    def test_non_digit_segment_is_skipped_not_crashed_on(self):
        keys = ['model.layers.attention.weight', 'model.layers.0.weight']
        self.assertEqual(layer_ids_for_prefix(keys, 'model.layers'), {0})

    def test_issue_335_verbatim_repro(self):
        # The exact key from the #335 report: the old
        # int(k[len(prefix):].split('.')[1]) read 'layers' here.
        k = 'language_model.model.layers.0.self_attn.q_proj.weight'
        self.assertEqual(layer_ids_for_prefix([k], 'model.layers'), {0})
        with self.assertRaises(ValueError):
            int(k[len('model.layers'):].split('.')[1])  # old parsing path


class TestAlignLayerNames(unittest.TestCase):

    def test_gemma4_generic_names_are_retargeted_to_the_language_model(self):
        names = dict(GENERIC_LAYER_NAMES)
        ids = align_layer_names(names, GEMMA4_KEYS)
        self.assertEqual(ids, {0, 1, 29})
        self.assertEqual(names['layer_prefix'], 'model.language_model.layers')
        self.assertEqual(names['embed'], 'model.language_model.embed_tokens')
        self.assertEqual(names['norm'], 'model.language_model.norm')
        # no lm_head weights in the checkpoint: the configured name is kept and
        # the splitter's no-weight filter drops it.
        self.assertEqual(names['lm_head'], 'lm_head')
        self.assertEqual(sorted(names['resident']), ['model.embed_vision', 'model.vision_tower'])

    def test_qwen36_dedicated_names_are_left_untouched(self):
        # AirLLMQwen3_5 already points at the nested stack; align must be a no-op
        # (and must not swallow mtp/visual into resident).
        names = {
            'embed': 'model.language_model.embed_tokens',
            'layer_prefix': 'model.language_model.layers',
            'norm': 'model.language_model.norm',
            'lm_head': 'lm_head',
            'resident': ['model.visual'],
        }
        original = dict(names)
        ids = align_layer_names(names, QWEN36_KEYS)
        self.assertEqual(ids, {0, 1, 63})
        self.assertEqual(names, original)

    def test_qwen36_generic_names_discover_the_stack_and_keep_mtp_resident(self):
        names = dict(GENERIC_LAYER_NAMES)
        ids = align_layer_names(names, QWEN36_KEYS)
        self.assertEqual(ids, {0, 1, 63})
        self.assertEqual(names['layer_prefix'], 'model.language_model.layers')
        self.assertEqual(names['embed'], 'model.language_model.embed_tokens')
        self.assertEqual(names['norm'], 'model.language_model.norm')
        self.assertEqual(names['lm_head'], 'lm_head')
        # mtp.* is shipped by the checkpoint but not built by the model class;
        # model.visual is the vision tower. Both must survive as resident shards.
        self.assertEqual(sorted(names['resident']), ['model.visual', 'mtp'])

    def test_flat_checkpoint_is_untouched(self):
        names = dict(GENERIC_LAYER_NAMES)
        ids = align_layer_names(names, LLAMA_FLAT_KEYS)
        self.assertEqual(ids, {0, 1, 2})
        self.assertEqual(names, GENERIC_LAYER_NAMES)

    def test_no_decoder_stack_at_all_returns_empty(self):
        names = dict(GENERIC_LAYER_NAMES)
        ids = align_layer_names(names, ['foo.bar.weight', 'baz.qux.weight'])
        self.assertEqual(ids, set())
        self.assertEqual(names, GENERIC_LAYER_NAMES)

    def test_language_model_stack_wins_over_vision_tower(self):
        # Both stacks have *.layers.<int>; the streamed one must be the language
        # model, not the vision encoder.
        keys = GEMMA4_KEYS + [f'model.vision_tower.encoder.layers.{i}.w.weight'
                              for i in range(60)]
        names = dict(GENERIC_LAYER_NAMES)
        ids = align_layer_names(names, keys)
        self.assertEqual(names['layer_prefix'], 'model.language_model.layers')
        self.assertEqual(len(ids), 3)


class _MiniCheckpointMixin(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write_checkpoint(self, shards):
        weight_map = {}
        for fname, sd in shards.items():
            save_file(sd, str(self.root / fname))
            for k in sd:
                weight_map[k] = fname
        with open(self.root / "model.safetensors.index.json", "w") as f:
            json.dump({"metadata": {"total_size": 1}, "weight_map": weight_map}, f)
        return weight_map


def gemma4_like_shards():
    """Two shards, several modules each -- the shape of the real 7-file Gemma 4 dump."""
    shard_a = {
        'model.language_model.embed_tokens.weight': torch.randn(32, 8),
        'model.language_model.layers.0.self_attn.q_proj.weight': torch.randn(8, 8),
        'model.language_model.layers.0.experts.down_proj': torch.randn(8, 4),
        'model.language_model.layers.0.experts.gate_up_proj': torch.randn(8, 8),
        'model.language_model.layers.0.input_layernorm.weight': torch.randn(8),
        'model.language_model.layers.1.self_attn.q_proj.weight': torch.randn(8, 8),
        'model.language_model.layers.1.experts.down_proj': torch.randn(8, 4),
    }
    shard_b = {
        'model.language_model.layers.2.self_attn.q_proj.weight': torch.randn(8, 8),
        'model.language_model.norm.weight': torch.randn(8),
        'model.vision_tower.encoder.layers.0.mlp.down_proj.linear.weight': torch.randn(8, 8),
        'model.vision_tower.encoder.layers.1.mlp.down_proj.linear.weight': torch.randn(8, 8),
        'model.vision_tower.patch_embedder.proj.weight': torch.randn(8, 8),
        'model.vision_tower.std_bias': torch.randn(8),
        'model.vision_tower.std_scale': torch.randn(8),
        'model.embed_vision.embedding_projection.weight': torch.randn(8, 8),
    }
    return {'model-00001-of-00002.safetensors': shard_a,
            'model-00002-of-00002.safetensors': shard_b}


class TestNestedSplitEndToEnd(_MiniCheckpointMixin):
    """The reported failure: splitting a Gemma-4-style checkpoint via the generic path."""

    def _run(self, layer_names):
        shards = gemma4_like_shards()
        self.write_checkpoint(shards)
        out = Path(split_and_save_layers(self.root, layer_names=layer_names))
        return shards, out

    def test_generic_path_splits_without_the_int_layers_crash(self):
        # Before the fix this raised ValueError: invalid literal for int() with
        # base 10: 'layers'.
        names = dict(GENERIC_LAYER_NAMES)
        _, out = self._run(names)
        self.assertEqual(names['layer_prefix'], 'model.language_model.layers')
        for module in ('model.language_model.embed_tokens',
                       'model.language_model.layers.0',
                       'model.language_model.layers.1',
                       'model.language_model.layers.2',
                       'model.language_model.norm',
                       'model.vision_tower',
                       'model.embed_vision'):
            self.assertTrue((out / f'{module}.safetensors').exists(),
                            f'missing split for {module}')
        # tied lm_head: no weights in the checkpoint, so no shard.
        self.assertFalse((out / 'lm_head.safetensors').exists())

    def test_default_none_layer_names_takes_the_same_path(self):
        _, out = self._run(None)
        self.assertTrue((out / 'model.language_model.layers.0.safetensors').exists())
        self.assertTrue((out / 'model.vision_tower.safetensors').exists())

    def test_no_tensor_is_lost_by_the_split(self):
        shards, out = self._run(dict(GENERIC_LAYER_NAMES))
        original = {}
        for sd in shards.values():
            original.update(sd)

        recovered = {}
        for f in out.glob('*.safetensors'):
            for k, v in load_file(str(f)).items():
                self.assertNotIn(k, recovered, f'{k} landed in more than one shard')
                recovered[k] = v

        self.assertEqual(set(original.keys()), set(recovered.keys()))
        for k, v in original.items():
            self.assertEqual(v.dtype, recovered[k].dtype, f'{k} changed dtype')
            self.assertTrue(torch.equal(v, recovered[k]), f'{k} changed value')

    def test_expert_tensors_stay_inside_their_layer_shard(self):
        # Fused MoE tensors (experts.down_proj / experts.gate_up_proj) live under
        # the decoder layer and must be streamed with it, not dropped.
        _, out = self._run(dict(GENERIC_LAYER_NAMES))
        sd = load_file(str(out / 'model.language_model.layers.0.safetensors'))
        self.assertIn('model.language_model.layers.0.experts.down_proj', sd)
        self.assertIn('model.language_model.layers.0.experts.gate_up_proj', sd)


class TestMissingDecoderStack(_MiniCheckpointMixin):
    def test_clear_error_when_no_layers_are_found(self):
        self.write_checkpoint({'model-00001-of-00001.safetensors': {
            'foo.bar.weight': torch.randn(4, 4),
        }})
        with self.assertRaises(ValueError) as ctx:
            split_and_save_layers(self.root)
        self.assertIn('decoder layers', str(ctx.exception))


try:
    import transformers  # noqa: F401
    _HAS_TRANSFORMERS = True
except ImportError:
    _HAS_TRANSFORMERS = False


@unittest.skipUnless(_HAS_TRANSFORMERS and os.environ.get('AIRLLM_TEST_TRANSFORMERS', '1') == '1',
                     'needs transformers (set AIRLLM_TEST_TRANSFORMERS=0 to skip anyway)')
class TestGemma4EndToEndOnCpu(unittest.TestCase):
    """Build a tiny real Gemma4ForConditionalGeneration, split it through the
    generic AirLLM path, instantiate it and run a forward pass on CPU."""

    def _tiny_gemma4_config(self):
        from transformers import Gemma4Config
        cfg = {
            'architectures': ['Gemma4ForConditionalGeneration'],
            'model_type': 'gemma4',
            'dtype': 'float32',
            'tie_word_embeddings': True,
            'boi_token_id': 256, 'eoi_token_id': 257, 'image_token_id': 258,
            'video_token_id': 259, 'boa_token_id': 260, 'eoa_token_index': 261,
            'audio_token_id': 262,
            'text_config': {
                'model_type': 'gemma4_text',
                'dtype': 'float32',
                'vocab_size': 512,
                'hidden_size': 64,
                'intermediate_size': 128,
                'num_hidden_layers': 2,
                'num_attention_heads': 4,
                'num_key_value_heads': 2,
                'num_global_key_value_heads': 2,
                'head_dim': 16,
                'global_head_dim': 32,
                'moe_intermediate_size': 32,
                'num_experts': 4,
                'top_k_experts': 2,
                'enable_moe_block': True,
                'max_position_embeddings': 256,
                'rms_norm_eps': 1e-06,
                'bos_token_id': 1,
                'eos_token_id': 2,
                'pad_token_id': 0,
                'tie_word_embeddings': True,
                'layer_types': ['full_attention', 'full_attention'],
                'hidden_activation': 'gelu_pytorch_tanh',
                'attention_k_eq_v': True,
                'use_bidirectional_attention': 'vision',
                'final_logit_softcapping': 30.0,
                'sliding_window': 128,
                'use_cache': True,
            },
            'vision_config': {
                'model_type': 'gemma4_vision',
                'dtype': 'float32',
                'hidden_size': 64,
                'intermediate_size': 128,
                'num_hidden_layers': 2,
                'num_attention_heads': 2,
                'num_key_value_heads': 2,
                'head_dim': 32,
                'global_head_dim': 32,
                'max_position_embeddings': 256,
                'patch_size': 16,
                'position_embedding_size': 640,
                'rms_norm_eps': 1e-06,
                'hidden_activation': 'gelu_pytorch_tanh',
                'pooling_kernel_size': 3,
                'standardize': True,
            },
        }
        return Gemma4Config(**cfg)

    def test_airllm_streams_a_nested_gemma4_checkpoint(self):
        from transformers import Gemma4ForConditionalGeneration

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        config = self._tiny_gemma4_config()
        model = Gemma4ForConditionalGeneration(config)
        state_dict = model.state_dict()
        # The real checkpoint ships no lm_head weights (tied to embed_tokens).
        state_dict = {k: v for k, v in state_dict.items() if not k.startswith('lm_head')}
        save_file({k: v.contiguous().to(torch.float32) for k, v in state_dict.items()},
                  str(root / 'model.safetensors'))
        config.save_pretrained(str(root))

        # A tiny tokenizer so AutoTokenizer.from_pretrained works offline.
        from tokenizers import Tokenizer, models, pre_tokenizers
        try:
            from transformers import PreTrainedTokenizerFast as _FastTok
        except ImportError:
            from transformers import PretrainedTokenizerFast as _FastTok  # transformers 5 name
        tok = Tokenizer(models.WordLevel(
            vocab={'<unk>': 0, '<s>': 1, '</s>': 2, 'hello': 3, 'world': 4, 'air': 5},
            unk_token='<unk>'))
        tok.pre_tokenizers = pre_tokenizers.Whitespace()
        _FastTok(tokenizer_object=tok, bos_token='<s>', eos_token='</s>').save_pretrained(str(root))

        from airllm.airllm_base import AirLLMBaseModel
        airllm_model = AirLLMBaseModel(str(root), device='cpu', dtype=torch.float32,
                                       prefetching=False, clean_memory_per_layer=False)

        # The splitter retargeted the generic names at the nested stack, and the
        # model wiring follows them.
        self.assertEqual(airllm_model.layer_names_dict['layer_prefix'],
                         'model.language_model.layers')
        self.assertEqual(len(airllm_model.layers), 1 + 2 + 1 + 1)  # embed+2 layers+norm+lm_head

        # The vision tower and projector were kept resident, not left on meta.
        vision_param = airllm_model.model.get_submodule('model.vision_tower')
        for p in vision_param.parameters():
            self.assertNotEqual(p.device.type, 'meta', 'vision tower stayed on meta')

        # A forward pass streams every decoder layer from the split shards.
        input_ids = torch.tensor([[3, 4, 5, 1]])
        with torch.no_grad():
            out = airllm_model.model(input_ids=input_ids)
        logits = out.logits if hasattr(out, 'logits') else out[0]
        self.assertEqual(tuple(logits.shape), (1, 4, 512))


if __name__ == '__main__':
    unittest.main(verbosity=2)

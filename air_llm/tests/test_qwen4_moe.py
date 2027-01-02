import tempfile
import unittest

import torch
from safetensors.torch import load_file, save_file

from airllm.airllm_qwen4_moe import AirLLMQwen4Moe
from airllm.auto_model import ARCH_OVERRIDES

try:
    from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
except ImportError:
    Qwen4MoeConfig = None

NUM_EXPERTS = 4


class TinyQwen4Moe(AirLLMQwen4Moe):
    """The tiny checkpoint ships no tokenizer, so skip loading one."""

    def get_tokenizer(self, hf_token=None):
        return None


def build_tiny_checkpoint(path):
    text = dict(
        vocab_size=300, hidden_size=64, num_hidden_layers=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        num_attention_heads=4, num_key_value_heads=2, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4,
        linear_key_head_dim=16, linear_value_head_dim=16,
        num_experts=NUM_EXPERTS, num_experts_per_tok=2,
        moe_intermediate_size=32, shared_expert_intermediate_size=32,
        hc_count=4, hc_lowrank=8,
        indexer_n_heads=2, indexer_kv_heads=1, indexer_head_dim=16,
        indexer_budget=8, indexer_compress_ratio=4,
        ple_layer_ids=[2], ple_embed_dim=64, ngram_size=3, heads_per_ngram=2,
        ngram_vocab_size_base=100, make_ngram_vocab_size_divisible_by=8, split_ngram_parts=4,
        rope_parameters={"rope_type": "default", "rope_theta": 10000000, "partial_rotary_factor": 0.25,
                         "mrope_interleaved": True, "mrope_section": [2, 1, 1]},
        bos_token_id=1, eos_token_id=2, tie_word_embeddings=False,
    )
    vision = dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)

    torch.manual_seed(0)
    config = Qwen4MoeConfig(text_config=text, vision_config=vision, tie_word_embeddings=False)
    Qwen4MoeForConditionalGeneration(config).float().save_pretrained(path)

    # The released checkpoint stores each layer's experts merged, but save_pretrained splits them.
    file = path + "/model.safetensors"
    weights = load_file(file)
    for prefix in sorted({k.split(".experts.")[0] + ".experts" for k in weights if ".experts." in k}):
        def stack(part):
            return torch.stack([weights.pop(f"{prefix}.{i}.{part}_proj.weight") for i in range(NUM_EXPERTS)])
        weights[prefix + ".gate_up_proj"] = torch.cat([stack("gate"), stack("up")], dim=1)
        weights[prefix + ".down_proj"] = stack("down")
    save_file(weights, file, metadata={"format": "pt"})


class TestQwen4Moe(unittest.TestCase):

    def test_architecture_is_registered(self):
        self.assertEqual(ARCH_OVERRIDES["Qwen4MoeForConditionalGeneration"], "AirLLMQwen4Moe")

    @unittest.skipIf(Qwen4MoeConfig is None, "transformers build has no qwen4_moe")
    def test_streamed_output_matches_transformers(self):
        # The n-gram table stays memory-mapped, and Windows cannot delete a file that is still open.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as path:
            build_tiny_checkpoint(path)
            normal = Qwen4MoeForConditionalGeneration.from_pretrained(path, dtype=torch.float32).eval()
            sliced = TinyQwen4Moe(path, device="cpu", dtype=torch.float32, clean_memory_per_layer=False)
            ids = torch.randint(3, 300, (1, 32))

            with torch.no_grad():
                expected = normal(input_ids=ids, use_cache=False).logits
                actual = sliced(input_ids=ids, use_cache=False).logits
            torch.testing.assert_close(actual, expected)

            expected = normal.generate(ids, max_new_tokens=8, do_sample=False)
            actual = sliced.generate(ids, max_new_tokens=8, do_sample=False)
            self.assertTrue(torch.equal(actual, expected))

            # The vision tower is loaded once and stays; the n-gram table never goes to the GPU.
            self.assertFalse(any(p.is_meta for p in sliced.model.model.visual.parameters()))
            self.assertIn("model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
                          sliced._cpu_resident_params)


if __name__ == "__main__":
    unittest.main()
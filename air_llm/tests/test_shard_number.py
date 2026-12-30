import unittest

from airllm.utils import _shard_number


class TestShardNumber(unittest.TestCase):
    def test_numbered_shards(self):
        self.assertEqual(_shard_number("model-00001-of-00003.safetensors"), 1)
        self.assertEqual(_shard_number("model-00003-of-00003.safetensors"), 3)
        self.assertEqual(_shard_number("pytorch_model-00002-of-00002.bin"), 2)

    def test_auxiliary_files_are_not_numbered_shards(self):
        self.assertIsNone(_shard_number("tensors/native-QB.safetensors"))
        self.assertIsNone(_shard_number("model.safetensors"))
        self.assertIsNone(_shard_number("tokenizer.json"))

    def test_mixed_index_last_shard(self):
        index = {
            "model.layers.0.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
            "model.layers.0.mlp.down_proj.weight": "tensors/native-QB.safetensors",
            "model.layers.1.self_attn.q_proj.weight": "model-00002-of-00002.safetensors",
        }
        nums = [n for k, v in index.items() if k.startswith("model.layers.0.")
                for n in [_shard_number(v)] if n is not None]
        self.assertEqual(max(nums), 1)


if __name__ == "__main__":
    unittest.main()

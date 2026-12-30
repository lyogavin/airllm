import unittest
from unittest.mock import patch

import torch

from airllm.airllm_base import AirLLMBaseModel
from airllm.airllm_qwen3_5 import AirLLMQwen3_5


class TinyVisionLanguageModel(torch.nn.Module):
    def __init__(self, load_resident):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.visual = torch.nn.Linear(1, 1, device='cpu' if load_resident else 'meta')

    def forward(self, input_ids=None, pixel_values=None, pixel_values_videos=None):
        if pixel_values is not None:
            return self.model.visual(pixel_values)
        if pixel_values_videos is not None:
            return self.model.visual(pixel_values_videos)
        return input_ids

    def generate(self, **kwargs):
        return self(**kwargs)


class TestQwenVisionOptOut(unittest.TestCase):
    def setUp(self):
        def init(base, model_path, *, load_resident=True):
            base.model = TinyVisionLanguageModel(load_resident)

        patcher = patch.object(AirLLMBaseModel, '__init__', autospec=True, side_effect=init)
        self.base_init = patcher.start()
        self.addCleanup(patcher.stop)

    def test_default_loads_vision_and_accepts_images(self):
        model = AirLLMQwen3_5('checkpoint')
        self.base_init.assert_called_once_with(model, 'checkpoint')
        self.assertEqual(model.model.model.visual.weight.device.type, 'cpu')
        self.assertEqual(model.generate(pixel_values=torch.ones(1, 1)).shape, (1, 1))

    def test_opt_out_leaves_vision_on_meta_and_still_accepts_text(self):
        model = AirLLMQwen3_5('checkpoint', disable_image_and_video_inputs=True)
        self.base_init.assert_called_once_with(model, 'checkpoint', load_resident=False)
        self.assertEqual(model.model.model.visual.weight.device.type, 'meta')
        tokens = torch.tensor([[1, 2]])
        self.assertIs(model.generate(input_ids=tokens), tokens)

    def test_opt_out_rejects_images_and_videos_before_the_tower_runs(self):
        model = AirLLMQwen3_5('checkpoint', disable_image_and_video_inputs=True)
        for field in ('pixel_values', 'pixel_values_videos'):
            for call in (model.generate, model.forward, model, model.model):
                with self.subTest(field=field, call=call):
                    with self.assertRaisesRegex(ValueError, 'Images and videos are disabled'):
                        call(**{field: torch.ones(1, 1)})

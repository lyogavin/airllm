import unittest
from unittest.mock import Mock

import torch

from airllm.airllm_base import AirLLMBaseModel


class TestBnbCompanionState(unittest.TestCase):
    def test_companion_names_are_deduplicated_without_swallowing_other_formats(self):
        keys = [
            'proj.weight.absmax',
            'proj.weight.nested_absmax',
            'proj.weight.nested_quant_map',
            'proj.weight.quant_map',
            'proj.weight.quant_state.bitsandbytes__nf4',
            'proj.weight',
            'other.weight.quant_state.bitsandbytes__fp4',
            'other.weight',
            'weight.absmax',
            'weight',
            'legacy.weight.4bit.absmax',
            'legacy.weight',
            'legacy8.weight.8bit.absmax',
            'legacy8.weight',
            'fp8.weight',
            'fp8.weight_scale_inv',
            'plain.weight_packed',
            'plain.weight.absmax_extra',
        ]
        model = AirLLMBaseModel.__new__(AirLLMBaseModel)
        self.assertEqual(model._param_names_from_state_dict(dict.fromkeys(keys)), [
            'proj.weight', 'other.weight', 'weight', 'legacy.weight', 'legacy8.weight',
            'fp8.weight', 'fp8.weight_scale_inv', 'plain.weight_packed', 'plain.weight.absmax_extra',
        ])

    def test_streaming_passes_companions_to_the_quantizer_without_resolving_them(self):
        model = AirLLMBaseModel.__new__(AirLLMBaseModel)
        model.model = torch.nn.Module()
        model.model.proj = torch.nn.Linear(2, 2, bias=False, device='meta')
        model.layer_names_dict = {}
        model.running_device = 'cpu'
        model.hf_quantizer = Mock()
        model.hf_quantizer.param_needs_quantization.side_effect = (
            lambda target, name: target.get_parameter(name) is model.model.proj.weight
        )
        state = {
            'proj.weight': torch.ones((2, 1), dtype=torch.uint8),
            'proj.weight.absmax': torch.tensor([2.0]),
            'proj.weight.quant_state.bitsandbytes__nf4': torch.tensor([1], dtype=torch.uint8),
        }

        self.assertEqual(model.move_layer_to_device(state), ['proj.weight'])

        model.hf_quantizer.param_needs_quantization.assert_called_once_with(model.model, 'proj.weight')
        model.hf_quantizer.create_quantized_param.assert_called_once_with(
            model.model, state['proj.weight'], 'proj.weight', 'cpu', state,
        )

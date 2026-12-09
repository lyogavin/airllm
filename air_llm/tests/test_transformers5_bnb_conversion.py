import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from airllm.airllm_base import AirLLMBaseModel


class TestTransformers5BnbConversion(unittest.TestCase):
    def setUp(self):
        self.model = AirLLMBaseModel.__new__(AirLLMBaseModel)
        self.model.model = torch.nn.Module()
        self.model.model.linear = torch.nn.Linear(2, 2, bias=False, device='meta')
        self.model.config = SimpleNamespace()
        self.model.running_device = 'cpu'
        self.packed = torch.ones((2, 1), dtype=torch.uint8)
        self.state = {
            'linear.weight': self.packed,
            'linear.weight.absmax': torch.tensor([2.0]),
            'linear.weight.quant_state.bitsandbytes__nf4': torch.tensor([1], dtype=torch.uint8),
            'other.weight.absmax': torch.tensor([3.0]),
        }
        self.result = torch.nn.Parameter(torch.ones(2, 2), requires_grad=False)
        self.operation = Mock()
        self.operation.convert.return_value = {'weight': self.result}
        self.converter = SimpleNamespace(
            source_patterns=['weight.absmax', 'weight.quant_state.bitsandbytes__nf4', 'weight'],
            target_patterns=['weight'],
            operations=[self.operation],
        )
        self.model.hf_quantizer = SimpleNamespace(get_weight_conversions=lambda: [self.converter])

    def test_conversion_receives_only_weight_and_its_companions_without_casting(self):
        self.model._create_quantized_param('linear.weight', self.state)

        (values,), kwargs = self.operation.convert.call_args
        self.assertEqual(set(values), set(self.converter.source_patterns))
        for key, (value,) in values.items():
            self.assertIs(value, self.state['linear.' + key])
        self.assertEqual(kwargs, dict(source_patterns=self.converter.source_patterns,
                                      target_patterns=['weight'], full_layer_name='linear.weight',
                                      model=self.model.model, config=self.model.config))
        self.assertIs(self.model.model.linear.weight, self.result)

    def test_legacy_quantizer_still_takes_precedence(self):
        legacy = Mock()
        self.model.hf_quantizer.create_quantized_param = legacy
        self.model._create_quantized_param('linear.weight', self.state)
        legacy.assert_called_once_with(self.model.model, self.packed, 'linear.weight', 'cpu', self.state)
        self.operation.convert.assert_not_called()

    def test_missing_state_fails_before_installing_raw_packed_weight(self):
        with self.assertRaisesRegex(RuntimeError, r'Missing quantization state.*linear.weight'):
            self.model._create_quantized_param('linear.weight', {'linear.weight': self.packed})
        self.assertEqual(self.model.model.linear.weight.device.type, 'meta')
        self.operation.convert.assert_not_called()

    def test_non_reconstructed_weights_use_existing_verbatim_path(self):
        self.model.layer_names_dict = {}
        self.model.running_dtype = torch.float16
        self.model.model.register_buffer('weight_packed', torch.empty_like(self.packed, device='meta'))
        self.model.hf_quantizer.param_needs_quantization = lambda *_: False

        self.assertEqual(self.model.move_layer_to_device({'weight_packed': self.packed}), ['weight_packed'])
        torch.testing.assert_close(self.model.model.weight_packed, self.packed)
        self.operation.convert.assert_not_called()

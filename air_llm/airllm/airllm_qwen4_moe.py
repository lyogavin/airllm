from .airllm_base import AirLLMBaseModel


class AirLLMQwen4Moe(AirLLMBaseModel):
    """Qwen4 MoE (``Qwen4MoeForConditionalGeneration``), e.g. Qwen4-35B-A3B."""

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.language_model.embed_tokens',
            'layer_prefix': 'model.language_model.layers',
            'norm': 'model.language_model.hyper_connection_mixer',
            'lm_head': 'lm_head',
            'resident': ['model.visual'],
            'cpu_resident_marker': 'ple.ple_embedding.ngram_embedding',
        }
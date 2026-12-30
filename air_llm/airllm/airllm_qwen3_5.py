from .airllm_base import AirLLMBaseModel


class AirLLMQwen3_5(AirLLMBaseModel):
    """Qwen3.5 / Qwen3.8 dense VL (``Qwen3_5ForConditionalGeneration``).

    Qwen3.8-27B is this architecture: a native vision-language wrapper whose decoder lives under
    ``model.language_model``, with a SigLIP-style tower at ``model.visual``. The language stack is
    a hybrid of Gated DeltaNet (linear attention) and Gated Attention, 64 layers, bf16, ~27B.

    Transformers ignores the checkpoint's ``mtp.*`` Multi-Token Prediction head
    (``_keys_to_ignore_on_load_unexpected``), so we do not stream or load it. The vision tower is
    kept resident by default. Pass ``disable_image_and_video_inputs=True`` for text-only
    inference to keep the tower on meta and reject calls that try to use it.

    Needs transformers 5.8+ (the class is in-tree; this repo ships no remote modeling code).
    Optional CUDA kernels ``fla`` / ``causal-conv1d`` speed up DeltaNet; transformers falls back
    to a PyTorch implementation when they are missing.
    """

    def __init__(self, *args, disable_image_and_video_inputs=False, **kwargs):
        if disable_image_and_video_inputs:
            kwargs['load_resident'] = False
        super().__init__(*args, **kwargs)
        if disable_image_and_video_inputs:
            # Both image and video features use this tower. Guard it directly so calls through
            # generate, forward, or the underlying HF model cannot execute its meta weights.
            self.model.get_submodule('model.visual').register_forward_pre_hook(self._reject_vision)

    @staticmethod
    def _reject_vision(module, args):
        raise ValueError('Images and videos are disabled by disable_image_and_video_inputs=True. '
                         'Reload the model without this option to use vision inputs.')

    def set_layer_names_dict(self):
        self.layer_names_dict = {
            'embed': 'model.language_model.embed_tokens',
            'layer_prefix': 'model.language_model.layers',
            'norm': 'model.language_model.norm',
            'lm_head': 'lm_head',
            'resident': [
                'model.visual',
            ],
        }

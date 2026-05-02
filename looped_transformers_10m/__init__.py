"""10M-class looped Transformer variants for Hugging Face Transformers.

Exports:
    LoopedTransformerConfig
    LoopedTransformerForCausalLM

Importing this package registers the config/model with AutoConfig and
AutoModelForCausalLM for local use.
"""

from .configuration_looped_transformer import LoopedTransformerConfig
from .modeling_looped_transformer import LoopedTransformerForCausalLM

try:
    from transformers import AutoConfig, AutoModelForCausalLM

    AutoConfig.register(LoopedTransformerConfig.model_type, LoopedTransformerConfig)
    AutoModelForCausalLM.register(LoopedTransformerConfig, LoopedTransformerForCausalLM)
except Exception:
    # Registration is a convenience. Direct class imports still work if a
    # particular transformers installation delays AutoClass imports.
    pass

__all__ = ["LoopedTransformerConfig", "LoopedTransformerForCausalLM"]

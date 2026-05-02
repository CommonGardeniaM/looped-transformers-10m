import torch

from looped_transformers_10m import (
    LoopedTransformerConfig,
    LoopedTransformerForCausalLM,
)


config = LoopedTransformerConfig(architecture="stable_hres")
model = LoopedTransformerForCausalLM(config)

input_ids = torch.randint(3, config.vocab_size, (2, 32))
out = model(input_ids=input_ids, labels=input_ids)
out.loss.backward()

print(out.loss)
print(out.logits)

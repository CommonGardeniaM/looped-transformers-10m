import torch
from looped_transformers_10m import LoopedTransformerConfig, LoopedTransformerForCausalLM

config = LoopedTransformerConfig(architecture="stable_hres")
model = LoopedTransformerForCausalLM(config)

input_ids = torch.randint(3, config.vocab_size, (1, 16))
out = model(input_ids=input_ids, labels=input_ids)
print(out.loss, out.logits)

out_4 = model(input_ids=input_ids)
print(out_4.logits.shape)

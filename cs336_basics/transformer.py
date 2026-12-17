import torch
import torch.nn as nn
from .embedding import Embedding
from .linear import Linear
from .rmsnorm import RMSNorm
from .rope import RoPE
from .transformer_block import TransformerBlock

class Transformer(nn.Module):
  def __init__(self, vocab_size: int, context_length: int, layers: int, d_model: int, heads: int, d_ff: int, rope: RoPE, device=None, dtype=None):
    super().__init__()
    self.vocab_size = vocab_size
    self.context_length = context_length
    self.layers = layers
    self.d_model = d_model
    self.heads = heads
    self.d_ff = d_ff
    self.embedding = Embedding(vocab_size, d_model, device=device, dtype=dtype)
    self.transformer_blocks = nn.ModuleList([TransformerBlock(d_model, heads, d_ff, rope, device=device, dtype=dtype) for i in range(layers)])
    self.ffn_prenorm = RMSNorm(d_model, device=device, dtype=dtype)
    self.ffn = Linear(d_model, vocab_size, device=device, dtype=dtype)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    token_positions = torch.arange(x.shape[-1], device=x.device)
    x = self.embedding(x)
    for transformer_block in self.transformer_blocks:
      x = transformer_block(x, token_positions)
    return self.ffn(self.ffn_prenorm(x))


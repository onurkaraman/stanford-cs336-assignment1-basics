import torch
import torch.nn as nn
from .multi_head_self_attention import MultiHeadSelfAttention
from .rmsnorm import RMSNorm
from .rope import RoPE
from .swiglu import SwiGLU

class TransformerBlock(nn.Module):
  def __init__(self, d_model: int, heads: int, d_ff: int, rope: RoPE, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    self.multi_head_self_attention_with_rope = MultiHeadSelfAttention(d_model, heads, rope, device, dtype)
    self.attention_prenorm = RMSNorm(d_model, device=device, dtype=dtype)
    self.ffn_prenorm = RMSNorm(d_model, device=device, dtype=dtype)
    self.ffn = SwiGLU(d_model, d_ff, device=device, dtype=dtype)

  def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    x = x + self.multi_head_self_attention_with_rope(self.attention_prenorm(x), token_positions)
    return x + self.ffn(self.ffn_prenorm(x))

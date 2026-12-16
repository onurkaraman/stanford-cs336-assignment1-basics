import torch
import torch.nn as nn
from .linear import Linear
from .scaled_dot_product_attention import scaled_dot_product_attention
from einops import rearrange

class MultiHeadSelfAttention(nn.Module):
  """
  Multi-head self attention splits the query, key, and value weights into H heads and runs attention
  on these heads in parallel.

  Multi-head self attention is more expressive than single-head self attention:
  - with single-head attention, a single attention head produces only one attention distribution per token,
    forcing different types of relationships to compete within the same weighted sum.
  - with multi-head attention, we can attend to different positions in different representation subspaces
    simultaneously, preserving distinct information until combining it.
  """
  def __init__(self, d_model: int, heads: int, rope=None, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    assert d_model % heads == 0
    self.heads = heads
    self.wo = Linear(d_model, d_model, dtype=dtype, device=device)
    self.wq = Linear(d_model, d_model, dtype=dtype, device=device)
    self.wk = Linear(d_model, d_model, dtype=dtype, device=device)
    self.wv = Linear(d_model, d_model, dtype=dtype, device=device)
    self.rope = rope

  def forward(self, x: torch.Tensor, token_positions: torch.Tensor = None) -> torch.Tensor:
    """
    x: (..., sequence_length, d_model)
    wo: (d_model, d_model)
    wq: (d_model, d_model)
    wk: (d_model, d_model)
    wv: (d_model, d_model)
    wq(x): (..., sequence_length, d_model)
    wk(x): (..., sequence_length, d_model)
    wv(x): (..., sequence_length, d_model)
    wqx_heads: (..., heads, sequence_length, d_k)
    wkx_heads: (..., heads, sequence_length, d_k)
    wvx_heads: (..., heads, sequence_length, d_v)
    casual mask: (sequence_length, sequence_length)
    """
    wqx_heads = rearrange(self.wq(x), '... sequence_length (heads d_k) -> ... heads sequence_length d_k', heads=self.heads)
    wkx_heads = rearrange(self.wk(x), '... sequence_length (heads d_k) -> ... heads sequence_length d_k', heads=self.heads)
    wvx_heads = rearrange(self.wv(x), '... sequence_length (heads d_v) -> ... heads sequence_length d_v', heads=self.heads)
    if self.rope != None and token_positions != None:
      wqx_heads = self.rope(wqx_heads, token_positions)
      wkx_heads = self.rope(wkx_heads, token_positions)
    sequence_length = x.shape[-2]
    causal_mask = ~torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=x.device), diagonal=1)
    # attention: (..., heads, sequence_length, d_v)
    attention = scaled_dot_product_attention(wqx_heads, wkx_heads, wvx_heads, causal_mask)
    # attention rearranged: (..., sequence_length, d_model)
    attention_rearranged = rearrange(attention, '... heads sequence_length d_v -> ... sequence_length (heads d_v)')
    return self.wo(attention_rearranged)

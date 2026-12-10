import torch
import torch.nn as nn

class Embedding(nn.Module):
  """
  Embedding maps token ids into embedding vectors of dimension d_model with a
  lookup on learned weights.

  This embedding module transforms the tokens into embedding vectors which later gets fed into
  the transformer blocks.
  """
  def __init__(self, vocab_size: int, d_model: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    w = torch.empty(vocab_size, d_model, dtype=dtype, device=device)
    nn.init.trunc_normal_(w, mean=0.0, std=1, a = -3, b = 3)
    self.w = nn.Parameter(w)

  def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
    """
    w: (vocab_size, d_model)
    token_ids: (...,)
    forward: (..., d_model)
    """
    return self.w[token_ids]

import torch
import torch.nn as nn

class RMSNorm(nn.Module):
  """
  RMSNorm implements root mean square layer normalization using a learnable gain parameter g.

  RMSNorm is used:
  - before attention in each transformer block
  - before the feed-forward network in each transformer block
  - before the final lm head in the transformer
  """
  def __init__(self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    self.d_model = d_model
    self.eps = eps
    g = torch.ones(d_model, dtype=dtype, device=device)
    self.g = nn.Parameter(g)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    g: d_model
    x: (..., d_model)
    return: (..., d_model)
    """
    in_dtype = x.dtype
    x = x.to(torch.float32)
    # Use keepdim=True to make rms: (..., 1)
    # instead of rms: (...,)
    #
    # This allows pytorch to broadcast rms to (..., d_model)
    # so that we can do an elementwise divide with x * self.g to get
    # result: (..., d_model)
    rms = ((torch.sum(x**2, dim=-1,keepdim=True) / self.d_model) + self.eps) ** 0.5
    result = x * self.g / rms
    return result.to(in_dtype)

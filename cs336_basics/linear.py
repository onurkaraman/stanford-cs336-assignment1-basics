import torch
import torch.nn as nn

class Linear(nn.Module):
  """
  Linear transformation without a bias.
  """
  def __init__(self, d_in: int, d_out: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    w = torch.empty(d_out, d_in, dtype=dtype, device=device)
    std = (2 / (d_in + d_out))**0.5
    nn.init.trunc_normal_(w, mean=0.0, std=std, a = -3*std, b = 3*std)
    self.w = nn.Parameter(w)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    W: (d_out, d_in)
    x: (..., d_in)
    return: (..., d_out)
    """
    return x @ self.w.T

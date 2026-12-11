import torch
import torch.nn as nn
from .linear import Linear

def silu(x: torch.Tensor) -> torch.Tensor:
  return x * torch.sigmoid(x)

class SwiGLU(nn.Module):
  """
  SwiGLU is used as the feed-forward network that's used after attention within each transformer block.

  It's comprised of two parts:
  - SiLU (Sigmoid Linear Unit): offers smooth, differentiable, non-zero gradients that avoid dead neurons
  - GLU (Gated Linear Unit): lets the network dynamically control which features pass through based on the input

  SwiGLU is used instead of ReLU which:
  - has a sharp corner (non-differentiable) at 0 causing optimization instability
  - has zero gradient for x < 0 causing dead neurons
  """
  def __init__(self, d_model: int, d_ff: int, device: torch.device | None = None, dtype: torch.dtype | None = None):
    super().__init__()
    self.w1 = Linear(d_model, d_ff, dtype=dtype, device=device)
    self.w2 = Linear(d_ff, d_model, dtype=dtype, device=device)
    self.w3 = Linear(d_model, d_ff, dtype=dtype, device=device)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    """
    x: (...,)
    return: (...,)
    """
    return self.w2(silu(self.w1(x)) * self.w3(x))

import torch

def softmax(x: torch.Tensor, i: int) -> torch.Tensor:
  # subtract the max from x for numerical stability
  normalized = x - torch.max(x, dim=i, keepdim=True).values
  exp = torch.exp(normalized)
  return exp / exp.sum(dim=i, keepdim=True)

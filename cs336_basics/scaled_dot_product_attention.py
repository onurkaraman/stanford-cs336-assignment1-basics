import torch
from .softmax import softmax

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
  """
  q: (batch_size, ..., sequence_length, d_k)
  k: (batch_size, ..., sequence_length, d_k)
  v: (batch_size, ..., sequence_length, d_v)
  mask: (sequence_length, sequence_length)
  return: (batch_size, ..., sequence_length, d_v)
  """
  d_k = q.shape[-1]
  denominator = d_k ** 0.5
  # inner: (batch_size, ..., sequence_length, sequence_length)
  inner = q @ k.transpose(-2, -1) / denominator
  if mask is not None:
    inner = inner.masked_fill(~mask, float('-inf'))
  return softmax(inner, -1) @ v

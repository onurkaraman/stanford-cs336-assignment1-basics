import torch
from .softmax import softmax

def scaled_dot_product_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
  """
  Attention is a mechanism for transforming embeddings into contextual embeddings. It adds context to each token based
  on the surrounding tokens.

  Each row in Q, K, and V represents a token in the context window, while each column represents some feature. The cells
  represent the level of activation each feature has on that token.

  The abstractions:
  - Query (Q): what this token is looking for
  - Key   (K): what this token advertises about itself, to be matched against
  - Value (V): what this token passes along if it's attended to

  These properties aren't hardcoded in any way, but attention is designed with these
  three matrices such that these properties emerge during training.

  Attention is made up of five steps:
  1. computing scores
  2. scaling the scores
  3. applying the mask
  4. computing the weights
  5. computing the weighted average of values

  1. Computing Scores
  ===================
  Recall that:
  - dot product of two vectors is a means of measuring the similarity of two vectors.
  - given matmul C = A @ B, cell C_ij is a dot product of A_i,: and B_:,j

  So Q @ K.T is just taking the dot product of all the queries and keys, meaning we're
  computing the similarity of each query with each key.

  2. Scaling the Scores
  =====================
  We scale the scores down by sqrt(d_k) to make attention work better with higher dimensions.

  Without this scaling, as we increase d_k:
  - the score variance grows
  - softmax acts more like a one-hot distribution with one weight near 1 and everything else near 0
  - softmax curve tails are nearly flat at slope ~0, making it harder for gradient updates to propagate

  3. Applying the Mask
  ====================
  We apply a mask on the scores to erase information during training that decode wouldn't know
  about yet during inference.

  4. Computing the Weights
  ========================
  We take a softmax to get a probability distribution of the similarities computed earlier.

  These weights have dimensions (sequence_length, sequence_length).

  Each row i represents how much token i attends to each token.

  5. Computing the Weighted Average of Values
  ===========================================
  matmul the resulting weights with V to get a weighted average of values.

  Each row i represents token i's weighted average of all the rows of V.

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

import torch
import torch.nn as nn
from einops import einsum, rearrange

class RoPE(nn.Module):
  """
  RoPE (Rotary Positional Embedding) is a technique for incorporating relative positional information during attention
  in transformer blocks.

  RoPE replaces positional embedding techniques like SPE (Sinusoidal Positional Encoding) that directly add
  absolute position information to the input token embeddings before the first transformer block.

  SPE had some problems that are solved with RoPE:
  1. absolute position information: absolute positional embeddings fed into the transformer blocks make it hard for
     attention to extract relative position information.
     - RoPE instead rotates each query and key by an angle proportional to their absolute positions after Q and K
       projection but before attention in the transformer block:
       - q_m' = R_m q_m
       - k_n' = R_n k_n
     - Their dot product cancels out absolute positions and leaves only relative positions:
       - q_m'.T @ k_n' = q_m.T @ R_m.T @ R_n @ k_n = q_m.T @ R_(n-m) @ k_n
     - This relies on two properties of rotations in a fixed plane:
       - composing them adds angles: R_a @ R_b = R_(a+b)
       - the transpose is the inverse: R_m.T = R_(-m)
  2. lack of translation invariance: a pair of tokens can have a wildly different attention score at (i, j) vs (i+c, j+c)
     - RoPE doesn't see a difference in the relative position when pairs of tokens are translated. This makes
       RoPE better suited for learning position-independent relationships.
  3. entanglement of fundamentally different signals (semantics vs. position): SPE literally does x' = x + p, allowing
     semantics and position to interfere in the same signal. This changes both magnitude and direction.
     - RoPE rotates the queries and keys but doesn't change their magnitude.
  4. signal dilution: SPE's single injection point prior to any of the transformer blocks gets washed out as the signal
     goes through more transformer blocks.
     - RoPE is explicitly used on the queries and keys in each of the transformer blocks.

  Disjoint Pairs
  ==============
  RoPE chooses disjoint pairs of dimensions. Why:
  1. rotations happens on a plane. A plane spans two dimensions.
  2. rotations in disjoint planes commute: important for preserving Rm.T @ Rn rotating theta_n - theta_m
    - Overlapping rotations generally don't commute and don't preserve relative positions.
  3. Efficiency: O(d) vs O(d^2): all combinations of pairs would be quadratic.

  Frequencies
  ===========
  RoPE also gives each pair of dimensions a different frequency. Since RoPE is applied after the learned query
  and key projections but before attention, the different frequencies gives us a chance to route different
  semantic features to different frequency subspaces. This routing is possible since Wq and Wk are dense matrices
  that can mix, move, combine info across dimensions. For example:
    x = [x1, x2, x3, x4].T
    W_q = [[0 0 1 0]
           [0 0 0 1]
           [1 0 0 0]
           [0 1 0 0]]
    q = W_q * x = [x3, x4, x1, x2].T

  Here we see that the learned W_q figured out that:
  - x3 and x4 should be a high-frequency pair for precise local syntactic relationships.
  - x1 and x2 should be a low-frequency pair long-range or relatively position-insensitive semantic relationships.

  Why Q and K but not V
  =====================
  Q and K determine where to look: routing
  W_q and W_k are learned to try to get Q KT to highlight semantic similarity and relative distance.
  The rotation matrices from Q and K multiply during Q KT to get the relative distance between Q and K.

  V determines what gets passed along: content
  By the time we get to V, the absolute positions have already been canceled out from Q KT and we're just left with
  relative positions. There are no remaining rotation matrices left, so rotating V would leave nothing to cancel out
  the absolute positioning with.
  """
  def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
    assert d_k % 2 == 0
    super().__init__()
    numerators = torch.arange(max_seq_len, dtype=torch.float, device=device)
    denominators = theta ** (2 * torch.arange(d_k // 2, device=device) / d_k)
    # angles computes every combination of position and frequency
    # equivalent to: angles[i, k] = numerators[i] * (1/denominators)[k]
    # row i represents a position
    # column k represents a frequency
    angles = einsum(numerators, 1 / denominators, 'max_seq_len, dimension_pairs -> max_seq_len dimension_pairs')
    self.register_buffer('cosines', torch.cos(angles), persistent=False)
    self.register_buffer('sines', torch.sin(angles), persistent=False)

  def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
    """
    x: (..., sequence_length, d_k)
    token_positions: (..., sequence_length)
    return: (..., sequence_length, d_k)
    """
    cosines = self.cosines[token_positions]
    sines = self.sines[token_positions]
    paired = rearrange(x, '... (dk1 dk2) -> ... dk1 dk2', dk2=2)
    x1 = paired[...,-2]
    x2 = paired[...,-1]
    x1rot = x1*cosines - x2*sines
    x2rot = x1*sines + x2*cosines
    rot = torch.stack([x1rot, x2rot], dim=-1)
    return rearrange(rot, '... dk1 dk2 -> ... (dk1 dk2)')

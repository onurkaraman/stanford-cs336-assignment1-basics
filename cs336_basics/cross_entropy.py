import torch

def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
  """
  cross-entropy loss is a measure of how inaccurate a predicted probability distribution
  is from the true probability distribution.

  For computing the loss at i, predicted logits o_i, and actual result y_i, cross entropy loss is computed as:
  loss_i = -log(softmax(o_i)[y_(i+1)])

  To see how we get here, let's start with a simplified scenario: Binary Cross Entropy.

  Binary Cross Entropy (BCE)
  ==========================
  With BCE, there are only two possible outcomes that we're trying to classify: 0 or 1.

  Suppose y=1:
  ------------
  - if our prediction is y'=0: we want a high loss
  - if our prediction is y'=1: we want a low loss

  We can model this as:
  loss = -log(y')

  Suppose y=0:
  ------------
  - if our prediction is y'=0: we want a low loss
  - if our prediction is y'=1: we want a high loss

  We can model this as:
  loss = -log(1 - y')

  But we don't want to conditionally apply different equations when y=0 vs y=1.
  We want to express this cleanly as one equation that we can differentiate:
  loss_i = -y_i * log(y'_i) - (1 - y_i) * log(1 - y'_i)

  With the above equation:
  - y_i=1 zeros out the right side, leaving us with loss = -log(y'_i)
  - y_i=0 zeros out the left side, leaving us with loss = -log (1 - y'_i)

  Cross-Entropy
  =============
  What if we wanted to generalize the BCE loss to allow for more than two outcomes?
  We can rewrite BCE in terms of:
  - y0 + y1 = 1 aka y1 = (1 - y0)
  - y0' + y1' = 1 aka y1' = (1 - y0')

  loss_i = -y0_i * log(y0'_i) - y1_i * log(y1'_i)

  With more terms, we just have:
  loss_i = -sum(yj_i * log(yj'_i))

  Since next-token prediction has a single known correct answer during training,
  we find that all of these yj_i terms are 0 except one, causing all the terms
  to erase to 0 except one term, just as what happened in BCE.

  So we're left with:
  loss_i = -log(yJ'_i) for some J among the j

  yJ'_i is just a predicted probability at i, which we compute with:
  yJ'_i = softmax(o_i)[y_(i+1)]

  Which gives us:
  loss_i = -log(softmax(o_i)[y_(i+1)])
  loss = mean(loss_i)

  inputs: (..., vocab_size)
  targets: (...) # same ... as inputs
  return: () # scalar
  """
  # flattened_inputs: (N, vocab_size)
  flattened_inputs = inputs.reshape(-1, inputs.shape[-1])
  # flattened_targets: (N,)
  flattened_targets = targets.reshape(-1)
  # shifted_inputs: (N, vocab_size)
  shifted_iputs = flattened_inputs - torch.max(flattened_inputs, dim=-1, keepdim=True).values
  exp = torch.exp(shifted_iputs)
  # loss_i = -log(softmax(o_i)[y_(i+1)])
  # = -log(exp(o_i)[y_(i+1)] / sum(exp(o_i)[j]))
  # = -(log(exp(o_i)[y_(i+1)]) - log(sum(exp(o_i)[j])))
  # = log(sum(exp(o_i)[j])) - log(exp(o_i)[y_(i+1)])
  # = log(sum(exp(o_i)[j])) - (o_i)[y_(i+1)]
  return torch.mean(torch.log(exp.sum(dim=-1)) - shifted_iputs[torch.arange(flattened_targets.shape[0], device=targets.device), flattened_targets])

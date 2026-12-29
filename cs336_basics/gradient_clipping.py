from collections.abc import Iterable
import torch

def gradient_clipping(parameters: Iterable[torch.nn.Parameter], max_l2_norm: float):
  """
  Gradient clipping helps stabilize training when we have large gradients.

  We apply this limit after the backward pass but before the optimizer step.
  """
  gradients_squared = 0
  parameter_list = list(parameters)
  with torch.no_grad():
    for parameter in parameter_list:
      if parameter.grad is not None:
        gradients_squared += torch.sum(parameter.grad**2)
    l2_norm = gradients_squared**0.5
    if l2_norm > max_l2_norm:
      for parameter in parameter_list:
        if parameter.grad is not None:
          parameter.grad *= max_l2_norm / (l2_norm + 1e-6)

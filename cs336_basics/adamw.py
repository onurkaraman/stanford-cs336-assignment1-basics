import torch

class AdamW(torch.optim.Optimizer):
  """
  AdamW is an optimizer for training language models, like stochastic gradient descent (SGD).
  """
  def __init__(self, params, lr, betas, weight_decay, eps):
    defaults = {'lr': lr, 'betas': betas, 'weight_decay': weight_decay, 'eps': eps}
    super().__init__(params, defaults)

  def step(self):
    for group in self.param_groups:
      lr = group['lr']
      betas = group['betas']
      weight_decay = group['weight_decay']
      eps = group['eps']
      for param in group['params']:
        if param.grad is None:
          continue
        state = self.state[param]
        if state.get('m') is None:
          state['m'] = torch.zeros_like(param)
          state['v'] = torch.zeros_like(param)
        m = state.get('m')
        v = state.get('v')
        t = state.get('t', 1)
        grad = param.grad
        adjusted_learning_rate = lr * ((1 - (betas[1]**t))**0.5) / (1 - (betas[0]**t))
        m = betas[0] * m + (1 - betas[0]) * grad
        v = betas[1] * v + (1 - betas[1]) * (grad**2)
        with torch.no_grad():
          param -= lr * weight_decay * param
          param -= adjusted_learning_rate * m / (eps + (v**0.5))
        state['m'] = m
        state['v'] = v
        state['t'] = t + 1

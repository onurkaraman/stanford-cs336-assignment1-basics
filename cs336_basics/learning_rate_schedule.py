import math

def cosine_annealing_schedule(iteration: int,
                              max_learning_rate: float,
                              min_learning_rate: float,
                              warmup_iters: int,
                              cosine_cycle_iters: int):
  if iteration < warmup_iters:
    return iteration * max_learning_rate / warmup_iters
  if iteration > cosine_cycle_iters:
    return min_learning_rate
  return min_learning_rate + 0.5 * (max_learning_rate - min_learning_rate) * (1 + math.cos(math.pi * ((iteration - warmup_iters) / (cosine_cycle_iters - warmup_iters))))

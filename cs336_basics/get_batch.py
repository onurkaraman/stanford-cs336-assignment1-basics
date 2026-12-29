import numpy
import numpy.typing as npt
import torch

def get_batch(dataset: npt.NDArray, batch_size: int, context_length: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
  start_indices = numpy.random.randint(0, dataset.shape[0] - context_length, size=batch_size)
  start_indices = start_indices[:, numpy.newaxis] # (batch_size,) to (batch_size, 1)
  indices = start_indices + numpy.arange(context_length) # (batch_size, context_length) due to broadcast rules
  samples = dataset[indices]
  next_samples = dataset[indices+1]
  torch_samples = torch.from_numpy(samples).to(device=device, dtype=torch.long)
  torch_next_samples = torch.from_numpy(next_samples).to(device=device, dtype=torch.long)
  return (torch_samples, torch_next_samples)

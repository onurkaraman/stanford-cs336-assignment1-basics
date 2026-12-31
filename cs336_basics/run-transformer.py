import argparse
import torch
from cs336_basics.adamw import AdamW
from cs336_basics.checkpointing import load_checkpoint
from cs336_basics.constants import END_OF_TEXT_STR
from cs336_basics.rope import RoPE
from cs336_basics.softmax import softmax
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.transformer import Transformer

def top_p_filter(probabilities: torch.Tensor, top_p: float) -> torch.Tensor:
  sorted_values, sorted_indices = torch.sort(probabilities, descending=True, dim=-1)
  cumulative_probabilities = torch.cumsum(sorted_values, dim=-1)
  sorted_indices_to_remove = cumulative_probabilities >= top_p
  sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
  sorted_indices_to_remove[..., 0] = False
  filtered_values = sorted_values.masked_fill(sorted_indices_to_remove, 0)
  normalized_filtered_values = filtered_values / torch.sum(filtered_values)
  restored_probabilities = torch.zeros_like(probabilities).scatter(dim=-1, index=sorted_indices, src=normalized_filtered_values)
  return restored_probabilities

def decode(transformer: torch.nn.Module, prompt: list[int], max_tokens: int, temperature: float, top_p: float, eos_token_id: int, device) -> list[int]:
  transformer.eval() # set transformer to eval mode: turn off training
  with torch.inference_mode():
    token_count = 0
    result = []
    prompt = prompt.copy()
    while max_tokens == -1 or token_count < max_tokens:
      token_sequence = torch.tensor([prompt[-transformer.context_length:]], device=device)
      # token_sequence is just a sigle-entry batch, so the transformer batch dimension is just size 1. pick the first.
      # then pick the last entry to get the vocab probability distribution of the full sequence length we know of so far.
      output = transformer(token_sequence)[0, -1]
      if temperature == 0:
        next_token = torch.argmax(output).item()
      else:
        distribution = softmax(output / temperature, -1)
        top_p_distribution = top_p_filter(distribution, top_p)
        next_token = torch.multinomial(top_p_distribution, num_samples=1).item()
      if next_token == eos_token_id:
        return result
      prompt.append(next_token)
      result.append(next_token)
      token_count += 1
    return result

def valid_temperature(value: str) -> float:
  temperature = float(value)
  if temperature < 0:
    raise argparse.ArgumentTypeError(f"{value} is not a valid temperature. Must be non-negative")
  return temperature

def valid_top_p(value: str) -> float:
  top_p = float(value)
  if top_p <= 0 or top_p > 1:
    raise argparse.ArgumentTypeError(f"{value} is not a valid top_p. Must be within range (0, 1]")
  return top_p

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='transformer decode runner', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  required_args = parser.add_argument_group('Required Arguments')
  required_args.add_argument('--checkpoint-path', type=str, required=True, help='Path for saved model and optimizer states')
  required_args.add_argument('--model-config-path', type=str, required=True, help='Path for saved model configs')
  required_args.add_argument('--vocab-path', type=str, required=True, help='Path of vocab data')
  required_args.add_argument('--merges-path', type=str, required=True, help='Path of merges data')
  required_args.add_argument('--prompt', type=str, required=True, help='Prompt to generate text from')
  model_args = parser.add_argument_group('Model Arguments')
  model_args.add_argument('--max-tokens', type=int, default=-1, help='Max tokens to be generated. -1 means keep going until we hit {END_OF_TEXT_STR}')
  model_args.add_argument('--temperature', type=valid_temperature, default=1.0, help='Temperature to scale the predicted next token')
  model_args.add_argument('--top-p', type=valid_top_p, default=1.0, help='Top-p applied to nucleus sampling')
  args = parser.parse_args()
  model_configs = torch.load(args.model_config_path)

  d_model = model_configs['d_model']
  num_heads = model_configs['num_heads']
  rope_theta = model_configs['rope_theta']
  context_length = model_configs['context_length']
  device = model_configs['device']
  vocab_size = model_configs['vocab_size']
  num_layers = model_configs['num_layers']
  d_ff = model_configs['d_ff']
  scheduler_max_learning_rate = model_configs['scheduler_max_learning_rate']
  adamw_b1 = model_configs['adamw_b1']
  adamw_b2 = model_configs['adamw_b2']
  adamw_weight_decay = model_configs['adamw_weight_decay']
  adamw_eps = model_configs['adamw_eps']

  d_k = d_model // num_heads
  rope = RoPE(rope_theta, d_k, context_length, device=device)
  transformer = Transformer(vocab_size, context_length, num_layers, d_model, num_heads, d_ff, rope, device=device)
  optimizer = AdamW(transformer.parameters(), lr=scheduler_max_learning_rate, betas=(adamw_b1, adamw_b2), weight_decay=adamw_weight_decay, eps=adamw_eps)
  load_checkpoint(args.checkpoint_path, transformer, optimizer)

  special_tokens = [END_OF_TEXT_STR]
  tokenizer = Tokenizer.from_files(args.vocab_path, args.merges_path, special_tokens)
  tokenized_prompt = tokenizer.encode(args.prompt)
  end_of_text_token_id = tokenizer.encode(END_OF_TEXT_STR)[0]
  response = decode(transformer, tokenized_prompt, args.max_tokens, args.temperature, args.top_p, end_of_text_token_id, device=device)
  print(tokenizer.decode(response))

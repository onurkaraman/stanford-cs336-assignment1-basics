import argparse
import numpy
import torch
from cs336_basics.adamw import AdamW
from cs336_basics.checkpointing import save_checkpoint, load_checkpoint
from cs336_basics.cross_entropy import cross_entropy
from cs336_basics.get_batch import get_batch
from cs336_basics.gradient_clipping import gradient_clipping
from cs336_basics.learning_rate_schedule import cosine_annealing_schedule
from cs336_basics.rope import RoPE
from cs336_basics.transformer import Transformer

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='transformer training runner', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  required_args = parser.add_argument_group('Required Arguments')
  required_args.add_argument('--training-data-path', type=str, required=True, help='Path of pretokenized training data')
  required_args.add_argument('--validation-data-path', type=str, required=True, help='Path of pretokenized validation data')
  required_args.add_argument('--checkpoint-path', type=str, required=True, help='Path for saved model and optimizer states')
  required_args.add_argument('--model-config-path', type=str, required=True, help='Path for saved model configs')
  model_args = parser.add_argument_group('Model Arguments')
  model_args.add_argument('--vocab-size', type=int, default=10000, help='Number of tokens in the vocabulary')
  model_args.add_argument('--context-length', type=int, default=256, help='Context length window')
  model_args.add_argument('--d-model', type=int, default=512, help='Model dimensions')
  model_args.add_argument('--batch-size', type=int, default=16, help='Training sequences per training step')
  model_args.add_argument('--num-layers', type=int, default=4, help='Number of transformer blocks')
  model_args.add_argument('--num-heads', type=int, default=16, help='Number of heads in multi-head attention')
  model_args.add_argument('--d-ff', type=int, default=1344, help='Feedforward dimensions')
  model_args.add_argument('--device', choices=['cpu', 'cuda', 'mps'], default='mps', help='Where to run computation')
  model_args.add_argument('--rope-theta', type=float, default=10000, help='Rope theta')
  optimizer_args = parser.add_argument_group('Optimizer Arguments')
  optimizer_args.add_argument('--max-steps', type=int, default=512, help='Total number of optimzer runs')
  optimizer_args.add_argument('--adamw-b1', type=float, default=0.9, help='b1')
  optimizer_args.add_argument('--adamw-b2', type=float, default=0.999, help='b2')
  optimizer_args.add_argument('--adamw-weight-decay', type=float, default=0.01, help='weight decay')
  optimizer_args.add_argument('--adamw-eps', type=float, default=1e-8, help='epsilon')
  optimizer_args.add_argument('--gradient-clipping-max-l2-norm', type=float, default=1.0, help='max l2 norm')
  scheduler_args = parser.add_argument_group('Scheduler Arguments')
  scheduler_args.add_argument('--scheduler-min-learning-rate', type=float, default=1e-4, help='Min learning rate')
  scheduler_args.add_argument('--scheduler-max-learning-rate', type=float, default=1e-3, help='Max learning rate')
  scheduler_args.add_argument('--scheduler-warmup-iterations', type=int, default=100, help='Warmup iteations')
  eval_args = parser.add_argument_group('Eval Arguments')
  eval_args.add_argument('--log-interval', type=int, default=10, help='How frequently to log metrics')
  eval_args.add_argument('--eval-interval', type=int, default=100, help='How frequently to run validations')
  eval_args.add_argument('--eval-batches', type=int, default=10, help='Number of batches used to run validations')
  checkpoint_args = parser.add_argument_group('Checkpoint Arguments')
  checkpoint_args.add_argument('--checkpoint-interval', type=int, default=100, help='How frequently to save checkpoints')
  checkpoint_args.add_argument('--checkpoint-resume-from', type=str, default=None, help='Checkpoint to resume from')
  args = parser.parse_args()

  d_k = args.d_model // args.num_heads
  rope = RoPE(args.rope_theta, d_k, args.context_length, device=args.device)
  transformer = Transformer(args.vocab_size, args.context_length, args.num_layers, args.d_model, args.num_heads, args.d_ff, rope, device=args.device)
  optimizer = AdamW(transformer.parameters(), lr=args.scheduler_max_learning_rate, betas=(args.adamw_b1, args.adamw_b2), weight_decay=args.adamw_weight_decay, eps=args.adamw_eps)

  total_parameters = (2 * args.vocab_size * args.d_model) + args.d_model + (args.num_layers * ((4 * args.d_model * args.d_model) + (2 * args.d_model) + (3 * args.d_model * args.d_ff)))
  print(f'param count: {total_parameters}')
  start_step = 0
  if args.checkpoint_resume_from is not None:
    start_step = load_checkpoint(args.checkpoint_resume_from, transformer, optimizer)

  training_dataset = numpy.memmap(args.training_data_path, dtype=numpy.uint16, mode="r")
  validation_dataset = numpy.memmap(args.validation_data_path, dtype=numpy.uint16, mode="r")
  for step in range(start_step, args.max_steps):
    (inputs, targets) = get_batch(training_dataset, args.batch_size, args.context_length, args.device)
    optimizer.zero_grad()
    predicted = transformer(inputs)
    loss = cross_entropy(predicted, targets)
    loss.backward()
    gradient_clipping(transformer.parameters(), args.gradient_clipping_max_l2_norm)
    adamw_learning_rate = cosine_annealing_schedule(step, args.scheduler_max_learning_rate, args.scheduler_min_learning_rate, args.scheduler_warmup_iterations, args.max_steps)
    for group in optimizer.param_groups:
      group['lr'] = adamw_learning_rate
    optimizer.step()
    if step % args.log_interval == 0:
      print(f'step: {step}, loss: {loss}')
    if step % args.eval_interval == 0:
      transformer.eval()
      validation_loss = 0
      with torch.inference_mode():
        for _ in range(args.eval_batches):
          (validation_inputs, validation_targets) = get_batch(validation_dataset, args.batch_size, args.context_length, args.device)
          validation_predicted = transformer(validation_inputs)
          validation_loss += cross_entropy(validation_predicted, validation_targets)
      validation_loss = validation_loss / args.eval_batches
      print(f'validation step: {step}, loss: {validation_loss}')
      transformer.train()
    if (step + 1) % args.checkpoint_interval == 0:
      save_checkpoint(transformer, optimizer, step+1, args.checkpoint_path)
  save_checkpoint(transformer, optimizer, args.max_steps, args.checkpoint_path)
  model_configs = dict()
  model_configs['d_model'] = args.d_model
  model_configs['num_heads'] = args.num_heads
  model_configs['rope_theta'] = args.rope_theta
  model_configs['context_length'] = args.context_length
  model_configs['device'] = args.device
  model_configs['vocab_size'] = args.vocab_size
  model_configs['num_layers'] = args.num_layers
  model_configs['d_ff'] = args.d_ff
  model_configs['scheduler_max_learning_rate'] = args.scheduler_max_learning_rate
  model_configs['adamw_b1'] = args.adamw_b1
  model_configs['adamw_b2'] = args.adamw_b2
  model_configs['adamw_weight_decay'] = args.adamw_weight_decay
  model_configs['adamw_eps'] = args.adamw_eps
  torch.save(model_configs, args.model_config_path)

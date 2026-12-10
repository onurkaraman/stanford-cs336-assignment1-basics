import logging
import time
from tokenizer import train_bpe, Tokenizer
from cs336_basics.constants import END_OF_TEXT_STR

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s [%(levelname)s] [%(name)s] %(message)s',
  datefmt='%Y-%m-%d %H:%M:%S'
)

logger = logging.getLogger(__name__)

def run_experiments(training_dataset_filepath, validation_dataset_filepath, token_count, samples):
  special_tokens = [END_OF_TEXT_STR]
  vocab, merges = train_bpe(training_dataset_filepath, token_count, special_tokens)
  tokenizer = Tokenizer(vocab, merges, special_tokens)
  with open(validation_dataset_filepath) as f:
    validation_dataset = f.readlines()
  sampled_validation_dataset = validation_dataset[:samples]
  sampled_validation_dataset_size_in_bytes = len(''.join(sampled_validation_dataset).encode('utf-8'))
  start_time = time.perf_counter()
  tokenized_sampled_validation_dataset = tokenizer.encode_iterable(sampled_validation_dataset)
  sampled_validation_dataset_token_count = len(list(tokenized_sampled_validation_dataset))
  end_time = time.perf_counter()
  execution_time = end_time - start_time
  bytes_per_token = sampled_validation_dataset_size_in_bytes / sampled_validation_dataset_token_count
  bytes_per_second = sampled_validation_dataset_size_in_bytes / execution_time
  tokens_per_second = sampled_validation_dataset_token_count / execution_time
  logger.info(f'training dataset: {training_dataset_filepath}')
  logger.info(f'sampled validation set: {validation_dataset_filepath}')
  logger.info(f'samples: {samples}')
  logger.info(f'sampled validation dataset size in bytes: {sampled_validation_dataset_size_in_bytes}')
  logger.info(f'sampled validation dataset token count: {sampled_validation_dataset_token_count}')
  logger.info(f'compression ratio (bytes/token): {bytes_per_token}')
  logger.info(f'bytes-per-second: {bytes_per_second}')
  logger.info(f'tokens-per-second: {tokens_per_second}')


if __name__ == "__main__":
  run_experiments('data/TinyStoriesV2-GPT4-train.txt', 'data/TinyStoriesV2-GPT4-valid.txt', 10000, 100)
  logger.info(f'====')
  run_experiments('data/TinyStoriesV2-GPT4-train.txt', 'data/owt_valid.txt', 10000, 100)

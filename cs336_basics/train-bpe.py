import argparse
import json
import logging
from cs336_basics.tokenizer import train_bpe
from cs336_basics.constants import END_OF_TEXT_STR

logging.basicConfig(
  level=logging.INFO,
  format='%(asctime)s [%(levelname)s] [%(name)s] %(message)s',
  datefmt='%Y-%m-%d %H:%M:%S'
)

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='train bpe', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  required_args = parser.add_argument_group('Required Arguments')
  required_args.add_argument('--input-path', type=str, required=True, help='Path of input data')
  required_args.add_argument('--output-path', type=str, required=True, help='Path prefix of output vocab and merges')
  required_args.add_argument('--vocab-size', type=int, required=True, help='Vocab size')
  args = parser.parse_args()

  special_tokens = [END_OF_TEXT_STR]
  (vocab, merges) = train_bpe(args.input_path, args.vocab_size, special_tokens)
  with open(args.output_path+'.vocab', 'w', encoding='utf-8') as vocab_file:
    hex_vocab = {token_id: token.hex() for (token_id, token) in vocab.items()}
    json.dump(hex_vocab, vocab_file)
  with open(args.output_path+'.merges', 'w', encoding='utf-8') as merges_file:
    hex_merges = [(left.hex(), right.hex()) for (left, right) in merges]
    json.dump(hex_merges, merges_file)

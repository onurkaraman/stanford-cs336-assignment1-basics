import argparse
from collections.abc import Iterator
import numpy
from cs336_basics.tokenizer import Tokenizer
from cs336_basics.constants import END_OF_TEXT_STR

def document_parse(input_path: str, special_token_bytes: bytes) -> Iterator[str]:
  if not special_token_bytes:
    raise ValueError("Special token cannot be empty")

  buffer = bytearray()
  read_size = 4096

  with open(input_path, 'rb') as file:
    while chunk := file.read(read_size):
      buffer.extend(chunk)

      while True:
        found_at = buffer.find(special_token_bytes)
        if found_at == -1:
          break

        end = found_at + len(special_token_bytes)
        document = bytes(buffer[:end])
        del buffer[:end]

        yield document.decode('utf-8')

  # Handle any remaining text after the last delimiter
  if buffer:
    yield buffer.decode('utf-8')

if __name__ == '__main__':
  parser = argparse.ArgumentParser(description='tokenizer', formatter_class=argparse.ArgumentDefaultsHelpFormatter)
  required_args = parser.add_argument_group('Required Arguments')
  required_args.add_argument('--input-path', type=str, required=True, help='Path of input data')
  required_args.add_argument('--vocab-path', type=str, required=True, help='Path of vocab dictionary')
  required_args.add_argument('--merges-path', type=str, required=True, help='Path of merges list')
  required_args.add_argument('--output-path', type=str, required=True, help='Path of output tokenized dataset')
  args = parser.parse_args()

  special_tokens = [END_OF_TEXT_STR]
  special_token_bytes = special_tokens[0].encode('utf-8')
  tokenizer = Tokenizer.from_files(args.vocab_path, args.merges_path, special_tokens)
  with open(args.output_path, 'ab') as output_file:
    for document in document_parse(args.input_path, special_token_bytes):
      tokens = tokenizer.encode(document)
      encoded_tokens = numpy.array(tokens, dtype=numpy.uint16)
      encoded_tokens.tofile(output_file)

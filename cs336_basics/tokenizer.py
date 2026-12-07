import logging
import regex as re
from cs336_basics.constants import END_OF_TEXT_BYTES

PRETOKEN_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

logger = logging.getLogger(__name__)

def _replace_all(needle, haystack, r):
  result = []
  i = 0
  len_needle = len(needle)
  len_haystack = len(haystack)
  while i < len_haystack:
    if i + len_needle <= len_haystack and haystack[i:i+len_needle] == needle:
      result.append(r)
      i += len_needle
    else:
      result.append(haystack[i])
      i += 1
  return tuple(result)

def train_bpe(input_path: str, vocab_size: int, special_tokens: list[str]) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
  """
    Args:
      input path: Path to a text file with BPE tokenizer training data
      vocab_size: A positive integer that defines the maximum final vocabulary size (including the initial byte
                  vocabulary, vocabulary items produced from merging, and any special tokens).
      special_tokens: A list of strings to add to the vocabulary. During training, treat them as hard boundaries that
                      prevent merges across their spans, but do not include them when computing merge statistics.
    Returns:
      vocab: The tokenizer vocabulary, a mapping from int (token ID in the vocabulary) to bytes (token bytes).
      merges: A list of BPE merges produced from training. Each list item is a tuple of bytes (<token1>, <token2>),
              representing that <token1> was merged with <token2>. The merges should be ordered by order of creation
  """
  vocab_index = 0
  vocab = dict()
  merges = list()
  logger.info('training bpe tokenizer')
  logger.info('initialize vocabulary with all the bytes (0 - 255)')
  for i in range(256):
    vocab[vocab_index] = i.to_bytes(1)
    vocab_index += 1

  logger.info('counting the pretokens')
  vocab_size -= len(special_tokens)
  with open(input_path, 'rb') as f:
    dataset = f.read().decode("utf-8", errors="ignore")
  special_token_pattern = '|'.join(map(re.escape, special_tokens))
  documents = re.split(special_token_pattern, dataset) if len(special_tokens) > 0 else [dataset]
  pretoken_counts = dict()
  for document in documents:
    for match in re.finditer(PRETOKEN_PATTERN, document):
      pretoken = tuple(match.group().encode('utf-8'))
      pretoken_counts[pretoken] = pretoken_counts.get(pretoken, 0) + 1

  logger.info('merging')
  pairwise_counts = dict()
  pair_to_pretokens = dict()
  for pretoken, count in pretoken_counts.items():
    for pair in zip(pretoken, pretoken[1:]):
      pretoken_set = pair_to_pretokens.get(pair, set())
      pretoken_set.add(pretoken)
      pair_to_pretokens[pair] = pretoken_set
      pairwise_counts[pair] = pairwise_counts.get(pair, 0) + count
  while len(vocab) < vocab_size and pairwise_counts:
    max_pair = max(pairwise_counts, key=lambda pair: (pairwise_counts[pair], vocab[pair[0]], vocab[pair[1]]))
    left = vocab[max_pair[0]]
    right = vocab[max_pair[1]]
    merges.append((left, right))
    vocab[vocab_index] = left+right

    impacted_pretokens = list(pair_to_pretokens[max_pair])
    for pretoken in impacted_pretokens:
      count = pretoken_counts.pop(pretoken)

      pretoken_pairs = list(zip(pretoken, pretoken[1:]))
      for pretoken_pair in pretoken_pairs:
        pairwise_counts[pretoken_pair] -= count
        if pairwise_counts[pretoken_pair] == 0:
          pairwise_counts.pop(pretoken_pair)
      for pretoken_pair in set(pretoken_pairs):
        pair_to_pretokens[pretoken_pair].remove(pretoken)
        if not pair_to_pretokens[pretoken_pair]:
          pair_to_pretokens.pop(pretoken_pair)

      updated_pretoken = _replace_all(max_pair, pretoken, vocab_index)
      pretoken_counts[updated_pretoken] = pretoken_counts.get(updated_pretoken, 0) + count

      for pair in zip(updated_pretoken, updated_pretoken[1:]):
        pairwise_counts[pair] = pairwise_counts.get(pair, 0) + count
        pretoken_set = pair_to_pretokens.get(pair, set())
        pretoken_set.add(updated_pretoken)
        pair_to_pretokens[pair] = pretoken_set
    vocab_index += 1

  logger.info('initialize vocabulary with all the special tokens')
  for special_token in special_tokens:
    vocab[vocab_index] = special_token.encode('utf-8')
    vocab_index += 1

  logger.info('finished training bpe tokenizer')
  return (vocab, merges)

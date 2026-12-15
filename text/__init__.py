"""Text-to-ID and ID-to-text conversion utilities."""

from text import cleaners
from text.symbols import symbols


# Mappings from symbol to numeric ID and vice versa:
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
_id_to_symbol = {i: s for i, s in enumerate(symbols)}


def find_unsupported_symbols(text, cleaner_names=None):
  """Return a sorted list of unique characters in text missing from symbols."""
  if cleaner_names:
    text = _clean_text(text, cleaner_names)
  return sorted({ch for ch in text if ch not in _symbol_to_id})


def text_to_sequence(text, cleaner_names):
  """Converts a string of text to a sequence of IDs corresponding to symbols."""
  clean_text = _clean_text(text, cleaner_names)
  return cleaned_text_to_sequence(clean_text)


def cleaned_text_to_sequence(cleaned_text):
  """Converts already-cleaned text to a sequence of symbol IDs."""
  sequence = []
  for symbol in cleaned_text:
    symbol_id = _symbol_to_id.get(symbol)
    if symbol_id is None:
      raise ValueError(
          f"Unsupported symbol {symbol!r} (U+{ord(symbol):04X}) in text: {cleaned_text!r}"
      )
    sequence.append(symbol_id)
  return sequence


def sequence_to_text(sequence):
  """Converts a sequence of IDs back to a string."""
  result = []
  for symbol_id in sequence:
    s = _id_to_symbol.get(symbol_id)
    if s is None:
      raise ValueError(f"Unknown symbol ID: {symbol_id}")
    result.append(s)
  return "".join(result)


def _clean_text(text, cleaner_names):
  for name in cleaner_names:
    cleaner = getattr(cleaners, name, None)
    if cleaner is None:
      raise ValueError(f"Unknown cleaner: {name!r}")
    text = cleaner(text)
  return text

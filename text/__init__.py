"""Text-to-ID and ID-to-text conversion utilities."""

# The cleaning functions
from text import cleaners
# The character list
from text.symbols import symbols


# Mappings from symbol to numeric ID and vice versa:
# Table: character to number
_symbol_to_id = {s: i for i, s in enumerate(symbols)}
# Table: number to character
_id_to_symbol = {i: s for i, s in enumerate(symbols)}


# Lists characters the model does not know
def find_unsupported_symbols(text, cleaner_names=None):
  """Return a sorted list of unique characters in text missing from symbols."""
  # If cleaning is wanted
  if cleaner_names:
    # Clean first
    text = _clean_text(text, cleaner_names)
  # Unknown ones
  return sorted({ch for ch in text if ch not in _symbol_to_id})


# Text to numbers
def text_to_sequence(text, cleaner_names):
  """Converts a string of text to a sequence of IDs corresponding to symbols."""
  # Clean the text
  clean_text = _clean_text(text, cleaner_names)
  # Convert it
  return cleaned_text_to_sequence(clean_text)


# Clean text to numbers
def cleaned_text_to_sequence(cleaned_text):
  """Converts already-cleaned text to a sequence of symbol IDs."""
  # Result list
  sequence = []
  # Each character
  for symbol in cleaned_text:
    # Find its number
    symbol_id = _symbol_to_id.get(symbol)
    # If unknown
    if symbol_id is None:
      # Stop and show it
      raise ValueError(
          f"Unsupported symbol {symbol!r} (U+{ord(symbol):04X}) in text: {cleaned_text!r}"
      )
    # Add the number
    sequence.append(symbol_id)
  # Give the list
  return sequence


# Numbers back to text
def sequence_to_text(sequence):
  """Converts a sequence of IDs back to a string."""
  # Result
  result = []
  # Each number
  for symbol_id in sequence:
    # Find the character
    s = _id_to_symbol.get(symbol_id)
    # If unknown
    if s is None:
      # Stop
      raise ValueError(f"Unknown symbol ID: {symbol_id}")
    # Add it
    result.append(s)
  # Join into one text
  return "".join(result)


# Applies the cleaners
def _clean_text(text, cleaner_names):
  # Each cleaner name
  for name in cleaner_names:
    # Find the function
    cleaner = getattr(cleaners, name, None)
    # If it does not exist
    if cleaner is None:
      # Stop
      raise ValueError(f"Unknown cleaner: {name!r}")
    # Apply it
    text = cleaner(text)
  # Give the clean text
  return text

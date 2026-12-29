"""Text cleaners for VITS, including native Amharic/Ethiopic cleaning."""

# Text patterns
import re
# Unicode tools
import unicodedata

# Number and short form expansion
from text.amharic_numbers import expand_amharic


# Many spaces
_whitespace_re = re.compile(r"\s+")
# Invisible characters
_invisible_re = re.compile(r"[\ufeff\u200b\u200c\u200d]")

# Makes many spaces into one
def collapse_whitespace(text: str) -> str:
  # Replace and trim
  return re.sub(_whitespace_re, " ", text).strip()


# CLEANS AMHARIC TEXT before training and speaking
def amharic_cleaners(text: str) -> str:
  """Clean Amharic/Ethiopic text while preserving Ethiopic script and punctuation.

  - Applies Unicode NFC normalization.
  - Strips BOM and zero-width invisible characters.
  - Lowercases only ASCII A-Z characters (never alters Ethiopic characters).
  - Spells out numbers and common abbreviations in Amharic words.
  - Normalizes whitespace without transliteration or English phonemization.
  """
  # Must be text
  if not isinstance(text, str):
    # Stop if not
    raise TypeError(f"Expected str for text, got {type(text).__name__}")
  # Same letter, one single code
  text = unicodedata.normalize("NFC", text)
  # Delete invisible characters
  text = _invisible_re.sub("", text)
  # Numbers and short forms become words
  text = expand_amharic(text)
  # Small letters for English A-Z only
  text = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in text)
  # Fix spaces
  text = collapse_whitespace(text)
  # Give the clean text
  return text

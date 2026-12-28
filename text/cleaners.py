"""Text cleaners for VITS, including native Amharic/Ethiopic cleaning."""

import re
import unicodedata

from text.amharic_numbers import expand_amharic


_whitespace_re = re.compile(r"\s+")
_invisible_re = re.compile(r"[\ufeff\u200b\u200c\u200d]")

def collapse_whitespace(text: str) -> str:
  return re.sub(_whitespace_re, " ", text).strip()


def amharic_cleaners(text: str) -> str:
  """Clean Amharic/Ethiopic text while preserving Ethiopic script and punctuation.

  - Applies Unicode NFC normalization.
  - Strips BOM and zero-width invisible characters.
  - Lowercases only ASCII A-Z characters (never alters Ethiopic characters).
  - Spells out numbers and common abbreviations in Amharic words.
  - Normalizes whitespace without transliteration or English phonemization.
  """
  if not isinstance(text, str):
    raise TypeError(f"Expected str for text, got {type(text).__name__}")
  text = unicodedata.normalize("NFC", text)
  text = _invisible_re.sub("", text)
  text = expand_amharic(text)
  text = "".join(ch.lower() if "A" <= ch <= "Z" else ch for ch in text)
  text = collapse_whitespace(text)
  return text

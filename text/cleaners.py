"""Text cleaners for VITS, including native Amharic/Ethiopic cleaning."""

import re
import unicodedata

from text.amharic_numbers import expand_amharic


_whitespace_re = re.compile(r"\s+")
_invisible_re = re.compile(r"[\ufeff\u200b\u200c\u200d]")

_abbreviations = [
    (re.compile(r"\b%s\." % x[0], re.IGNORECASE), x[1])
    for x in [
        ("mrs", "misess"),
        ("mr", "mister"),
        ("dr", "doctor"),
        ("st", "saint"),
        ("co", "company"),
        ("jr", "junior"),
        ("maj", "major"),
        ("gen", "general"),
        ("drs", "doctors"),
        ("rev", "reverend"),
        ("lt", "lieutenant"),
        ("hon", "honorable"),
        ("sgt", "sergeant"),
        ("capt", "captain"),
        ("esq", "esquire"),
        ("ltd", "limited"),
        ("col", "colonel"),
        ("ft", "fort"),
    ]
]


def expand_abbreviations(text: str) -> str:
  for regex, replacement in _abbreviations:
    text = re.sub(regex, replacement, text)
  return text


def lowercase(text: str) -> str:
  return text.lower()


def collapse_whitespace(text: str) -> str:
  return re.sub(_whitespace_re, " ", text).strip()


def convert_to_ascii(text: str) -> str:
  from unidecode import unidecode
  return unidecode(text)


def basic_cleaners(text: str) -> str:
  """Basic pipeline that lowercases and collapses whitespace without transliteration."""
  text = lowercase(text)
  text = collapse_whitespace(text)
  return text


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


def transliteration_cleaners(text: str) -> str:
  """Pipeline for non-English text that transliterates to ASCII."""
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = collapse_whitespace(text)
  return text


def english_cleaners(text: str) -> str:
  """Pipeline for English text, including abbreviation expansion."""
  from phonemizer import phonemize
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  phonemes = phonemize(text, language="en-us", backend="espeak", strip=True)
  phonemes = collapse_whitespace(phonemes)
  return phonemes


def english_cleaners2(text: str) -> str:
  """Pipeline for English text, including abbreviation expansion + punctuation + stress."""
  from phonemizer import phonemize
  text = convert_to_ascii(text)
  text = lowercase(text)
  text = expand_abbreviations(text)
  phonemes = phonemize(
      text,
      language="en-us",
      backend="espeak",
      strip=True,
      preserve_punctuation=True,
      with_stress=True,
  )
  phonemes = collapse_whitespace(phonemes)
  return phonemes

"""Spell out numbers and common abbreviations in Amharic words."""

import re

_UNITS = ["ዜሮ", "አንድ", "ሁለት", "ሶስት", "አራት", "አምስት", "ስድስት", "ሰባት", "ስምንት", "ዘጠኝ"]
_TENS = ["", "አስር", "ሃያ", "ሰላሳ", "አርባ", "ሃምሳ", "ስልሳ", "ሰባ", "ሰማንያ", "ዘጠና"]
_SCALES = [(10**9, "ቢሊዮን"), (10**6, "ሚሊዮን"), (1000, "ሺህ"), (100, "መቶ")]

# Ordinals change the last letter of the number word (አምስት -> አምስተኛ).
_ORDINALS = {
    "ዜሮ": "ዜሮኛ", "አንድ": "አንደኛ", "ሁለት": "ሁለተኛ", "ሶስት": "ሶስተኛ", "አራት": "አራተኛ",
    "አምስት": "አምስተኛ", "ስድስት": "ስድስተኛ", "ሰባት": "ሰባተኛ", "ስምንት": "ስምንተኛ",
    "ዘጠኝ": "ዘጠነኛ", "አስር": "አስረኛ", "ሺህ": "ሺኛ", "ሚሊዮን": "ሚሊዮነኛ", "ቢሊዮን": "ቢሊዮነኛ",
}

_ABBREVIATIONS = [
    (r"ዓ\.\s?ም\.?", "ዓመተ ምህረት"),
    (r"ዓ\.\s?ዓ\.?", "ዓመተ ዓለም"),
    (r"ዶ/ር", "ዶክተር"),
    (r"ፕ/ር", "ፕሮፌሰር"),
    (r"ወ/ሮ", "ወይዘሮ"),
    (r"ወ/ሪት", "ወይዘሪት"),
    (r"ጠ/ሚ(?:/ር)?", "ጠቅላይ ሚኒስትር"),
    (r"ት/ቤት", "ትምህርት ቤት"),
    (r"ክ/ከተማ", "ክፍለ ከተማ"),
]

_ETHIOPIC_DIGITS = {chr(0x1369 + i): i + 1 for i in range(9)}  # ፩-፱
_ETHIOPIC_DIGITS.update({chr(0x1372 + i): (i + 1) * 10 for i in range(9)})  # ፲-፺
_ETHIOPIC_RE = re.compile("[\u1369-\u137c]+")
_NUMBER_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s?%)?(ኛ)?")


def number_to_words(n: int) -> str:
  if n < 10:
    return _UNITS[n]
  if n < 100:
    tens, unit = divmod(n, 10)
    if unit == 0:
      return _TENS[tens]
    return f"{'አስራ' if tens == 1 else _TENS[tens]} {_UNITS[unit]}"
  for value, name in _SCALES:
    if n >= value:
      count, rest = divmod(n, value)
      words = f"{number_to_words(count)} {name}"
      return f"{words} {number_to_words(rest)}" if rest else words


def _digits_one_by_one(digits: str) -> str:
  return " ".join(_UNITS[int(d)] for d in digits)


def _ordinal(words: str) -> str:
  head, _, last = words.rpartition(" ")
  return f"{head} {_ORDINALS.get(last, last + 'ኛ')}".strip()


def _expand_number(match: "re.Match") -> str:
  integer, fraction, percent, ordinal = match.groups()
  digits = integer.replace(",", "")
  # Phone numbers, codes and very long runs are read digit by digit.
  if (len(digits) > 1 and digits[0] == "0") or len(digits) > 12:
    words = _digits_one_by_one(digits)
  else:
    words = number_to_words(int(digits))
  if fraction:
    words += " ነጥብ " + _digits_one_by_one(fraction[1:])
  if ordinal:
    words = _ordinal(words)
  if percent:
    words += " በመቶ"
  return words


def _expand_ethiopic(match: "re.Match") -> str:
  """Convert an Ethiopic numeral (e.g. ፳፻፲፯ = 2017) to Arabic digits."""
  total = hundreds = current = 0
  for ch in match.group():
    if ch == "፻":
      hundreds += (current or 1) * 100
      current = 0
    elif ch == "፼":
      total = (total + hundreds + current or 1) * 10000
      hundreds = current = 0
    else:
      current += _ETHIOPIC_DIGITS[ch]
  return str(total + hundreds + current)


def expand_amharic(text: str) -> str:
  for pattern, words in _ABBREVIATIONS:
    text = re.sub(pattern, words, text)
  text = _ETHIOPIC_RE.sub(_expand_ethiopic, text)
  return _NUMBER_RE.sub(_expand_number, text)

"""Spell out numbers and common abbreviations in Amharic words."""

# Text patterns
import re

# Words for 0 to 9
_UNITS = ["ዜሮ", "አንድ", "ሁለት", "ሶስት", "አራት", "አምስት", "ስድስት", "ሰባት", "ስምንት", "ዘጠኝ"]
# Words for tens
_TENS = ["", "አስር", "ሃያ", "ሰላሳ", "አርባ", "ሃምሳ", "ስልሳ", "ሰባ", "ሰማንያ", "ዘጠና"]
# Words for billion, million, thousand, hundred
_SCALES = [(10**9, "ቢሊዮን"), (10**6, "ሚሊዮን"), (1000, "ሺህ"), (100, "መቶ")]

# Ordinals change the last letter of the number word (አምስት -> አምስተኛ).
# Words for first, second, ...
_ORDINALS = {
    "ዜሮ": "ዜሮኛ", "አንድ": "አንደኛ", "ሁለት": "ሁለተኛ", "ሶስት": "ሶስተኛ", "አራት": "አራተኛ",
    "አምስት": "አምስተኛ", "ስድስት": "ስድስተኛ", "ሰባት": "ሰባተኛ", "ስምንት": "ስምንተኛ",
    "ዘጠኝ": "ዘጠነኛ", "አስር": "አስረኛ", "ሺህ": "ሺኛ", "ሚሊዮን": "ሚሊዮነኛ", "ቢሊዮን": "ቢሊዮነኛ",
}

# Short forms and their full words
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

# Ethiopic digits 1 to 9
_ETHIOPIC_DIGITS = {chr(0x1369 + i): i + 1 for i in range(9)}  # ፩-፱
# Ethiopic tens 10 to 90
_ETHIOPIC_DIGITS.update({chr(0x1372 + i): (i + 1) * 10 for i in range(9)})  # ፲-፺
# Pattern to find Ethiopic numbers
_ETHIOPIC_RE = re.compile("[\u1369-\u137c]+")
# Pattern to find normal numbers (with commas, decimals, percent)
_NUMBER_RE = re.compile(r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\s?%)?(ኛ)?")


# Number to Amharic words
def number_to_words(n: int) -> str:
  # 0 to 9
  if n < 10:
    # From the list
    return _UNITS[n]
  # 10 to 99
  if n < 100:
    # Tens and ones
    tens, unit = divmod(n, 10)
    # If no ones
    if unit == 0:
      # Just the tens word
      return _TENS[tens]
    # Both words (11-19 use a special form)
    return f"{'አስራ' if tens == 1 else _TENS[tens]} {_UNITS[unit]}"
  # 100 and more
  for value, name in _SCALES:
    # Find the biggest unit
    if n >= value:
      # How many, and the rest
      count, rest = divmod(n, value)
      # Words for this part
      words = f"{number_to_words(count)} {name}"
      # Add the rest
      return f"{words} {number_to_words(rest)}" if rest else words


# Read digits one by one
def _digits_one_by_one(digits: str) -> str:
  # Join them
  return " ".join(_UNITS[int(d)] for d in digits)


# Makes "first, second"
def _ordinal(words: str) -> str:
  # Split off the last word
  head, _, last = words.rpartition(" ")
  # Change only the last word
  return f"{head} {_ORDINALS.get(last, last + 'ኛ')}".strip()


# Changes one found number
def _expand_number(match: "re.Match") -> str:
  # Its parts
  integer, fraction, percent, ordinal = match.groups()
  # Remove commas
  digits = integer.replace(",", "")
  # Phone numbers, codes and very long runs are read digit by digit.
  # Leading zero or very long (like a phone number)
  if (len(digits) > 1 and digits[0] == "0") or len(digits) > 12:
    # Read digit by digit
    words = _digits_one_by_one(digits)
  # Otherwise
  else:
    # Read as a number
    words = number_to_words(int(digits))
  # If there is a decimal part
  if fraction:
    # Say "point" and the digits
    words += " ነጥብ " + _digits_one_by_one(fraction[1:])
  # If ordinal
  if ordinal:
    # Change it
    words = _ordinal(words)
  # If percent
  if percent:
    # Add "percent"
    words += " በመቶ"
  # Give the words
  return words


# Changes an Ethiopic numeral
def _expand_ethiopic(match: "re.Match") -> str:
  """Convert an Ethiopic numeral (e.g. ፳፻፲፯ = 2017) to Arabic digits."""
  # Running totals
  total = hundreds = current = 0
  # Each symbol
  for ch in match.group():
    # The hundred sign
    if ch == "፻":
      # Multiply by 100
      hundreds += (current or 1) * 100
      # Reset
      current = 0
    # The ten thousand sign
    elif ch == "፼":
      # Multiply by 10000
      total = (total + hundreds + current or 1) * 10000
      # Reset
      hundreds = current = 0
    # A digit
    else:
      # Add it
      current += _ETHIOPIC_DIGITS[ch]
  # Give normal digits
  return str(total + hundreds + current)


# Main function
def expand_amharic(text: str) -> str:
  # Each short form
  for pattern, words in _ABBREVIATIONS:
    # Replace it
    text = re.sub(pattern, words, text)
  # Change Ethiopic numbers
  text = _ETHIOPIC_RE.sub(_expand_ethiopic, text)
  # Change normal numbers into words
  return _NUMBER_RE.sub(_expand_number, text)

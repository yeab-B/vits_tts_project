"""Validate Amharic dataset transcripts, symbol coverage, and speaker counts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_amharic_dataset import detect_columns, discover_csv_file
from text import find_unsupported_symbols, sequence_to_text, text_to_sequence
from text.cleaners import amharic_cleaners
from text.symbols import PAD_ID, SPACE_ID, symbols


def validate_dataset_text(
    dataset_dir: Path,
    csv_file: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
  csv_path = discover_csv_file(dataset_dir, csv_file)
  with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if not reader.fieldnames:
      raise ValueError(f"Empty CSV header in {csv_path}")
    speaker_col, audio_col, text_col = detect_columns(reader.fieldnames)
    rows = list(reader)

  char_freq: Counter = Counter()
  unsupported_freq: Counter = Counter()
  speaker_counts: Counter = Counter()
  empty_count = 0
  round_trip_failures = 0

  for row in rows:
    spk = (row.get(speaker_col) or "spk0").strip() if speaker_col else "spk0"
    speaker_counts[spk] += 1
    raw = row.get(text_col) or ""
    cleaned = amharic_cleaners(raw)
    if not cleaned:
      empty_count += 1
      continue
    for ch in cleaned:
      char_freq[ch] += 1
    bad = find_unsupported_symbols(cleaned)
    if bad:
      for ch in bad:
        unsupported_freq[ch] += 1
    else:
      seq = text_to_sequence(cleaned, ["amharic_cleaners"])
      if sequence_to_text(seq) != cleaned:
        round_trip_failures += 1

  report = {
      "csv_file": str(csv_path),
      "total_rows": len(rows),
      "empty_transcripts": empty_count,
      "unique_speakers_in_csv": len(speaker_counts),
      "symbol_inventory_size": len(symbols),
      "pad_id": PAD_ID,
      "space_id": SPACE_ID,
      "unique_characters_in_dataset": len(char_freq),
      "unsupported_character_count": len(unsupported_freq),
      "unsupported_characters": {
          f"{ch} (U+{ord(ch):04X})": cnt for ch, cnt in unsupported_freq.most_common()
      },
      "round_trip_failures": round_trip_failures,
      "top_30_characters": {
          f"{ch} (U+{ord(ch):04X})": cnt for ch, cnt in char_freq.most_common(30)
      },
  }

  if output_path is not None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

  return report


def main() -> None:
  parser = argparse.ArgumentParser(description="Validate Amharic transcripts and generate report.")
  parser.add_argument("--dataset-dir", default=str(PROJECT_ROOT / "amharic_dataset"))
  parser.add_argument("--csv-file", default=None)
  parser.add_argument("--output", default=str(PROJECT_ROOT / "reports" / "amharic_text_validation.json"))
  args = parser.parse_args()

  report = validate_dataset_text(Path(args.dataset_dir), args.csv_file, Path(args.output))
  print(
      f"[OK] Validated {report['total_rows']} rows in {report['csv_file']}: "
      f"speakers={report['unique_speakers_in_csv']}, "
      f"unique_chars={report['unique_characters_in_dataset']}, "
      f"unsupported={report['unsupported_character_count']}, "
      f"round_trip_failures={report['round_trip_failures']}"
  )


if __name__ == "__main__":
  main()

"""Validate Amharic dataset transcripts, symbol coverage, and speaker counts."""

# Command line options
import argparse
# Counting
from collections import Counter
# CSV tables
import csv
# JSON
import json
# File paths
from pathlib import Path
# Python system tools
import sys
# Type hints
from typing import Any, Dict, Optional

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If unknown
if str(PROJECT_ROOT) not in sys.path:
  # Add it
  sys.path.insert(0, str(PROJECT_ROOT))

# Reuse CSV functions
from scripts.prepare_amharic_dataset import detect_columns, discover_csv_file
# Text checks
from text import find_unsupported_symbols, sequence_to_text, text_to_sequence
# Cleaning
from text.cleaners import amharic_cleaners
# Characters
from text.symbols import PAD_ID, SPACE_ID, symbols


# Checks all sentences
def validate_dataset_text(
    dataset_dir: Path,
    csv_file: Optional[str] = None,
    output_path: Optional[Path] = None,
) -> Dict[str, Any]:
  # Find the CSV
  csv_path = discover_csv_file(dataset_dir, csv_file)
  # Open it
  with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    # Read as a table
    reader = csv.DictReader(f)
    # Header needed
    if not reader.fieldnames:
      # Stop
      raise ValueError(f"Empty CSV header in {csv_path}")
    # Find columns
    speaker_col, audio_col, text_col = detect_columns(reader.fieldnames)
    # Read rows
    rows = list(reader)

  # Character counts
  char_freq: Counter = Counter()
  # Unknown counts
  unsupported_freq: Counter = Counter()
  # Clips per speaker
  speaker_counts: Counter = Counter()
  # Empty sentences
  empty_count = 0
  # Failed round trips
  round_trip_failures = 0

  # Each row
  for row in rows:
    # Speaker
    spk = (row.get(speaker_col) or "spk0").strip() if speaker_col else "spk0"
    # Count
    speaker_counts[spk] += 1
    # Sentence
    raw = row.get(text_col) or ""
    # Clean
    cleaned = amharic_cleaners(raw)
    # If empty
    if not cleaned:
      # Count
      empty_count += 1
      # Next
      continue
    # Each character
    for ch in cleaned:
      # Count
      char_freq[ch] += 1
    # Unknown characters
    bad = find_unsupported_symbols(cleaned)
    # If any
    if bad:
      # Each
      for ch in bad:
        # Count
        unsupported_freq[ch] += 1
    # Otherwise
    else:
      # Text to numbers
      seq = text_to_sequence(cleaned, ["amharic_cleaners"])
      # Numbers back to text must be equal
      if sequence_to_text(seq) != cleaned:
        # Count failures
        round_trip_failures += 1

  # Build the report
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

  # If a file is wanted
  if output_path is not None:
    # Create the folder
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Write
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

  # Give back
  return report


# Command line program
def main() -> None:
  # Options
  parser = argparse.ArgumentParser(description="Validate Amharic transcripts and generate report.")
  # Dataset folder
  parser.add_argument("--dataset-dir", default=str(PROJECT_ROOT / "amharic_dataset"))
  # CSV file
  parser.add_argument("--csv-file", default=None)
  # Report file
  parser.add_argument("--output", default=str(PROJECT_ROOT / "reports" / "amharic_text_validation.json"))
  # Read
  args = parser.parse_args()

  # Check
  report = validate_dataset_text(Path(args.dataset_dir), args.csv_file, Path(args.output))
  # Print a summary
  print(
      f"[OK] Validated {report['total_rows']} rows in {report['csv_file']}: "
      f"speakers={report['unique_speakers_in_csv']}, "
      f"unique_chars={report['unique_characters_in_dataset']}, "
      f"unsupported={report['unsupported_character_count']}, "
      f"round_trip_failures={report['round_trip_failures']}"
  )


# If run directly
if __name__ == "__main__":
  # Start
  main()

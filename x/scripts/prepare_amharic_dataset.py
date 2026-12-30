"""Prepare and validate the Amharic TTS dataset for VITS training.

Handles:
- Flexible CSV column detection (speaker, wav_id/audio, transcription/text).
- Audio path resolution across speaker subdirectories or flat directories.
- Multi-format audio decoding (PCM WAV via scipy, Ogg/FLAC/etc. via soundfile/torchaudio/ffmpeg).
- Multi-channel to mono conversion, resampling to target_sr, and safe PCM16 export.
- Amharic text cleaning, Unicode NFC normalization, and symbol-coverage validation.
- Deterministic train/val/test splitting that keeps speed-augmented copies together.
- Optional removal of the _fast/_slow copies (--exclude-augmented).
- Detailed preprocessing report and per-record exclusion log.
"""

# Command line options
import argparse
# Counting tool
from collections import Counter
# Read CSV tables
import csv
# Exact fractions, for resampling
from fractions import Fraction
# JSON files
import json
# Log messages
import logging
# File paths
from pathlib import Path
# Fixed random mixing
import random
# Text patterns
import re
# Find programs and copy files
import shutil
# Run other programs
import subprocess
# Python system tools
import sys
# Type hints
from typing import Any, Dict, List, Optional, Tuple

# NumPy
import numpy as np
# Read and write wav files
from scipy.io import wavfile
# Change the sample rate
from scipy.signal import resample_poly

# The project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If Python does not know it
if str(PROJECT_ROOT) not in sys.path:
  # Add it
  sys.path.insert(0, str(PROJECT_ROOT))

# Check characters and turn text into numbers
from text import find_unsupported_symbols, text_to_sequence
# Amharic cleaning
from text.cleaners import amharic_cleaners

# How log messages look
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
# The logger of this file
logger = logging.getLogger("prepare_amharic_dataset")

# Pattern for names ending in _fast or _slow
_AUG_SUFFIX_RE = re.compile(r"_(fast|slow)$")


# STEP: find the CSV file
def discover_csv_file(dataset_dir: Path, csv_arg: Optional[str]) -> Path:
  """Locate the metadata CSV file via explicit path or recursive discovery."""
  # List all CSV files
  all_csvs = sorted(
      p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
  )

  # If a file was given
  if csv_arg:
    # Its path
    candidate = Path(csv_arg)
    # If it exists
    if candidate.is_file():
      # Use it
      return candidate.resolve()
    # Or look inside the dataset folder
    rel_candidate = dataset_dir / csv_arg
    # If found
    if rel_candidate.is_file():
      # Use it
      return rel_candidate.resolve()
    # Or match by name
    name_matches = [p for p in all_csvs if p.name.lower() == Path(csv_arg).name.lower()]
    # Exactly one match
    if len(name_matches) == 1:
      # Use it
      return name_matches[0].resolve()
    # More than one
    if len(name_matches) > 1:
      # Stop: not clear which
      raise ValueError(
          f"Ambiguous --csv-file {csv_arg!r}; matched multiple files: "
          f"{[str(p) for p in name_matches]}"
      )
    # Nothing matched
    raise FileNotFoundError(
        f"Metadata CSV {csv_arg!r} not found under {dataset_dir}. "
        f"Discovered CSVs: {[str(p) for p in all_csvs]}"
    )

  # If there is no CSV at all
  if not all_csvs:
    # List other data files, to help you
    other_meta = sorted(
        str(p)
        for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".tsv", ".txt", ".jsonl")
    )[:15]
    # And the top folders
    top_entries = sorted(p.name for p in dataset_dir.iterdir())[:20]
    # Stop with details
    raise FileNotFoundError(
        f"No CSV metadata files found under {dataset_dir} (searched recursively). "
        f"Top-level entries: {top_entries}. Other text/tsv/jsonl files: {other_meta}"
    )

  # Show what was found
  logger.info("Discovered CSV candidates (%d): %s", len(all_csvs), [str(p) for p in all_csvs])

  # Try the preferred names in order
  for preferred in ("cac_da_tts_am_augmented.csv", "cac_da_tts_am.csv", "metadata.csv"):
    # Matching files
    matches = [p for p in all_csvs if p.name.lower() == preferred]
    # Exactly one
    if len(matches) == 1:
      # Use it
      return matches[0].resolve()
    # Several
    if len(matches) > 1:
      # Stop: not clear
      raise ValueError(
          f"Ambiguous CSV discovery: multiple {preferred} files found: "
          f"{[str(p) for p in matches]}. Pass --csv-file explicitly."
      )

  # Only one CSV
  if len(all_csvs) == 1:
    # Use it
    return all_csvs[0].resolve()

  # Otherwise stop and ask you to choose
  raise ValueError(
      f"Ambiguous CSV discovery under {dataset_dir}: found {len(all_csvs)} CSV files "
      f"{[str(p) for p in all_csvs]} and none matched preferred names. "
      "Pass --csv-file explicitly."
  )


# STEP: find the audio folder
def discover_audio_dir(dataset_dir: Path, csv_path: Path, audio_arg: Optional[str]) -> Path:
  """Locate the audio root directory relative to CSV or dataset_dir."""
  # If a folder was given
  if audio_arg:
    # Its path
    p = Path(audio_arg)
    # It must exist
    if not p.is_dir():
      # Stop
      raise FileNotFoundError(f"Audio directory not found: {audio_arg}")
    # Use it
    return p.resolve()

  # Look beside the CSV and in the dataset
  for base in (csv_path.parent, dataset_dir):
    # Common folder names
    for sub in ("wav", "wavs", "WAV", "WAVS", "audio"):
      # Full path
      cand = base / sub
      # If it exists
      if cand.is_dir():
        # Use it
        return cand.resolve()

  # Search deeper
  nested = sorted(
      p for p in dataset_dir.rglob("*")
      if p.is_dir() and p.name.lower() in ("wav", "wavs")
  )
  # If found
  if nested:
    # Use the first
    return nested[0].resolve()

  # If wav files are beside the CSV
  if any(csv_path.parent.glob("*.wav")):
    # Use that folder
    return csv_path.parent.resolve()
  # Otherwise the dataset folder
  return dataset_dir.resolve()


# STEP: find the column names
def detect_columns(fieldnames: List[str]) -> Tuple[Optional[str], str, str]:
  """Infer (speaker_col, audio_col, text_col) from CSV headers."""
  # Column names in small letters
  norm = {c.strip().lower(): c for c in fieldnames}
  # Speaker column (optional)
  speaker_col = next(
      (norm[k] for k in ("speaker", "speaker_id", "spk", "sid") if k in norm),
      None,
  )
  # Audio file column
  audio_col = next(
      (norm[k] for k in ("wav_id", "audio", "audio_path", "filename", "file", "path", "id") if k in norm),
      None,
  )
  # Text column
  text_col = next(
      (norm[k] for k in ("transcription", "transcript", "text", "sentence", "normalized_text") if k in norm),
      None,
  )
  # Audio and text are required
  if audio_col is None or text_col is None:
    # Stop
    raise ValueError(
        f"Could not detect audio/text columns from CSV headers: {fieldnames}"
    )
  # Give the three names
  return speaker_col, audio_col, text_col


# STEP: find the audio file of one row
def resolve_audio_path(
    dataset_dir: Path,
    audio_dir: Path,
    audio_ref: str,
    speaker: Optional[str],
    csv_dir: Optional[Path] = None,
) -> Optional[Path]:
  """Resolve an audio filename/ID to an existing file path."""
  # Remove spaces
  ref = audio_ref.strip()
  # Empty name
  if not ref:
    # No file
    return None

  # Possible places
  candidates: List[Path] = []
  # The name as a path
  ref_path = Path(ref)
  # Folders to search
  search_bases = [audio_dir]
  # Also the CSV folder
  if csv_dir and csv_dir != audio_dir:
    # Add it
    search_bases.append(csv_dir)
  # Also the dataset folder
  if dataset_dir not in search_bases:
    # Add it
    search_bases.append(dataset_dir)

  # A full path
  if ref_path.is_absolute():
    # Use it
    candidates.append(ref_path)
  # Otherwise
  else:
    # If it has an ending like .wav
    if ref_path.suffix:
      # Each folder
      for base in search_bases:
        # Folder/name
        candidates.append(base / ref)
        # With a speaker
        if speaker:
          # Folder/speaker/name
          candidates.append(base / speaker / ref)
    # No ending
    else:
      # Try common endings
      for ext in (".wav", ".flac", ".ogg", ".mp3"):
        # Each folder
        for base in search_bases:
          # With a speaker
          if speaker:
            # Speaker folder
            candidates.append(base / speaker / f"{ref}{ext}")
          # Direct
          candidates.append(base / f"{ref}{ext}")

  # Check each place
  for cand in candidates:
    # If the file exists
    if cand.is_file():
      # Use it
      return cand
  # Not found
  return None


# Makes the sound one channel with values -1 to 1
def _to_float32_mono(data: np.ndarray) -> Tuple[np.ndarray, int]:
  """Convert numpy audio array to 1D float32 in [-1.0, 1.0] and return original channel count."""
  # Scale integer PCM first: averaging channels turns it into floats.
  # If whole numbers
  if np.issubdtype(data.dtype, np.integer):
    # Their range
    info = np.iinfo(data.dtype)
    # The middle value
    midpoint = (info.max + info.min + 1) / 2.0  # 0 for signed, 128 for 8-bit WAV
    # Scale to -1 and 1
    data = (data.astype(np.float32) - midpoint) / float(info.max - midpoint + 1)
  # Already decimals
  else:
    # Just convert
    data = data.astype(np.float32)

  # One channel
  if data.ndim == 1:
    # Done
    return data, 1
  # Two or more channels
  if data.ndim == 2:
    # Which direction is the channels
    axis = 1 if data.shape[1] <= 8 else 0  # (samples, channels) or (channels, samples)
    # Average them
    return data.mean(axis=axis), data.shape[axis]
  # Other shapes are not supported
  raise ValueError(f"Unsupported audio array shape: {data.shape}")


# STEP: read the audio, trying four tools
def decode_audio(path: Path, ffmpeg_sr: int = 16000) -> Tuple[np.ndarray, int, int, str]:
  """Decode audio file to (mono_float32, sample_rate, orig_channels, backend)."""
  # 1. Fast path: scipy for standard RIFF WAV
  # Tool 1: SciPy
  try:
    # Read
    sr, data = wavfile.read(str(path))
    # Make mono
    mono, ch = _to_float32_mono(data)
    # Done
    return mono, int(sr), ch, "scipy"
  # If it failed
  except Exception as scipy_err:
    # Remember why
    last_err = scipy_err

  # 2. soundfile (handles Ogg Opus, FLAC, etc.)
  # Tool 2: soundfile
  try:
    # Load it
    import soundfile as sf  # type: ignore

    # Read
    data, sr = sf.read(str(path), always_2d=False)
    # Mono
    mono, ch = _to_float32_mono(np.asarray(data))
    # Done
    return mono, int(sr), ch, "soundfile"
  # Failed
  except Exception as sf_err:
    # Remember
    last_err = sf_err

  # 3. torchaudio fallback
  # Tool 3: torchaudio
  try:
    # Load
    import torchaudio

    # Read
    wav_t, sr = torchaudio.load(str(path))
    # Channels
    ch = int(wav_t.shape[0])
    # Average
    mono = wav_t.mean(dim=0).cpu().numpy().astype(np.float32)
    # Done
    return mono, int(sr), ch, "torchaudio"
  # Failed
  except Exception as ta_err:
    # Remember
    last_err = ta_err

  # 4. ffmpeg fallback
  # Tool 4: the ffmpeg program
  ffmpeg_bin = shutil.which("ffmpeg")
  # If installed
  if ffmpeg_bin:
    # Try
    try:
      # Run it
      proc = subprocess.run(
          # The command
          [
              ffmpeg_bin,
              # Quiet
              "-v",
              "error",
              # Input
              "-i",
              # The file
              str(path),
              # Output format
              "-f",
              # 16 bit
              "s16le",
              # Codec
              "-acodec",
              "pcm_s16le",
              # Channels
              "-ac",
              # One
              "1",
              # Sample rate
              "-ar",
              # Wanted rate
              str(ffmpeg_sr),
              # Send to Python
              "-",
          ],
          # Keep the output
          capture_output=True,
          # Stop on error
          check=True,
      )
      # Bytes to numbers
      pcm = np.frombuffer(proc.stdout, dtype=np.int16)
      # Done
      return pcm.astype(np.float32) / 32768.0, ffmpeg_sr, 1, "ffmpeg"
    # Failed
    except Exception as ff_err:
      # Remember
      last_err = ff_err

  # No tool could read it
  raise RuntimeError(f"Failed to decode {path}: {last_err}")


# STEP: change to the wanted sample rate
def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
  """Resample 1D float32 audio from orig_sr to target_sr."""
  # Already right
  if orig_sr == target_sr:
    # Nothing to do
    return audio
  # The ratio
  frac = Fraction(target_sr, orig_sr).limit_denominator(1000)
  # Resample
  return resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)


# Saves a clean 16 bit wav
def export_pcm16_wav(audio: np.ndarray, target_sr: int, out_path: Path) -> None:
  """Safely scale (only if clipping) and write 16-bit PCM WAV."""
  # Create the folder
  out_path.parent.mkdir(parents=True, exist_ok=True)
  # Loudest point
  peak = float(np.max(np.abs(audio)))
  # Too loud
  if peak > 0.99:
    # Make quieter
    audio = audio * (0.99 / peak)
  # To 16 bit
  pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
  # Write
  wavfile.write(str(out_path), target_sr, pcm16)


# Name of a sentence without _fast/_slow, so copies stay together
def utterance_group_key(wav_id: str, speaker: Optional[str]) -> str:
  """Group augmented variants (_fast/_slow) with their base utterance to prevent split leakage."""
  # File name
  stem = Path(wav_id).stem
  # Remove the ending
  base = _AUG_SUFFIX_RE.sub("", stem)
  # Speaker plus name
  return f"{speaker or 'spk0'}::{base}"


# STEP: split into train, validation and test
def split_records_by_group(
    valid_records: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
  """Deterministically split valid_records into (train, val, test) grouped by utterance."""
  # Check the ratios
  if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
    # Stop if wrong
    raise ValueError(
        f"val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be >= 0 and sum to < 1.0"
    )

  # Groups of the same sentence
  groups: Dict[str, List[Dict[str, Any]]] = {}
  # Each record
  for rec in valid_records:
    # Put it in its group
    groups.setdefault(rec["group_key"], []).append(rec)

  # Sorted group names
  group_keys = sorted(groups.keys())
  # Fixed random
  rng = random.Random(seed)
  # Mix
  rng.shuffle(group_keys)

  # How many groups
  n_groups = len(group_keys)
  # How many for validation
  val_count = max(1, int(round(n_groups * val_ratio))) if val_ratio > 0 and n_groups >= 2 else 0
  # How many for test
  test_count = max(1, int(round(n_groups * test_ratio))) if test_ratio > 0 and n_groups >= 3 else 0
  # If too few groups
  if val_count + test_count >= n_groups:
    # Take at most one
    val_count = 1 if val_ratio > 0 and n_groups >= 2 else 0
    # And one
    test_count = 1 if test_ratio > 0 and (n_groups - val_count) >= 2 else 0

  # Validation groups
  val_keys = set(group_keys[:val_count])
  # Test groups
  test_keys = set(group_keys[val_count : val_count + test_count])

  # Three lists
  train_records: List[Dict[str, Any]] = []
  val_records: List[Dict[str, Any]] = []
  test_records: List[Dict[str, Any]] = []
  # Each group
  for gk in group_keys:
    # Validation?
    if gk in val_keys:
      # Add there
      val_records.extend(groups[gk])
    # Test?
    elif gk in test_keys:
      # Add there
      test_records.extend(groups[gk])
    # Otherwise
    else:
      # Training
      train_records.extend(groups[gk])
  # Give the three lists
  return train_records, val_records, test_records


# STEP: keep only part of the data (for example 10%)
def select_group_subset(
    records: List[Dict[str, Any]],
    sample_fraction: float,
    seed: int,
) -> List[Dict[str, Any]]:
  """Deterministically retain sample_fraction of utterance groups."""
  # The fraction must be between 0 and 1
  if not (0.0 < sample_fraction <= 1.0):
    # Stop
    raise ValueError(f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}")
  # Everything
  if sample_fraction >= 1.0:
    # Return all
    return records

  # Group copies together
  groups: Dict[str, List[Dict[str, Any]]] = {}
  for rec in records:
    groups.setdefault(rec["group_key"], []).append(rec)

  # Names
  group_keys = sorted(groups.keys())
  # Fixed random
  rng = random.Random(seed)
  # Mix
  rng.shuffle(group_keys)
  # How many to keep
  keep_count = max(1, int(round(len(group_keys) * sample_fraction)))
  # Result
  kept: List[Dict[str, Any]] = []
  # Take them
  for gk in group_keys[:keep_count]:
    # Add
    kept.extend(groups[gk])
  # Give back
  return kept


# Speaker and file name of one row
def row_speaker_and_ref(row: Dict[str, str], speaker_col: Optional[str], audio_col: str) -> Tuple[str, str]:
  """Return (speaker, audio reference) for one CSV row."""
  # Speaker, or "spk0" if none
  speaker = (row.get(speaker_col) or "spk0").strip() if speaker_col else "spk0"
  # Give both
  return speaker, (row.get(audio_col) or "").strip()


# Writes a JSON file
def write_json(path: Path, data: Dict[str, Any]) -> None:
  # Open
  with open(path, "w", encoding="utf-8") as f:
    # Write
    json.dump(data, f, ensure_ascii=False, indent=2)


# THE MAIN PREPARATION
def prepare_dataset(args: argparse.Namespace) -> Dict[str, Any]:
  # Dataset folder
  dataset_dir = Path(args.dataset_dir).resolve()
  # It must exist
  if not dataset_dir.is_dir():
    # Stop
    raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

  # Find the CSV
  csv_path = discover_csv_file(dataset_dir, args.csv_file)
  # Find the audio
  audio_dir = discover_audio_dir(dataset_dir, csv_path, args.audio_dir)
  # Where new audio goes
  output_audio_dir = Path(args.output_audio_dir).resolve()
  # Training list
  train_filelist = Path(args.train_filelist).resolve()
  # Validation list
  val_filelist = Path(args.val_filelist).resolve()
  # Test list
  test_filelist = Path(args.test_filelist).resolve()
  # Split record
  split_manifest_path = Path(args.split_manifest_path).resolve()
  # Report
  report_path = Path(args.report_path).resolve()
  # Removed records
  excluded_path = Path(args.excluded_path).resolve()
  # Speaker numbers
  speaker_map_path = Path(args.speaker_map_path).resolve()

  # For each output file
  for p in (
      train_filelist,
      val_filelist,
      test_filelist,
      split_manifest_path,
      report_path,
      excluded_path,
      speaker_map_path,
  ):
    # Create its folder
    p.parent.mkdir(parents=True, exist_ok=True)

  # Show the dataset
  logger.info("Dataset dir: %s", dataset_dir)
  # Show the CSV
  logger.info("Metadata CSV: %s", csv_path)
  # Show the audio folder
  logger.info("Audio dir: %s", audio_dir)

  # Open the CSV
  with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    # Read it as a table
    reader = csv.DictReader(f)
    # It needs a header
    if not reader.fieldnames:
      # Stop
      raise ValueError(f"CSV file has no header row: {csv_path}")
    # Find the columns
    speaker_col, audio_col, text_col = detect_columns(reader.fieldnames)
    # Read all rows
    rows = list(reader)

  # Show the columns
  logger.info(
      "Detected columns -> speaker=%s, audio=%s, text=%s (%d rows)",
      speaker_col,
      audio_col,
      text_col,
      len(rows),
  )

  # Count the rows
  total_csv_rows = len(rows)
  # If asked to remove speed copies
  if args.exclude_augmented:
    # Keep
    rows = [
        # Only rows
        r for r in rows
        # Without _fast or _slow
        if not _AUG_SUFFIX_RE.search(Path((r.get(audio_col) or "").strip()).stem)
    ]
    # Say how many were removed
    logger.info("Removed %d _fast/_slow copies (%d rows left)", total_csv_rows - len(rows), len(rows))

  # If only part of the data is wanted
  if args.sample_fraction < 1.0:
    # Give each row its group
    keyed = [
        {"group_key": utterance_group_key(ref, spk), "row": row}
        for row in rows
        for spk, ref in [row_speaker_and_ref(row, speaker_col, audio_col)]
    ]
    # Keep the chosen part
    rows = [k["row"] for k in select_group_subset(keyed, args.sample_fraction, args.seed)]
    # Say how many
    logger.info("Sampled %.1f%% of utterance groups (%d CSV rows)", args.sample_fraction * 100.0, len(rows))

  # To find repeated names
  seen_audio_refs = set()
  # To find repeated files
  seen_paths = set()
  # Count sample rates
  sr_dist: Counter = Counter()
  # Count channels
  ch_dist: Counter = Counter()
  # Count unknown characters
  unsupported_chars: Counter = Counter()
  # Count removal reasons
  exclusion_reasons: Counter = Counter()
  # Removed records
  excluded_records: List[Dict[str, Any]] = []
  # Good records
  valid_records: List[Dict[str, Any]] = []
  # Lengths in seconds
  durations: List[float] = []
  # Text lengths
  text_lengths: List[int] = []

  # Records why a row is removed
  def exclude(row_idx: int, wav_ref: str, speaker: str, reason: str, detail: str = "") -> None:
    # Count the reason
    exclusion_reasons[reason] += 1
    # Save details
    excluded_records.append(
        {
            "row": row_idx,
            "speaker": speaker,
            "wav_id": wav_ref,
            "reason": reason,
            "detail": detail,
        }
    )

  # THE LOOP: check every row
  for idx, row in enumerate(rows):
    # Speaker and file
    speaker, wav_ref = row_speaker_and_ref(row, speaker_col, audio_col)
    # The sentence
    raw_text = row.get(text_col) or ""

    # No file name
    if not wav_ref:
      # Remove
      exclude(idx, wav_ref, speaker, "empty_audio_ref")
      # Next row
      continue

    # Speaker and file
    dedup_key = (speaker, wav_ref)
    # Seen before
    if dedup_key in seen_audio_refs:
      # Remove
      exclude(idx, wav_ref, speaker, "duplicate_metadata_record")
      # Next
      continue
    # Remember it
    seen_audio_refs.add(dedup_key)

    # Clean the text
    cleaned = amharic_cleaners(raw_text).replace("|", " ").strip()
    # Empty after cleaning
    if not cleaned:
      # Remove
      exclude(idx, wav_ref, speaker, "empty_transcript")
      # Next
      continue

    # Unknown characters?
    bad_chars = find_unsupported_symbols(cleaned)
    # Yes
    if bad_chars:
      # Count each
      for ch in bad_chars:
        unsupported_chars[ch] += 1
      # Remove the row
      exclude(
          idx,
          wav_ref,
          speaker,
          "unsupported_characters",
          ",".join(f"{c}(U+{ord(c):04X})" for c in bad_chars),
      )
      # Next
      continue

    # Verify text_to_sequence succeeds deterministically
    # Final test: text must turn into numbers
    text_to_sequence(cleaned, ["amharic_cleaners"])

    # Find the audio file
    src_path = resolve_audio_path(dataset_dir, audio_dir, wav_ref, speaker, csv_dir=csv_path.parent)
    # Not found
    if src_path is None:
      # Remove
      exclude(idx, wav_ref, speaker, "missing_audio_file")
      # Next
      continue

    # Full path
    src_resolved = str(src_path.resolve())
    # Same file used twice
    if src_resolved in seen_paths:
      # Remove
      exclude(idx, wav_ref, speaker, "duplicate_audio_path", src_resolved)
      # Next
      continue
    # Remember
    seen_paths.add(src_resolved)

    # Try
    try:
      # Read the audio
      audio, orig_sr, orig_ch, backend = decode_audio(src_path, ffmpeg_sr=args.target_sr)
    # If unreadable
    except Exception as exc:
      # Remove
      exclude(idx, wav_ref, speaker, "invalid_or_unreadable_audio", str(exc))
      # Next
      continue

    # Count the sample rate
    sr_dist[str(orig_sr)] += 1
    # Count the channels
    ch_dist[str(orig_ch)] += 1

    # Empty or broken
    if audio.size == 0 or not np.isfinite(audio).all():
      # Remove
      exclude(idx, wav_ref, speaker, "empty_or_nonfinite_audio")
      # Next
      continue

    # Silence
    if float(np.max(np.abs(audio))) < 1e-6:
      # Remove
      exclude(idx, wav_ref, speaker, "silent_audio")
      # Next
      continue

    # Length in seconds
    dur_sec = float(audio.size) / float(orig_sr)
    # Too short
    if dur_sec < args.min_duration:
      # Remove
      exclude(idx, wav_ref, speaker, "too_short_audio", f"{dur_sec:.3f}s")
      # Next
      continue
    # Too long
    if args.max_duration > 0 and dur_sec > args.max_duration:
      # Remove
      exclude(idx, wav_ref, speaker, "too_long_audio", f"{dur_sec:.3f}s")
      # Next
      continue

    # Reuse original file if it is already target-rate mono RIFF WAV and --reuse-valid-wavs is set
    # Is the file already in the right form?
    already_target_pcm = (
        backend == "scipy" and orig_sr == args.target_sr and orig_ch == 1
    )
    # If so, and allowed
    if args.reuse_valid_wavs and already_target_pcm:
      # Use the original
      final_audio_path = src_path.resolve()
    # Otherwise
    else:
      # New file name
      rel_name = f"{speaker}_{Path(wav_ref).stem}.wav"
      # New path
      final_audio_path = (output_audio_dir / speaker / rel_name).resolve()
      # If not made yet
      if args.overwrite_audio or not final_audio_path.is_file():
        # Resample
        resampled = resample_audio(audio, orig_sr, args.target_sr)
        # Save
        export_pcm16_wav(resampled, args.target_sr, final_audio_path)

    # Note the length
    durations.append(dur_sec)
    # Note the text length
    text_lengths.append(len(cleaned))
    # Add the good record
    valid_records.append(
        {
            "audio_path": str(final_audio_path),
            "speaker": speaker,
            "wav_id": wav_ref,
            "text": cleaned,
            "group_key": utterance_group_key(wav_ref, speaker),
            "duration": dur_sec,
        }
    )

  # No good records
  if not valid_records:
    # Stop
    raise RuntimeError("No valid records remained after preprocessing!")

  # Speaker mapping
  # List of speakers
  unique_speakers = sorted({r["speaker"] for r in valid_records})
  # Give each a number
  speaker_map = {spk: i for i, spk in enumerate(unique_speakers)}
  # More than one speaker?
  use_multi_speaker = (not args.single_speaker) and (len(unique_speakers) > 1)

  # Save the speaker numbers
  write_json(
      speaker_map_path,
      {
          "n_speakers": len(unique_speakers) if use_multi_speaker else 0,
          "unique_speaker_count": len(unique_speakers),
          "speaker_to_id": speaker_map,
      },
  )

  # Deterministic group-based train/val/test split (prevents augmented utterance leakage)
  # Split the data
  train_records, val_records, test_records = split_records_by_group(
      valid_records, args.val_ratio, args.test_ratio, args.seed
  )
  # Training groups
  train_groups = {r["group_key"] for r in train_records}
  # Validation groups
  val_groups = {r["group_key"] for r in val_records}
  # Test groups
  test_groups = {r["group_key"] for r in test_records}
  # No sentence in two lists (training and validation)
  assert train_groups.isdisjoint(val_groups), "Data leakage between train and val!"
  # Training and test
  assert train_groups.isdisjoint(test_groups), "Data leakage between train and test!"
  # Validation and test
  assert val_groups.isdisjoint(test_groups), "Data leakage between val and test!"

  # Total
  total_valid = len(valid_records)
  # Record of the split
  split_manifest = {
      "seed": args.seed,
      "sample_fraction": args.sample_fraction,
      "requested_ratios": {
          "train": round(1.0 - args.val_ratio - args.test_ratio, 4),
          "val": args.val_ratio,
          "test": args.test_ratio,
      },
      "counts": {
          "total_valid": total_valid,
          "train": len(train_records),
          "val": len(val_records),
          "test": len(test_records),
      },
      "percentages": {
          "train": round(100.0 * len(train_records) / total_valid, 2),
          "val": round(100.0 * len(val_records) / total_valid, 2),
          "test": round(100.0 * len(test_records) / total_valid, 2),
      },
      "group_counts": {
          "train": len(train_groups),
          "val": len(val_groups),
          "test": len(test_groups),
      },
      "leakage_verified": True,
  }
  # Save it
  write_json(split_manifest_path, split_manifest)

  # Makes one line of a list file
  def format_line(rec: Dict[str, Any]) -> str:
    # Many speakers
    if use_multi_speaker:
      # Speaker number
      sid = speaker_map[rec["speaker"]]
      # path|speaker|text
      return f"{rec['audio_path']}|{sid}|{rec['text']}\n"
    # path|text
    return f"{rec['audio_path']}|{rec['text']}\n"

  # For each of the three lists
  for path, records in (
      (train_filelist, train_records),
      (val_filelist, val_records),
      (test_filelist, test_records),
  ):
    # Open
    with open(path, "w", encoding="utf-8") as f:
      # Write
      f.writelines(format_line(r) for r in records)

  # Removed records file
  with open(excluded_path, "w", encoding="utf-8") as f:
    # Each one
    for item in excluded_records:
      # Write it
      f.write(json.dumps(item, ensure_ascii=False) + "\n")

  # Lengths
  dur_arr = np.array(durations, dtype=np.float64)
  # Text lengths
  txt_arr = np.array(text_lengths, dtype=np.int64)
  # Build the report
  report = {
      "dataset_dir": str(dataset_dir),
      "csv_file": str(csv_path),
      "target_sample_rate": args.target_sr,
      "sample_fraction": args.sample_fraction,
      "multi_speaker": use_multi_speaker,
      "n_speakers": len(unique_speakers) if use_multi_speaker else 0,
      "unique_speakers_in_valid": len(unique_speakers),
      "total_metadata_records": total_csv_rows,
      "sampled_metadata_records": len(rows),
      "valid_recordings": len(valid_records),
      "excluded_recordings": len(excluded_records),
      "exclusion_reasons": dict(exclusion_reasons),
      "unsupported_characters": {
          f"{ch} (U+{ord(ch):04X})": cnt for ch, cnt in unsupported_chars.most_common()
      },
      "train_record_count": len(train_records),
      "val_record_count": len(val_records),
      "test_record_count": len(test_records),
      "split_percentages": split_manifest["percentages"],
      "sample_rate_distribution": dict(sr_dist),
      "channel_distribution": dict(ch_dist),
      "duration_stats_sec": {
          "min": round(float(dur_arr.min()), 3),
          "max": round(float(dur_arr.max()), 3),
          "mean": round(float(dur_arr.mean()), 3),
          "total_hours": round(float(dur_arr.sum()) / 3600.0, 3),
      },
      "transcript_length_stats_chars": {
          "min": int(txt_arr.min()),
          "max": int(txt_arr.max()),
          "mean": round(float(txt_arr.mean()), 2),
      },
      "outputs": {
          "train_filelist": str(train_filelist),
          "val_filelist": str(val_filelist),
          "test_filelist": str(test_filelist),
          "split_manifest": str(split_manifest_path),
          "speaker_map": str(speaker_map_path),
          "excluded_log": str(excluded_path),
          "output_audio_dir": str(output_audio_dir),
      },
  }

  # Save the report
  write_json(report_path, report)

  # Show the summary
  logger.info("Preprocessing complete!")
  # Rows
  logger.info("  Total CSV records : %d", report["total_metadata_records"])
  # Good
  logger.info("  Valid recordings  : %d", report["valid_recordings"])
  # Removed
  logger.info("  Excluded records  : %d %s", report["excluded_recordings"], dict(exclusion_reasons))
  # Split
  logger.info(
      "  Train / Val / Test: %d (%.2f%%) / %d (%.2f%%) / %d (%.2f%%)",
      len(train_records), split_manifest["percentages"]["train"],
      len(val_records), split_manifest["percentages"]["val"],
      len(test_records), split_manifest["percentages"]["test"],
  )
  # Speakers
  logger.info("  Speakers (valid)  : %d (multi_speaker=%s)", len(unique_speakers), use_multi_speaker)
  # Hours of audio
  logger.info("  Total audio hours : %.2f h", report["duration_stats_sec"]["total_hours"])
  # Report location
  logger.info("  Report written to : %s", report_path)
  # Give the report back
  return report


# Reads the command line options
def parse_args() -> argparse.Namespace:
  # Option reader
  parser = argparse.ArgumentParser(description="Prepare Amharic dataset for VITS.")
  # Dataset folder
  parser.add_argument(
      "--dataset-dir",
      default=str(PROJECT_ROOT / "amharic_dataset"),
      help="Path to dataset directory containing CSV and wav/",
  )
  # CSV file
  parser.add_argument("--csv-file", default=None, help="Optional CSV filename or path")
  # Audio folder
  parser.add_argument("--audio-dir", default=None, help="Optional audio root directory")
  # Where new audio goes
  parser.add_argument(
      "--output-audio-dir",
      default=str(PROJECT_ROOT / "prepared_amharic_wavs"),
      help="Writable directory for resampled/mono PCM16 WAVs",
  )
  # Training list file
  parser.add_argument(
      "--train-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_train.txt"),
  )
  # Validation list file
  parser.add_argument(
      "--val-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_val.txt"),
  )
  # Test list file
  parser.add_argument(
      "--test-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_test.txt"),
  )
  # Split record file
  parser.add_argument(
      "--split-manifest-path",
      default=str(PROJECT_ROOT / "filelists" / "split_manifest.json"),
  )
  # Speaker map file
  parser.add_argument(
      "--speaker-map-path",
      default=str(PROJECT_ROOT / "filelists" / "speaker_map.json"),
  )
  # Report file
  parser.add_argument(
      "--report-path",
      default=str(PROJECT_ROOT / "filelists" / "amharic_preprocessing_report.json"),
  )
  # Removed records file
  parser.add_argument(
      "--excluded-path",
      default=str(PROJECT_ROOT / "filelists" / "amharic_excluded_records.jsonl"),
  )
  # Wanted sample rate
  parser.add_argument("--target-sr", type=int, default=16000)
  # Part of the data to use
  parser.add_argument(
      "--sample-fraction",
      type=float,
      default=1.0,
      help="Fraction of dataset utterance groups to use (e.g. 0.10 for 10%% pilot run, 1.0 for full dataset)",
  )
  # Validation share
  parser.add_argument("--val-ratio", type=float, default=0.05)
  # Test share
  parser.add_argument("--test-ratio", type=float, default=0.05)
  # Shortest clip in seconds
  parser.add_argument("--min-duration", type=float, default=0.55)
  # Longest clip in seconds
  parser.add_argument("--max-duration", type=float, default=16.0)
  # Random seed
  parser.add_argument("--seed", type=int, default=1234)
  # Force one speaker
  parser.add_argument("--single-speaker", action="store_true")
  # Use original wav files when already correct
  parser.add_argument(
      "--reuse-valid-wavs",
      action="store_true",
      default=True,
      help="Point directly to original WAVs when already target_sr mono PCM16",
  )
  # Or always copy them
  parser.add_argument(
      "--no-reuse-valid-wavs",
      dest="reuse_valid_wavs",
      action="store_false",
      help="Always copy/export all WAVs to --output-audio-dir",
  )
  # Rewrite existing audio
  parser.add_argument("--overwrite-audio", action="store_true")
  # Skip speed copies
  parser.add_argument(
      "--exclude-augmented",
      action="store_true",
      help="Skip the _fast/_slow speed copies and use only the original recordings",
  )
  # Give the options
  return parser.parse_args()


# If run directly
if __name__ == "__main__":
  # Start
  prepare_dataset(parse_args())

"""Prepare and validate the Amharic TTS dataset for VITS training.

Handles:
- Flexible CSV column detection (speaker, wav_id/audio, transcription/text).
- Audio path resolution across speaker subdirectories or flat directories.
- Multi-format audio decoding (PCM WAV via scipy, Ogg/FLAC/etc. via soundfile/torchaudio/ffmpeg).
- Multi-channel to mono conversion, resampling to target_sr, and safe PCM16 export.
- Amharic text cleaning, Unicode NFC normalization, and symbol-coverage validation.
- Deterministic, leakage-free train/val splitting (grouping speed-augmented variants).
- Detailed preprocessing report and per-record exclusion log.
"""

import argparse
from collections import Counter
import csv
from fractions import Fraction
import json
import logging
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

from text import find_unsupported_symbols, text_to_sequence
from text.cleaners import amharic_cleaners

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("prepare_amharic_dataset")

_AUG_SUFFIX_RE = re.compile(r"_(fast|slow)$")


def discover_csv_file(dataset_dir: Path, csv_arg: Optional[str]) -> Path:
  """Locate the metadata CSV file via explicit path or recursive discovery."""
  all_csvs = sorted(
      p for p in dataset_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
  )

  if csv_arg:
    candidate = Path(csv_arg)
    if candidate.is_file():
      return candidate.resolve()
    rel_candidate = dataset_dir / csv_arg
    if rel_candidate.is_file():
      return rel_candidate.resolve()
    name_matches = [p for p in all_csvs if p.name.lower() == Path(csv_arg).name.lower()]
    if len(name_matches) == 1:
      return name_matches[0].resolve()
    if len(name_matches) > 1:
      raise ValueError(
          f"Ambiguous --csv-file {csv_arg!r}; matched multiple files: "
          f"{[str(p) for p in name_matches]}"
      )
    raise FileNotFoundError(
        f"Metadata CSV {csv_arg!r} not found under {dataset_dir}. "
        f"Discovered CSVs: {[str(p) for p in all_csvs]}"
    )

  if not all_csvs:
    other_meta = sorted(
        str(p)
        for p in dataset_dir.rglob("*")
        if p.is_file() and p.suffix.lower() in (".tsv", ".txt", ".jsonl")
    )[:15]
    top_entries = sorted(p.name for p in dataset_dir.iterdir())[:20]
    raise FileNotFoundError(
        f"No CSV metadata files found under {dataset_dir} (searched recursively). "
        f"Top-level entries: {top_entries}. Other text/tsv/jsonl files: {other_meta}"
    )

  logger.info("Discovered CSV candidates (%d): %s", len(all_csvs), [str(p) for p in all_csvs])

  for preferred in ("cac_da_tts_am_augmented.csv", "cac_da_tts_am.csv", "metadata.csv"):
    matches = [p for p in all_csvs if p.name.lower() == preferred]
    if len(matches) == 1:
      return matches[0].resolve()
    if len(matches) > 1:
      raise ValueError(
          f"Ambiguous CSV discovery: multiple {preferred} files found: "
          f"{[str(p) for p in matches]}. Pass --csv-file explicitly."
      )

  if len(all_csvs) == 1:
    return all_csvs[0].resolve()

  raise ValueError(
      f"Ambiguous CSV discovery under {dataset_dir}: found {len(all_csvs)} CSV files "
      f"{[str(p) for p in all_csvs]} and none matched preferred names. "
      "Pass --csv-file explicitly."
  )


def discover_audio_dir(dataset_dir: Path, csv_path: Path, audio_arg: Optional[str]) -> Path:
  """Locate the audio root directory relative to CSV or dataset_dir."""
  if audio_arg:
    p = Path(audio_arg)
    if not p.is_dir():
      raise FileNotFoundError(f"Audio directory not found: {audio_arg}")
    return p.resolve()

  for base in (csv_path.parent, dataset_dir):
    for sub in ("wav", "wavs", "WAV", "WAVS", "audio"):
      cand = base / sub
      if cand.is_dir():
        return cand.resolve()

  nested = sorted(
      p for p in dataset_dir.rglob("*")
      if p.is_dir() and p.name.lower() in ("wav", "wavs")
  )
  if nested:
    return nested[0].resolve()

  if any(csv_path.parent.glob("*.wav")):
    return csv_path.parent.resolve()
  return dataset_dir.resolve()


def detect_columns(fieldnames: List[str]) -> Tuple[Optional[str], str, str]:
  """Infer (speaker_col, audio_col, text_col) from CSV headers."""
  norm = {c.strip().lower(): c for c in fieldnames}
  speaker_col = next(
      (norm[k] for k in ("speaker", "speaker_id", "spk", "sid") if k in norm),
      None,
  )
  audio_col = next(
      (norm[k] for k in ("wav_id", "audio", "audio_path", "filename", "file", "path", "id") if k in norm),
      None,
  )
  text_col = next(
      (norm[k] for k in ("transcription", "transcript", "text", "sentence", "normalized_text") if k in norm),
      None,
  )
  if audio_col is None or text_col is None:
    raise ValueError(
        f"Could not detect audio/text columns from CSV headers: {fieldnames}"
    )
  return speaker_col, audio_col, text_col


def resolve_audio_path(
    dataset_dir: Path,
    audio_dir: Path,
    audio_ref: str,
    speaker: Optional[str],
    csv_dir: Optional[Path] = None,
) -> Optional[Path]:
  """Resolve an audio filename/ID to an existing file path."""
  ref = audio_ref.strip()
  if not ref:
    return None

  candidates: List[Path] = []
  ref_path = Path(ref)
  search_bases = [audio_dir]
  if csv_dir and csv_dir != audio_dir:
    search_bases.append(csv_dir)
  if dataset_dir not in search_bases:
    search_bases.append(dataset_dir)

  if ref_path.is_absolute():
    candidates.append(ref_path)
  else:
    if ref_path.suffix:
      for base in search_bases:
        candidates.append(base / ref)
        if speaker:
          candidates.append(base / speaker / ref)
    else:
      for ext in (".wav", ".flac", ".ogg", ".mp3"):
        for base in search_bases:
          if speaker:
            candidates.append(base / speaker / f"{ref}{ext}")
          candidates.append(base / f"{ref}{ext}")

  for cand in candidates:
    if cand.is_file():
      return cand
  return None


def _to_float32_mono(data: np.ndarray) -> Tuple[np.ndarray, int]:
  """Convert numpy audio array to 1D float32 in [-1.0, 1.0] and return original channel count."""
  if data.ndim == 1:
    channels = 1
    mono = data
  elif data.ndim == 2:
    channels = data.shape[1] if data.shape[1] <= 8 else data.shape[0]
    if data.shape[1] <= 8:
      mono = data.astype(np.float32).mean(axis=1)
    else:
      mono = data.astype(np.float32).mean(axis=0)
  else:
    raise ValueError(f"Unsupported audio array shape: {data.shape}")

  if np.issubdtype(mono.dtype, np.integer):
    info = np.iinfo(mono.dtype)
    scale = float(max(abs(info.min), info.max))
    mono_f = mono.astype(np.float32) / scale
  else:
    mono_f = mono.astype(np.float32)
  return mono_f, channels


def decode_audio(path: Path) -> Tuple[np.ndarray, int, int, str]:
  """Decode audio file to (mono_float32, sample_rate, orig_channels, backend)."""
  # 1. Fast path: scipy for standard RIFF WAV
  try:
    sr, data = wavfile.read(str(path))
    mono, ch = _to_float32_mono(data)
    return mono, int(sr), ch, "scipy"
  except Exception as scipy_err:
    last_err = scipy_err

  # 2. soundfile (handles Ogg Opus, FLAC, etc.)
  try:
    import soundfile as sf  # type: ignore

    data, sr = sf.read(str(path), always_2d=False)
    mono, ch = _to_float32_mono(np.asarray(data))
    return mono, int(sr), ch, "soundfile"
  except Exception as sf_err:
    last_err = sf_err

  # 3. torchaudio fallback
  try:
    import torchaudio

    wav_t, sr = torchaudio.load(str(path))
    ch = int(wav_t.shape[0])
    mono = wav_t.mean(dim=0).cpu().numpy().astype(np.float32)
    return mono, int(sr), ch, "torchaudio"
  except Exception as ta_err:
    last_err = ta_err

  # 4. ffmpeg fallback
  ffmpeg_bin = shutil.which("ffmpeg")
  if ffmpeg_bin:
    try:
      proc = subprocess.run(
          [
              ffmpeg_bin,
              "-v",
              "error",
              "-i",
              str(path),
              "-f",
              "s16le",
              "-acodec",
              "pcm_s16le",
              "-ac",
              "1",
              "-",
          ],
          capture_output=True,
          check=True,
      )
      pcm = np.frombuffer(proc.stdout, dtype=np.int16)
      return pcm.astype(np.float32) / 32768.0, 16000, 1, "ffmpeg"
    except Exception as ff_err:
      last_err = ff_err

  raise RuntimeError(f"Failed to decode {path}: {last_err}")


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
  """Resample 1D float32 audio from orig_sr to target_sr."""
  if orig_sr == target_sr:
    return audio
  frac = Fraction(target_sr, orig_sr).limit_denominator(1000)
  return resample_poly(audio, frac.numerator, frac.denominator).astype(np.float32)


def export_pcm16_wav(audio: np.ndarray, target_sr: int, out_path: Path) -> None:
  """Safely scale (only if clipping) and write 16-bit PCM WAV."""
  out_path.parent.mkdir(parents=True, exist_ok=True)
  peak = float(np.max(np.abs(audio)))
  if peak > 0.99:
    audio = audio * (0.99 / peak)
  pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
  wavfile.write(str(out_path), target_sr, pcm16)


def utterance_group_key(wav_id: str, speaker: Optional[str]) -> str:
  """Group augmented variants (_fast/_slow) with their base utterance to prevent split leakage."""
  stem = Path(wav_id).stem
  base = _AUG_SUFFIX_RE.sub("", stem)
  return f"{speaker or 'spk0'}::{base}"


def split_records_by_group(
    valid_records: List[Dict[str, Any]],
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
  """Deterministically split valid_records into (train, val, test) grouped by utterance."""
  if val_ratio < 0 or test_ratio < 0 or (val_ratio + test_ratio) >= 1.0:
    raise ValueError(
        f"val_ratio ({val_ratio}) and test_ratio ({test_ratio}) must be >= 0 and sum to < 1.0"
    )

  groups: Dict[str, List[Dict[str, Any]]] = {}
  for rec in valid_records:
    groups.setdefault(rec["group_key"], []).append(rec)

  group_keys = sorted(groups.keys())
  rng = random.Random(seed)
  rng.shuffle(group_keys)

  n_groups = len(group_keys)
  val_count = max(1, int(round(n_groups * val_ratio))) if val_ratio > 0 and n_groups >= 2 else 0
  test_count = max(1, int(round(n_groups * test_ratio))) if test_ratio > 0 and n_groups >= 3 else 0
  if val_count + test_count >= n_groups:
    val_count = 1 if val_ratio > 0 and n_groups >= 2 else 0
    test_count = 1 if test_ratio > 0 and (n_groups - val_count) >= 2 else 0

  val_keys = set(group_keys[:val_count])
  test_keys = set(group_keys[val_count : val_count + test_count])

  train_records: List[Dict[str, Any]] = []
  val_records: List[Dict[str, Any]] = []
  test_records: List[Dict[str, Any]] = []
  for gk in group_keys:
    if gk in val_keys:
      val_records.extend(groups[gk])
    elif gk in test_keys:
      test_records.extend(groups[gk])
    else:
      train_records.extend(groups[gk])
  return train_records, val_records, test_records


def select_group_subset(
    records: List[Dict[str, Any]],
    sample_fraction: float,
    seed: int,
) -> List[Dict[str, Any]]:
  """Deterministically retain sample_fraction of utterance groups."""
  if not (0.0 < sample_fraction <= 1.0):
    raise ValueError(f"sample_fraction must be in (0.0, 1.0], got {sample_fraction}")
  if sample_fraction >= 1.0:
    return records

  groups: Dict[str, List[Dict[str, Any]]] = {}
  for rec in records:
    groups.setdefault(rec["group_key"], []).append(rec)

  group_keys = sorted(groups.keys())
  rng = random.Random(seed)
  rng.shuffle(group_keys)
  keep_count = max(1, int(round(len(group_keys) * sample_fraction)))
  kept: List[Dict[str, Any]] = []
  for gk in group_keys[:keep_count]:
    kept.extend(groups[gk])
  return kept


def prepare_dataset(args: argparse.Namespace) -> Dict[str, Any]:
  dataset_dir = Path(args.dataset_dir).resolve()
  if not dataset_dir.is_dir():
    raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

  csv_path = discover_csv_file(dataset_dir, args.csv_file)
  audio_dir = discover_audio_dir(dataset_dir, csv_path, args.audio_dir)
  output_audio_dir = Path(args.output_audio_dir).resolve()
  train_filelist = Path(args.train_filelist).resolve()
  val_filelist = Path(args.val_filelist).resolve()
  test_filelist = Path(args.test_filelist).resolve()
  split_manifest_path = Path(args.split_manifest_path).resolve()
  report_path = Path(args.report_path).resolve()
  excluded_path = Path(args.excluded_path).resolve()
  speaker_map_path = Path(args.speaker_map_path).resolve()

  for p in (
      train_filelist,
      val_filelist,
      test_filelist,
      split_manifest_path,
      report_path,
      excluded_path,
      speaker_map_path,
  ):
    p.parent.mkdir(parents=True, exist_ok=True)

  logger.info("Dataset dir: %s", dataset_dir)
  logger.info("Metadata CSV: %s", csv_path)
  logger.info("Audio dir: %s", audio_dir)

  with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    if not reader.fieldnames:
      raise ValueError(f"CSV file has no header row: {csv_path}")
    speaker_col, audio_col, text_col = detect_columns(reader.fieldnames)
    rows = list(reader)

  logger.info(
      "Detected columns -> speaker=%s, audio=%s, text=%s (%d rows)",
      speaker_col,
      audio_col,
      text_col,
      len(rows),
  )

  total_csv_rows = len(rows)
  if args.exclude_augmented:
    rows = [
        r for r in rows
        if not _AUG_SUFFIX_RE.search(Path((r.get(audio_col) or "").strip()).stem)
    ]
    logger.info("Removed %d _fast/_slow copies (%d rows left)", total_csv_rows - len(rows), len(rows))

  if args.sample_fraction < 1.0:
    if not (0.0 < args.sample_fraction <= 1.0):
      raise ValueError(f"--sample-fraction must be in (0.0, 1.0], got {args.sample_fraction}")
    row_groups: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
      spk = (row.get(speaker_col) or "spk0").strip() if speaker_col else "spk0"
      ref = (row.get(audio_col) or "").strip()
      gk = utterance_group_key(ref, spk)
      row_groups.setdefault(gk, []).append(row)
    all_gks = sorted(row_groups.keys())
    rng = random.Random(args.seed)
    rng.shuffle(all_gks)
    keep_gks = all_gks[: max(1, int(round(len(all_gks) * args.sample_fraction)))]
    rows = [r for gk in keep_gks for r in row_groups[gk]]
    logger.info(
        "Sampled %.1f%% of utterance groups (%d/%d groups -> %d CSV rows)",
        args.sample_fraction * 100.0,
        len(keep_gks),
        len(all_gks),
        len(rows),
    )

  seen_audio_refs = set()
  seen_paths = set()
  sr_dist: Counter = Counter()
  ch_dist: Counter = Counter()
  unsupported_chars: Counter = Counter()
  exclusion_reasons: Counter = Counter()
  excluded_records: List[Dict[str, Any]] = []
  valid_records: List[Dict[str, Any]] = []
  durations: List[float] = []
  text_lengths: List[int] = []

  def exclude(row_idx: int, wav_ref: str, speaker: str, reason: str, detail: str = "") -> None:
    exclusion_reasons[reason] += 1
    excluded_records.append(
        {
            "row": row_idx,
            "speaker": speaker,
            "wav_id": wav_ref,
            "reason": reason,
            "detail": detail,
        }
    )

  for idx, row in enumerate(rows):
    speaker = (row.get(speaker_col) or "spk0").strip() if speaker_col else "spk0"
    wav_ref = (row.get(audio_col) or "").strip()
    raw_text = row.get(text_col) or ""

    if not wav_ref:
      exclude(idx, wav_ref, speaker, "empty_audio_ref")
      continue

    dedup_key = (speaker, wav_ref)
    if dedup_key in seen_audio_refs:
      exclude(idx, wav_ref, speaker, "duplicate_metadata_record")
      continue
    seen_audio_refs.add(dedup_key)

    cleaned = amharic_cleaners(raw_text).replace("|", " ").strip()
    if not cleaned:
      exclude(idx, wav_ref, speaker, "empty_transcript")
      continue

    bad_chars = find_unsupported_symbols(cleaned)
    if bad_chars:
      for ch in bad_chars:
        unsupported_chars[ch] += 1
      exclude(
          idx,
          wav_ref,
          speaker,
          "unsupported_characters",
          ",".join(f"{c}(U+{ord(c):04X})" for c in bad_chars),
      )
      continue

    # Verify text_to_sequence succeeds deterministically
    text_to_sequence(cleaned, ["amharic_cleaners"])

    src_path = resolve_audio_path(dataset_dir, audio_dir, wav_ref, speaker, csv_dir=csv_path.parent)
    if src_path is None:
      exclude(idx, wav_ref, speaker, "missing_audio_file")
      continue

    src_resolved = str(src_path.resolve())
    if src_resolved in seen_paths:
      exclude(idx, wav_ref, speaker, "duplicate_audio_path", src_resolved)
      continue
    seen_paths.add(src_resolved)

    try:
      audio, orig_sr, orig_ch, backend = decode_audio(src_path)
    except Exception as exc:
      exclude(idx, wav_ref, speaker, "invalid_or_unreadable_audio", str(exc))
      continue

    sr_dist[str(orig_sr)] += 1
    ch_dist[str(orig_ch)] += 1

    if audio.size == 0 or not np.isfinite(audio).all():
      exclude(idx, wav_ref, speaker, "empty_or_nonfinite_audio")
      continue

    if float(np.max(np.abs(audio))) < 1e-6:
      exclude(idx, wav_ref, speaker, "silent_audio")
      continue

    dur_sec = float(audio.size) / float(orig_sr)
    if dur_sec < args.min_duration:
      exclude(idx, wav_ref, speaker, "too_short_audio", f"{dur_sec:.3f}s")
      continue
    if args.max_duration > 0 and dur_sec > args.max_duration:
      exclude(idx, wav_ref, speaker, "too_long_audio", f"{dur_sec:.3f}s")
      continue

    # Reuse original file if it is already 16kHz mono RIFF WAV and --reuse-valid-wavs is set
    already_target_pcm = (
        backend == "scipy" and orig_sr == args.target_sr and orig_ch == 1
    )
    if args.reuse_valid_wavs and already_target_pcm:
      final_audio_path = src_path.resolve()
    else:
      rel_name = f"{speaker}_{Path(wav_ref).stem}.wav"
      final_audio_path = (output_audio_dir / speaker / rel_name).resolve()
      if args.overwrite_audio or not final_audio_path.is_file():
        resampled = resample_audio(audio, orig_sr, args.target_sr)
        export_pcm16_wav(resampled, args.target_sr, final_audio_path)

    durations.append(dur_sec)
    text_lengths.append(len(cleaned))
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

  if not valid_records:
    raise RuntimeError("No valid records remained after preprocessing!")

  # Speaker mapping
  unique_speakers = sorted({r["speaker"] for r in valid_records})
  speaker_map = {spk: i for i, spk in enumerate(unique_speakers)}
  use_multi_speaker = (not args.single_speaker) and (len(unique_speakers) > 1)

  with open(speaker_map_path, "w", encoding="utf-8") as f:
    json.dump(
        {
            "n_speakers": len(unique_speakers) if use_multi_speaker else 0,
            "unique_speaker_count": len(unique_speakers),
            "speaker_to_id": speaker_map,
        },
        f,
        ensure_ascii=False,
        indent=2,
    )

  # Deterministic group-based train/val/test split (prevents augmented utterance leakage)
  train_records, val_records, test_records = split_records_by_group(
      valid_records, args.val_ratio, args.test_ratio, args.seed
  )
  train_groups = {r["group_key"] for r in train_records}
  val_groups = {r["group_key"] for r in val_records}
  test_groups = {r["group_key"] for r in test_records}
  assert train_groups.isdisjoint(val_groups), "Data leakage between train and val!"
  assert train_groups.isdisjoint(test_groups), "Data leakage between train and test!"
  assert val_groups.isdisjoint(test_groups), "Data leakage between val and test!"

  total_valid = len(valid_records)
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
  with open(split_manifest_path, "w", encoding="utf-8") as f:
    json.dump(split_manifest, f, ensure_ascii=False, indent=2)

  def format_line(rec: Dict[str, Any]) -> str:
    if use_multi_speaker:
      sid = speaker_map[rec["speaker"]]
      return f"{rec['audio_path']}|{sid}|{rec['text']}\n"
    return f"{rec['audio_path']}|{rec['text']}\n"

  with open(train_filelist, "w", encoding="utf-8") as f:
    f.writelines(format_line(r) for r in train_records)
  with open(val_filelist, "w", encoding="utf-8") as f:
    f.writelines(format_line(r) for r in val_records)
  with open(test_filelist, "w", encoding="utf-8") as f:
    f.writelines(format_line(r) for r in test_records)

  with open(excluded_path, "w", encoding="utf-8") as f:
    for item in excluded_records:
      f.write(json.dumps(item, ensure_ascii=False) + "\n")

  dur_arr = np.array(durations, dtype=np.float64)
  txt_arr = np.array(text_lengths, dtype=np.int64)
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

  with open(report_path, "w", encoding="utf-8") as f:
    json.dump(report, f, ensure_ascii=False, indent=2)

  logger.info("Preprocessing complete!")
  logger.info("  Total CSV records : %d", report["total_metadata_records"])
  logger.info("  Valid recordings  : %d", report["valid_recordings"])
  logger.info("  Excluded records  : %d %s", report["excluded_recordings"], dict(exclusion_reasons))
  logger.info(
      "  Train / Val / Test: %d (%.2f%%) / %d (%.2f%%) / %d (%.2f%%)",
      len(train_records), split_manifest["percentages"]["train"],
      len(val_records), split_manifest["percentages"]["val"],
      len(test_records), split_manifest["percentages"]["test"],
  )
  logger.info("  Speakers (valid)  : %d (multi_speaker=%s)", len(unique_speakers), use_multi_speaker)
  logger.info("  Total audio hours : %.2f h", report["duration_stats_sec"]["total_hours"])
  logger.info("  Report written to : %s", report_path)
  return report


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Prepare Amharic dataset for VITS.")
  parser.add_argument(
      "--dataset-dir",
      default=str(PROJECT_ROOT / "amharic_dataset"),
      help="Path to dataset directory containing CSV and wav/",
  )
  parser.add_argument("--csv-file", default=None, help="Optional CSV filename or path")
  parser.add_argument("--audio-dir", default=None, help="Optional audio root directory")
  parser.add_argument(
      "--output-audio-dir",
      default=str(PROJECT_ROOT / "prepared_amharic_wavs"),
      help="Writable directory for resampled/mono PCM16 WAVs",
  )
  parser.add_argument(
      "--train-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_train.txt"),
  )
  parser.add_argument(
      "--val-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_val.txt"),
  )
  parser.add_argument(
      "--test-filelist",
      default=str(PROJECT_ROOT / "filelists" / "amharic_test.txt"),
  )
  parser.add_argument(
      "--split-manifest-path",
      default=str(PROJECT_ROOT / "filelists" / "split_manifest.json"),
  )
  parser.add_argument(
      "--speaker-map-path",
      default=str(PROJECT_ROOT / "filelists" / "speaker_map.json"),
  )
  parser.add_argument(
      "--report-path",
      default=str(PROJECT_ROOT / "filelists" / "amharic_preprocessing_report.json"),
  )
  parser.add_argument(
      "--excluded-path",
      default=str(PROJECT_ROOT / "filelists" / "amharic_excluded_records.jsonl"),
  )
  parser.add_argument("--target-sr", type=int, default=16000)
  parser.add_argument(
      "--sample-fraction",
      type=float,
      default=1.0,
      help="Fraction of dataset utterance groups to use (e.g. 0.10 for 10%% pilot run, 1.0 for full dataset)",
  )
  parser.add_argument("--val-ratio", type=float, default=0.05)
  parser.add_argument("--test-ratio", type=float, default=0.05)
  parser.add_argument("--min-duration", type=float, default=0.55)
  parser.add_argument("--max-duration", type=float, default=16.0)
  parser.add_argument("--seed", type=int, default=1234)
  parser.add_argument("--single-speaker", action="store_true")
  parser.add_argument(
      "--reuse-valid-wavs",
      action="store_true",
      default=True,
      help="Point directly to original WAVs when already target_sr mono PCM16",
  )
  parser.add_argument(
      "--no-reuse-valid-wavs",
      dest="reuse_valid_wavs",
      action="store_false",
      help="Always copy/export all WAVs to --output-audio-dir",
  )
  parser.add_argument("--overwrite-audio", action="store_true")
  parser.add_argument(
      "--exclude-augmented",
      action="store_true",
      help="Skip the _fast/_slow speed copies and use only the original recordings",
  )
  return parser.parse_args()


if __name__ == "__main__":
  prepare_dataset(parse_args())

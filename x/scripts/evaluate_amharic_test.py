"""Independent final evaluation of a trained Amharic VITS model on the held-out test set."""

# Command line options
import argparse
# JSON
import json
# Math
import math
# File paths
from pathlib import Path
# Python system tools
import sys
# Type hints
from typing import Any, Dict, List

# NumPy
import numpy as np
# PyTorch
import torch
# Ready-made functions
from torch.nn import functional as F
# Data batches
from torch.utils.data import DataLoader

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If unknown to Python
if str(PROJECT_ROOT) not in sys.path:
  # Add it
  sys.path.insert(0, str(PROJECT_ROOT))

# Project helpers
import commons
# Settings and saving
import utils
# Data readers
from data_utils import (
    TextAudioCollate,
    TextAudioLoader,
    TextAudioSpeakerCollate,
    TextAudioSpeakerLoader,
)
# Speech functions
from infer_amharic import load_generator, save_wav, synthesize_text
# KL mistake
from losses import kl_loss
# Mel spectrograms
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
# Unknown characters
from text import find_unsupported_symbols


# Picks the best model
def resolve_best_or_latest_checkpoint(model_dir: Path) -> Path:
  # Best file
  best = model_dir / "G_best.pth"
  # If it exists
  if best.is_file():
    # Use it
    return best
  # Otherwise the newest
  return Path(utils.latest_checkpoint_path(str(model_dir), "G_*.pth"))


# Tests a model on clips it never trained on
def evaluate_test_set(
    config_path: Path,
    checkpoint_path: Path,
    test_filelist: Path,
    output_dir: Path,
    max_synth_samples: int = 10,
    batch_size: int = 4,
) -> Dict[str, Any]:
  # GPU or CPU
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  # Load the model
  net_g, hps = load_generator(str(config_path), str(checkpoint_path), device)
  # Many speakers?
  use_speakers = int(getattr(hps.data, "n_speakers", 0)) > 1

  # Data reader
  ds_cls = TextAudioSpeakerLoader if use_speakers else TextAudioLoader
  # Padding tool
  collate_fn = TextAudioSpeakerCollate() if use_speakers else TextAudioCollate()
  # Open the test list
  test_ds = ds_cls(str(test_filelist), hps.data)
  # Batches
  test_loader = DataLoader(
      test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
  )

  # Sum of mel
  total_mel = 0.0
  # Sum of KL
  total_kl = 0.0
  # Sum of duration
  total_dur = 0.0
  # Batch count
  n_batches = 0

  # No learning
  with torch.no_grad():
    # Each batch
    for batch in test_loader:
      # With speakers
      if use_speakers:
        # Move to the device
        x, x_len, spec, spec_len, y, y_len, sid = [t.to(device) for t in batch]
        # Run the model
        y_hat, l_len, _, ids_slice, _, z_mask, latents = net_g(
            x, x_len, spec, spec_len, sid
        )
      # Without speakers
      else:
        # Move
        x, x_len, spec, spec_len, y, y_len = [t.to(device) for t in batch]
        # Run
        y_hat, l_len, _, ids_slice, _, z_mask, latents = net_g(
            x, x_len, spec, spec_len
        )
      # Hidden codes
      _, z_p, m_p, logs_p, _, logs_q = latents
      # Real mel
      mel_full = spec_to_mel_torch(
          spec, hps.data.filter_length, hps.data.n_mel_channels,
          hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
      )
      # Matching piece
      y_mel = commons.slice_segments(
          mel_full, ids_slice, hps.train.segment_size // hps.data.hop_length
      )
      # Made mel
      y_hat_mel = mel_spectrogram_torch(
          y_hat.squeeze(1).float(), hps.data.filter_length,
          hps.data.n_mel_channels, hps.data.sampling_rate,
          hps.data.hop_length, hps.data.win_length,
          hps.data.mel_fmin, hps.data.mel_fmax,
      )
      # Mel mistake
      total_mel += F.l1_loss(y_mel, y_hat_mel).item() * hps.train.c_mel
      # KL mistake
      total_kl += kl_loss(z_p, logs_q, m_p, logs_p, z_mask).item() * hps.train.c_kl
      # Duration mistake
      total_dur += l_len.float().sum().item()
      # Count
      n_batches += 1

  # Synthesize held-out test sentences for listening & waveform quality inspection
  # Output folder
  output_dir.mkdir(parents=True, exist_ok=True)
  # Test lines
  test_entries = utils.load_filepaths_and_text(str(test_filelist))
  # Made samples
  synth_samples: List[Dict[str, Any]] = []
  # Make speech for the first few
  for idx, entry in enumerate(test_entries[:max_synth_samples], start=1):
    # With speaker
    if len(entry) == 3:
      # Read the parts
      _, sid_str, transcript = entry
      # Speaker number
      spk_id = int(sid_str)
    # Without
    else:
      # Read the parts
      _, transcript = entry
      # Speaker 0
      spk_id = 0

    # Text to speech
    audio = synthesize_text(net_g, hps, transcript, device, speaker_id=spk_id)
    # File name
    out_wav = output_dir / f"test_sample_{idx:02d}.wav"
    # Save
    save_wav(audio, hps.data.sampling_rate, out_wav)
    # Length in seconds
    dur = float(len(audio)) / float(hps.data.sampling_rate)
    # Loudness
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    # Loudest point
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    # Record the details
    synth_samples.append(
        {
            "file": str(out_wav),
            "speaker_id": spk_id,
            "transcript": transcript,
            "duration_s": round(dur, 3),
            "rms": round(rms, 4),
            "peak": round(peak, 4),
            "is_finite": bool(np.isfinite(audio).all()),
            "unsupported_chars": find_unsupported_symbols(transcript, hps.data.text_cleaners),
        }
    )

  # Average mel
  mel_avg = total_mel / max(1, n_batches)
  # Average KL
  kl_avg = total_kl / max(1, n_batches)
  # Average duration
  dur_avg = total_dur / max(1, n_batches)
  # The numbers must be valid
  assert math.isfinite(mel_avg) and math.isfinite(kl_avg), "Non-finite test metrics!"

  # The report
  report = {
      "checkpoint": str(checkpoint_path),
      "config": str(config_path),
      "test_filelist": str(test_filelist),
      "test_sample_count": len(test_ds),
      "objective_metrics": {
          "test/loss_mel": round(mel_avg, 4),
          "test/loss_kl": round(kl_avg, 4),
          "test/loss_dur": round(dur_avg, 4),
          "test/loss_total": round(mel_avg + kl_avg + dur_avg, 4),
      },
      "cer_wer_status": "Not computed (requires an external Amharic ASR model).",
      "mos_note": "MOS requires human native-Amharic listening evaluation and is never fabricated.",
      "synthesized_samples": synth_samples,
  }
  # Report file
  report_path = output_dir / "test_evaluation_report.json"
  # Write it
  report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
  # Give it back
  return report


# Command line program
def main() -> None:
  # Options
  parser = argparse.ArgumentParser(description="Evaluate VITS on the untouched test split.")
  # Settings
  parser.add_argument("-c", "--config", required=True)
  # Model file
  parser.add_argument("-m", "--checkpoint", default=None, help="Path to G_best.pth or G_*.pth")
  # Or model folder
  parser.add_argument("--model-dir", default=None, help="Model log dir if --checkpoint omitted")
  # Test list
  parser.add_argument("--test-filelist", required=True)
  # Output folder
  parser.add_argument("-o", "--output-dir", default="outputs_amharic_test")
  # How many sounds to make
  parser.add_argument("--max-samples", type=int, default=10)
  # Batch size
  parser.add_argument("--batch-size", type=int, default=4)
  # Read
  args = parser.parse_args()

  # If a model file is given
  if args.checkpoint:
    # Use it
    ckpt = Path(args.checkpoint)
  # If a folder is given
  elif args.model_dir:
    # Pick the best
    ckpt = resolve_best_or_latest_checkpoint(Path(args.model_dir))
  # Otherwise
  else:
    # Stop
    raise ValueError("Provide either --checkpoint or --model-dir.")

  # Run the test
  report = evaluate_test_set(
      Path(args.config),
      ckpt,
      Path(args.test_filelist),
      Path(args.output_dir),
      max_synth_samples=args.max_samples,
      batch_size=args.batch_size,
  )
  # Print numbers
  print(json.dumps(report["objective_metrics"], indent=2))
  # Print the report place
  print(f"[OK] Saved test evaluation report to {Path(args.output_dir) / 'test_evaluation_report.json'}")


# If run directly
if __name__ == "__main__":
  # Start
  main()

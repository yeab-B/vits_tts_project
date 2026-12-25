"""Independent final evaluation of a trained Amharic VITS model on the held-out test set."""

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import commons
import utils
from data_utils import (
    TextAudioCollate,
    TextAudioLoader,
    TextAudioSpeakerCollate,
    TextAudioSpeakerLoader,
)
from infer_amharic import load_generator, save_wav, synthesize_text
from losses import kl_loss
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch
from text import find_unsupported_symbols


def resolve_best_or_latest_checkpoint(model_dir: Path) -> Path:
  best = model_dir / "G_best.pth"
  if best.is_file():
    return best
  return Path(utils.latest_checkpoint_path(str(model_dir), "G_*.pth"))


def evaluate_test_set(
    config_path: Path,
    checkpoint_path: Path,
    test_filelist: Path,
    output_dir: Path,
    max_synth_samples: int = 10,
    batch_size: int = 4,
) -> Dict[str, Any]:
  device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
  net_g, hps = load_generator(str(config_path), str(checkpoint_path), device)
  use_speakers = int(getattr(hps.data, "n_speakers", 0)) > 1

  ds_cls = TextAudioSpeakerLoader if use_speakers else TextAudioLoader
  collate_fn = TextAudioSpeakerCollate() if use_speakers else TextAudioCollate()
  test_ds = ds_cls(str(test_filelist), hps.data)
  test_loader = DataLoader(
      test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
  )

  total_mel = 0.0
  total_kl = 0.0
  total_dur = 0.0
  n_batches = 0

  with torch.no_grad():
    for batch in test_loader:
      if use_speakers:
        x, x_len, spec, spec_len, y, y_len, sid = [t.to(device) for t in batch]
        y_hat, l_len, _, ids_slice, _, z_mask, latents = net_g(
            x, x_len, spec, spec_len, sid
        )
      else:
        x, x_len, spec, spec_len, y, y_len = [t.to(device) for t in batch]
        y_hat, l_len, _, ids_slice, _, z_mask, latents = net_g(
            x, x_len, spec, spec_len
        )
      _, z_p, m_p, logs_p, _, logs_q = latents
      mel_full = spec_to_mel_torch(
          spec, hps.data.filter_length, hps.data.n_mel_channels,
          hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax,
      )
      y_mel = commons.slice_segments(
          mel_full, ids_slice, hps.train.segment_size // hps.data.hop_length
      )
      y_hat_mel = mel_spectrogram_torch(
          y_hat.squeeze(1).float(), hps.data.filter_length,
          hps.data.n_mel_channels, hps.data.sampling_rate,
          hps.data.hop_length, hps.data.win_length,
          hps.data.mel_fmin, hps.data.mel_fmax,
      )
      total_mel += F.l1_loss(y_mel, y_hat_mel).item() * hps.train.c_mel
      total_kl += kl_loss(z_p, logs_q, m_p, logs_p, z_mask).item() * hps.train.c_kl
      total_dur += l_len.float().sum().item()
      n_batches += 1

  # Synthesize held-out test sentences for listening & waveform quality inspection
  output_dir.mkdir(parents=True, exist_ok=True)
  test_entries = utils.load_filepaths_and_text(str(test_filelist))
  synth_samples: List[Dict[str, Any]] = []
  for idx, entry in enumerate(test_entries[:max_synth_samples], start=1):
    if len(entry) == 3:
      _, sid_str, transcript = entry
      spk_id = int(sid_str)
    else:
      _, transcript = entry
      spk_id = 0

    audio = synthesize_text(net_g, hps, transcript, device, speaker_id=spk_id)
    out_wav = output_dir / f"test_sample_{idx:02d}.wav"
    save_wav(audio, hps.data.sampling_rate, out_wav)
    dur = float(len(audio)) / float(hps.data.sampling_rate)
    rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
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

  mel_avg = total_mel / max(1, n_batches)
  kl_avg = total_kl / max(1, n_batches)
  dur_avg = total_dur / max(1, n_batches)
  assert math.isfinite(mel_avg) and math.isfinite(kl_avg), "Non-finite test metrics!"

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
  report_path = output_dir / "test_evaluation_report.json"
  report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
  return report


def main() -> None:
  parser = argparse.ArgumentParser(description="Evaluate VITS on the untouched test split.")
  parser.add_argument("-c", "--config", required=True)
  parser.add_argument("-m", "--checkpoint", default=None, help="Path to G_best.pth or G_*.pth")
  parser.add_argument("--model-dir", default=None, help="Model log dir if --checkpoint omitted")
  parser.add_argument("--test-filelist", required=True)
  parser.add_argument("-o", "--output-dir", default="outputs_amharic_test")
  parser.add_argument("--max-samples", type=int, default=10)
  parser.add_argument("--batch-size", type=int, default=4)
  args = parser.parse_args()

  if args.checkpoint:
    ckpt = Path(args.checkpoint)
  elif args.model_dir:
    ckpt = resolve_best_or_latest_checkpoint(Path(args.model_dir))
  else:
    raise ValueError("Provide either --checkpoint or --model-dir.")

  report = evaluate_test_set(
      Path(args.config),
      ckpt,
      Path(args.test_filelist),
      Path(args.output_dir),
      max_synth_samples=args.max_samples,
      batch_size=args.batch_size,
  )
  print(json.dumps(report["objective_metrics"], indent=2))
  print(f"[OK] Saved test evaluation report to {Path(args.output_dir) / 'test_evaluation_report.json'}")


if __name__ == "__main__":
  main()

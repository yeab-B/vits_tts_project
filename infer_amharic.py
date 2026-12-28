"""Amharic VITS speech synthesis inference script.

Uses the exact same symbol inventory, amharic_cleaners, and add_blank
convention as training. Supports both single-speaker and multi-speaker models.
"""

import argparse
import json
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.io import wavfile
import torch

import commons
import utils
from models import SynthesizerTrn
from text import text_to_sequence
from text.symbols import symbols


DEFAULT_TEST_SENTENCES = [
    "ሰላም፡ እንደምን አለህ፡ ይህ የአማርኛ ድምፅ ሙከራ ነው።",
    "ኢትዮጵያ ታሪካዊ እና ውብ ሀገር ናት።",
    "የሰው ልጅ በነፃነት የመኖር መብት አለው።",
    "ትምህርት ለሕይወት መሠረት ነው።",
    "አመሰግናለሁ።",
]


def prepare_text_tensor(text: str, hps) -> torch.LongTensor:
  """Clean and convert Amharic text to model input symbol IDs."""
  text_norm = text_to_sequence(text, hps.data.text_cleaners)
  if hps.data.add_blank:
    text_norm = commons.intersperse(text_norm, 0)
  return torch.LongTensor(text_norm)


def load_generator(config_path: str, checkpoint_path: str, device: torch.device):
  """Load config, instantiate SynthesizerTrn, and restore generator weights."""
  hps = utils.get_hparams_from_file(config_path)
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  net_g = SynthesizerTrn(
      len(symbols),
      hps.data.filter_length // 2 + 1,
      hps.train.segment_size // hps.data.hop_length,
      n_speakers=n_speakers,
      **hps.model,
  ).to(device)
  net_g.eval()
  utils.load_checkpoint(checkpoint_path, net_g, None)
  return net_g, hps


def synthesize_text(
    net_g: SynthesizerTrn,
    hps,
    text: str,
    device: torch.device,
    speaker_id: int = 0,
    noise_scale: float = 0.667,
    noise_scale_w: float = 0.8,
    length_scale: float = 1.0,
) -> np.ndarray:
  """Synthesize a single Amharic sentence into a float32 waveform."""
  if not text_to_sequence(text, hps.data.text_cleaners):
    raise ValueError("Text is empty; type an Amharic sentence.")
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  if n_speakers > 1 and not 0 <= speaker_id < n_speakers:
    raise ValueError(f"Speaker must be between 0 and {n_speakers - 1}, got {speaker_id}.")
  stn_tst = prepare_text_tensor(text, hps)
  with torch.no_grad():
    x_tst = stn_tst.to(device).unsqueeze(0)
    x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).to(device)
    sid = torch.LongTensor([speaker_id]).to(device) if n_speakers > 1 else None
    audio = (
        net_g.infer(
            x_tst,
            x_tst_lengths,
            sid=sid,
            noise_scale=noise_scale,
            noise_scale_w=noise_scale_w,
            length_scale=length_scale,
        )[0][0, 0]
        .data.cpu()
        .float()
        .numpy()
    )
  return audio


def save_wav(audio: np.ndarray, sampling_rate: int, out_path: Path) -> None:
  out_path.parent.mkdir(parents=True, exist_ok=True)
  peak = float(np.max(np.abs(audio))) if audio.size else 0.0
  if peak > 0.99:
    audio = audio * (0.99 / peak)
  pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
  wavfile.write(str(out_path), sampling_rate, pcm16)


def file_next_to_checkpoint(checkpoint_path: str, name: str, option: str) -> str:
  """Return the file saved beside the checkpoint; never guess a different model's file."""
  path = Path(checkpoint_path).parent / name
  if not path.is_file():
    raise FileNotFoundError(
        f"{name} not found next to the checkpoint ({path}); pass it with {option}."
    )
  return str(path)


def resolve_speaker_id(speaker_arg: str, speaker_map_path: Optional[str]) -> int:
  if speaker_arg.isdigit():
    return int(speaker_arg)
  if speaker_map_path and os.path.isfile(speaker_map_path):
    with open(speaker_map_path, "r", encoding="utf-8") as f:
      data = json.load(f)
    mapping = data.get("speaker_to_id", {})
    if speaker_arg in mapping:
      return int(mapping[speaker_arg])
  raise ValueError(f"Unknown speaker {speaker_arg!r}; pass an integer ID or valid speaker_map.json.")


def main() -> None:
  parser = argparse.ArgumentParser(description="Synthesize Amharic speech with VITS.")
  parser.add_argument("-c", "--config", default=None, help="Default: config.json next to the checkpoint")
  parser.add_argument("-m", "--checkpoint", required=True, help="Path to G_*.pth")
  parser.add_argument("-o", "--output-dir", default="outputs_amharic")
  parser.add_argument("-s", "--speaker", default="0", help="Speaker ID or speaker name")
  parser.add_argument("--speaker-map", default=None, help="Default: speaker_map.json next to the checkpoint")
  parser.add_argument("--text", nargs="*", default=None, help="Sentences to synthesize")
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  parser.add_argument("--noise-scale", type=float, default=0.667)
  parser.add_argument("--noise-scale-w", type=float, default=0.8)
  parser.add_argument("--length-scale", type=float, default=1.0)
  args = parser.parse_args()

  device = torch.device(args.device)
  config = args.config or file_next_to_checkpoint(args.checkpoint, "config.json", "--config")
  net_g, hps = load_generator(config, args.checkpoint, device)
  sid = 0
  if int(getattr(hps.data, "n_speakers", 0)) > 1:
    speaker_map = args.speaker_map
    if not args.speaker.isdigit() and not speaker_map:  # A numeric ID needs no map.
      speaker_map = file_next_to_checkpoint(args.checkpoint, "speaker_map.json", "--speaker-map")
    sid = resolve_speaker_id(args.speaker, speaker_map)
  sentences: List[str] = args.text if args.text else DEFAULT_TEST_SENTENCES

  out_dir = Path(args.output_dir)
  for idx, sentence in enumerate(sentences, start=1):
    audio = synthesize_text(
        net_g,
        hps,
        sentence,
        device,
        speaker_id=sid,
        noise_scale=args.noise_scale,
        noise_scale_w=args.noise_scale_w,
        length_scale=args.length_scale,
    )
    out_path = out_dir / f"amharic_{idx:02d}.wav"
    save_wav(audio, hps.data.sampling_rate, out_path)
    dur = len(audio) / float(hps.data.sampling_rate)
    print(f"[{idx}/{len(sentences)}] Saved {out_path} ({dur:.2f}s): {sentence}")


if __name__ == "__main__":
  main()

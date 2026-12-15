"""Validate a VITS JSON configuration and instantiate SynthesizerTrn."""

import argparse
import math
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import utils
from text import cleaners as text_cleaners
from text.symbols import PAD_ID, symbols


def validate_config(config_path: str, instantiate_model: bool = True) -> utils.HParams:
  """Load config_path, validate invariants, and optionally construct VITS models."""
  if not os.path.isfile(config_path):
    raise FileNotFoundError(f"Config file not found: {config_path}")

  hps = utils.get_hparams_from_file(config_path)

  # Audio / STFT / Decoder invariants
  upsample_prod = math.prod(hps.model.upsample_rates)
  if upsample_prod != hps.data.hop_length:
    raise ValueError(
        f"Product of model.upsample_rates ({upsample_prod}) must equal "
        f"data.hop_length ({hps.data.hop_length})."
    )
  if hps.train.segment_size % hps.data.hop_length != 0:
    raise ValueError(
        f"train.segment_size ({hps.train.segment_size}) must be divisible by "
        f"data.hop_length ({hps.data.hop_length})."
    )
  if hps.data.sampling_rate <= 0 or hps.data.filter_length <= 0:
    raise ValueError("data.sampling_rate and data.filter_length must be positive.")

  # Speaker invariants
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  gin_channels = int(getattr(hps.model, "gin_channels", 0))
  if n_speakers == 1:
    raise ValueError("data.n_speakers must be 0 (single-speaker) or >= 2 (multi-speaker).")
  if n_speakers > 1 and gin_channels <= 0:
    raise ValueError("model.gin_channels must be > 0 when data.n_speakers > 1.")

  # Symbol & cleaner invariants
  if PAD_ID != 0:
    raise ValueError(f"Expected PAD_ID == 0 for add_blank compatibility, got {PAD_ID}.")
  for cleaner_name in hps.data.text_cleaners:
    if not hasattr(text_cleaners, cleaner_name):
      raise ValueError(f"Unknown text cleaner in config: {cleaner_name!r}")

  spec_channels = hps.data.filter_length // 2 + 1
  segment_frames = hps.train.segment_size // hps.data.hop_length

  if instantiate_model:
    from models import MultiPeriodDiscriminator, SynthesizerTrn
    net_g = SynthesizerTrn(
        len(symbols),
        spec_channels,
        segment_frames,
        n_speakers=n_speakers,
        **hps.model,
    )
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    g_params = sum(p.numel() for p in net_g.parameters())
    d_params = sum(p.numel() for p in net_d.parameters())
    print(
        f"[OK] Validated {config_path}: n_symbols={len(symbols)}, "
        f"spec_channels={spec_channels}, segment_frames={segment_frames}, "
        f"upsample_prod={upsample_prod}, n_speakers={n_speakers}, "
        f"G_params={g_params:,}, D_params={d_params:,}"
    )
  else:
    print(
        f"[OK] Validated {config_path} (no-model): n_symbols={len(symbols)}, "
        f"spec_channels={spec_channels}, segment_frames={segment_frames}, "
        f"upsample_prod={upsample_prod}, n_speakers={n_speakers}"
    )
  return hps


def main() -> None:
  parser = argparse.ArgumentParser(description="Validate VITS configuration.")
  parser.add_argument(
      "-c", "--config", default="configs/amharic_base.json", help="Path to config JSON"
  )
  parser.add_argument(
      "--no-model", action="store_true", help="Skip model instantiation"
  )
  args = parser.parse_args()
  validate_config(args.config, instantiate_model=not args.no_model)


if __name__ == "__main__":
  main()

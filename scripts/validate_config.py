"""Validate a VITS JSON configuration and instantiate SynthesizerTrn."""

# Command line options
import argparse
# Math
import math
# Folders and files
import os
# Python system tools
import sys
# File paths
from pathlib import Path

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If unknown
if str(PROJECT_ROOT) not in sys.path:
  # Add it
  sys.path.insert(0, str(PROJECT_ROOT))

# Settings
import utils
# Cleaners
from text import cleaners as text_cleaners
# Characters
from text.symbols import PAD_ID, symbols


# Checks the settings file, so mistakes are found before training
def validate_config(config_path: str, instantiate_model: bool = True) -> utils.HParams:
  """Load config_path, validate invariants, and optionally construct VITS models."""
  # The file must exist
  if not os.path.isfile(config_path):
    # Stop
    raise FileNotFoundError(f"Config file not found: {config_path}")

  # Read it
  hps = utils.get_hparams_from_file(config_path)

  # Audio / STFT / Decoder invariants
  # The decoder stretches by the product of these numbers
  upsample_prod = math.prod(hps.model.upsample_rates)
  # It must equal the hop length
  if upsample_prod != hps.data.hop_length:
    # Stop
    raise ValueError(
        f"Product of model.upsample_rates ({upsample_prod}) must equal "
        f"data.hop_length ({hps.data.hop_length})."
    )
  # The piece size must divide evenly
  if hps.train.segment_size % hps.data.hop_length != 0:
    # Stop
    raise ValueError(
        f"train.segment_size ({hps.train.segment_size}) must be divisible by "
        f"data.hop_length ({hps.data.hop_length})."
    )
  # Sizes must be positive
  if hps.data.sampling_rate <= 0 or hps.data.filter_length <= 0:
    # Stop
    raise ValueError("data.sampling_rate and data.filter_length must be positive.")

  # Speaker invariants
  # Speakers
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  # Speaker code size
  gin_channels = int(getattr(hps.model, "gin_channels", 0))
  # 1 speaker is not allowed
  if n_speakers == 1:
    # Stop
    raise ValueError("data.n_speakers must be 0 (single-speaker) or >= 2 (multi-speaker).")
  # Many speakers need a voice code
  if n_speakers > 1 and gin_channels <= 0:
    # Stop
    raise ValueError("model.gin_channels must be > 0 when data.n_speakers > 1.")

  # Symbol & cleaner invariants
  # Padding must be number 0
  if PAD_ID != 0:
    # Stop
    raise ValueError(f"Expected PAD_ID == 0 for add_blank compatibility, got {PAD_ID}.")
  # Each cleaner
  for cleaner_name in hps.data.text_cleaners:
    # It must exist
    if not hasattr(text_cleaners, cleaner_name):
      # Stop
      raise ValueError(f"Unknown text cleaner in config: {cleaner_name!r}")

  # Spectrogram height
  spec_channels = hps.data.filter_length // 2 + 1
  # Frames in one piece
  segment_frames = hps.train.segment_size // hps.data.hop_length

  # If the model should be built
  if instantiate_model:
    # Load the model code
    from models import MultiPeriodDiscriminator, SynthesizerTrn
    # Build the model
    net_g = SynthesizerTrn(
        len(symbols),
        spec_channels,
        segment_frames,
        n_speakers=n_speakers,
        **hps.model,
    )
    # Build the judges
    net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm)
    # Count the model numbers
    g_params = sum(p.numel() for p in net_g.parameters())
    # Count the judge numbers
    d_params = sum(p.numel() for p in net_d.parameters())
    # Print the result
    print(
        f"[OK] Validated {config_path}: n_symbols={len(symbols)}, "
        f"spec_channels={spec_channels}, segment_frames={segment_frames}, "
        f"upsample_prod={upsample_prod}, n_speakers={n_speakers}, "
        f"G_params={g_params:,}, D_params={d_params:,}"
    )
  # Otherwise
  else:
    # Print without building
    print(
        f"[OK] Validated {config_path} (no-model): n_symbols={len(symbols)}, "
        f"spec_channels={spec_channels}, segment_frames={segment_frames}, "
        f"upsample_prod={upsample_prod}, n_speakers={n_speakers}"
    )
  # Give the settings
  return hps


# Command line program
def main() -> None:
  # Options
  parser = argparse.ArgumentParser(description="Validate VITS configuration.")
  # Settings file
  parser.add_argument(
      "-c", "--config", default="configs/amharic_base.json", help="Path to config JSON"
  )
  # Skip building
  parser.add_argument(
      "--no-model", action="store_true", help="Skip model instantiation"
  )
  # Read
  args = parser.parse_args()
  # Check
  validate_config(args.config, instantiate_model=not args.no_model)


# If run directly
if __name__ == "__main__":
  # Start
  main()

"""Amharic VITS speech synthesis inference script.

Uses the exact same symbol inventory, amharic_cleaners, and add_blank
convention as training. Supports both single-speaker and multi-speaker models.
"""

# Command line options
import argparse
# JSON files
import json
# Computer tools
import os
# File paths
from pathlib import Path
# Type hints
from typing import List, Optional

# NumPy
import numpy as np
# Save wav files
from scipy.io import wavfile
# PyTorch
import torch

# Project helpers
import commons
# Settings and loading
import utils
# The VITS model
from models import SynthesizerTrn
# Text to numbers
from text import text_to_sequence
# Character list
from text.symbols import symbols


# Sentences used when you give none
DEFAULT_TEST_SENTENCES = [
    "ሰላም፡ እንደምን አለህ፡ ይህ የአማርኛ ድምፅ ሙከራ ነው።",
    "ኢትዮጵያ ታሪካዊ እና ውብ ሀገር ናት።",
    "የሰው ልጅ በነፃነት የመኖር መብት አለው።",
    "ትምህርት ለሕይወት መሠረት ነው።",
    "አመሰግናለሁ።",
]


# Turns Amharic text into numbers
def prepare_text_tensor(text: str, hps) -> torch.LongTensor:
  """Clean and convert Amharic text to model input symbol IDs."""
  # Clean and convert, the same way as in training
  text_norm = text_to_sequence(text, hps.data.text_cleaners)
  # If training used blanks
  if hps.data.add_blank:
    # Add them
    text_norm = commons.intersperse(text_norm, 0)
  # Give a PyTorch list
  return torch.LongTensor(text_norm)


# Loads the trained model for speaking
def load_generator(config_path: str, checkpoint_path: str, device: torch.device):
  """Load config, instantiate SynthesizerTrn, and restore generator weights."""
  # Read the settings
  hps = utils.get_hparams_from_file(config_path)
  # Number of speakers
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  # Build the model
  net_g = SynthesizerTrn(
      # Number of characters
      len(symbols),
      # Spectrogram height
      hps.data.filter_length // 2 + 1,
      # Audio piece length
      hps.train.segment_size // hps.data.hop_length,
      # Speakers
      n_speakers=n_speakers,
      # Other settings
      **hps.model,
  # Move to GPU or CPU
  ).to(device)
  # Test mode
  net_g.eval()
  # Load the trained numbers
  utils.load_checkpoint(checkpoint_path, net_g, None)
  # Give model and settings
  return net_g, hps


# Makes speech from one sentence
def synthesize_text(
    # The model
    net_g: SynthesizerTrn,
    # Settings
    hps,
    # The sentence
    text: str,
    # GPU or CPU
    device: torch.device,
    # Which voice
    speaker_id: int = 0,
    # How much variety in the sound
    noise_scale: float = 0.667,
    # How much variety in the rhythm
    noise_scale_w: float = 0.8,
    # Speaking speed (bigger is slower)
    length_scale: float = 1.0,
) -> np.ndarray:
  """Synthesize a single Amharic sentence into a float32 waveform."""
  # If nothing is left after cleaning
  if not text_to_sequence(text, hps.data.text_cleaners):
    # Stop
    raise ValueError("Text is empty; type an Amharic sentence.")
  # Number of speakers
  n_speakers = int(getattr(hps.data, "n_speakers", 0))
  # If the speaker number is wrong
  if n_speakers > 1 and not 0 <= speaker_id < n_speakers:
    # Stop
    raise ValueError(f"Speaker must be between 0 and {n_speakers - 1}, got {speaker_id}.")
  # Text to numbers
  stn_tst = prepare_text_tensor(text, hps)
  # No learning
  with torch.no_grad():
    # Add the batch dimension
    x_tst = stn_tst.to(device).unsqueeze(0)
    # The length
    x_tst_lengths = torch.LongTensor([stn_tst.size(0)]).to(device)
    # Speaker number
    sid = torch.LongTensor([speaker_id]).to(device) if n_speakers > 1 else None
    # Make the audio
    audio = (
        # INFERENCE of VITS
        net_g.infer(
            # Text
            x_tst,
            # Length
            x_tst_lengths,
            # Speaker
            sid=sid,
            # Sound variety
            noise_scale=noise_scale,
            # Rhythm variety
            noise_scale_w=noise_scale_w,
            # Speed
            length_scale=length_scale,
        # Take the first sound
        )[0][0, 0]
        # Move to the CPU
        .data.cpu()
        # Normal precision
        .float()
        # To NumPy
        .numpy()
    )
  # Give the sound
  return audio


# Saves sound as a wav file
def save_wav(audio: np.ndarray, sampling_rate: int, out_path: Path) -> None:
  # Create the folder
  out_path.parent.mkdir(parents=True, exist_ok=True)
  # Loudest point
  peak = float(np.max(np.abs(audio))) if audio.size else 0.0
  # If too loud
  if peak > 0.99:
    # Make it quieter
    audio = audio * (0.99 / peak)
  # Change to 16 bit numbers
  pcm16 = np.clip(np.round(audio * 32767.0), -32768, 32767).astype(np.int16)
  # Write the file
  wavfile.write(str(out_path), sampling_rate, pcm16)


# Finds a file next to the model
def file_next_to_checkpoint(checkpoint_path: str, name: str, option: str) -> str:
  """Return the file saved beside the checkpoint; never guess a different model's file."""
  # Its path
  path = Path(checkpoint_path).parent / name
  # If missing
  if not path.is_file():
    # Stop with advice
    raise FileNotFoundError(
        f"{name} not found next to the checkpoint ({path}); pass it with {option}."
    )
  # Give the path
  return str(path)


# Speaker name or number to number
def resolve_speaker_id(speaker_arg: str, speaker_map_path: Optional[str]) -> int:
  # If it is a number
  if speaker_arg.isdigit():
    # Use it
    return int(speaker_arg)
  # If there is a speaker map
  if speaker_map_path and os.path.isfile(speaker_map_path):
    # Open it
    with open(speaker_map_path, "r", encoding="utf-8") as f:
      # Read it
      data = json.load(f)
    # The name list
    mapping = data.get("speaker_to_id", {})
    # If the name is known
    if speaker_arg in mapping:
      # Give its number
      return int(mapping[speaker_arg])
  # Otherwise stop
  raise ValueError(f"Unknown speaker {speaker_arg!r}; pass an integer ID or valid speaker_map.json.")


# The command line program
def main() -> None:
  # Option reader
  parser = argparse.ArgumentParser(description="Synthesize Amharic speech with VITS.")
  # Settings file
  parser.add_argument("-c", "--config", default=None, help="Default: config.json next to the checkpoint")
  # Model file (required)
  parser.add_argument("-m", "--checkpoint", required=True, help="Path to G_*.pth")
  # Output folder
  parser.add_argument("-o", "--output-dir", default="outputs_amharic")
  # Speaker
  parser.add_argument("-s", "--speaker", default="0", help="Speaker ID or speaker name")
  # Speaker map file
  parser.add_argument("--speaker-map", default=None, help="Default: speaker_map.json next to the checkpoint")
  # Sentences
  parser.add_argument("--text", nargs="*", default=None, help="Sentences to synthesize")
  # GPU or CPU
  parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
  # Sound variety
  parser.add_argument("--noise-scale", type=float, default=0.667)
  # Rhythm variety
  parser.add_argument("--noise-scale-w", type=float, default=0.8)
  # Speed
  parser.add_argument("--length-scale", type=float, default=1.0)
  # Read the options
  args = parser.parse_args()

  # Choose the device
  device = torch.device(args.device)
  # Find the settings
  config = args.config or file_next_to_checkpoint(args.checkpoint, "config.json", "--config")
  # Load the model
  net_g, hps = load_generator(config, args.checkpoint, device)
  # Default speaker
  sid = 0
  # If there are many speakers
  if int(getattr(hps.data, "n_speakers", 0)) > 1:
    # The map
    speaker_map = args.speaker_map
    # If a name was given
    if not args.speaker.isdigit() and not speaker_map:  # A numeric ID needs no map.
      # Find the map beside the model
      speaker_map = file_next_to_checkpoint(args.checkpoint, "speaker_map.json", "--speaker-map")
    # Get the number
    sid = resolve_speaker_id(args.speaker, speaker_map)
  # Which sentences
  sentences: List[str] = args.text if args.text else DEFAULT_TEST_SENTENCES

  # Output folder
  out_dir = Path(args.output_dir)
  # Each sentence
  for idx, sentence in enumerate(sentences, start=1):
    # Make speech
    audio = synthesize_text(
        # Model
        net_g,
        # Settings
        hps,
        # Sentence
        sentence,
        # Device
        device,
        # Voice
        speaker_id=sid,
        # Sound variety
        noise_scale=args.noise_scale,
        # Rhythm variety
        noise_scale_w=args.noise_scale_w,
        # Speed
        length_scale=args.length_scale,
    )
    # File name
    out_path = out_dir / f"amharic_{idx:02d}.wav"
    # Save
    save_wav(audio, hps.data.sampling_rate, out_path)
    # Length in seconds
    dur = len(audio) / float(hps.data.sampling_rate)
    # Print
    print(f"[{idx}/{len(sentences)}] Saved {out_path} ({dur:.2f}s): {sentence}")


# If run directly
if __name__ == "__main__":
  # Start
  main()

# Folders and files
import os
# Find files by pattern
import glob
# System tools
import sys
# Reads command line options
import argparse
# Writes log messages
import logging
# JSON files
import json
# Runs other programs
import subprocess
# NumPy
import numpy as np
# Read wav files
from scipy.io.wavfile import read
# PyTorch
import torch

# Is the plotting library set up yet?
MATPLOTLIB_FLAG = False

# Show log messages on the screen
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
# The logger used here
logger = logging


# Loads a saved model
def load_checkpoint(checkpoint_path, model, optimizer=None):
  # The file must exist
  assert os.path.isfile(checkpoint_path)
  # Checkpoints include optimizer state and are trusted project artifacts.
  # Read the file
  checkpoint_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
  # The epoch number saved inside
  iteration = checkpoint_dict['iteration']
  # The learning rate
  learning_rate = checkpoint_dict['learning_rate']
  # The model numbers
  saved_state_dict = checkpoint_dict['model']
  # Remove the multi-GPU wrapper if there is one
  target = model.module if hasattr(model, 'module') else model
  # The numbers the current model expects
  state_dict = target.state_dict()
  # Map legacy torch.nn.utils.weight_norm keys (weight_g/weight_v) to parametrizations if needed
  # Old names are renamed to new names
  remapped_state_dict = {}
  # Each saved item
  for k, v in saved_state_dict.items():
    # Old name of one weight part
    if k == "weight_g" or k.endswith(".weight_g"):
      # Keep the first part of the name
      prefix = k[:-len("weight_g")]
      # New name
      remapped_state_dict[prefix + "parametrizations.weight.original0"] = v
    # Old name of the other part
    elif k == "weight_v" or k.endswith(".weight_v"):
      # Keep the first part
      prefix = k[:-len("weight_v")]
      # New name
      remapped_state_dict[prefix + "parametrizations.weight.original1"] = v
    # Otherwise
    else:
      # Same name
      remapped_state_dict[k] = v
  # Refuse partial or foreign checkpoints: missing weights would stay random.
  # Items the file does not have
  missing = sorted(set(state_dict) - set(remapped_state_dict))
  # Items the model does not know
  unexpected = sorted(set(remapped_state_dict) - set(state_dict))
  # If anything does not match
  if missing or unexpected:
    # Stop, so we never load half a model
    raise ValueError(
        "Checkpoint {} does not match the model: {} missing (e.g. {}), {} unexpected (e.g. {})".format(
            checkpoint_path, len(missing), missing[:3], len(unexpected), unexpected[:3]))
  # Put the numbers into the model
  target.load_state_dict(remapped_state_dict)
  # If an optimizer is given
  if optimizer is not None:
    # Restore it too
    optimizer.load_state_dict(checkpoint_dict['optimizer'])
  # Write a message
  logger.info("Loaded checkpoint '{}' (iteration {})" .format(
    checkpoint_path, iteration))
  # Give back model, optimizer, rate and epoch
  return model, optimizer, learning_rate, iteration


# Saves a model
def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path):
  # Write a message
  logger.info("Saving model and optimizer state at iteration {} to {}".format(
    iteration, checkpoint_path))
  # Remove the multi-GPU wrapper
  if hasattr(model, 'module'):
    # Numbers from inside
    state_dict = model.module.state_dict()
  # Otherwise
  else:
    # Numbers directly
    state_dict = model.state_dict()
  # Write to a temporary file first
  tmp_path = checkpoint_path + ".tmp"
  # Save model
  torch.save({'model': state_dict,
              # Epoch number
              'iteration': iteration,
              # Optimizer state, needed to continue training
              'optimizer': optimizer.state_dict(),
              # Learning rate
              'learning_rate': learning_rate}, tmp_path)
  # Rename when complete, so a stop never leaves half a file
  os.replace(tmp_path, checkpoint_path)


# Is this file named like G_1234.pth?
def _is_step_checkpoint(path):
  # The name without .pth
  stem = os.path.splitext(os.path.basename(path))[0]
  # Split at "_"
  parts = stem.split("_", 1)
  # True if the second part is a number
  return len(parts) == 2 and parts[1].isdigit()


# Deletes old saved files
def prune_checkpoints(dir_path, regex="G_*.pth", keep_last=1):
  # If nothing should be deleted
  if keep_last <= 0:
    return
  # Only numbered files (never G_best)
  f_list = [f for f in glob.glob(os.path.join(dir_path, regex)) if _is_step_checkpoint(f)]
  # If there are not too many
  if len(f_list) <= keep_last:
    return
  # Sort by number
  f_list.sort(key=lambda f: int(os.path.splitext(os.path.basename(f))[0].split("_", 1)[1]))
  # All except the newest
  for old_path in f_list[:-keep_last]:
    # Try
    try:
      # Delete it
      os.remove(old_path)
    # If it fails
    except OSError as exc:
      # Warn
      logger.warning("Could not remove old checkpoint %s: %s", old_path, exc)


# Adds one line to a history file
def append_jsonl_record(path, record):
  # Create the folder
  os.makedirs(os.path.dirname(path), exist_ok=True)
  # Open to add at the end
  with open(path, "a", encoding="utf-8") as f:
    # Write the line as JSON
    f.write(json.dumps(record, ensure_ascii=False) + "\n")


# Sends values to TensorBoard
def summarize(writer, global_step, scalars={}, histograms={}, images={}, audios={}, audio_sampling_rate=22050):
  # Numbers
  for k, v in scalars.items():
    # Add each
    writer.add_scalar(k, v, global_step)
  # Distributions
  for k, v in histograms.items():
    # Add each
    writer.add_histogram(k, v, global_step)
  # Pictures
  for k, v in images.items():
    # Add each
    writer.add_image(k, v, global_step, dataformats='HWC')
  # Sounds
  for k, v in audios.items():
    # Add each
    writer.add_audio(k, v, global_step, audio_sampling_rate)


# Finds the newest saved file
def latest_checkpoint_path(dir_path, regex="G_*.pth"):
  # All matching files
  all_matches = glob.glob(os.path.join(dir_path, regex))
  # Numbered files
  step_matches = [f for f in all_matches if _is_step_checkpoint(f)]
  # Prefer numbered files
  f_list = step_matches if step_matches else all_matches
  # If none
  if not f_list:
    # Stop
    raise FileNotFoundError("No checkpoint matching {} in {}".format(regex, dir_path))
  # Sort by the number in the name
  f_list.sort(key=lambda f: int("".join(filter(str.isdigit, os.path.basename(f))) or 0))
  # Take the last
  x = f_list[-1]
  # Show it
  print(x)
  # Give it back
  return x


# Makes a picture of a spectrogram
def plot_spectrogram_to_numpy(spectrogram):
  # Use the shared flag
  global MATPLOTLIB_FLAG
  # First time only
  if not MATPLOTLIB_FLAG:
    # Load matplotlib
    import matplotlib
    # Draw without a screen
    matplotlib.use("Agg")
    # Remember
    MATPLOTLIB_FLAG = True
    # Its logger
    mpl_logger = logging.getLogger('matplotlib')
    # Show only warnings
    mpl_logger.setLevel(logging.WARNING)
  # Plot functions
  import matplotlib.pylab as plt
  # NumPy
  import numpy as np
  
  # New figure
  fig, ax = plt.subplots(figsize=(10,2))
  # Draw it, low pitches at the bottom
  im = ax.imshow(spectrogram, aspect="auto", origin="lower",
                  interpolation='none')
  # Color scale
  plt.colorbar(im, ax=ax)
  # Label: time
  plt.xlabel("Frames")
  # Label: pitch
  plt.ylabel("Channels")
  # Tidy
  plt.tight_layout()

  # Draw
  fig.canvas.draw()
  # Turn the picture into numbers
  data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
  # Close
  plt.close()
  # Give it back
  return data


# Makes a picture of the alignment
def plot_alignment_to_numpy(alignment, info=None):
  # Shared flag
  global MATPLOTLIB_FLAG
  # First time
  if not MATPLOTLIB_FLAG:
    # Load matplotlib
    import matplotlib
    # No screen
    matplotlib.use("Agg")
    # Remember
    MATPLOTLIB_FLAG = True
    # Logger
    mpl_logger = logging.getLogger('matplotlib')
    # Warnings only
    mpl_logger.setLevel(logging.WARNING)
  # Plot functions
  import matplotlib.pylab as plt
  # NumPy
  import numpy as np

  # New figure
  fig, ax = plt.subplots(figsize=(6, 4))
  # Draw the alignment
  im = ax.imshow(alignment.transpose(), aspect='auto', origin='lower',
                  interpolation='none')
  # Color scale
  fig.colorbar(im, ax=ax)
  # Label
  xlabel = 'Decoder timestep'
  # Extra information
  if info is not None:
      # Add it
      xlabel += '\n\n' + info
  # Set the label
  plt.xlabel(xlabel)
  # Other label
  plt.ylabel('Encoder timestep')
  # Tidy
  plt.tight_layout()

  # Draw
  fig.canvas.draw()
  # To numbers
  data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
  # Close
  plt.close()
  # Give back
  return data


# Loads a wav file
def load_wav_to_torch(full_path):
  # First try with SciPy
  try:
    # Read it
    sampling_rate, data = read(full_path)
    # If two channels
    if data.ndim > 1:
      # Average them
      data = data.mean(axis=1)
    # If values are between -1 and 1
    if np.issubdtype(data.dtype, np.floating):
      # Scale to 16 bit size
      data = data * 32768.0
    # If 32 bit
    elif data.dtype == np.int32:
      # Scale down
      data = data.astype(np.float32) / 65536.0
    # Give sound and rate
    return torch.FloatTensor(data.astype(np.float32)), sampling_rate
  # If SciPy failed
  except Exception as scipy_err:
    # Try another library
    try:
      # soundfile
      import soundfile as sf  # type: ignore
      # Read
      data, sampling_rate = sf.read(full_path, always_2d=False)
      # To array
      data = np.asarray(data)
      # If two channels
      if data.ndim > 1:
        # Average
        data = data.mean(axis=1)
      # Give sound and rate
      return torch.FloatTensor((data * 32768.0).astype(np.float32)), int(sampling_rate)
    # If both failed
    except Exception as sf_err:
      # Stop with the reasons
      raise RuntimeError(f"Failed to load audio {full_path}: {scipy_err}; {sf_err}") from sf_err


# Reads a list file (path|speaker|text)
def load_filepaths_and_text(filename, split="|"):
  # Open it
  with open(filename, encoding='utf-8') as f:
    # Result list
    filepaths_and_text = []
    # Each line
    for line_no, line in enumerate(f, start=1):
      # Remove spaces at the ends
      line = line.strip()
      # Skip empty lines
      if not line:
        continue
      # Split at "|"
      parts = line.split(split)
      # Must have 2 or 3 parts
      if len(parts) not in (2, 3):
        # Stop with the line number
        raise ValueError(
            f"Malformed filelist entry in {filename}:{line_no} "
            f"(expected 2 or 3 '{split}'-separated fields, got {len(parts)})"
        )
      # Keep the line
      filepaths_and_text.append(parts)
  # Give the list
  return filepaths_and_text


# Reads settings from the command line
def get_hparams(init=True):
  # Option reader
  parser = argparse.ArgumentParser()
  # -c: settings file
  parser.add_argument('-c', '--config', type=str, default="./configs/base.json",
                      help='JSON file for configuration')
  # -m: model name
  parser.add_argument('-m', '--model', type=str, required=True,
                      help='Model name')
  
  # Read the options
  args = parser.parse_args()
  # The log folder of this model
  model_dir = os.path.join("./logs", args.model)

  # If it does not exist
  if not os.path.exists(model_dir):
    # Create it
    os.makedirs(model_dir)

  # Given settings file
  config_path = args.config
  # A copy is kept with the model
  config_save_path = os.path.join(model_dir, "config.json")
  # At the start
  if init:
    # Open the given file
    with open(config_path, "r") as f:
      # Read it
      data = f.read()
    # Open the copy
    with open(config_save_path, "w") as f:
      # Write it
      f.write(data)
  # Otherwise
  else:
    # Use the copy
    with open(config_save_path, "r") as f:
      data = f.read()
  # Turn JSON into Python data
  config = json.loads(data)
  
  # Make it easy to use with dots
  hparams = HParams(**config)
  # Remember the folder
  hparams.model_dir = model_dir
  # Give it back
  return hparams


# Reads settings from a file
def get_hparams_from_file(config_path):
  # Open
  with open(config_path, "r") as f:
    # Read
    data = f.read()
  # Parse
  config = json.loads(data)

  # Make the settings object
  hparams =HParams(**config)
  # Give it
  return hparams


# Notes which code version trains the model
def check_git_hash(model_dir):
  # The code folder
  source_dir = os.path.dirname(os.path.realpath(__file__))
  # If it is not a git project
  if not os.path.exists(os.path.join(source_dir, ".git")):
    # Warn
    logger.warn("{} is not a git repository, therefore hash value comparison will be ignored.".format(
      source_dir
    ))
    # Stop here
    return

  # The current commit
  cur_hash = subprocess.getoutput("git rev-parse HEAD")

  # File that remembers it
  path = os.path.join(model_dir, "githash")
  # If it exists
  if os.path.exists(path):
    # Read it
    saved_hash = open(path).read()
    # If different
    if saved_hash != cur_hash:
      # Warn
      logger.warn("git hash values are different. {}(saved) != {}(current)".format(
        saved_hash[:8], cur_hash[:8]))
  # Otherwise
  else:
    # Save it
    open(path, "w").write(cur_hash)


# Creates the log file
def get_logger(model_dir, filename="train.log"):
  # Use the shared logger
  global logger
  # Name it after the model
  logger = logging.getLogger(os.path.basename(model_dir))
  # Record everything
  logger.setLevel(logging.DEBUG)
  
  # Format of each line
  formatter = logging.Formatter("%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s")
  # If the folder is missing
  if not os.path.exists(model_dir):
    # Create it
    os.makedirs(model_dir)
  # Write into a file
  h = logging.FileHandler(os.path.join(model_dir, filename))
  # All levels
  h.setLevel(logging.DEBUG)
  # Apply the format
  h.setFormatter(formatter)
  # Attach it
  logger.addHandler(h)
  # Give it back
  return logger


# Settings object: allows hps.train.batch_size
class HParams():
  # Start
  def __init__(self, **kwargs):
    # Each setting
    for k, v in kwargs.items():
      # If it is a group
      if type(v) == dict:
        # Make it an object too
        v = HParams(**v)
      # Store it
      self[k] = v
    
  # Names
  def keys(self):
    # Return them
    return self.__dict__.keys()

  # Pairs
  def items(self):
    # Return them
    return self.__dict__.items()

  # Values
  def values(self):
    # Return them
    return self.__dict__.values()

  # Count
  def __len__(self):
    # Return it
    return len(self.__dict__)

  # Read with brackets
  def __getitem__(self, key):
    # Return it
    return getattr(self, key)

  # Write with brackets
  def __setitem__(self, key, value):
    # Set it
    return setattr(self, key, value)

  # "in" test
  def __contains__(self, key):
    # Check
    return key in self.__dict__

  # Printing
  def __repr__(self):
    # Show the settings
    return self.__dict__.__repr__()

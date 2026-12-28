import os
import glob
import sys
import argparse
import logging
import json
import subprocess
import numpy as np
from scipy.io.wavfile import read
import torch

MATPLOTLIB_FLAG = False

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging


def load_checkpoint(checkpoint_path, model, optimizer=None):
  assert os.path.isfile(checkpoint_path)
  # Checkpoints include optimizer state and are trusted project artifacts.
  checkpoint_dict = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
  iteration = checkpoint_dict['iteration']
  learning_rate = checkpoint_dict['learning_rate']
  saved_state_dict = checkpoint_dict['model']
  target = model.module if hasattr(model, 'module') else model
  state_dict = target.state_dict()
  # Map legacy torch.nn.utils.weight_norm keys (weight_g/weight_v) to parametrizations if needed
  remapped_state_dict = {}
  for k, v in saved_state_dict.items():
    if k == "weight_g" or k.endswith(".weight_g"):
      prefix = k[:-len("weight_g")]
      remapped_state_dict[prefix + "parametrizations.weight.original0"] = v
    elif k == "weight_v" or k.endswith(".weight_v"):
      prefix = k[:-len("weight_v")]
      remapped_state_dict[prefix + "parametrizations.weight.original1"] = v
    else:
      remapped_state_dict[k] = v
  # Refuse partial or foreign checkpoints: missing weights would stay random.
  missing = sorted(set(state_dict) - set(remapped_state_dict))
  unexpected = sorted(set(remapped_state_dict) - set(state_dict))
  if missing or unexpected:
    raise ValueError(
        "Checkpoint {} does not match the model: {} missing (e.g. {}), {} unexpected (e.g. {})".format(
            checkpoint_path, len(missing), missing[:3], len(unexpected), unexpected[:3]))
  target.load_state_dict(remapped_state_dict)
  if optimizer is not None:
    optimizer.load_state_dict(checkpoint_dict['optimizer'])
  logger.info("Loaded checkpoint '{}' (iteration {})" .format(
    checkpoint_path, iteration))
  return model, optimizer, learning_rate, iteration


def save_checkpoint(model, optimizer, learning_rate, iteration, checkpoint_path):
  logger.info("Saving model and optimizer state at iteration {} to {}".format(
    iteration, checkpoint_path))
  if hasattr(model, 'module'):
    state_dict = model.module.state_dict()
  else:
    state_dict = model.state_dict()
  tmp_path = checkpoint_path + ".tmp"
  torch.save({'model': state_dict,
              'iteration': iteration,
              'optimizer': optimizer.state_dict(),
              'learning_rate': learning_rate}, tmp_path)
  os.replace(tmp_path, checkpoint_path)


def _is_step_checkpoint(path):
  stem = os.path.splitext(os.path.basename(path))[0]
  parts = stem.split("_", 1)
  return len(parts) == 2 and parts[1].isdigit()


def prune_checkpoints(dir_path, regex="G_*.pth", keep_last=1):
  if keep_last <= 0:
    return
  f_list = [f for f in glob.glob(os.path.join(dir_path, regex)) if _is_step_checkpoint(f)]
  if len(f_list) <= keep_last:
    return
  f_list.sort(key=lambda f: int(os.path.splitext(os.path.basename(f))[0].split("_", 1)[1]))
  for old_path in f_list[:-keep_last]:
    try:
      os.remove(old_path)
    except OSError as exc:
      logger.warning("Could not remove old checkpoint %s: %s", old_path, exc)


def append_jsonl_record(path, record):
  os.makedirs(os.path.dirname(path), exist_ok=True)
  with open(path, "a", encoding="utf-8") as f:
    f.write(json.dumps(record, ensure_ascii=False) + "\n")


def summarize(writer, global_step, scalars={}, histograms={}, images={}, audios={}, audio_sampling_rate=22050):
  for k, v in scalars.items():
    writer.add_scalar(k, v, global_step)
  for k, v in histograms.items():
    writer.add_histogram(k, v, global_step)
  for k, v in images.items():
    writer.add_image(k, v, global_step, dataformats='HWC')
  for k, v in audios.items():
    writer.add_audio(k, v, global_step, audio_sampling_rate)


def latest_checkpoint_path(dir_path, regex="G_*.pth"):
  all_matches = glob.glob(os.path.join(dir_path, regex))
  step_matches = [f for f in all_matches if _is_step_checkpoint(f)]
  f_list = step_matches if step_matches else all_matches
  if not f_list:
    raise FileNotFoundError("No checkpoint matching {} in {}".format(regex, dir_path))
  f_list.sort(key=lambda f: int("".join(filter(str.isdigit, os.path.basename(f))) or 0))
  x = f_list[-1]
  print(x)
  return x


def plot_spectrogram_to_numpy(spectrogram):
  global MATPLOTLIB_FLAG
  if not MATPLOTLIB_FLAG:
    import matplotlib
    matplotlib.use("Agg")
    MATPLOTLIB_FLAG = True
    mpl_logger = logging.getLogger('matplotlib')
    mpl_logger.setLevel(logging.WARNING)
  import matplotlib.pylab as plt
  import numpy as np
  
  fig, ax = plt.subplots(figsize=(10,2))
  im = ax.imshow(spectrogram, aspect="auto", origin="lower",
                  interpolation='none')
  plt.colorbar(im, ax=ax)
  plt.xlabel("Frames")
  plt.ylabel("Channels")
  plt.tight_layout()

  fig.canvas.draw()
  data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
  plt.close()
  return data


def plot_alignment_to_numpy(alignment, info=None):
  global MATPLOTLIB_FLAG
  if not MATPLOTLIB_FLAG:
    import matplotlib
    matplotlib.use("Agg")
    MATPLOTLIB_FLAG = True
    mpl_logger = logging.getLogger('matplotlib')
    mpl_logger.setLevel(logging.WARNING)
  import matplotlib.pylab as plt
  import numpy as np

  fig, ax = plt.subplots(figsize=(6, 4))
  im = ax.imshow(alignment.transpose(), aspect='auto', origin='lower',
                  interpolation='none')
  fig.colorbar(im, ax=ax)
  xlabel = 'Decoder timestep'
  if info is not None:
      xlabel += '\n\n' + info
  plt.xlabel(xlabel)
  plt.ylabel('Encoder timestep')
  plt.tight_layout()

  fig.canvas.draw()
  data = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
  plt.close()
  return data


def load_wav_to_torch(full_path):
  try:
    sampling_rate, data = read(full_path)
    if data.ndim > 1:
      data = data.mean(axis=1)
    if np.issubdtype(data.dtype, np.floating):
      data = data * 32768.0
    elif data.dtype == np.int32:
      data = data.astype(np.float32) / 65536.0
    return torch.FloatTensor(data.astype(np.float32)), sampling_rate
  except Exception as scipy_err:
    try:
      import soundfile as sf  # type: ignore
      data, sampling_rate = sf.read(full_path, always_2d=False)
      data = np.asarray(data)
      if data.ndim > 1:
        data = data.mean(axis=1)
      return torch.FloatTensor((data * 32768.0).astype(np.float32)), int(sampling_rate)
    except Exception as sf_err:
      raise RuntimeError(f"Failed to load audio {full_path}: {scipy_err}; {sf_err}") from sf_err


def load_filepaths_and_text(filename, split="|"):
  with open(filename, encoding='utf-8') as f:
    filepaths_and_text = []
    for line_no, line in enumerate(f, start=1):
      line = line.strip()
      if not line:
        continue
      parts = line.split(split)
      if len(parts) not in (2, 3):
        raise ValueError(
            f"Malformed filelist entry in {filename}:{line_no} "
            f"(expected 2 or 3 '{split}'-separated fields, got {len(parts)})"
        )
      filepaths_and_text.append(parts)
  return filepaths_and_text


def get_hparams(init=True):
  parser = argparse.ArgumentParser()
  parser.add_argument('-c', '--config', type=str, default="./configs/base.json",
                      help='JSON file for configuration')
  parser.add_argument('-m', '--model', type=str, required=True,
                      help='Model name')
  
  args = parser.parse_args()
  model_dir = os.path.join("./logs", args.model)

  if not os.path.exists(model_dir):
    os.makedirs(model_dir)

  config_path = args.config
  config_save_path = os.path.join(model_dir, "config.json")
  if init:
    with open(config_path, "r") as f:
      data = f.read()
    with open(config_save_path, "w") as f:
      f.write(data)
  else:
    with open(config_save_path, "r") as f:
      data = f.read()
  config = json.loads(data)
  
  hparams = HParams(**config)
  hparams.model_dir = model_dir
  return hparams


def get_hparams_from_dir(model_dir):
  config_save_path = os.path.join(model_dir, "config.json")
  with open(config_save_path, "r") as f:
    data = f.read()
  config = json.loads(data)

  hparams =HParams(**config)
  hparams.model_dir = model_dir
  return hparams


def get_hparams_from_file(config_path):
  with open(config_path, "r") as f:
    data = f.read()
  config = json.loads(data)

  hparams =HParams(**config)
  return hparams


def check_git_hash(model_dir):
  source_dir = os.path.dirname(os.path.realpath(__file__))
  if not os.path.exists(os.path.join(source_dir, ".git")):
    logger.warn("{} is not a git repository, therefore hash value comparison will be ignored.".format(
      source_dir
    ))
    return

  cur_hash = subprocess.getoutput("git rev-parse HEAD")

  path = os.path.join(model_dir, "githash")
  if os.path.exists(path):
    saved_hash = open(path).read()
    if saved_hash != cur_hash:
      logger.warn("git hash values are different. {}(saved) != {}(current)".format(
        saved_hash[:8], cur_hash[:8]))
  else:
    open(path, "w").write(cur_hash)


def get_logger(model_dir, filename="train.log"):
  global logger
  logger = logging.getLogger(os.path.basename(model_dir))
  logger.setLevel(logging.DEBUG)
  
  formatter = logging.Formatter("%(asctime)s\t%(name)s\t%(levelname)s\t%(message)s")
  if not os.path.exists(model_dir):
    os.makedirs(model_dir)
  h = logging.FileHandler(os.path.join(model_dir, filename))
  h.setLevel(logging.DEBUG)
  h.setFormatter(formatter)
  logger.addHandler(h)
  return logger


class HParams():
  def __init__(self, **kwargs):
    for k, v in kwargs.items():
      if type(v) == dict:
        v = HParams(**v)
      self[k] = v
    
  def keys(self):
    return self.__dict__.keys()

  def items(self):
    return self.__dict__.items()

  def values(self):
    return self.__dict__.values()

  def __len__(self):
    return len(self.__dict__)

  def __getitem__(self, key):
    return getattr(self, key)

  def __setitem__(self, key, value):
    return setattr(self, key, value)

  def __contains__(self, key):
    return key in self.__dict__

  def __repr__(self):
    return self.__dict__.__repr__()

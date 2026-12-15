"""Automated tests for Amharic VITS text processing, config, preprocessing, and loaders."""

import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from scipy.io import wavfile
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import utils
from scripts.prepare_amharic_dataset import detect_columns, utterance_group_key
from scripts.validate_config import validate_config
from text import find_unsupported_symbols, sequence_to_text, text_to_sequence
from text.cleaners import amharic_cleaners
from text.symbols import PAD_ID, SPACE_ID, symbols

HAS_LIBROSA = importlib.util.find_spec("librosa") is not None


class TestAmharicTextSupport(unittest.TestCase):
  def test_symbols_unique_and_pad_zero(self):
    self.assertEqual(PAD_ID, 0)
    self.assertEqual(symbols[0], "_")
    self.assertEqual(len(symbols), len(set(symbols)))
    self.assertEqual(symbols[SPACE_ID], " ")
    for ch in "ቨቩቪቫቬቭቮቯጛ፡።":
      self.assertIn(ch, symbols)

  def test_amharic_cleaners_preserves_ethiopic(self):
    raw = "\ufeff  ሰላም፡  እንደምን   አለህ።  "
    cleaned = amharic_cleaners(raw)
    self.assertEqual(cleaned, "ሰላም፡ እንደምን አለህ።")

  def test_text_to_sequence_round_trip(self):
    sentences = [
        "ሰላም፡ እንደምን አለህ፡ ይህ የአማርኛ ድምፅ ሙከራ ነው።",
        "ኢትዮጵያ ታሪካዊ እና ውብ ሀገር ናት።",
        "የሰው ልጅ በነፃነት የመኖር መብት አለው።",
        "ትምህርት ለሕይወት መሠረት ነው።",
        "አመሰግናለሁ።",
    ]
    for s in sentences:
      self.assertEqual(find_unsupported_symbols(s, ["amharic_cleaners"]), [])
      seq = text_to_sequence(s, ["amharic_cleaners"])
      self.assertEqual(sequence_to_text(seq), s)

  def test_unknown_symbol_raises_value_error(self):
    with self.assertRaises(ValueError):
      text_to_sequence("ሰላም 😀", ["amharic_cleaners"])


class TestConfigAndMetadata(unittest.TestCase):
  def test_amharic_config_validates_invariants(self):
    hps = validate_config(str(PROJECT_ROOT / "configs" / "amharic_base.json"), instantiate_model=False)
    self.assertEqual(hps.data.sampling_rate, 16000)
    self.assertEqual(hps.data.hop_length, 256)
    self.assertEqual(hps.data.text_cleaners, ["amharic_cleaners"])

  def test_detect_columns_and_group_key(self):
    spk, aud, txt = detect_columns(["speaker", "wav_id", "transcription"])
    self.assertEqual((spk, aud, txt), ("speaker", "wav_id", "transcription"))
    k1 = utterance_group_key("tr_10000_tr097082", "spk104")
    k2 = utterance_group_key("tr_10000_tr097082_fast", "spk104")
    k3 = utterance_group_key("tr_10000_tr097082_slow", "spk104")
    self.assertEqual(k1, k2)
    self.assertEqual(k2, k3)


class TestAudioAndLoaders(unittest.TestCase):
  def test_load_wav_to_torch_mono_and_stereo(self):
    with tempfile.TemporaryDirectory() as tmp:
      mono_path = Path(tmp) / "mono.wav"
      stereo_path = Path(tmp) / "stereo.wav"
      samples = (np.sin(np.linspace(0, 10, 1600)) * 16000).astype(np.int16)
      wavfile.write(str(mono_path), 16000, samples)
      wavfile.write(str(stereo_path), 16000, np.stack([samples, samples], axis=1))

      t_mono, sr_mono = utils.load_wav_to_torch(str(mono_path))
      t_stereo, sr_stereo = utils.load_wav_to_torch(str(stereo_path))
      self.assertEqual(sr_mono, 16000)
      self.assertEqual(sr_stereo, 16000)
      self.assertEqual(t_mono.ndim, 1)
      self.assertEqual(t_stereo.ndim, 1)

  @unittest.skipUnless(HAS_LIBROSA, "librosa not installed")
  def test_spectrogram_cache_path_no_collision(self):
    from data_utils import _spectrogram_cache_path
    with tempfile.TemporaryDirectory() as tmp:
      p1 = _spectrogram_cache_path("/data/spk1/2.wav", cache_dir=tmp)
      p2 = _spectrogram_cache_path("/data/spk2/2.wav", cache_dir=tmp)
      self.assertNotEqual(p1, p2)

  @unittest.skipUnless(HAS_LIBROSA, "librosa not installed")
  def test_bucket_sampler_handles_empty_first_bucket(self):
    from data_utils import DistributedBucketSampler
    class DummyDS:
      lengths = [350, 360, 370, 380]
      def __len__(self):
        return len(self.lengths)

    sampler = DistributedBucketSampler(
        DummyDS(), batch_size=2, boundaries=[32, 300, 400], num_replicas=1, rank=0, shuffle=False
    )
    batches = list(iter(sampler))
    self.assertEqual(len(batches), 2)


if __name__ == "__main__":
  unittest.main()

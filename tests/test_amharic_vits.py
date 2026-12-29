"""Comprehensive automated tests for Amharic VITS."""

# JSON
import json
# Check if a library is installed
import importlib.util
# File paths
from pathlib import Path
# Python system tools
import sys
# Temporary folders
import tempfile
# The testing library
import unittest
# Fake objects for tests
from unittest import mock

# NumPy
import numpy as np
# Wav files
from scipy.io import wavfile
# PyTorch
import torch
# Network blocks
from torch import nn
# Weight normalization
from torch.nn.utils.parametrizations import weight_norm

# Project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# If unknown
if str(PROJECT_ROOT) not in sys.path:
  # Add it
  sys.path.insert(0, str(PROJECT_ROOT))

# Project helpers
import utils
# Analysis function
from scripts.analyze_training_progress import analyze_model_dir
# Data preparation functions
from scripts.prepare_amharic_dataset import (
    decode_audio,
    detect_columns,
    discover_audio_dir,
    discover_csv_file,
    resample_audio,
    resolve_audio_path,
    select_group_subset,
    split_records_by_group,
    utterance_group_key,
)
# Settings check
from scripts.validate_config import validate_config
# Text functions
from text import find_unsupported_symbols, sequence_to_text, text_to_sequence
# Cleaner
from text.cleaners import amharic_cleaners
# Characters
from text.symbols import PAD_ID, SPACE_ID, symbols

# Some tests need librosa
HAS_LIBROSA = importlib.util.find_spec("librosa") is not None


# TESTS: finding data and reading audio
class TestDatasetDiscoveryAndAudio(unittest.TestCase):
  # Whole-number wav files become values -1 to 1
  def test_integer_wavs_are_scaled_to_unit_range(self):
    # Three kinds
    cases = [
        np.full((100, 2), 16384, dtype=np.int16),  # stereo 16-bit
        np.full(100, 16384, dtype=np.int16),  # mono 16-bit
        np.full(100, 192, dtype=np.uint8),  # 8-bit, centred at 128
    ]
    # Temporary folder
    with tempfile.TemporaryDirectory() as tmp:
      # Each kind
      for i, data in enumerate(cases):
        # File
        path = Path(tmp) / f"{i}.wav"
        # Write it
        wavfile.write(str(path), 16000, data)
        # Read it
        mono, _, channels, _ = decode_audio(path)
        # Channel count is right
        self.assertEqual(channels, data.ndim)
        # Value is right
        np.testing.assert_allclose(mono, 0.5)

  # The ffmpeg tool gives the wanted sample rate
  def test_ffmpeg_fallback_resamples_to_requested_rate(self):
    # Fake sound
    pcm = np.zeros(10, dtype=np.int16).tobytes()
    # Temporary folder
    with tempfile.TemporaryDirectory() as tmp:
      # A broken file
      path = Path(tmp) / "bad.wav"
      # So only ffmpeg is left
      path.write_bytes(b"not audio")
      # Pretend ffmpeg exists
      with mock.patch("shutil.which", return_value="ffmpeg"), mock.patch(
          "subprocess.run", return_value=mock.Mock(stdout=pcm)
      ) as run:
        # Read
        _, rate, _, backend = decode_audio(path, ffmpeg_sr=22050)
    # The command used
    command = run.call_args[0][0]
    # Right rate asked
    self.assertEqual(command[command.index("-ar") + 1], "22050")
    # Right result
    self.assertEqual((rate, backend), (22050, "ffmpeg"))

  # Finds the CSV file
  def test_discover_csv_in_root_and_nested(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      csv_root = root / "CAC_DA_TTS_am_augmented.csv"
      csv_root.write_text("speaker,wav_id,transcription\n", encoding="utf-8")
      self.assertEqual(discover_csv_file(root, None), csv_root.resolve())

    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      nested = root / "sub" / "CAC_DA_TTS_am.csv"
      nested.parent.mkdir(parents=True)
      nested.write_text("speaker,wav_id,transcription\n", encoding="utf-8")
      self.assertEqual(discover_csv_file(root, None), nested.resolve())

  # Given, unclear and missing CSV
  def test_discover_csv_explicit_and_ambiguous_and_missing(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      with self.assertRaises(FileNotFoundError):
        discover_csv_file(root, None)

      a = root / "a.csv"
      b = root / "b.csv"
      a.write_text("x\n", encoding="utf-8")
      b.write_text("y\n", encoding="utf-8")
      with self.assertRaises(ValueError):
        discover_csv_file(root, None)
      self.assertEqual(discover_csv_file(root, str(b)), b.resolve())

  # Finds audio and missing files
  def test_discover_audio_dir_and_missing_audio(self):
    with tempfile.TemporaryDirectory() as tmp:
      root = Path(tmp)
      csv_p = root / "meta.csv"
      csv_p.write_text("speaker,wav_id,transcription\n", encoding="utf-8")
      with self.assertRaises(FileNotFoundError):
        discover_audio_dir(root, csv_p, str(root / "missing_wav"))
      wav_dir = root / "wav" / "spk1"
      wav_dir.mkdir(parents=True)
      f = wav_dir / "utt1.wav"
      f.write_bytes(b"RIFF")
      found_dir = discover_audio_dir(root, csv_p, None)
      self.assertEqual(found_dir, (root / "wav").resolve())
      self.assertEqual(resolve_audio_path(root, found_dir, "utt1", "spk1"), f)
      self.assertIsNone(resolve_audio_path(root, found_dir, "missing", "spk1"))

  # Wrong columns give an error
  def test_detect_columns_invalid_csv(self):
    with self.assertRaises(ValueError):
      detect_columns(["foo", "bar"])

  # Changing to 16000 samples per second
  def test_resample_audio_16k(self):
    # One second of time
    t = np.linspace(0, 1, 48000, endpoint=False, dtype=np.float32)
    # A 440 Hz tone
    sig = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    # Resample
    out = resample_audio(sig, 48000, 16000)
    # Right length
    self.assertEqual(out.size, 16000)
    # No broken numbers
    self.assertTrue(np.isfinite(out).all())


# TESTS: Amharic text
class TestAmharicTextSupport(unittest.TestCase):
  # Characters are unique and padding is 0
  def test_symbols_unique_and_pad_zero(self):
    self.assertEqual(PAD_ID, 0)
    self.assertEqual(symbols[0], "_")
    self.assertEqual(len(symbols), len(set(symbols)))
    self.assertEqual(symbols[SPACE_ID], " ")
    for ch in "ቨቩቪቫቬቭቮቯጛ፡።":
      self.assertIn(ch, symbols)

  # Cleaning keeps Amharic letters
  def test_amharic_cleaners_preserves_ethiopic(self):
    raw = "\ufeff  ሰላም፡  እንደምን   አለህ።  "
    self.assertEqual(amharic_cleaners(raw), "ሰላም፡ እንደምን አለህ።")

  # Text to numbers and back is the same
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

  # Numbers and short forms become words
  def test_numbers_and_abbreviations_are_spelled_out(self):
    cases = {
        "25": "ሃያ አምስት",
        "፲፪": "አስራ ሁለት",
        "፳፻፲፯": "ሁለት ሺህ አስራ ሰባት",
        "1,500": "አንድ ሺህ አምስት መቶ",
        "3.5%": "ሶስት ነጥብ አምስት በመቶ",
        "5ኛ": "አምስተኛ",
        "09": "ዜሮ ዘጠኝ",
        "በ2017 ዓ.ም": "በሁለት ሺህ አስራ ሰባት ዓመተ ምህረት",
        "ዶ/ር": "ዶክተር",
    }
    for raw, expected in cases.items():
      self.assertEqual(amharic_cleaners(raw), expected, raw)
      self.assertEqual(find_unsupported_symbols(raw, ["amharic_cleaners"]), [])

  # Unknown character gives an error
  def test_unknown_symbol_raises_value_error(self):
    with self.assertRaises(ValueError):
      text_to_sequence("ሰላም 😀", ["amharic_cleaners"])


# TESTS: settings, saved models and alignment
class TestConfigWeightNormAndAlignment(unittest.TestCase):
  # The Amharic settings are valid
  def test_amharic_config_validates_invariants(self):
    hps = validate_config(str(PROJECT_ROOT / "configs" / "amharic_base.json"), instantiate_model=False)
    self.assertEqual(hps.data.sampling_rate, 16000)
    self.assertEqual(hps.data.hop_length, 256)
    self.assertEqual(hps.data.text_cleaners, ["amharic_cleaners"])

  # Copies of one sentence get the same group
  def test_group_key_prevents_leakage(self):
    k1 = utterance_group_key("tr_10000_tr097082", "spk104")
    k2 = utterance_group_key("tr_10000_tr097082_fast", "spk104")
    k3 = utterance_group_key("tr_10000_tr097082_slow", "spk104")
    self.assertEqual(k1, k2)
    self.assertEqual(k2, k3)

  # No sentence in two lists
  def test_split_records_by_group_three_way_no_leakage(self):
    records = []
    for i in range(50):
      gk = f"spk1::utt_{i}"
      for suffix in ("", "_fast", "_slow"):
        records.append({"group_key": gk, "wav_id": f"utt_{i}{suffix}"})
    train_r, val_r, test_r = split_records_by_group(records, val_ratio=0.1, test_ratio=0.1, seed=1234)
    self.assertEqual(len(train_r) + len(val_r) + len(test_r), len(records))
    self.assertGreater(len(train_r), 0)
    self.assertGreater(len(val_r), 0)
    self.assertGreater(len(test_r), 0)
    train_g = {r["group_key"] for r in train_r}
    val_g = {r["group_key"] for r in val_r}
    test_g = {r["group_key"] for r in test_r}
    self.assertTrue(train_g.isdisjoint(val_g))
    self.assertTrue(train_g.isdisjoint(test_g))
    self.assertTrue(val_g.isdisjoint(test_g))

  # 10% sample and split
  def test_select_group_subset_10_percent_and_split(self):
    records = []
    for i in range(100):
      gk = f"spk1::utt_{i}"
      for suffix in ("", "_fast", "_slow"):
        records.append({"group_key": gk, "wav_id": f"utt_{i}{suffix}"})
    sub = select_group_subset(records, sample_fraction=0.10, seed=1234)
    self.assertEqual(len({r["group_key"] for r in sub}), 10)
    self.assertEqual(len(sub), 30)
    tr, va, te = split_records_by_group(sub, val_ratio=0.05, test_ratio=0.05, seed=1234)
    self.assertEqual(len(tr) + len(va) + len(te), 30)
    self.assertGreater(len(tr), 0)
    self.assertGreater(len(va), 0)
    self.assertGreater(len(te), 0)

  # Old saved models can still be loaded
  def test_legacy_weight_norm_checkpoint_compat(self):
    with tempfile.TemporaryDirectory() as tmp:
      ckpt = Path(tmp) / "legacy.pth"
      m = weight_norm(nn.Conv1d(4, 4, 3, padding=1), name="weight")
      sd = m.state_dict()
      legacy_sd = {
          "bias": sd["bias"],
          "weight_g": sd["parametrizations.weight.original0"] + 1.0,
          "weight_v": sd["parametrizations.weight.original1"] * 2.0,
      }
      torch.save({"model": legacy_sd, "iteration": 5, "learning_rate": 1e-4}, ckpt)
      m2 = weight_norm(nn.Conv1d(4, 4, 3, padding=1), name="weight")
      utils.load_checkpoint(str(ckpt), m2, None)
      self.assertTrue(torch.allclose(m2.state_dict()["parametrizations.weight.original0"], legacy_sd["weight_g"]))
      self.assertTrue(torch.allclose(m2.state_dict()["parametrizations.weight.original1"], legacy_sd["weight_v"]))

  # Wrong saved models are refused
  def test_load_checkpoint_rejects_partial_or_foreign_weights(self):
    with tempfile.TemporaryDirectory() as tmp:
      ckpt = Path(tmp) / "bad.pth"
      model = nn.Linear(4, 4)
      before = model.weight.detach().clone()
      for state in ({"bias": torch.zeros(4)}, {**model.state_dict(), "extra": torch.zeros(1)}):
        torch.save({"model": state, "iteration": 1, "learning_rate": 1e-4}, ckpt)
        with self.assertRaises(ValueError):
          utils.load_checkpoint(str(ckpt), model, None)
      self.assertTrue(torch.equal(model.weight, before))

  # Old files are deleted, best is kept
  def test_rolling_checkpoint_prune_keeps_latest_and_preserves_best(self):
    with tempfile.TemporaryDirectory() as tmp:
      m = nn.Linear(4, 4)
      opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
      utils.save_checkpoint(m, opt, 1e-3, 1, str(Path(tmp) / "G_best.pth"))
      for step in (100, 200, 300):
        utils.save_checkpoint(m, opt, 1e-3, step // 100, str(Path(tmp) / f"G_{step}.pth"))
        utils.prune_checkpoints(tmp, "G_*.pth", keep_last=1)
      remaining = sorted(p.name for p in Path(tmp).glob("G_*.pth"))
      self.assertEqual(remaining, ["G_300.pth", "G_best.pth"])
      self.assertEqual(Path(utils.latest_checkpoint_path(tmp, "G_*.pth")).name, "G_300.pth")

  # Analysis finds the best epoch and overfitting
  def test_analyze_training_progress_detects_best_and_overfitting(self):
    with tempfile.TemporaryDirectory() as tmp:
      mdir = Path(tmp)
      train_rows = [
          {"epoch": 1, "loss_mel": 30.0, "loss_kl": 2.0, "loss_dur": 1.0, "loss_disc": 2.5, "loss_gen": 2.5},
          {"epoch": 2, "loss_mel": 20.0, "loss_kl": 1.5, "loss_dur": 0.8, "loss_disc": 2.2, "loss_gen": 2.4},
          {"epoch": 3, "loss_mel": 15.0, "loss_kl": 1.2, "loss_dur": 0.6, "loss_disc": 2.0, "loss_gen": 2.3},
      ]
      val_rows = [
          {"epoch": 1, "global_step": 10, "val/loss_mel": 28.0, "val/loss_kl": 1.8, "val/loss_dur": 0.9, "val/loss_total": 30.7, "sample_duration_s": 2.0, "sample_rms": 0.05},
          {"epoch": 2, "global_step": 20, "val/loss_mel": 19.0, "val/loss_kl": 1.4, "val/loss_dur": 0.7, "val/loss_total": 21.1, "sample_duration_s": 2.1, "sample_rms": 0.06},
          {"epoch": 3, "global_step": 30, "val/loss_mel": 22.0, "val/loss_kl": 1.3, "val/loss_dur": 0.7, "val/loss_total": 24.0, "sample_duration_s": 2.2, "sample_rms": 0.06},
      ]
      (mdir / "train_history.jsonl").write_text("\n".join(json.dumps(r) for r in train_rows) + "\n", encoding="utf-8")
      (mdir / "val_history.jsonl").write_text("\n".join(json.dumps(r) for r in val_rows) + "\n", encoding="utf-8")
      report = analyze_model_dir(mdir)
      self.assertEqual(report["best_epoch"], 2)
      self.assertEqual(report["best_val_mel"], 19.0)
      self.assertTrue(report["overfitting_warning"])
      self.assertEqual(report["kl_status"], "healthy")
      self.assertTrue(Path(report["plot_path"]).is_file())

  # The simple alignment gives one letter per frame
  def test_monotonic_align_numpy_reference(self):
    from monotonic_align import maximum_path_numpy
    neg_cent = torch.randn(2, 5, 10, dtype=torch.float32)
    mask = torch.ones(2, 5, 10, dtype=torch.float32)
    path = maximum_path_numpy(neg_cent, mask)
    self.assertEqual(path.shape, (2, 5, 10))
    self.assertTrue(torch.all(path.sum(dim=1) >= 0))
    self.assertTrue(torch.all(path.sum(dim=2) == 1))


# TESTS: speech input
class TestInferenceInput(unittest.TestCase):
  @unittest.skipUnless(HAS_LIBROSA, "librosa not installed")
  # Empty text and wrong speaker are refused
  def test_synthesize_rejects_empty_text_and_bad_speaker(self):
    from infer_amharic import synthesize_text
    hps = utils.get_hparams_from_file(str(PROJECT_ROOT / "configs" / "amharic_base.json"))
    device = torch.device("cpu")
    for text in ("", "   "):
      with self.assertRaisesRegex(ValueError, "empty"):
        synthesize_text(None, hps, text, device)
    for speaker in (-1, hps.data.n_speakers):
      with self.assertRaisesRegex(ValueError, "Speaker must be between"):
        synthesize_text(None, hps, "ሰላም", device, speaker_id=speaker)


# TESTS: loading audio
class TestAudioAndLoaders(unittest.TestCase):
  # One and two channel files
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
  # Saved spectrograms never share a name
  def test_spectrogram_cache_path_no_collision(self):
    from data_utils import _spectrogram_cache_path
    with tempfile.TemporaryDirectory() as tmp:
      p1 = _spectrogram_cache_path("/data/spk1/2.wav", cache_dir=tmp)
      p2 = _spectrogram_cache_path("/data/spk2/2.wav", cache_dir=tmp)
      self.assertNotEqual(p1, p2)

  @unittest.skipUnless(HAS_LIBROSA, "librosa not installed")
  # The length groups work even if one is empty
  def test_bucket_sampler_handles_empty_first_bucket(self):
    from data_utils import DistributedBucketSampler
    class DummyDS:
      lengths = [350, 360, 370, 380]
      def __len__(self):
        return len(self.lengths)

    sampler = DistributedBucketSampler(
        DummyDS(), batch_size=2, boundaries=[32, 300, 400], num_replicas=1, rank=0, shuffle=False
    )
    self.assertEqual(len(list(iter(sampler))), 2)


# If run directly
if __name__ == "__main__":
  # Run all tests
  unittest.main()

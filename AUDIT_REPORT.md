# Amharic VITS Project Audit & Verification Report

## 1. Dataset Inspection Summary (`/home/eliora/projects/vits_tts_project/amharic_dataset`)
- **CSV files**: `CAC_DA_TTS_am.csv` (12,813 rows) and `CAC_DA_TTS_am_augmented.csv` (38,439 rows), UTF-8 with BOM, columns `['speaker', 'wav_id', 'transcription']`.
- **Speakers**: 198 unique speaker IDs in CSV; 120 speaker directories present on disk under `wav/<speaker>/`.
- **Audio properties**: Mixed sample rates (`16000`: 12,803; `48000`: 1,466; `44100`: 45), mixed channels (`1`: 14,269; `2`: 30; `3`: 15), plus 733 Ogg Opus files named `*.wav` (`spk133`).
- **Character gaps found in initial inventory**: `ቨ ቩ ቪ ቫ ቬ ቭ ቮ ቯ`, `ጛ`, `፡` (U+1361), `።` (U+1362), and embedded `\ufeff` BOMs.

## 2. Defects Found and Fixed
1. **English/IPA-only symbol inventory (`text/symbols.py`, `text/cleaners.py`, `text/__init__.py`)**:
   - Replaced with a deterministic 367-symbol Amharic/Ethiopic inventory (`PAD_ID = 0`, `SPACE_ID = 1`), added `amharic_cleaners` (NFC normalization, BOM/zero-width stripping, Ethiopic preservation, whitespace normalization), lazy-imported `unidecode`/`phonemizer` so Amharic cleaning has zero English-phonemizer dependency, and added `find_unsupported_symbols` + contextual `ValueError` messages.
2. **Spectrogram cache filename collision (`data_utils.py`)**:
   - `_spectrogram_cache_path` previously used `os.path.basename(filename)`, which collides on files like `spk133/2.wav` and `spk134/2.wav`. Fixed by prefixing a SHA-1 hash of the absolute path.
3. **Empty first bucket crash (`data_utils.py`)**:
   - `DistributedBucketSampler._create_buckets` previously iterated `range(len(buckets) - 1, 0, -1)`, skipping bucket `0` and causing `ZeroDivisionError` on small subsets. Fixed to `range(len(buckets) - 1, -1, -1)` with an explicit empty-bucket guard.
4. **Audio loading & filelist parsing (`utils.py`, `data_utils.py`)**:
   - `load_wav_to_torch` now averages multi-channel audio to mono, handles float/int32 WAVs, and falls back to `soundfile` for Ogg/FLAC. `load_filepaths_and_text` validates field counts and skips blank lines.
5. **Missing Amharic config, preprocessing, inference, and Kaggle notebook**:
   - Added `configs/amharic_base.json`, `scripts/validate_config.py`, `scripts/prepare_amharic_dataset.py` (with leakage-free base-utterance split grouping), `infer_amharic.py`, `tests/test_amharic_vits.py`, `AMHARIC_TRAINING_GUIDE.md`, and `kaggle_amharic_vits_training.ipynb`.
   - Added `soundfile>=0.12,<1` to `requirements.txt`.

## 3. Verification Results (Actual Runtime vs Static)
| Check | Status | Notes / Environment |
|---|---|---|
| Python syntax compilation (`py_compile`) | **Passed** | All core Python modules, scripts, and tests compiled locally. |
| Amharic symbol coverage on full CSVs | **Passed** | 0 unsupported symbols across 12,813 rows (`CAC_DA_TTS_am.csv`) and 38,439 rows (`CAC_DA_TTS_am_augmented.csv`), plus all 5 inference sentences. |
| Dataset preprocessing (`prepare_amharic_dataset.py`) | **Passed (partial audio)** | 14,249 valid recordings (25.35 h, 120 speakers, 13,961 train / 288 val) written to `filelists/`. 733 Ogg Opus files excluded locally because `soundfile`/`ffmpeg` are absent in this container; they will decode on Kaggle once `soundfile` is installed. |
| Config validation (`validate_config.py --no-model`) | **Passed** | Verified `configs/amharic_base.json` invariants (`n_symbols=367`, `spec_channels=513`, `segment_frames=32`, `upsample_prod=256`, `n_speakers=120`). |
| Automated unit tests (`tests/test_amharic_vits.py`) | **Partial pass** | 7 passed, 2 skipped (`librosa` not installed in local container). |
| Notebook JSON & Python cell syntax | **Passed** | Validated `kaggle_amharic_vits_training.ipynb` JSON and Python AST. |
| `monotonic_align` Cython build & `SynthesizerTrn` init | **Not run locally** | `Cython` is absent in this local container; executed in Kaggle Notebook Section 5. |
| CUDA forward/backward, checkpointing, smoke/full training, inference WAVs | **Not run locally** | No CUDA GPU in this local container; executed in Kaggle Notebook Sections 8–15. |

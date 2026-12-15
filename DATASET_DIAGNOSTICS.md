# Amharic Dataset Diagnostics

## 1. Local Dataset Structure (`/home/eliora/projects/vits_tts_project/amharic_dataset`)
- `CAC_DA_TTS_am.csv`: 12,813 rows, UTF-8 with BOM, columns `speaker,wav_id,transcription`.
- `CAC_DA_TTS_am_augmented.csv`: 38,439 rows (base + `_fast` + `_slow` speed-augmented variants).
- `wav/`: 120 speaker subdirectories (`spk1`, `spk10`, ..., `spk133`, etc.) containing 15,047 audio files.

## 2. Speaker Count Investigation (`n_speakers=120`)
- The CSV references 198 unique speaker IDs (`spk1`..`spk198`).
- On disk, 120 speaker directories exist under `wav/`, while 78 speakers in the CSV have no audio files present (`missing_audio_file`: 23,392 rows in `CAC_DA_TTS_am_augmented.csv`).
- Therefore, `n_speakers=120` is genuine multi-speaker data, not a parser error. `prepare_amharic_dataset.py` builds a deterministic `speaker_map.json` (`0..N-1`) from the valid speakers and syncs `data.n_speakers` and `model.gin_channels=256`.

## 3. Audio Format & Sample-Rate Findings
- Sample rates: `16000` Hz (12,803), `48000` Hz (1,466), `44100` Hz (45).
- Channels: `1` (14,269), `2` (30), `3` (15).
- Encoding: 14,314 standard RIFF PCM WAVs + 733 Ogg Opus files named `*.wav` (`spk133`).
- `prepare_amharic_dataset.py` decodes multi-format audio (using `scipy`, `soundfile`, `torchaudio`, or `ffmpeg`), averages multi-channel audio to mono, and resamples to 16,000 Hz PCM16.

## 4. Amharic Text Validation (`reports/amharic_text_validation.json`)
- Total rows validated: 38,439 (`CAC_DA_TTS_am_augmented.csv`).
- Unique characters in dataset: 283.
- Supported symbol inventory: 367 (`PAD_ID=0`, `SPACE_ID=1`).
- Unsupported characters: **0**.
- Round-trip failures: **0**.

## 5. Kaggle CSV Discovery Fix
- Previous failure: `discover_csv_file()` only searched top-level `*.csv` in `dataset_dir`, failing when Kaggle mounted the dataset in nested directories.
- Fix: `discover_csv_file()` and `discover_audio_dir()` now search recursively (`rglob`), prefer `CAC_DA_TTS_am_augmented.csv` > `CAC_DA_TTS_am.csv` > `metadata.csv`, reject ambiguous matches with full candidate lists, and accept explicit `--csv-file` / `--audio-dir` from the Kaggle notebook's filesystem diagnostic.

# Amharic VITS Training Guide

## 1. Overview
This repository trains the original VITS architecture (`SynthesizerTrn` + `MultiPeriodDiscriminator`) on Amharic speech using native Ethiopic-script symbols (`text/symbols.py`, 367 symbols) and `amharic_cleaners` (`text/cleaners.py`) without English transliteration or phonemization.

## 2. Dataset Findings (`amharic_dataset`)
- **Metadata**: `CAC_DA_TTS_am_augmented.csv` (38,439 rows; columns `speaker,wav_id,transcription` with UTF-8 BOM).
- **Audio on disk**: 120 speakers present in `wav/<speaker>/<wav_id>.wav`.
- **Formats & sample rates**: Mostly 16 kHz mono PCM WAV, plus 48 kHz / 44.1 kHz files, 2-channel and 3-channel WAVs, and 733 Ogg Opus files with `.wav` extensions (`spk133`).
- **Text coverage**: Includes `ቨ-ቯ`, `ጛ`, `፡`, and `።` in addition to the base Ethiopic inventory; all are supported in `text/symbols.py`.

## 3. Preparing the Dataset
Run `scripts/prepare_amharic_dataset.py` to validate metadata, decode/resample/mono-convert audio to 16 kHz PCM16, and create leakage-free train/val splits (grouping `_fast` and `_slow` variants with their base utterance):

```bash
python3 scripts/prepare_amharic_dataset.py \
  --dataset-dir /path/to/amharic_dataset \
  --val-ratio 0.02 \
  --target-sr 16000
```

Outputs in `filelists/`:
- `amharic_train.txt` and `amharic_val.txt` (`path|speaker_id|transcript` for multi-speaker, or `path|transcript` with `--single-speaker`)
- `speaker_map.json`
- `amharic_preprocessing_report.json`
- `amharic_excluded_records.jsonl`

## 4. Training on Kaggle GPU
1. Upload `vits_tts_project_amharic.zip` (or clone the repo) and attach your Amharic dataset to Kaggle.
2. Enable a **GPU** accelerator (e.g., Tesla T4 16 GB) and Internet (if installing `librosa`, `soundfile`, `Cython`, `tensorboard`).
3. Open `kaggle_amharic_vits_training.ipynb` and run Sections 1–12 in order to verify dependencies, compile `monotonic_align`, prepare the dataset, and validate forward/backward/checkpoint steps.
4. Set `RUN_FULL_TRAINING = True` in Section 13 to train on the full dataset (`configs/amharic_base.json`, default `batch_size=16`, `fp16_run=False`).
5. Monitor `loss/g/mel`, `loss/g/kl`, and `eval` audio in TensorBoard. Stop training when validation mel loss plateaus and synthesized validation speech is clear and natural; resume anytime from `logs/amharic_vits_prod/G_*.pth` and `D_*.pth`.

## 5. Inference
```bash
python3 infer_amharic.py \
  -c configs/amharic_base.json \
  -m logs/amharic_vits_prod/G_10000.pth \
  -o outputs_amharic \
  -s 0
```

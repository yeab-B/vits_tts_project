# Amharic VITS Improvement Report

## 1. Original Problems Discovered & Fixed
1. **Kaggle CSV discovery failure (`scripts/prepare_amharic_dataset.py`)**: Non-recursive `glob("*.csv")` failed when Kaggle mounted the dataset in nested subdirectories. Replaced with recursive `discover_csv_file()` + `discover_audio_dir()`, explicit `--csv-file` / `--audio-dir` support, ambiguity detection, and full stdout/stderr diagnostics in the notebook.
2. **Cython 3.x GIL exception-check warnings (`monotonic_align/core.pyx`, `monotonic_align/__init__.py`)**: Added `noexcept` to `maximum_path_each` and `maximum_path_c` (verified pure C-array arithmetic with no Python exceptions) and added `maximum_path_numpy` as a reference implementation for regression testing.
3. **PyTorch `weight_norm` deprecation (`models.py`, `modules.py`, `utils.py`)**: Migrated `torch.nn.utils.weight_norm` / `remove_weight_norm` to `torch.nn.utils.parametrizations.weight_norm` / `remove_parametrizations(..., "weight")`, and added transparent `.weight_g`/`.weight_v` -> `.parametrizations.weight.original0`/`.original1` remapping in `utils.load_checkpoint` for legacy checkpoint compatibility.
4. **Amharic text & speaker validation (`text/symbols.py`, `text/cleaners.py`, `text/__init__.py`, `scripts/validate_amharic_text.py`)**: 367-symbol Ethiopic inventory, `amharic_cleaners`, and `reports/amharic_text_validation.json` (0 unsupported chars across 38,439 rows).
5. **DataLoader & cache safety (`data_utils.py`, `utils.py`)**: Collision-free SHA-1 spectrogram cache paths, mono/finite audio checks, and `DistributedBucketSampler` empty bucket `0` fix.

## 2. Verification Summary
| Check | Status | Notes |
|---|---|---|
| `scripts/validate_amharic_text.py` | **Passed** | 38,439 rows, 198 CSV speakers, 283 unique chars, 0 unsupported, 0 round-trip failures. |
| `scripts/validate_config.py` (full model) | **Passed** | `n_symbols=367`, `spec_channels=513`, `segment_frames=32`, `upsample_prod=256`, `n_speakers=120`, `G_params=39,739,312`, `D_params=46,747,132`, zero `weight_norm` warnings. |
| `tests/test_amharic_vits.py` | **14 passed, 2 skipped** | 2 `data_utils` tests skipped locally due to missing `librosa`. |
| `kaggle_amharic_vits_training.ipynb` AST | **Passed** | 31 cells, valid JSON and Python AST. |
| Cython build, CUDA training, inference WAVs | **Pending Kaggle GPU** | Ready to execute in Kaggle Sections 5–15. |

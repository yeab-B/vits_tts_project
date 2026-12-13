# VITS project audit

## Scope and environment

The workspace contained the extracted VITS repository, not a ZIP archive. The review covered all project Python modules, configuration JSON, file-list formats, requirements, and the existing inference notebook. No audio dataset, pretrained weights, or CUDA GPU is available in this environment. The source compiles under the installed Python 3.14, but this environment is beyond the supported Kaggle Python 3.13 target. The available environment has CPU-only PyTorch 2.15, NumPy 2.5.3, and SciPy 1.18.1; librosa, Cython, phonemizer, and TensorBoard are absent.

## Architecture and pipeline

The project is the original VITS model layout: `models.py` combines text encoding, posterior encoding, normalizing flows, duration prediction, and waveform generation; `modules.py` and `attentions.py` provide the neural building blocks; `monotonic_align/` provides the Cython maximum-path alignment; `data_utils.py` loads and batches audio/text pairs; `mel_processing.py` computes spectrograms and mel features; `losses.py` defines adversarial, feature, and KL losses; unified `train.py` supports both single-speaker and speaker-conditioned training based on `data.n_speakers`, while `train_ms.py` is a compatibility wrapper; `preprocess.py` phonemizes custom file lists; `utils.py` supplies checkpoint, configuration, and logging helpers. The JSON files preserve the original model and training hyperparameters.

## Detected defects and changes

1. **Broken monotonic alignment import/build layout.** `__init__.py` imported `monotonic_align.monotonic_align.core`, although the Cython source is at `monotonic_align/core.pyx`. The setup command was also documented from a subdirectory, making output placement ambiguous. The import now targets `.core`, setup builds the fully qualified extension `monotonic_align.core`, and the README command runs from the project root. A clear message is raised if the extension has not been compiled.
2. **Invalid distributed port.** Both trainers set `MASTER_PORT=80000`, outside the valid TCP port range. They now preserve an existing port or default to 29500.
3. **Checkpoint discovery failure was opaque.** An empty checkpoint glob previously caused an `IndexError`; it now raises an actionable `FileNotFoundError`.
4. **Checkpoint load safety default changed in modern PyTorch.** Loading project checkpoints requires optimizer and model state dictionaries, so `load_checkpoint` explicitly uses `weights_only=False`. Only use this helper with trusted checkpoints. Cached spectrograms are tensors and are loaded on CPU with `weights_only=True`.
5. **Matplotlib rendering API drift.** Deprecated `tostring_rgb`/`np.fromstring` calls were replaced with RGBA canvas buffers for current Matplotlib.
6. **Obsolete dependency set.** The original requirements pinned PyTorch 1.6, NumPy 1.18, old librosa/SciPy/Matplotlib and other releases that are not practical on supported Kaggle Python. `requirements.txt` now targets Python 3.10–3.13 compatible scientific packages and deliberately leaves NumPy, SciPy, torch, and torchaudio to Kaggle's platform installation.
7. **Notebook was inference-only and contained placeholder weights.** Added `kaggle_vits_training.ipynb` with dependency/device checks, GitHub clone, LJSpeech mount discovery, Cython build, text preprocessing, loader validation, model forward pass, losses/backprop/optimizer steps, checkpoint round-trip, a small training run, and audio synthesis.
8. **Kaggle's platform scientific Python stack was being replaced during setup.** The default NumPy 2.1.3/SciPy 1.16.3 pair imported successfully in the reported Kaggle environment. The requirements no longer pin NumPy or SciPy, and the notebook installs only the additional VITS packages, checks that NumPy/SciPy/PyTorch versions remain unchanged, and validates the SciPy WAV import before continuing.
9. **Recent PyTorch requires explicit complex STFT output.** Both spectrogram functions now call `torch.stft(..., return_complex=True)` and recover the old real/imaginary magnitude calculation with `torch.view_as_real`, preserving the original output values. The notebook applies the same fix to its cloned checkout.
10. **Kaggle input mounts are read-only.** The data loaders previously wrote `.spec.pt` caches beside each WAV file, which fails under `/kaggle/input`. Both loaders now accept `data.spec_cache_dir`; the notebook points this at writable `/kaggle/working/vits_run/spectrogram_cache` and patches its cloned checkout.
11. **Current librosa makes mel arguments keyword-only.** Both mel-filter calls now pass `sr`, `n_fft`, `n_mels`, `fmin`, and `fmax` by name. The Kaggle compatibility cell applies this update to a cloned checkout and reloads the module.
12. **Duplicate training entry points.** Consolidated the training pipeline in `train.py`. It chooses the appropriate dataset loader and speaker-ID model inputs from `data.n_speakers`; `train_ms.py` delegates to this shared implementation for backwards compatibility. The trainer validates the speaker-count setting, resumes only when both generator and discriminator checkpoints exist, and closes writers and distributed process groups on exit.

The VITS network architecture and its configuration dimensions were not changed. GPU training remains CUDA/DDP based; no CPU-only replacement was introduced.

## Verification results

| Check | Result | Evidence / limitation |
|---|---|---|
| Python syntax compilation | Pass | `python -m compileall -q .` completed after source edits. |
| Notebook structure and Python parsing | Pass | JSON decoded; all notebook Python cells parsed after stripping the `%cd` IPython magic. |
| Runtime import/dependency check | Blocked | Importing `train` stops at missing TensorBoard; librosa, Cython, and phonemizer are also absent from the host environment. |
| Cython extension build/import | Blocked | Cython is unavailable in the host; direct import now fails with the intended actionable build instruction. |
| Dataset parsing/audio validation | Blocked | No LJSpeech/VCTK audio mounted. File-list samples refer to `DUMMY1`/`DUMMY2`. |
| Model forward/loss/backward/optimizer | Blocked | Requires working dependencies and data; notebook contains these executable checks. |
| Checkpoint round-trip | Blocked | Not run because model construction dependencies are absent. |
| GPU/CUDA validation | Blocked | `torch.cuda.is_available()` is false. |
| Training/inference/end-to-end audio | Blocked | Requires dataset, CUDA GPU, and compiled alignment extension. |

`git diff --check` also passed. Do not interpret the notebook's validation cells as evidence of passed execution until run in a Kaggle GPU session. The small smoke split verifies pipeline mechanics only; it does not train a useful speech model.

## Kaggle run steps

1. Enable internet and a GPU accelerator in Kaggle. Add an LJSpeech dataset containing `metadata.csv` and `wavs/*.wav` as an input.
2. Run the first notebook cell to clone the public GitHub repository into `/kaggle/working/vits_tts_project`; the following cell discovers the attached LJSpeech path automatically (or allows explicit selection if multiple datasets are attached).
3. Confirm that the environment cell reports a CUDA-enabled PyTorch build and the alignment extension imports.
4. Run data validation, model/loss/checkpoint checks, and the one-epoch smoke training and inference cells in order.
5. For actual training, use the complete cleaned LJSpeech file lists (or generate them with `preprocess.py`), point configuration paths at those lists, select a feasible batch size, and increase epochs. Preserve both generator and discriminator checkpoints under the same log directory to resume training.
6. Save/download checkpoints and generated artifacts from `/kaggle/working` before the session ends.

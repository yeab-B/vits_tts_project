# Amharic VITS: Independent Technical Audit

Audited: commit `c79145b`, 28 December 2026. No project code was changed during the audit.

> **Note:** this report describes commit `c79145b`. Several issues (H2, H3, H5, M10) were fixed later, and legacy files listed below were removed in a cleanup, so line numbers and the file inventory are out of date.

## Update after the audit: Kaggle training completed

Your private Hugging Face repository `yab12/vits_tts_small` was inspected after the audit was written. This replaces the statements below that no GPU epoch or real upload was confirmed.

- 10 epochs (8,550 steps), 171 speakers, batch 2, fp16 on, cuDNN off.
- `G_best.pth` (epoch 9), the last G/D pair, histories and speaker map were saved. The repository is private.
- `G_best.pth` loads with strict key matching and synthesises on CPU.
- Validation at epoch 9: mel 24.97, KL 1.36, duration 2.20.
- Output level depends strongly on the speaker: peak 0.012 to 0.47 over 35 sampled speakers. Speaker 0, the default, is the quietest sampled.
- Intelligibility has **not** been judged. A real resume after a disconnect has still not been observed.

## 1. Executive summary

**The model is a genuine end-to-end VITS and its core mathematics is correct. The project is not production-ready.** A short 10-epoch pilot model now exists (see the update above), but nobody has judged its speech.

| Question | Answer |
|---|---|
| Genuine end-to-end VITS? | **Yes** |
| Follows the VITS architecture? | **Yes**, matching the reference implementation design, including its added scale discriminator |
| Important components correct? | **Yes**. No mathematical defect found |
| Amharic text handling reliable? | For the current dataset, yes. For arbitrary real-world text, **no** |
| Training pipeline correct? | Logic yes (ran on CPU). GPU stability **unresolved** |
| Inference correct? | Core path yes. Defaults and input checks are **broken** |
| Can it produce high-quality Amharic speech? | **Not with the current settings** (10% of data, 15 epochs, from scratch) |
| Maintainable / professionally organised? | Partly |
| Production-ready? | **No** |

No issue is rated CRITICAL. Eight are HIGH (section 14).

### How this was verified

- Read all Python source, configs, documents, and the code cells of all five notebooks.
- Ran the 20 unit tests: **20 passed**.
- Wrote numerical checks for alignment search, flow invertibility, spline likelihood, KL loss, gradients, inputs and checkpoint loading.
- Ran the real `prepare_amharic_dataset.py`, `train.py` (3 epochs, including a resume), test evaluation, analysis and inference on a small slice of the local data.

Limits:
- Local runs were **CPU only** (Python 3.14, PyTorch 2.15). CUDA, NCCL and cuDNN calls were redirected by a test shim. Kaggle uses Python 3.13 and PyTorch 2.11.
- **Not tested:** fp16, two-GPU training, a real Hugging Face upload of checkpoints, Colab, any perceptual audio quality.
- Paper compliance is judged from knowledge of the paper and the reference repository. I did not download either or diff against them.
- Data statistics come from the local dataset (120 speakers). Your Kaggle run reported **171 speakers**, so the Kaggle data differs.

## 2. Project inventory

| Path | Purpose | Verdict |
|---|---|---|
| `models.py` | Text encoder, posterior encoder, flow, duration predictors, decoder, discriminators, `SynthesizerTrn` | Keep unchanged |
| `modules.py`, `attentions.py`, `transforms.py` | WaveNet blocks, ResBlocks, flow layers, relative attention, splines | Keep unchanged |
| `commons.py` | Masks, slicing, padding helpers | Keep; remove duplicate and unused functions |
| `losses.py`, `mel_processing.py` | Losses, spectrograms | Keep |
| `monotonic_align/` | Cython alignment search and NumPy reference | Improve (length guard) |
| `data_utils.py` | Datasets, collate, bucket sampler | Refactor: the two loader and two collate classes are near copies |
| `train.py` | Trainer, validation, checkpointing | Improve |
| `train_ms.py` | 7-line wrapper | Remove |
| `utils.py` | Checkpoints, logging, audio and config loading | Improve |
| `hf_sync.py` | Hugging Face backup and resume | Keep |
| `infer_amharic.py` | Amharic inference CLI and functions | Improve |
| `preprocess.py` | English phonemizer preprocessing | Legacy: remove |
| `text/` | Symbols, cleaners, conversion | Improve |
| `configs/amharic_base.json` | Active config | Keep |
| `configs/ljs_*.json`, `vctk_base.json` | English configs | **Broken** with the current symbols: remove |
| `scripts/prepare_amharic_dataset.py` | Data preparation and split | Improve |
| `scripts/validate_*.py`, `evaluate_amharic_test.py`, `analyze_training_progress.py` | Checks and reports | Keep |
| `tests/test_amharic_vits.py` | Unit tests | Extend |
| `kaggle_amharic_vits_training.ipynb` | Active notebook | Improve |
| `colab_amharic_vits_training.ipynb` | Colab copy of the same pipeline | Fix or remove |
| `kaggle_vits_training.ipynb`, `kaggle_vits_debug_and_train.ipynb`, `inference.ipynb` | English legacy | Remove |
| `filelists/amharic_*`, `speaker_map.json` | Generated files with absolute home paths, partly tracked despite `.gitignore` | Untrack |
| `filelists/ljs_*`, `vctk_*` | English filelists | Remove |
| `prepared_amharic_wavs/` (1,502 tracked WAVs) | Generated audio | Untrack |
| `vits_tts_project_amharic.zip` | Stale copy of the repository | Remove |
| `amharic_dataset/` (3.7 GB, untracked) | Source data | Correct to keep out of Git |
| `README.md` | Upstream English README | Rewrite for Amharic |
| `AMHARIC_TRAINING_GUIDE.md` | Guide | Update (stale settings) |
| `AUDIT_REPORT.md`, `CODE_REVIEW_REPORT.md`, `IMPROVEMENT_REPORT.md`, `DATASET_DIAGNOSTICS.md`, `VITS_RESEARCH_AND_EVALUATION.md`, `reports/` | Earlier reports | Merge the useful parts into `docs/`, drop the rest |
| `requirements.txt` | Dependencies | Improve |
| `resources/`, `LICENSE`, `text/LICENSE` | Upstream figures and licences | Keep |

## 3. VITS architecture analysis

| Component | Evidence | Result |
|---|---|---|
| Text encoder: embedding, 6-layer Transformer with relative attention, prior mean and log-scale of 192 channels | `models.py:141-182`, `attentions.py:13-47` | Correct |
| Posterior encoder: linear spectrogram (513), 16-layer WaveNet, reparameterisation | `models.py:218-247`, `modules.py:116-181` | Correct |
| Flow: 4 mean-only coupling layers with flips | `models.py:185-215`, `modules.py:303-348` | **Verified**: inverse error 2e-16, log-determinant 0 |
| Alignment search | `models.py:476-486`, `core.pyx` | **Verified**: 0 of 300 random cases differ from brute force. No guard when text is longer than audio (M1) |
| Stochastic duration predictor: variational dequantisation, spline flows, input detached | `models.py:23-101`, `modules.py:351-395` | **Verified**: spline inverse error 4e-16; analytic and numeric log-determinant agree (-2.24925) |
| Decoder: upsampling 8,8,2,2 = hop 256 | `models.py:250-295` | **Verified**: 32 frames give 8,192 samples |
| Discriminators: periods 2,3,5,7,11 plus one scale discriminator | `models.py:305-392` | Correct. The class name `MultiPeriodDiscriminator` understates it |
| Speaker conditioning of posterior, flow, duration predictor and decoder | `models.py:465-529` | Correct |
| Generator gradients | full forward and backward | **Verified**: no parameter without a gradient |

Parameters: generator 39,739,312 (120 speakers); discriminator 46,747,132.

**Data flow is complete.** Training: text to prior; spectrogram to posterior `z`; flow to `z_p`; alignment links `z_p` to the prior; a random segment of `z` is decoded to audio and judged. Inference: text to prior, predicted durations, sample, reverse flow, decode. There is no separate acoustic model or vocoder.

## 4. Paper compliance

| Item | Status |
|---|---|
| Conditional VAE with flow prior, adversarial decoder, stochastic duration predictor, alignment search | Compliant |
| Mel loss (weight 45), KL (weight 1), least-squares GAN, feature matching | Compliant |
| AdamW, betas 0.8/0.99, learning rate 2e-4, decay 0.999875, segment 8192 | Compliant |
| Scale discriminator in addition to period discriminators | Follows the reference code |
| 16 kHz instead of 22.05 kHz | Reasonable adaptation to the data |
| Characters instead of phonemes | Reasonable for Ethiopic script; gemination is not written, so it must be learned from context |
| Batch 64 and about 800k steps | **Far below**: batch 2 per GPU and at most about 15k steps in the current pilot (estimate) |

Loss check: `kl_loss` gave 0.3534 by sampling against 0.3529 in closed form.

## 5. Amharic language support

Works:
- 367 symbols, `_` at index 0, deterministic order, no duplicates.
- NFC normalisation, removal of byte-order and zero-width marks, whitespace collapse.
- Training and inference use the same `amharic_cleaners` and blank insertion.
- Unknown characters raise a clear error.

Gaps:
- **No number, date or abbreviation normalisation** (H5). Digits are symbols with only 93 occurrences in the data; Ethiopic numerals raise an error.
- 38 assigned Ethiopic syllables are missing, including the `ቐ` and `ዸ` series. These mainly serve related languages and rare Amharic forms.
- 84 of 367 symbols never occur in the data, and 33 occur fewer than 20 times. Their embeddings will be untrained or poorly trained.
- Homophone letters (ሀ/ሐ/ኀ, ሰ/ሠ, አ/ዐ, ጸ/ፀ) are kept distinct although the rare forms have very little data (ኀ: 3 occurrences).
- Lowercase Latin is accepted although the data contains none.

## 6. Dataset and preprocessing

Good: recursive discovery, multi-format decoding, mono and 16 kHz conversion, exclusion log, seeded grouping that keeps `_fast` and `_slow` variants together.

Measured on the local data:

| Check | Result |
|---|---|
| Rows kept | 14,249 of 38,439; 23,392 have no audio file |
| Split (train/val/test) | 12,821 / 717 / 711 |
| Speed-augmented share | about 70% in **every** split, including val and test |
| Byte-identical audio files | none among 15,047 |
| Val/test sentences also in train | 72 of 717 and 69 of 711 (about 10%, read by another speaker or under another ID) |
| Utterances per speaker | min 3, median 30, max 1,383 |
| Text tokens longer than audio frames | 2 (`spk155_341_fast`, `_slow`): 85 characters in about 2 s, so the transcript is probably wrong |
| RMS level (1,500 files) | -44 to -17 dBFS (5th to 95th percentile) |
| Peak (95th percentile) | 1.00, so some files probably clip |
| Silence (95th percentile) | 0.8 s leading, 0.96 s trailing |

Missing: loudness normalisation, silence trimming, clipping filter, transcript-to-duration sanity filter.

The split is leakage-free for audio variants but not for sentence text.

## 7. Training pipeline

Verified on CPU: 3 epochs ran; validation and `G_best` selection worked; resume loaded epoch 3 with the correct step and learning rate (0.0002, 0.000199975, 0.00019995). I tested for an off-by-one in the scheduler on resume and **there is none**.

Correct: separate discriminator and generator updates, `detach` on the generator output for the discriminator, one `scaler.update()` per step, finite-loss guards, atomic checkpoint writes. No gradient clipping is applied, which matches the reference.

Weak points: unresolved CUDA crash (H1), noisy validation (M2), independent choice of latest G and D (M4), possible distributed timeout during upload (M5).

Measured noise: the same checkpoint on the same 2 validation utterances gave mel loss **70 to 111** over 5 runs, because random segments and random latents are used. The full validation set averages much of this out, but small trial runs do not.

Checkpoint sizes: G 478 MB, D 561 MB. Each epoch uploads about 1.5 GB (G, D, G_best).

## 8. Checkpoint compatibility

- **There is no pretrained or MMS checkpoint in this project**, and no code to load one. Training starts from random weights.
- An original English VITS checkpoint cannot be used directly: its vocabulary differs. Warm-starting from compatible weights would need a loader that skips the embedding and speaker tables and reports what it skipped. An MMS checkpoint must be assumed incompatible until its keys and shapes are compared.
- Own checkpoints: save, reload and optimiser restore work.
- Legacy `weight_g`/`weight_v` key mapping is correct.
- **Verified defect:** a checkpoint missing all 111 text-encoder tensors, plus an unknown key, loads without error (H2).
- A 171-speaker checkpoint fails on the 120-speaker base config (H3).

## 9. Inference

Works: loading, noise and length scales, multi-speaker IDs, peak-limited 16-bit WAV output.

Observed behaviour:

| Input | Result |
|---|---|
| Empty string | Produces audio (1,024 samples), no error |
| Spaces only | Produces audio, no error |
| Digits, uppercase Latin | Synthesised silently |
| Emoji, Ethiopic numerals | Clear `ValueError` |
| Speaker 500 | Raw `IndexError` (on GPU this would be a device-side assert) |
| Default config and checkpoint with another speaker count | `size mismatch` |

No sentence splitting or length limit for long text. No fixed seed option.

## 10. Configuration and dependencies

- `amharic_base.json` is internally consistent (upsampling product equals hop; 513 spectrogram channels; `gin_channels` 256).
- `n_speakers: 120` and local filelist paths are placeholders that the notebook overwrites. Using the file directly for inference fails.
- `torch`, `numpy` and `scipy` are not listed or pinned. No lock file, so a clean install is not reproducible.
- `phonemizer`, `Unidecode` (English only) are unnecessary for Amharic. `pytest` is not needed; tests use `unittest`.
- Installing `librosa<0.12`, `soundfile`, `Cython`, `tensorboard`, `huggingface_hub` on top of the system packages worked, and the extension built.

## 11. Notebooks

**`kaggle_amharic_vits_training.ipynb`** (33 cells)
- Calls the central modules. Good.
- Cell 5 reuses an existing clone and never updates it. This already caused a run with old code (H7).
- Cells 25 and 29 use `check_call`; the child's error output did not appear in the notebook, which hid the crash cause (M9).
- Cells 17 to 23 re-implement parts of the training step for smoke testing and can drift from `train.py`.
- Cell 29 trains by default. If a local checkpoint exists it wins over Hugging Face.
- Cells 31 and 33 assume Section 13 ran; after a restart they also need Section 6.

**`colab_amharic_vits_training.ipynb`** (33 cells)
- Copies checkpoints to Drive only **after** training ends, so a disconnect loses the run (H6).
- Copies only `*.pth`, so `best_metric.json` and histories are lost and a later resume can overwrite `G_best` with a worse model.
- `HF_REPO_ID = None`, `FP16_RUN = False`, batch 8, 200 epochs: inconsistent with the Kaggle notebook.

**`kaggle_vits_training.ipynb`**: English. Rewrites `mel_processing.py` and `data_utils.py` at run time; uses `english_cleaners2`, whose IPA symbols are no longer in the inventory, so it cannot work.

**`kaggle_vits_debug_and_train.ipynb`**: English. Needs `requirements-kaggle.txt`, which does not exist, and sets `VITS_MAX_STEPS`, which `train.py` does not read.

**`inference.ipynb`**: placeholder checkpoint paths and English phonemes. Cannot run.

## 12. Software engineering

Strengths: clear separation of model, data, training and scripts; central modules reused by the active notebook; useful error messages in new code; atomic saves; secrets read from Kaggle Secrets, and no token found in Git history.

Weaknesses: mixed code styles (2 and 4 spaces); almost no type hints in core modules; bare `except` (`utils.py:46`); module-level globals (`global_step`, caches, logger); duplicated loader classes; `random.seed` changes global state; no package layout, linting or CI; generated data and a zip in Git; the repository clones without credentials, so it appears public, and it contains dataset audio and transcripts whose licence is not recorded (H8).

Earlier reports: their claim that the architecture is sound is confirmed. Several statements are stale (batch 16 and fp16 off, 2% validation split, differing test counts), and none found the issues H2, H3 or H8.

## 13. Testing results

`python -m unittest tests.test_amharic_vits`: **20 passed** with all dependencies installed (2 are skipped without `librosa`).

| Area | Covered by repository tests |
|---|---|
| Text, dataset discovery, split, sampler, pruning, analysis | Yes |
| NumPy alignment reference | Shape only; Cython not compared |
| Model shapes, flows, losses, forward, backward | **No** |
| `train.py`, resume, inference, `hf_sync` | **No** |

The most important components are the least tested.

## 14. Critical and high issues

There are no CRITICAL issues. In priority order:

### H1. Unexplained CUDA crash, worked around by disabling cuDNN
- **Where:** `train.py:36`. **Area:** training.
- **Evidence:** on Kaggle T4, torch 2.11, the generator backward pass raised `illegal memory access`. A one-epoch single-GPU run succeeded with cuDNN off.
- **Why it matters:** the root cause is unknown; one passing run is weak evidence. Disabling cuDNN also slows convolutions. Two GPUs and fp16 are untested.
- **Fix:** complete several epochs on two GPUs; then try other PyTorch versions with cuDNN on and keep a known-good version.

### H2. Partial checkpoints load silently
- **Where:** `utils.py:18-56`, `load_checkpoint`. **Area:** training, inference.
- **Why:** missing keys keep random weights and are only logged; unknown keys are ignored.
- **Consequence:** a wrong checkpoint produces noise with no error, or training continues from partly random weights.
- **Fix:** strict loading by default; an explicit warm-start option that lists skipped keys.

### H3. Inference defaults do not match trained models
- **Where:** `infer_amharic.py:113,117,127`. **Area:** inference.
- **Why:** default config has 120 speakers and the default speaker map is a stale local file; the Kaggle model has 171.
- **Consequence:** load failure, or a speaker name mapped to the wrong voice.
- **Fix:** default to the `config.json` and `speaker_map.json` next to the checkpoint; validate the speaker ID.

### H4. Current training plan cannot yield usable speech
- **Where:** notebook cells 13 and 29, `amharic_base.json`. **Area:** training.
- **Why:** 10% of the data, 15 epochs, 171 speakers, random initialisation.
- **Fix:** use all data; consider fewer speakers with more audio each (or a single strong speaker first); add warm-starting; train far longer.

### H5. No text normalisation for numbers and similar input
- **Where:** `text/cleaners.py`, `infer_amharic.py:33`. **Area:** inference, language.
- **Consequence:** numbers, dates and abbreviations are mispronounced or rejected.
- **Fix:** add Amharic number, date and abbreviation expansion, applied identically in preprocessing and inference; reject empty text.

### H6. Colab notebook loses work on disconnect
- **Where:** Colab cell 29. **Area:** training.
- **Fix:** write the log directory directly to Drive, or remove the notebook.

### H7. Kaggle notebook can run old code
- **Where:** Kaggle cell 5. **Area:** training, reproducibility.
- **Consequence:** this happened: a run used commit `83b4d61` after newer code was pushed.
- **Fix:** `git pull --ff-only` when the folder exists, and print the commit.

### H8. Dataset audio and transcripts in an apparently public repository
- **Where:** `prepared_amharic_wavs/`, `filelists/`, the zip. **Area:** legal, software quality.
- **Fix:** confirm the licence and consent for the recordings; otherwise make the repository private and remove the files **and their Git history**.

## 15. Complete issue register

High issues are above. All line numbers refer to the audited commit.

| ID | Location | Problem and consequence | Fix | Area |
|---|---|---|---|---|
| M1 | `core.pyx:7-33`, `models.py:486` | With more tokens than frames the search returns an invalid path, gives tokens zero frames and, with bounds checks off, can read outside the array. 2 such training files exist | Filter such items and raise in `maximum_path` | training |
| M2 | `train.py:420-515` | Random segments and latents make validation noisy; `G_best` may not be best | Seed validation, or use fixed or full segments | training |
| M3 | `prepare_amharic_dataset.py:299-346` | Augmented copies in val/test; about 10% of val/test sentences also in train | Group by sentence text; evaluate on originals only | data |
| M4 | `train.py:158-166` | Latest G and D are picked independently; a crash between saves can pair different epochs | Require the same step | training |
| M5 | `train.py:212-257` | Only rank 0 validates and uploads while rank 1 waits in the next step; a slow upload may exceed the distributed timeout (not tested) | Barrier with a long timeout, or upload in the background | training |
| M6 | `data_utils.py:95-106,232-242` | Spectrogram cache is keyed by path only and written non-atomically; stale or half-written files can be read | Include audio settings in the key; write then rename | data |
| M7 | `data_utils.py`, full data | Cache is about 0.8 MB per item, about 10 GB for 12,821 items (estimate), in Kaggle's 20 GB working folder | Cache in temporary storage | training |
| M8 | `prepare_amharic_dataset.py:466-550` | No loudness normalisation, trimming or clipping filter | Add them | data |
| M9 | Kaggle cells 25, 29 | Child process errors are not visible in the notebook | Stream and save the output | software |
| M10 | `infer_amharic.py:57-86` | Out-of-range speaker, empty text and very long text are unchecked | Validate; split by sentence | inference |
| M11 | `tests/` | No tests of model, losses, training, inference or upload | Add small CPU tests | software |
| M12 | `requirements.txt` | Core packages unpinned or absent; no lock file | Pin a tested set | reproducibility |
| M13 | `configs/ljs_*`, `vctk_*`, legacy notebooks, `inference.ipynb` | All 12,500 LJS and 43,470 VCTK training lines are unencodable; README still tells users to train them | Remove | software |
| M14 | Dataset | 23,392 rows lack audio locally; speakers range from 3 to 1,383 utterances | Obtain missing audio; filter or balance speakers | data |
| M15 | `hf_sync.py` | Verified only against a fake Hub; only a write test ran for real. History squashing permanently removes older saves | Confirm one real epoch and one real resume | training |
| M16 | `text/symbols.py` | 38 syllables missing; 84 symbols never seen | Decide a normalisation policy and document it. Changing symbols invalidates checkpoints | language |
| L1 | `train.py:485` | `gt_reference.wav` is never written because `global_step` is above 0 at first validation (confirmed) | Write when the file is absent | software |
| L2 | `utils.py:46` | Bare `except` | Catch `KeyError` | software |
| L3 | `commons.py:18,110` | `convert_pad_shape` defined twice; unused helpers | Remove | software |
| L4 | `data_utils.py:69-86` | Over-long items are dropped silently; the sampler also drops items outside its ranges | Log counts | data |
| L5 | `analyze_training_progress.py` | Can report "overfitting", "healthy" and "underfitting" together after very few epochs | Require more epochs before advising | software |
| L6 | `core.pyx:41` | `prange` is built without OpenMP, so it runs serially | Add flags or use `range` | performance |
| L7 | `AMHARIC_TRAINING_GUIDE.md`, `README.md` | Stale or upstream instructions | Update | documentation |
| L8 | `.gitignore` versus tracked files | Ignored generated files are still tracked | Untrack | software |
| I1 | `train.py:361,387` | No gradient clipping (same as reference) | Watch gradient norms | training |
| I2 | `models.py:370` | Class includes a scale discriminator despite its name | Comment only; renaming is unnecessary | architecture |
| I3 | `train.py:113` | Both GPUs use the same random seed | Offset by rank | training |

## 16. Production readiness scorecard

| Category | Score | Evidence |
|---|---|---|
| VITS architectural correctness | 9 | All components present and connected; numerical checks pass |
| End-to-end implementation | 9 | Single model from text to waveform; full loop ran |
| Mathematical correctness | 9 | Flows, spline likelihood, KL and alignment verified; alignment lacks a guard |
| Amharic text support | 5 | Good character coverage; no normalisation |
| Dataset pipeline | 5 | Sound mechanics; audio quality, leakage-by-text and missing data issues |
| Training correctness | 7 | Completed 10 epochs on Kaggle; resume verified on CPU; crash cause unknown |
| Inference correctness | 5 | Core path works; defaults and validation poor |
| Checkpoint compatibility | 4 | Own files reload; silent partial loading; no warm start |
| Numerical stability | 6 | Finite guards; fp16 ran 10 epochs; unexplained cuDNN fault |
| Code quality | 5 | Readable, inherited research style, duplication |
| Project organisation | 4 | Legacy files, generated data and zip in Git |
| Testing | 3 | Core model and training untested |
| Documentation | 4 | Much of it stale or upstream |
| Reproducibility | 4 | Unpinned dependencies; notebook could run old code |
| Maintainability | 5 | Manageable size, but several parallel versions |
| Deployment readiness | 2 | Pilot model only; no service, export or listening test |

## 17. Recommended structure

Keep the model files where they are until a first good model exists. Moving them changes every import for no gain in correctness.

Now:

```text
configs/amharic_base.json
models.py modules.py attentions.py transforms.py commons.py losses.py
mel_processing.py data_utils.py utils.py train.py infer_amharic.py hf_sync.py
monotonic_align/  text/
scripts/  tests/
notebooks/   # one Kaggle notebook (plus Colab only if maintained)
docs/        # one guide, this audit
requirements.txt  README.md  LICENSE
```

- **Remove:** `train_ms.py`, `preprocess.py`, English configs, filelists and notebooks, the zip.
- **Untrack:** generated audio and filelists.
- **Introduce:** `text/normalize.py` for Amharic numbers and dates; `tests/test_model.py` and `tests/test_training_smoke.py`; a lock file.
- **Later, if the project grows:** move to a `src/` package in one dedicated change.

## 18. Roadmap

1. **Before spending more GPU time:** listen to the pilot model and observe one real resume (M15). Fix H7.
2. **Safety fixes:** strict checkpoint loading (H2), inference defaults and validation (H3, M10), alignment guard (M1).
3. **Data:** settle the licence (H8); recover missing audio; trim, normalise and filter; group the split by sentence; choose speakers (H4, M3, M8, M14).
4. **Model:** add warm-starting; train on all data; check audio by ear every few thousand steps.
5. **Language:** number and date normalisation (H5).
6. **Evaluation:** fixed-seed validation (M2); native-speaker listening test (MOS) on held-out sentences.
7. **Cleanup and tests:** M9, M11, M12, M13 and the low items.
8. **Deployment:** inference service or export, only after quality is accepted.

## 19. Final technical verdict

This repository is a **trustworthy VITS foundation**: the model is the real end-to-end architecture, and the parts that are hardest to get right checked out numerically. Do not rewrite or replace it.

It is **not yet a trustworthy product**. Before production it needs, at minimum: stable GPU training, strict checkpoint loading, correct inference defaults, Amharic text normalisation, cleaner and licensed data, a model trained at full scale, and a listening test by native speakers.

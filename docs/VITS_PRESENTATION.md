# Amharic Text-to-Speech with VITS: how it works, step by step

---

## 1. The goal

**Input:** Amharic text, for example `ሰላም`
**Output:** a sound file of a person saying it

This is called **Text-to-Speech (TTS)**.

Older TTS systems use two models: one makes a spectrogram (a picture of sound) from text, and a second one (a vocoder) turns the picture into sound. **VITS** (Kim, Kong and Son, 2021) does both in **one model**, trained together. This is called **end-to-end**.

### Words used in this document

| Word | Simple meaning |
|---|---|
| Waveform | The sound itself: 16,000 numbers for each second |
| Spectrogram | Which pitches are present at each moment |
| Mel spectrogram | A smaller spectrogram, closer to how people hear |
| Frame | One small time step of a spectrogram (256 samples = 16 ms) |
| Latent `z` | A hidden code for the sound that the model invents itself |
| Alignment | Which text symbol is spoken during which frames |
| Loss | A number that says how wrong the model is. Lower is better |
| Batch | A few clips processed together |
| Step | One update of the model, using one batch |
| Epoch | One pass over all the training data |

---

## 2. The VITS architecture

These diagrams follow Figure 1 of the VITS paper.

### 2.1 Training (the model has both text and real audio)

```
      TEXT                                            REAL AUDIO
        |                                                 |
        v                                                 v
 +--------------+                                 linear spectrogram
 | (1) TEXT     |                                         |
 |     ENCODER  |                                         v
 +--------------+                                +------------------+
        |                                        | (2) POSTERIOR    |
  prior mean, variance                           |     ENCODER      |
   (one per symbol)                              +------------------+
        |                                                 |  z
        |                                 +---------------+---------------+
        |                                 |                               |
        |                                 v                               v
        |                          +-------------+             take a short random
        |                          | (3) FLOW  f |             piece of z
        |                          +-------------+                        |
        |                                 |  z_p                          v
        |                                 v                       +---------------+
        +---------------------->  (4) MONOTONIC ALIGNMENT         | (6) DECODER   |
        |                             SEARCH (MAS)                |   (HiFi-GAN)  |
        |                                 |                       +---------------+
        |                        duration of each symbol                  |
        |                                 |                        generated audio
        v                                 v                               |
 +-------------------------------------------+                            v
 | (5) STOCHASTIC DURATION PREDICTOR (learns)|                    +----------------+
 +-------------------------------------------+                    | (7) DISCRIMI-  |
                                                                  |     NATORS     |
   KL loss: z_p must match the text's prior                       +----------------+
                                                                   real or fake?
```

### 2.2 Inference (only text, no audio)

```
   TEXT
    |
    v
 (1) TEXT ENCODER  ----> prior mean and variance for each symbol
    |
    v
 (5) DURATION PREDICTOR, run backwards, from noise ----> how many frames per symbol
    |
    v
 stretch the prior to that length, add a little noise ----> z_p
    |
    v
 (3) FLOW, run backwards (f inverse) ----> z
    |
    v
 (6) DECODER ----> AUDIO
```

**Not used in inference:** the posterior encoder (2), MAS (4) and the discriminators (7). They only help during training.

### 2.3 The main idea in four sentences

1. During training, the **posterior encoder** listens to the real audio and writes it as a code `z`.
2. The **decoder** learns to turn `z` back into audio.
3. The **text encoder** and **flow** learn to predict that code from text only.
4. So at inference, text alone is enough to make `z`, and then audio.

---

## 3. Where each part is in the code

| # | VITS part | Job | Code |
|---|---|---|---|
| 1 | Text encoder | Text IDs to meaning; Transformer, 6 layers | `TextEncoder`, [models.py:141](../models.py#L141); [attentions.py:13](../attentions.py#L13) |
| 2 | Posterior encoder | Real spectrogram to `z` | `PosteriorEncoder`, [models.py:218](../models.py#L218) |
| 3 | Normalizing flow | Reversible change between `z` and `z_p` | `ResidualCouplingBlock`, [models.py:185](../models.py#L185); [modules.py:268](../modules.py#L268) |
| 4 | MAS | Finds which frames belong to which symbol | [models.py:476-486](../models.py#L476-L486); [monotonic_align/core.pyx](../monotonic_align/core.pyx) |
| 5 | Stochastic duration predictor | Learns how long each symbol lasts | [models.py:23](../models.py#L23); [transforms.py](../transforms.py) |
| 6 | Decoder (HiFi-GAN) | `z` to waveform | `Generator`, [models.py:250](../models.py#L250) |
| 7 | Discriminators | Judge real against generated audio | [models.py:305-392](../models.py#L305-L392) |
| all | The whole model | Joins parts 1-6 | `SynthesizerTrn`, [models.py:396](../models.py#L396) |

---

## 4. The whole pipeline, in the order it runs

```
A. Start (Kaggle notebook)
B. Prepare the data        scripts/prepare_amharic_dataset.py
C. Text  -> numbers        text/
D. Audio -> spectrogram    data_utils.py, mel_processing.py
E. Set up training         train.py
F. One training step       train.py + models.py + losses.py
G. End of each epoch       train.py, hf_sync.py
H. Inference               infer_amharic.py
I. Testing                 scripts/
```

### A. Start: the notebook

[kaggle_amharic_vits_training.ipynb](../kaggle_amharic_vits_training.ipynb) is the control panel. It runs these in order:

1. Checks the GPU, gets the code from GitHub and finds the dataset.
2. Checks that every character in the text is known.
3. Compiles the alignment code (MAS is written in Cython to be fast).
4. Prepares the data (part B).
5. Does a quick test of the model, one training step and saving/loading.
6. Does a short 5-epoch trial, then the full training.
7. Generates speech, tests and plots the results.

### B. Prepare the data

File: [scripts/prepare_amharic_dataset.py](../scripts/prepare_amharic_dataset.py). The input is a CSV file (`speaker, wav_id, transcription`) and a folder of audio files.

| Step | What happens | Where (function) |
|---|---|---|
| B1 | Find the CSV and audio folder | `discover_csv_file` line 48, `discover_audio_dir` line 108 |
| B2 | Read the rows; find the speaker, file and text columns | `detect_columns` line 134 |
| B3 | Remove the `_fast` and `_slow` copies (if asked) | line 429 |
| B4 | Keep only a part of the data, for example 10% | `select_group_subset` line 346 |
| B5 | Clean each sentence | line 482 |
| B6 | Read each audio file; combine channels into one | `decode_audio` line 215 |
| B7 | Skip bad clips: missing, unreadable, silent, too short or long | lines 500-540 |
| B8 | Change the sample rate to 16,000 Hz and save as 16-bit WAV | lines 278 and 286 |
| B9 | Give each speaker a number | line 569 |
| B10 | Split into train 90%, validation 5%, test 5% | `split_records_by_group` line 303 |

The result is three list files. Each line is:

```
path/to/audio.wav|speaker_number|cleaned Amharic text
```

### C. Text to numbers

A model reads numbers, not letters.

| Step | What happens | Where |
|---|---|---|
| C1 | Normalize the Unicode characters and remove invisible ones | [text/cleaners.py:16](../text/cleaners.py#L16) |
| C2 | Write numbers and abbreviations as words: `250` becomes `ሁለት መቶ ሃምሳ` | [text/amharic_numbers.py:90](../text/amharic_numbers.py#L90) |
| C3 | Replace each character with its ID from a fixed list of 367 symbols | [text/__init__.py:19](../text/__init__.py#L19), [text/symbols.py](../text/symbols.py) |
| C4 | Put a blank (0) between all IDs | [commons.py:24](../commons.py#L24) |

Example: `ሰላም` has 3 characters. After C4 it is 7 numbers:

```
0, ID(ሰ), 0, ID(ላ), 0, ID(ም), 0
```

The blanks give the model room for pauses and changes between sounds.

We use **Amharic characters directly**. Each Ethiopic character is already close to a syllable, so no phoneme converter is used.

### D. Audio to spectrogram, and making batches

| Step | What happens | Where |
|---|---|---|
| D1 | Read the list file | [data_utils.py:184](../data_utils.py#L184) |
| D2 | Drop texts longer than 190 characters | [data_utils.py:204-221](../data_utils.py#L204-L221) |
| D3 | Load the audio and scale it to between -1 and 1 | [data_utils.py:26](../data_utils.py#L26) |
| D4 | Make the linear spectrogram (513 pitch bands) and save it for next time | [data_utils.py:231](../data_utils.py#L231), [mel_processing.py:37](../mel_processing.py#L37) |
| D5 | Group clips of similar length | `DistributedBucketSampler`, [data_utils.py:319](../data_utils.py#L319) |
| D6 | Pad with zeros so all clips in a batch have the same size | `TextAudioSpeakerCollate`, [data_utils.py:265](../data_utils.py#L265) |

Example: 2 seconds of audio = 32,000 samples = about 125 frames.

One batch holds: `text IDs, text lengths, spectrogram, spectrogram lengths, audio, audio lengths, speaker numbers`.

### E. Set up training

The notebook runs `python train.py -c config.json -m model_name`.

| Step | What happens | Where |
|---|---|---|
| E1 | Python starts at `main()` | [train.py:40](../train.py#L40) |
| E2 | Read the settings file | [utils.py:209](../utils.py#L209), [configs/amharic_base.json](../configs/amharic_base.json) |
| E3 | Start one process for each GPU | [train.py:51-54](../train.py#L51-L54) |
| E4 | Build the data loaders | [train.py:64](../train.py#L64) |
| E5 | Build the generator `net_g` (parts 1-6) and discriminators `net_d` (part 7) | [train.py:127-134](../train.py#L127-L134) |
| E6 | Create two AdamW optimizers, one for each | [train.py:136-143](../train.py#L136-L143) |
| E7 | If a checkpoint exists here or on Hugging Face, load it and continue | [train.py:147-171](../train.py#L147-L171) |
| E8 | Start the epoch loop | [train.py:195](../train.py#L195) |

### F. One training step (the most important part)

The loop is at [train.py:293](../train.py#L293). For every batch:

#### F1. Forward pass through the model

Called at [train.py:301](../train.py#L301); the code is `SynthesizerTrn.forward`, [models.py:465-503](../models.py#L465-L503).

| Order | Code line | What happens | Diagram part |
|---|---|---|---|
| 1 | [models.py:467](../models.py#L467) | Text encoder gives a mean `m_p` and spread `logs_p` for each symbol | (1) |
| 2 | [models.py:469](../models.py#L469) | Speaker number becomes a speaker vector `g` | |
| 3 | [models.py:473](../models.py#L473) | Posterior encoder turns the real spectrogram into `z` | (2) |
| 4 | [models.py:474](../models.py#L474) | Flow turns `z` into `z_p`, removing speaker information | (3) |
| 5 | [models.py:476-486](../models.py#L476-L486) | MAS finds the best alignment between symbols and frames | (4) |
| 6 | [models.py:488](../models.py#L488) | Count the frames of each symbol = its **duration** `w` | |
| 7 | [models.py:490](../models.py#L490) | Duration predictor learns to predict `w` | (5) |
| 8 | [models.py:498-499](../models.py#L498-L499) | Stretch the text prior from symbols to frames | |
| 9 | [models.py:501](../models.py#L501) | Cut a random piece of `z`: 32 frames, about half a second | |
| 10 | [models.py:502](../models.py#L502) | Decoder turns that piece into 8,192 audio samples | (6) |

**Why only a piece?** Making full audio needs a lot of GPU memory.

**How MAS works:** it builds a table that scores every symbol against every frame. Then it finds the best path that only moves forward: speech never goes back to an earlier letter or skips one. So the dataset needs **no manual timing labels**.

```
frames:    1  2  3  4  5  6  7
symbol ሰ   ■  ■
symbol ላ         ■  ■  ■
symbol ም                  ■  ■      -> durations: 2, 3, 2
```

(This picture leaves out the blank symbols.)

**How the decoder makes audio:** it enlarges the sequence four times, by 8, 8, 2 and 2. 8 x 8 x 2 x 2 = 256, which is exactly the number of samples in one frame.

#### F2. Prepare what to compare

[train.py:304-318](../train.py#L304-L318): make the mel spectrogram of the real piece and of the generated piece, and cut the real audio to the same time.

#### F3. Train the discriminators (the judges)

[train.py:319-331](../train.py#L319-L331). They see real and generated audio and learn to score real as 1 and generated as 0.

There are six: one looks at the whole wave, five look at repeating patterns with periods 2, 3, 5, 7 and 11.

#### F4. Train the generator

[train.py:333-354](../train.py#L333-L354). Five losses are added:

| Loss | Question it asks | Code |
|---|---|---|
| Mel (x45) | Does the generated sound match the real sound? | [train.py:337](../train.py#L337) |
| KL | Does the prior from text match the code from audio? | [losses.py:46](../losses.py#L46) |
| Duration | Are the symbol lengths predicted well? | [models.py:490-491](../models.py#L490-L491) |
| Adversarial | Can the generator fool the judges? | [losses.py:34](../losses.py#L34) |
| Feature matching (x2) | Do the judges' inner layers see real and generated as similar? | [losses.py:7](../losses.py#L7) |

```
total generator loss = adversarial + feature matching + mel + duration + KL
```

Then **backpropagation** works out how to change each weight, and the optimizer changes them. This is the learning. It repeats for every batch.

#### F5. Log

[train.py:356-399](../train.py#L356-L399): every 100 steps, write the losses to the log, TensorBoard and `train_history.jsonl`.

### G. End of each epoch

| Step | What happens | Where |
|---|---|---|
| G1 | Lower the learning rate slightly | [train.py:209-210](../train.py#L209-L210) |
| G2 | **Validation:** measure the losses on clips not used for training | [train.py:420](../train.py#L420) |
| G3 | Generate one example sentence from text only | [train.py:467-483](../train.py#L467-L483) |
| G4 | If validation mel loss is the lowest so far, save `G_best.pth` | [train.py:215-231](../train.py#L215-L231) |
| G5 | Save the newest checkpoint and delete the older one | [train.py:233-244](../train.py#L233-L244) |
| G6 | Upload to Hugging Face and check the upload | [train.py:245-257](../train.py#L245-L257), [hf_sync.py:58](../hf_sync.py#L58) |

If Kaggle disconnects, the next run downloads the last checkpoint and continues from the next epoch.

### H. Inference: making speech

File: [infer_amharic.py](../infer_amharic.py)

```bash
python infer_amharic.py -m path/to/G_best.pth --text "ሰላም እንደምን አለህ።"
```

| Step | What happens | Where |
|---|---|---|
| H1 | Load the settings and the trained weights | [infer_amharic.py:41](../infer_amharic.py#L41) |
| H2 | Text to numbers, the same way as in training | [infer_amharic.py:33](../infer_amharic.py#L33) |
| H3 | Call `infer()` | [models.py:505](../models.py#L505) |
| H4 | Text encoder makes the prior | [models.py:506](../models.py#L506) |
| H5 | Duration predictor, run backwards, gives the length of each symbol | [models.py:512-517](../models.py#L512-L517) |
| H6 | Build the alignment from these lengths (no MAS) | [models.py:519-521](../models.py#L519-L521) |
| H7 | Stretch the prior and add a little noise to get `z_p` | [models.py:523-526](../models.py#L523-L526) |
| H8 | Flow runs **backwards**: `z_p` to `z` | [models.py:527](../models.py#L527) |
| H9 | Decoder makes the waveform | [models.py:528](../models.py#L528) |
| H10 | Save the WAV file | [infer_amharic.py:94](../infer_amharic.py#L94) |

Three controls:

| Setting | Default | Effect |
|---|---|---|
| `noise_scale` | 0.667 | Variety in the voice |
| `noise_scale_w` | 0.8 | Variety in rhythm |
| `length_scale` | 1.0 | Speed: bigger is slower |

### I. Testing

- [scripts/evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py): losses on the test clips.
- [scripts/analyze_training_progress.py](../scripts/analyze_training_progress.py): table and graphs for each epoch.
- [tests/test_amharic_vits.py](../tests/test_amharic_vits.py): automatic checks of the code.

---

## 5. Detailed Comparison: Original English VITS vs. This Amharic VITS Project

| Dimension | Original VITS (English) | This Amharic VITS Project |
|---|---|---|
| **Language & Script** | English (Latin alphabet) | Amharic (Ethiopic / *Fidel* script) |
| **Text Frontend** | `english_cleaners2`: ASCII conversion, lowercase, English abbreviations, `phonemizer` (`espeak` IPA) | `amharic_cleaners` + `amharic_numbers.py`: Unicode NFC normalization, BOM/zero-width removal, Amharic number & abbreviation expansion (e.g., `250` → `ሁለት መቶ ሃምሳ`), Ethiopic preservation |
| **Symbol Inventory** | 178 symbols (English letters + IPA + punctuation) | **367 deterministic symbols** (Ethiopic syllabary + Amharic punctuation + digits/IPA) |
| **Phonemizer Dependency** | Requires `phonemizer` + system `espeak-ng` | **None required** for Amharic (Ethiopic characters are already near-syllabic) |
| **Dataset** | LJSpeech (1 speaker, ~24h studio) or VCTK (109 speakers, ~44h studio) | `CAC_DA_TTS_am_augmented.csv` (multi-speaker ASR-oriented corpus, 120–171 speakers depending on Ogg/WAV decoding, mixed sample rates & channels) |
| **Sample Rate & STFT** | 22,050 Hz (`filter_length=1024`, `hop=256`, `n_mel=80`) | **16,000 Hz** (`filter_length=1024`, `hop=256`, `win=1024`, `n_mel=80`, `spec_channels=513`) |
| **Batch Size & Precision** | Batch 64, `fp16_run=true` (4× V100 GPUs) | Batch 16 (Kaggle T4) / 8 (Colab) / 2 (10% pilot), `fp16_run=false` by default for numerical stability |
| **Training Length** | ~800,000 steps | 8,550 steps in the 10% / 10-epoch pilot; configurable for 200+ epochs |

---

## 6. Improvements Added Over the First VITS Repository

1. **Native Amharic Text Pipeline**:
   - Deterministic 367-symbol Ethiopic inventory ([text/symbols.py](../text/symbols.py)), `amharic_cleaners` ([text/cleaners.py](../text/cleaners.py)), Amharic numeral/abbreviation expansion ([text/amharic_numbers.py](../text/amharic_numbers.py)), and transcript coverage validation ([scripts/validate_amharic_text.py](../scripts/validate_amharic_text.py)).
2. **Robust Dataset Preparation & Leakage-Free Splitting**:
   - [scripts/prepare_amharic_dataset.py](../scripts/prepare_amharic_dataset.py) performs recursive CSV/audio discovery, multi-format decoding (`scipy`, `soundfile`, `torchaudio`, `ffmpeg`), mono conversion, 16 kHz resampling, optional exclusion of `_fast`/`_slow` augmented copies, `--sample-fraction` for 10% pilot runs, and deterministic **90% Train / 5% Validation / 5% Test** splitting grouped by base utterance (`split_manifest.json` + `amharic_excluded_records.jsonl`).
3. **PyTorch 2.x, NumPy 2.x & Cython 3.x Compatibility**:
   - Complex STFT fix (`torch.stft(..., return_complex=True)` + `torch.view_as_real` in [mel_processing.py](../mel_processing.py)) and keyword-only `librosa.filters.mel` arguments.
   - Migrated `weight_norm` to `torch.nn.utils.parametrizations.weight_norm` ([models.py](../models.py), [modules.py](../modules.py)) with automatic legacy `weight_g`/`weight_v` checkpoint remapping ([utils.py](../utils.py)).
   - Updated AMP to `torch.amp.autocast("cuda")` / `GradScaler("cuda")`.
   - Added `noexcept` to Cython MAS ([monotonic_align/core.pyx](../monotonic_align/core.pyx)) + `maximum_path_numpy` reference ([monotonic_align/__init__.py](../monotonic_align/__init__.py)).
   - Fixed invalid `MASTER_PORT=80000` → `29500`, single-GPU `mp.spawn` bypass, and `NCCL_P2P_DISABLE=1` for Kaggle T4×2 ([train.py](../train.py)).
   - Writable SHA-1 `spec_cache_dir` ([data_utils.py](../data_utils.py)) so read-only `/kaggle/input` mounts never fail or collide.
4. **Full Validation, Best-Checkpoint Selection & Cloud Persistence**:
   - Full-loader `evaluate()` computing `val/loss_mel`, `val/loss_kl`, `val/loss_dur`, `val/loss_total` and saving fixed-sentence `val_samples/epoch_XXXX.wav`.
   - Atomic `.tmp` checkpoint saves, rolling pruning (`keep_last_checkpoints`), `G_best.pth` / `D_best.pth` preservation (`best_metric.json`), `NaN`/`Inf` & CUDA OOM guards, and automatic Hugging Face Hub sync/resume ([hf_sync.py](../hf_sync.py) → `yab12/vits_tts`).
   - Synchronized [kaggle_amharic_vits_training.ipynb](../kaggle_amharic_vits_training.ipynb) and [colab_amharic_vits_training.ipynb](../colab_amharic_vits_training.ipynb) notebooks.
5. **Automated Testing & Diagnostics**:
   - Config invariant validator ([scripts/validate_config.py](../scripts/validate_config.py)), epoch-to-epoch curve analyzer ([scripts/analyze_training_progress.py](../scripts/analyze_training_progress.py)), independent test evaluator ([scripts/evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py)), and 20 unit tests ([tests/test_amharic_vits.py](../tests/test_amharic_vits.py)).

---

## 7. Results, Limits, and How to Evaluate (With Stages)

### First Pilot Run (10% of data, batch 2, 10 epochs)

| Measure | Result | Meaning |
|---|---|---|
| Validation mel loss | `34.56` → `24.97` (`-27.7%`, best at **epoch 9**) | Model is actively learning; `G_best.pth` updated up to epoch 9 and was preserved when epoch 10 did not improve |
| Test mel loss | `25.54` | Matches validation (`24.97`), confirming **no overfitting** and real generalization |
| Steps completed | `8,550` (~1% of the paper's `800,000` steps) | Pipeline, gradients, and alignment work, but training is still in an early stage |

### Will Adding More Resources Give Good Results?

| Resource Added | Expected Impact | Limitation / What Else Is Needed |
|---|---|---|
| **Full dataset (`DATASET_FRACTION=1.0`, original recordings only)** | ~10× more audio per speaker; better pronunciation coverage and fewer rare-character gaps | Still fragmented across 120–171 speakers if using the same ASR corpus |
| **Larger GPU / longer training (100–200+ epochs, batch 16–32)** | Much lower `val/loss_mel`, clearer formants, stronger loudness, and better alignment | Cannot fix background noise or recording-quality mismatch present in ASR data |
| **Clean TTS-grade data (1–5 consistent speakers, 5–20+ hours)** | **Biggest quality jump**: natural, clear, production-grade Amharic speech | Requires curating or recording clean studio/quiet speech |

**Bottom line:** The architecture, Amharic text frontend, and training pipeline are verified and ready. Adding GPU compute and full-dataset epochs will noticeably improve clarity and loss, while **clean single- or few-speaker TTS data** is what unlocks natural, studio-quality Amharic voice output.

### Four-Stage Evaluation Procedure

| Stage | Tool / Script | What to Check | Healthy Target / Action |
|---|---|---|---|
| **Stage 1: Training & Validation Curves** | [scripts/analyze_training_progress.py](../scripts/analyze_training_progress.py) | `val/loss_mel`, `val/loss_kl`, `val/loss_dur`, `loss_disc` vs. `loss_gen`, `val_mel - train_mel` | `val/loss_mel` trending down (`< 15–20` for clearer speech); `val/loss_kl` in `0.5–3.0` (not `< 0.05` collapse or `> 10` explosion); stop or restore `G_best.pth` if `val_mel` rises while `train_mel` drops. |
| **Stage 2: Epoch-to-Epoch Listening** | `logs/<model>/val_samples/epoch_*.wav` vs. `gt_reference.wav` | Fixed validation sentence across epochs | Listen for noise → vowel formants → prosody/rhythm → clear Amharic words. |
| **Stage 3: Independent Test Set** | [scripts/evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py) on `amharic_test.txt` | `test/loss_mel`, `test/loss_kl`, `test/loss_dur`, waveform duration, RMS, peak/clipping | Run **only** after training finishes (never tune on test data). Verify finite waveforms and no clipping (`peak <= 0.99`). |
| **Stage 4: Intelligibility & Naturalness** | External Amharic ASR (CER/WER) + Human Listeners (MOS) | **CER/WER** (pronunciation accuracy) and **MOS** (1–5 naturalness) | Transcribe test WAVs with an Amharic ASR model to measure CER/WER; collect blind native-speaker MOS ratings for naturalness (never fabricate MOS scores). |

---

## 8. Questions you may be asked

**Why VITS?** One model goes from text to sound, so there is no separate vocoder, and it can produce natural speech.

**Why is it called "variational"?** It is a variational autoencoder: the posterior encoder turns audio into a code with some randomness, and the decoder rebuilds the audio from it.

**Why "adversarial"?** The discriminators compete with the generator, which makes the sound more realistic.

**What is the flow for?** The text prior is simple and the audio code is complex. The flow connects them and can run in both directions.

**Why a *stochastic* duration predictor?** People don't say a sentence with the same rhythm each time. It can produce different natural rhythms.

**How does the model know when each letter is spoken?** MAS finds it during training. No timing labels are needed.

**Why is there noise at inference?** So the speech is not identical and flat every time.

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

## 5. Our project compared with the paper

| Topic | VITS paper | This project |
|---|---|---|
| Structure | Parts 1-7 | The same |
| Language | English | Amharic |
| Text input | Phonemes | Amharic characters |
| Sample rate | 22,050 Hz | 16,000 Hz |
| Batch size | 64 | 2 |
| Training length | About 800,000 steps | 8,550 steps in the first run |
| Speakers | 1 or 109 | 171 in the first run |
| Added by us | | Number reading, data preparation, save and resume with Hugging Face |

The model code comes from the original VITS project. The Amharic work is the text processing, data preparation, training setup and tools.

---

## 6. Results and limits

**First run** (10% of the data, batch 2, 10 epochs):

| Measure | Result |
|---|---|
| Validation mel loss | 34.56 to 24.97 (best at epoch 9) |
| Test mel loss | 25.54 |

**It works, but the voice is not good yet:**

- The data was prepared for speech-to-text, not text-to-speech.
- There are many speakers, with little audio for each.
- Training was very short compared with the paper.
- The generated audio is very quiet.

**Next:** use original recordings only, get more audio from one speaker, and train much longer.

---

## 7. Questions you may be asked

**Why VITS?** One model goes from text to sound, so there is no separate vocoder, and it can produce natural speech.

**Why is it called "variational"?** It is a variational autoencoder: the posterior encoder turns audio into a code with some randomness, and the decoder rebuilds the audio from it.

**Why "adversarial"?** The discriminators compete with the generator, which makes the sound more realistic.

**What is the flow for?** The text prior is simple and the audio code is complex. The flow connects them and can run in both directions.

**Why a *stochastic* duration predictor?** People don't say a sentence with the same rhythm each time. It can produce different natural rhythms.

**How does the model know when each letter is spoken?** MAS finds it during training. No timing labels are needed.

**Why is there noise at inference?** So the speech is not identical and flat every time.

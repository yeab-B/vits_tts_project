# Amharic Text-to-Speech with VITS

---

## 1. What does it do?

```
Amharic text  "ሰላም"   --->   [ VITS model ]   --->   sound of a person saying "ሰላም"
```

This is called **Text-to-Speech (TTS)**.

Older systems need two models (text to sound picture, then sound picture to audio). **VITS does everything in one model.**

### A few words to know

| Word | Simple meaning |
|---|---|
| Waveform | The sound itself |
| Spectrogram | A picture of the sound: which pitches, at which moment |
| Frame | A very small slice of time (16 ms) |
| `z` | A secret code for the sound, made by the model |
| Duration | How many frames each letter lasts |
| Loss | How wrong the model is. Lower is better |

---

## 2. The VITS picture

![VITS architecture: training and inference](images/vits_figure1.png)

*Source: Figure 1 of the VITS paper (Kim, Kong and Son, 2021).*

**How to read it**

- **Left and middle (a): Training.** The model learns. It has the **text** and the **real audio**.
- **Right (b): Inference.** The model speaks. It has **only text**.
- **Red, blue, green boxes:** three letters (the paper uses phonemes; we use Amharic characters).

### The main idea

Think of a student learning to speak:

1. The student **listens** to real speech and takes short notes (`z`).
2. The student practises **turning the notes back into sound**.
3. The student learns to **guess the notes from the text**.
4. Later, **text alone is enough** to speak.

| Student | Part of VITS |
|---|---|
| Listening and taking notes | Posterior encoder |
| Turning notes into sound | Decoder |
| Guessing notes from text | Text encoder + Flow |
| Learning the rhythm | Duration predictor |

---

## VITS training: simple summary

```
              Step 1: TRAINING DATA
          written text + original recording
              |                     |
              v                     v
   Step 2: TEXT ENCODER     Step 3: POSTERIOR ENCODER
     reads the text           listens to the audio
              |                     |
              v                     v
        prior (guess)         z (notes) --------------+
              |                     |                 |
              |                     v                 |
              |          Step 4: NORMALIZING FLOW     |
              |               z  ->  f(z)             |
              |                     |                 |
              +----------+----------+                 |
                         v                            |
          Step 5: MONOTONIC ALIGNMENT SEARCH          |
             which letter is in which frame           |
                         |                            |
                         v                            v
          Step 6: DURATION PREDICTOR      Step 7: DECODER
             learns how long each           turns a small piece
             letter lasts                   of z into sound
                         |                            |
                         |                            v
                         |                Step 8: DISCRIMINATOR
                         |                  real or generated?
                         |                            |
                         +-------------+--------------+
                                       v
                  Step 9: CALCULATE LOSSES AND UPDATE THE MODEL
```

| Step | Part | In simple words |
|---|---|---|
| 1 | Training data | The text and a recording of it |
| 2 | Text encoder | Reads the text and makes a guess |
| 3 | Posterior encoder | Listens to the audio and writes notes `z` |
| 4 | Normalizing flow | Makes the notes easy: `f(z)` |
| 5 | MAS | Matches letters with sound frames |
| 6 | Duration predictor | Learns how long each letter lasts |
| 7 | Decoder | Turns a piece of `z` into sound |
| 8 | Discriminator | Checks if the sound is real or generated |
| 9 | Losses and update | Counts mistakes and fixes the model |

**Remember:**
- The **flow comes before MAS**, because MAS compares the guess with `f(z)`.
- The **decoder takes `z`**, not `f(z)`.

**In one sentence:** the model reads the text, listens to the audio, matches them, rebuilds the sound and fixes its mistakes.

---

## 3. Before training: preparing the data

The picture starts with text and a spectrogram. These steps create them.

| Step | What happens | Where |
|---|---|---|
| 1 | Read the CSV file: speaker, audio name, text | [prepare_amharic_dataset.py:610](../scripts/prepare_amharic_dataset.py#L610) |
| 2 | Clean the text and write numbers as words (`250` becomes `ሁለት መቶ ሃምሳ`) | [text/cleaners.py:24](../text/cleaners.py#L24) |
| 3 | Change audio to one channel, 16,000 Hz; skip bad clips | [prepare_amharic_dataset.py:336](../scripts/prepare_amharic_dataset.py#L336) |
| 4 | Split: 90% train, 5% validation, 5% test | [prepare_amharic_dataset.py:485](../scripts/prepare_amharic_dataset.py#L485) |
| 5 | Turn each character into a number | [text/__init__.py:28](../text/__init__.py#L28) |
| 6 | Turn audio into a spectrogram | [data_utils.py:386](../data_utils.py#L386) |
| 7 | Group clips of similar length into batches | [data_utils.py:535](../data_utils.py#L535) |

Training starts at [train.py:69](../train.py#L69). The model itself is in [models.py](../models.py).

---

## 4. Training, step by step (picture part a)

Training has **two roads that must meet**:

| Road | Starts from | Path | Steps |
|---|---|---|---|
| **Sound road** | the recording | listener, notes `z`, speaker, sound | T4, T5 |
| **Text road** | the text | reader, guessed notes | T1, T2, T3 |
| **Meeting** | both | flow, timing, compare | T6, T7, T8, T9 |

**Important:** during training the decoder gets its notes from the **recording**, not from the text. The text road learns by being **compared** with the sound road.

The numbers in the examples are made up, to make them easy. The main function is `SynthesizerTrn.forward`, [models.py:702](../models.py#L702).

---

### T1. The text goes in

<img src="images/T1.png" width="650" alt="VITS picture with step T1 highlighted">

🎓 **Analogy:** Like giving every student in a class a **roll number**: each letter gets its own number.

**In one line:** The computer turns each letter into a number.

**What goes in:** The Amharic sentence, for example `ሰላም`. (The picture says *phonemes*; we use Amharic characters.)

**What happens:**

1. The text is cleaned. Numbers are written as words.
2. Each character gets an ID from a fixed list of 367 symbols.
3. A blank (0) is put between the IDs, to give room for pauses and changes between sounds.

**Example:**

```
ሰላም  ->  ሰ, ላ, ም  ->  0, 21, 0, 15, 0, 34, 0
```

**What comes out:** A list of numbers.

**Why we need it:** A neural network can only calculate with numbers.

**In the code** ([data_utils.py:409-425](../data_utils.py#L409-L425)):

```python
text_norm = text_to_sequence(text, self.text_cleaners)
text_norm = commons.intersperse(text_norm, 0)
```

> **Say it like this:** "First the Amharic text is turned into numbers, with a blank between them."

---

### T2. Text Encoder: the reader

<img src="images/T2.png" width="650" alt="VITS picture with step T2 highlighted">

🎓 **Analogy:** Like **reading the whole sentence before reading it aloud**, so you know what comes before and after each letter.

**In one line:** It reads the whole sentence and describes each letter together with its neighbours.

**What goes in:** The numbers from T1.

**What happens:**

1. Each ID becomes a list of 192 numbers.
2. A **Transformer** with 6 layers lets every letter look at all the other letters. This is called **attention**.
3. After this, the description of `ላ` also knows that `ሰ` is before it and `ም` is after it.

**Example:**

```
ሰ  ->  [192 numbers: 'I am ሰ, at the start, before ላ']
ላ  ->  [192 numbers: 'I am ላ, in the middle']
ም  ->  [192 numbers: 'I am ም, at the end']
```

**What comes out:** `h_text`: one list of numbers for each symbol.

**Why we need it:** The same letter can sound different in different places.

**In the code** ([models.py:267-276](../models.py#L267-L276), Transformer in [attentions.py:23](../attentions.py#L23)):

```python
x = self.emb(x) * math.sqrt(self.hidden_channels)
x = self.encoder(x * x_mask, x_mask)      # h_text
```

> **Say it like this:** "The text encoder is a Transformer that understands each letter in its context."

---

### T3. Projection: the guess

<img src="images/T3.png" width="650" alt="VITS picture with step T3 highlighted">

🎓 **Analogy:** Like a student **guessing** before hearing the teacher: "I think this letter sounds like this."

**In one line:** The reader guesses what the sound notes of each letter should be.

**What goes in:** `h_text` from T2.

**What happens:**

A small layer turns each description into two things:

- **μ (mean):** the most likely value
- **σ (spread):** how much it may change

Together they are called the **prior**.

**Example:**

```
Think of one number only:
for ላ:  μ = 5,  σ = 1   ->  'the note is probably near 5, maybe 4 to 6'
```

**What comes out:** One `μ` and one `σ` for each symbol. (In the code, `m` is μ and `logs` is log σ.)

**Why we need it:** People say the same letter in slightly different ways, so the guess is a range, not one exact value.

**In the code** ([models.py:278-281](../models.py#L278-L281)):

```python
stats = self.proj(x) * x_mask
m, logs = torch.split(stats, self.out_channels, dim=1)
```

> **Say it like this:** "From the text, the model predicts a mean and a spread for each letter."

---

### T4. Posterior Encoder: the listener

<img src="images/T4.png" width="650" alt="VITS picture with step T4 highlighted">

🎓 **Analogy:** Like **listening to the teacher and writing notes** about how it sounded.

**In one line:** It listens to the real recording and writes secret notes `z`.

**What goes in:** A **linear spectrogram** (a picture of the recording) and the speaker number.

**What happens:**

1. The recording is turned into a spectrogram: 513 pitch bands for each small time step (frame = 16 ms).
2. 16 layers of convolutions read it.
3. They write 192 numbers for each frame.
4. A little randomness is added.

Nobody tells the model what the notes mean. It **invents** them. This box is used **only in training**.

**Example:**

```
recording of 'selam', 5 frames (made small for the example)

frame:   1     2     3     4     5
z     [...] [...] [...] [...] [...]
```

**What comes out:** `z`: the notes, one column for each frame.

**Why we need it:** The text road needs something correct to aim for.

**In the code** ([models.py:334-375](../models.py#L334-L375), called at [models.py:716](../models.py#L716)):

```python
x = self.enc(x, x_mask, g=g)
z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
```

> **Say it like this:** "The posterior encoder turns real audio into a hidden code called z."

---

### T5. Slice and Decoder: the speaker

<img src="images/T5.png" width="650" alt="VITS picture with step T5 highlighted">

🎓 **Analogy:** Like **practising one short line** of a song from your notes, not the whole song.

**In one line:** It takes a short piece of the notes and turns it back into sound.

**What goes in:** A random piece of `z`: 32 frames, about half a second.

**What happens:**

1. A random piece is cut (the **Slice** box).
2. The **decoder** (HiFi-GAN) enlarges it in 4 steps: x8, x8, x2, x2 = **256 samples per frame**.
3. The new sound is compared with the same piece of the real recording.

A whole sentence would need too much GPU memory. After many steps, all parts get practised.

**Example:**

```
32 frames of z  x  256  =  8,192 sound samples
```

**What comes out:** A short waveform.

**Why we need it:** It teaches the listener to write useful notes, and the speaker to read them.

**In the code** ([models.py:765-767](../models.py#L765-L767), decoder at [models.py:379](../models.py#L379)):

```python
z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
o = self.dec(z_slice, g=g)
```

> **Say it like this:** "The decoder rebuilds a short piece of audio from z."

---

### GAN: the judge (happens here, right after T5)

<img src="images/T5_GAN.png" width="650" alt="VITS training picture with the GAN judge added above the decoder output">

*The red **GAN JUDGE** box is added by us. It is not in the paper's Figure 1.*

**GAN** means **Generative Adversarial Network**: two parts that compete.

🎓 **Analogy:** a **singer** copies a real singer, and a **judge** tries to say which one is real. Both keep getting better.

```
real recording ─────────────┐
                            ├──>  JUDGE  ──>  "real" or "fake"?
text/notes ──> VITS ──> new sound ┘
```

| GAN part | In VITS | In the code |
|---|---|---|
| **Generator** (the singer) | The VITS model; the decoder makes the sound | `net_g`, [train.py:225](../train.py#L225) |
| **Discriminator** (the judge) | 6 small judges | `net_d`, [models.py:576](../models.py#L576) |

**Where it happens:** only in **training**, after the decoder makes sound (step T5).

```
Decoder (T5) --> new sound --> JUDGE <-- real sound
                                 |
                           "real or fake?"
```

1. **The judge learns** to tell real from fake: [train.py:574-596](../train.py#L574-L596), [losses.py:30](../losses.py#L30)
2. **The singer learns** to fool the judge: [train.py:601-615](../train.py#L601-L615), [losses.py:59](../losses.py#L59) and [losses.py:11](../losses.py#L11)

**In the picture:** the GAN is **not drawn** in Figure 1. **In speaking:** the judge is **not used**.

---

### T6. Flow: the translator

<img src="images/T6.png" width="650" alt="VITS picture with step T6 highlighted">

🎓 **Analogy:** Like a **translator**: the teacher's detailed notes are rewritten in the student's simple language.

**In one line:** the flow turns **hard notes** (`z`) into **easy notes** (`f(z)`). Its name is **normalizing flow**.

```
z (hard notes)  --->  [ flow ]  --->  f(z) (easy notes)
```

#### What is added?

A number called the **shift**. The model **calculates** it. It is **not noise**.

```
10 + 5 = 15
```

The notes are split into two halves. A small network reads **half A** and calculates the shift for **half B**. The next layer swaps the halves. There are 4 such layers.

#### What does "easy notes" mean?

**Easy = close together and predictable.**

Three people say the same letter **ላ**. The numbers are made up:

```
Hard notes (z):          Easy notes (f(z)):

person 1:   3            person 1:   10
person 2:  18     flow   person 2:   11
person 3:  25    ---->   person 3:    9
(very different)         (all near 10)
```

- **Hard:** the numbers are all over the place, because each voice is different. From the letter **ላ** alone, you can't guess them.
- **Easy:** they're all **near 10**. Now the text side can say "for ላ, I guess **10**."

#### How does it learn the shift?

It uses the **mistake**:

```
text guess:      10
flow's result:   14      ->  too far!  mistake = 4
```

So the model changes itself a little, so that next time the result is closer:

```
14  ->  13  ->  11  ->  10.2   (very close)
```

The **text guess** also learns, so the two move toward each other. In your project this mistake is the **KL loss**.

#### Person 1 needed +7 and person 3 needed −16. How?

The shift is **not one fixed number**. The small network **calculates it each time**, from the notes (half A) and from **who is speaking**.

**In one line:** easy notes are notes that the text can guess, and the model learns the shift by reducing the difference between the guess and the result.

**Code** ([models.py:718](../models.py#L718), layers at [modules.py:393](../modules.py#L393)):

```python
z_p = self.flow(z, y_mask, g=g)     # z_p is f(z)
```

> **Say it like this:** "In training, the flow changes the audio code into a simpler form that the text can predict."

---

### T7. Monotonic Alignment Search: who speaks when?

<img src="images/T7.png" width="650" alt="VITS picture with step T7 highlighted">

🎓 **Analogy:** Like **karaoke**: finding which word is being sung at each moment.

**In one line:** It finds which frames belong to which letter.

**What goes in:** `f(z)` (5 frames) and the guesses `μ, σ` (3 letters).

**What happens:**

1. Every frame is scored against every letter: how well does it fit that letter's guess?
2. It picks the best path that **only moves forward**: no going back, no skipping.
3. It counts the frames of each letter. These are the **durations** `d`.

No person ever marked the timing. MAS has no learned weights: it is a search.

**Example:**

```
              frame 1  2  3  4  5
  letter ሰ          ●  ●  ○  ○  ○     d = 2
  letter ላ          ○  ○  ●  ●  ○     d = 2
  letter ም          ○  ○  ○  ○  ●     d = 1
```

**What comes out:** The alignment `A` and the durations `d = 2, 2, 1`.

**Why we need it:** To compare the text guess with the sound, we must know which belongs to which.

**In the code** ([models.py:721-742](../models.py#L721-L742), [monotonic_align/core.pyx](../monotonic_align/core.pyx)):

```python
attn = monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1))   # A
w = attn.sum(2)                                                       # d
```

> **Say it like this:** "Monotonic alignment search finds how many frames each letter lasts, without labels."

---

### T8. Stochastic Duration Predictor: learning the rhythm

<img src="images/T8.png" width="650" alt="VITS picture with step T8 highlighted">

🎓 **Analogy:** Like **learning the rhythm** of a song: how long to hold each letter.

**In one line:** It learns to guess the durations from the text only.

**What goes in:** `h_text` from T2 and the durations `d` from T7.

**What happens:**

- When speaking there is no recording, so MAS cannot be used.
- This part practises now, with the correct durations from MAS.
- **Stochastic** means it uses noise, so the rhythm can differ each time.
- **Stop gradient** (`//` in the picture): its learning does **not** change the text encoder.

**Example:**

```
input:  ሰ ላ ም
target: 2 2 1    (found by MAS)
```

**What comes out:** A duration loss: how wrong it was.

**Why we need it:** At speaking time the model must decide by itself how long each letter lasts.

**In the code** ([models.py:93](../models.py#L93), [models.py:746](../models.py#L746), class at [models.py:40](../models.py#L40)):

```python
x = torch.detach(x)                      # stop gradient
l_length = self.dp(x, x_mask, w, g=g)    # duration loss
```

> **Say it like this:** "The duration predictor learns the rhythm, so it can be used when there is no audio."

---

### T9. Compare, then fix (the learning)

🎓 **Analogy:** Like the **teacher marking your exam**: see the mistakes, then study to fix them.

First the guess is **stretched** to the frames, using the alignment: `ሰ ሰ ላ ላ ም`.

```python
m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
```
[models.py:760-762](../models.py#L760-L762)

Then five mistakes are measured:

| Loss | Question | What it fixes | Code |
|---|---|---|---|
| Mel (x45) | Does the new sound match the real one? | Listener and speaker | [train.py:607](../train.py#L607) |
| KL | Does the guess match `f(z)`? | **Text road** and flow | [losses.py:80](../losses.py#L80) |
| Duration | Is the rhythm right? | Duration predictor | [train.py:605](../train.py#L605) |
| Adversarial | Can it fool the judges? | Makes sound real | [losses.py:59](../losses.py#L59) |
| Feature matching (x2) | Do the judges hear both as similar? | Fine detail | [losses.py:11](../losses.py#L11) |

**The judges (discriminators)** are not drawn in the picture. There are six: one looks at the whole wave, five look for repeating patterns. They learn to tell real from made sound. [models.py:476-613](../models.py#L476-L613)

**One learning step, in order:**

1. Run steps T1 to T8.
2. Train the judges: [train.py:574-596](../train.py#L574-L596)
3. Add the five mistakes.
4. **Backpropagation:** work out which way to change each number inside the model.
5. Change them a little: [train.py:599-639](../train.py#L599-L639)

Then take the next batch. Your first run did this 8,550 times.

#### All the mistakes (losses), one by one

There are **6**: five for the VITS model and one for the judge. A smaller number is better.

**1. Mel loss: "Does it sound right?"**
The new sound and the real sound are turned into pictures (mel spectrograms) and compared.
🎓 Like comparing your singing with the song. It counts **45 times**, so it matters most.
Code: [train.py:607](../train.py#L607)

**2. KL loss: "Was the text guess right?"**
Compares the guess from the text with `f(z)` from the sound.
🎓 You guessed 10, the answer was 14.
Code: [losses.py:80](../losses.py#L80)

**3. Duration loss: "Is the rhythm right?"**
How well the model learned how long each letter lasts.
🎓 Holding a note too long or too short.
Code: [models.py:746](../models.py#L746), [train.py:605](../train.py#L605)

**4. Adversarial loss: "Did you fool the judge?"**
High if the judge can tell the sound is fake.
🎓 The judge says "that is not a real person".
Code: [losses.py:59](../losses.py#L59)

**5. Feature matching loss: "Does the judge notice the same things?"**
Compares what the judge sees **inside** for the real and the new sound. It counts **2 times**.
🎓 Not only "pass or fail", but also the judge's notes about why.
Code: [losses.py:11](../losses.py#L11)

**6. Discriminator loss: "Was the judge right?"**
The judge's own mistake: calling real sound fake, or fake sound real. It teaches **only the judge**.
🎓 The judge practises too.
Code: [losses.py:30](../losses.py#L30)

```
VITS model's mistake = mel + KL + duration + adversarial + feature matching
Judge's mistake      = discriminator loss
```

### After each epoch

| What | Where |
|---|---|
| Check on validation clips | [train.py:746](../train.py#L746) |
| Keep the best model as `G_best.pth` | [train.py:388-415](../train.py#L388-L415) |
| Save and upload to Hugging Face | [train.py:418-463](../train.py#L418-L463) |

---

## 5. Inference, step by step (picture part b)

Now there is **only text**. No recording, no listener, no MAS, no judges. The function is `infer`, [models.py:772](../models.py#L772).

```bash
python infer_amharic.py -m path/to/G_best.pth --text "ሰላም እንደምን አለህ።"
```

---

### I1. Text Encoder and Projection

<img src="images/I1.png" width="340" alt="VITS picture with step I1 highlighted">

🎓 **Analogy:** Like **reading a new sentence** and guessing how each letter should sound. Now there's no teacher.

**Simply:** read the text, then guess how each letter should sound.

```
ሰላም  ->  numbers  ->  Text Encoder  ->  Projection  ->  guess (μ, σ)
                       (understand)      (make a guess)
```

#### What is Projection?

**Projection is a small layer that turns "what the letter is" into "how it should sound".**

**What happens inside it, for each letter:**

1. **Take** the 192 numbers from the Text Encoder.
2. **Calculate** 384 new numbers from them (multiply by learned weights and add).
3. **Cut** them into two halves:
   - first 192 = **μ**: the most likely sound
   - last 192 = **σ**: how much it can change

```
letter ላ:  [192 numbers]  ->  Projection  ->  [384 numbers]
                                                 |
                                     +-----------+-----------+
                                     |                       |
                                  μ (192)                 σ (192)
```

**The code** ([models.py:264](../models.py#L264) and [models.py:278-281](../models.py#L278-L281)):

```python
self.proj= nn.Conv1d(hidden_channels, out_channels * 2, 1)    # 192 in, 384 out

stats = self.proj(x) * x_mask                                 # calculate 384 numbers
m, logs = torch.split(stats, self.out_channels, dim=1)        # cut into m (μ) and logs (log σ)
```

The `1` at the end means it works on **one letter at a time**. The Text Encoder has already looked at the neighbours.

> **Say it like this:** "The projection turns each letter's description into a mean and a spread, which is the guess about its sound."

---

### I2. Duration Predictor, backwards

<img src="images/I2.png" width="340" alt="VITS picture with step I2 highlighted">

🎓 **Analogy:** Like a singer **deciding how long to hold each letter**. It's a little different each time.

**In one line:** From noise and text, it decides how long each letter lasts.

**What goes in:** `h_text`, the speaker number and random noise.

**What happens:**

What it learned in T8 is run in reverse: noise goes in, a length for each letter comes out. Different noise gives a slightly different rhythm (`noise_scale_w`).

**Example:**

```
ሰ = 1.8    ላ = 1.2    ም = 0.9
```

**What comes out:** A length for each letter (stored as a logarithm).

**Why we need it:** There is no recording to show the timing.

**In the code** ([models.py:785-787](../models.py#L785-L787)):

```python
logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
```

> **Say it like this:** "The duration predictor now predicts the length of each letter from noise."

---

### I3. Ceil: round up

<img src="images/I3.png" width="340" alt="VITS picture with step I3 highlighted">

🎓 **Analogy:** Like counting **musical beats**: you use whole beats, not 1.8 beats.

**Simply:** make each letter's length a **whole number**.

```
letter      ሰ      ላ      ም
before     1.8    1.2    0.9
              \      |      /
                 round UP
after       2      2      1      (total: 5 frames)
```

**Why?** Sound is made frame by frame, and there is no "half a frame".

**Why always up, even `1.2` to `2`?** So that every letter gets time. Rounding `0.4` down would give 0, and the letter would disappear.

**The code** ([models.py:793-795](../models.py#L793-L795)):

```python
w = torch.exp(logw) * x_mask * length_scale    # the real length, times the speed setting
w_ceil = torch.ceil(w)                         # round up
```

`length_scale` changes the speed: bigger than 1 is slower, smaller than 1 is faster.

> **Say it like this:** "Each letter's length is rounded up to a whole number of frames."

---

### I4. Stretch the guess

<img src="images/I4.png" width="340" alt="VITS picture with step I4 highlighted">

🎓 **Analogy:** Like singing **"laaa"**: you hold the letter for all its beats.

**What is it?** **Repeat** each letter's guess as many times as its length.

```
guess:     ሰ        ላ        ም          (one per letter)
length:    2        2        1
stretched: ሰ  ሰ     ላ  ላ     ም          (one per frame)
```

**Why?** The text has **3 letters**, but the sound has **5 frames**. The decoder needs one value for **every frame**, so the 3 guesses must become 5.

It's like singing: in "laaa" you hold the letter longer. Stretching holds each letter for its time.

**Then add a little noise**, so the voice doesn't sound flat and exactly the same every time.

**The code** ([models.py:797-811](../models.py#L797-L811)):

```python
attn = commons.generate_path(w_ceil, attn_mask)                        # which frame gets which letter
m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)         # repeat μ
logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)   # repeat σ
z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale    # add a little noise
```

> **Say it like this:** "Each letter's guess is repeated for as many frames as it lasts, so there is one value for every frame."

---

### I5. Flow, backwards

<img src="images/I5.png" width="340" alt="VITS picture with step I5 highlighted">

🎓 **Analogy:** Like the **translator working the other way**: from simple language back to detailed notes.

**In one line:** the same translator, in the **opposite direction**: easy notes to hard notes.

```
text guess (easy notes)  --->  [ flow backwards ]  --->  z (hard notes)
```

#### Why go backwards?

When speaking there is **only text**, which gives easy notes. The decoder can read only **hard** notes.

#### What happens?

It **subtracts (−)** the shift that training added:

```
Training:    10 + 5 = 15
Speaking:    15 - 5 = 10
```

- The half that was not changed is still there, so the small network calculates the **same shift** again.
- The layers run in the opposite order.
- **Nothing new is learned.** The model only uses what it learned in training.

| | Training | Speaking |
|---|---|---|
| Starts from | The recording | The text |
| Changes | Hard to easy | Easy to hard |
| Shift | Added | Subtracted |

**Code** ([models.py:813](../models.py#L813)):

```python
z = self.flow(z_p, y_mask, g=g, reverse=True)    # reverse=True means backwards
```

> **Say it like this:** "In speaking, the flow runs backwards and turns the text guess into the code the decoder understands."

---

### I6. Decoder: the speaker

<img src="images/I6.png" width="340" alt="VITS picture with step I6 highlighted">

🎓 **Analogy:** Like the **singer finally singing** from the detailed notes.

**In one line:** It turns all the notes into sound.

**What goes in:** The whole of `z`.

**What happens:**

Each frame becomes 256 sound samples. The result is saved as a WAV file.

**Example:**

```
5 frames x 256 = 1,280 samples   (a real sentence has hundreds of frames)
```

**What comes out:** The speech.

**Why we need it:** This is the output we wanted.

**In the code** ([models.py:815](../models.py#L815), saved by [infer_amharic.py:159](../infer_amharic.py#L159)):

```python
o = self.dec((z * y_mask)[:,:,:max_len], g=g)
```

> **Say it like this:** "Finally the decoder produces the waveform directly, so no separate vocoder is needed."

---

### Three controls

| Setting | Default | What it changes |
|---|---|---|
| `noise_scale` | 0.667 | Variety in the voice |
| `noise_scale_w` | 0.8 | Variety in rhythm |
| `length_scale` | 1.0 | Speed (bigger is slower) |

---

## 6. Training and inference side by side

| Part | Training | Inference |
|---|---|---|
| Text encoder + projection | Used | Used |
| Posterior encoder | Used | **Not used** |
| Flow | Forwards | **Backwards** |
| MAS | Used | **Not used** |
| Duration predictor | Learns | **Predicts** |
| Decoder | Short piece | Whole sentence |
| Judges (discriminators) | Used | **Not used** |

---

## 7. Original English VITS and our Amharic VITS

The model design is the same. These things differ:

| Topic | Original VITS | Our project |
|---|---|---|
| Language | English | Amharic (Ethiopic script) |
| Text input | Phonemes (needs `espeak`) | Amharic characters, 367 symbols |
| Numbers and abbreviations | English rules | Amharic words |
| Audio | 22,050 Hz | 16,000 Hz |
| Data | Studio recordings, 1 or 109 speakers | Speech-to-text data, many speakers |
| Batch size | 64 | 2 (small resources) |
| Training length | About 800,000 steps | 8,550 steps in the first run |

### What we added

- **Amharic text processing:** [text/](../text/)
- **Data preparation** that keeps copies of a clip out of the test set: [prepare_amharic_dataset.py](../scripts/prepare_amharic_dataset.py)
- **Support for new library versions** (PyTorch 2, NumPy 2, Cython 3)
- **Save and continue** with Hugging Face: [hf_sync.py](../hf_sync.py)
- **Checks and tests:** [tests/](../tests/test_amharic_vits.py), [scripts/](../scripts/)
- **Kaggle and Colab notebooks**

---

## 8. Our results

First run: 10% of the data, batch 2, 10 epochs.

| Measure | Result |
|---|---|
| Validation mel loss | 34.56 to 24.97 (best at epoch 9) |
| Test mel loss | 25.54 |

**What it means:**
- The system works, and the model **is learning**.
- The voice is **not good yet**: it is very quiet and training was short.
- These numbers don't show whether people can understand it. **People must listen.**

### How to check the quality

| Stage | What to do |
|---|---|
| 1 | Look at the loss graphs ([analyze_training_progress.py](../scripts/analyze_training_progress.py)) |
| 2 | Listen to the sample made after each epoch |
| 3 | Measure on the test clips ([evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py)) |
| 4 | Ask Amharic speakers to listen and rate it from 1 to 5 |

### What will make it better

1. **Clean TTS recordings from one speaker, 5-20 hours.** This matters most.
2. Original clips only, without fast/slow copies.
3. Much longer training on a bigger GPU.

---

## 9. Evaluation report

**Evaluation** means checking how good the model is.

### 9.1 What the VITS paper used

| Measure | Simple meaning |
|---|---|
| **Mean opinion score** (main measure) | People listen and rate the voice from 1 (bad) to 5 (very natural). The paper reports about 4.4 on English (LJ Speech), close to real recordings |
| Speech variation | Does the same sentence come out with different pitch and rhythm? |
| Synthesis speed | How fast the model makes sound |

### 9.2 What this Amharic project uses

| What was added | Simple meaning | Where |
|---|---|---|
| Validation after every round | Mel spectrogram loss, Kullback–Leibler divergence loss and duration loss | [train.py:746](../train.py#L746) |
| Best model | Keeps the model with the lowest validation mel spectrogram loss | [train.py:388-415](../train.py#L388-L415) |
| Sample sentence after every round | To listen to the progress | [train.py:827-854](../train.py#L827-L854) |
| Separate test set | Recordings not used for training or for picking the model | [evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py) |
| Sound checks | Length in seconds, loudness (root mean square), peak | [evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py) |
| Amharic text check | Finds characters the model doesn't know | [evaluate_amharic_test.py](../scripts/evaluate_amharic_test.py) |
| Graphs and warnings | Shows the change in every round | [analyze_training_progress.py](../scripts/analyze_training_progress.py) |

### 9.3 Our first result

| Measure | Result |
|---|---|
| Validation mel spectrogram loss | 34.56 to 24.97 (lower is better) |
| Test mel spectrogram loss | 25.54 |
| Loudness | Very quiet |
| Human rating | **Not done yet** |

### 9.4 What is missing

- No **mean opinion score**
- No **mel cepstral distortion** (difference in voice colour from the real recording)
- No **pitch error**
- No **character or word error rate** (can a speech-to-text program understand it?)

The losses receive the real recording during testing, so they **do not prove** that speech made from text alone is good.

### 9.5 Recommendation

| Priority | Do this | Why | How |
|---|---|---|---|
| 1 | **Mean opinion score** | It shows what people really hear | 5 to 10 Amharic speakers rate 20 new sentences from 1 to 5. Mix in some real recordings to compare |
| 2 | **Understanding test** | Speech must be understandable | Listeners write what they hear; count the wrong words |
| 3 | **Mel cepstral distortion** | A number to compare one training run with another | Add it to the test script; match the timing of the two recordings first |
| 4 | **Character error rate** | Automatic understanding check | Needs a good Amharic speech-to-text model |

> **Say it like this:** "The VITS paper mainly uses the mean opinion score from human listeners. My project currently uses losses, sound checks and listening. Next I will collect a mean opinion score from Amharic speakers."

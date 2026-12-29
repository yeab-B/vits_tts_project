# The Kaggle notebook, step by step

File: [kaggle_amharic_vits_training.ipynb](../kaggle_amharic_vits_training.ipynb)

A **notebook** is a list of boxes called **cells**. Kaggle runs them from top to bottom. The lines starting with `#` are comments: they explain the code and do nothing.

## The whole journey

```
Check computer -> Get code -> Find data -> Check text -> Build alignment
  -> Prepare data -> Test loading, model, learning, saving
  -> Short trial -> REAL TRAINING -> Speak -> Test and download
```

| Cell | What it does |
|---|---|
| [3](#cell-3) | Check the computer |
| [5](#cell-5) | Get the project code |
| [7](#cell-7) | Find the dataset |
| [9](#cell-9) | Check the Amharic text |
| [11](#cell-11) | Build the alignment code |
| [13](#cell-13) | Prepare the data |
| [15](#cell-15) | Test the data loading |
| [17](#cell-17) | Build the model |
| [19](#cell-19) | Test the forward pass |
| [21](#cell-21) | Test the learning step |
| [23](#cell-23) | Test saving and loading |
| [25](#cell-25) | Short trial training |
| [27](#cell-27) | Listen to and test the trial model |
| [29](#cell-29) | The real training |
| [31](#cell-31) | Speak with the trained model |
| [33](#cell-33) | Final test and download folder |

## Which cells are the important ones?

- **Cell 13** prepares the data.
- **Cell 29** trains the model.
- **Cell 31** makes the speech.
- Cells 15 to 27 are **safety tests**.

---

<a id="cell-3"></a>

## Cell 3: Check the computer

**Purpose:** Make sure Kaggle has everything we need.

**How it is done:**

1. Prints the versions of Python and PyTorch and the GPU name.
2. Looks for the libraries: `librosa`, `soundfile`, `Cython`, `tensorboard`, `huggingface_hub`.
3. Installs only the missing ones.
4. Stops if installing changed Kaggle's own `numpy`, `scipy` or `torch`.

**The code:**

```python
# Load basic tools
# Load tools: find libraries, read computer info, run commands, and PyTorch (the AI library)
import importlib, platform, subprocess, sys, torch

# Show the versions of Python and the computer
# Print the Python version on one line
print("Python     :", sys.version.replace("\n", " "))
# Print the operating system of this computer
print("Platform   :", platform.platform())

# Check that the basic math and audio libraries are there
# Go through three important libraries, one by one
for pkg in ("numpy", "scipy", "torchaudio"):
    # Try the next step; it may fail
    try:
        # Load the library using its name
        mod = __import__(pkg)
        # Print the library name and its version
        print(f"{pkg:<11}: {getattr(mod, '__version__', 'installed')}")
    # If loading failed, catch the error
    except Exception as exc:
        # Say this library is not available and why
        print(f"{pkg:<11}: NOT AVAILABLE ({exc})")

# Show if a graphics card (GPU) is ready
# Print the PyTorch version
print("PyTorch    :", torch.__version__)
# Print True if a graphics card (GPU) can be used
print("CUDA avail :", torch.cuda.is_available())
# Only when there is a GPU
if torch.cuda.is_available():
    # Go through every GPU (Kaggle T4 x2 has two)
    for idx in range(torch.cuda.device_count()):
        # Read the details of this GPU
        props = torch.cuda.get_device_properties(idx)
        # Print the GPU name and its memory in gigabytes
        print(f"  GPU[{idx}]  : {props.name} ({props.total_memory / (1024**3):.2f} GB VRAM)")
# If there is no GPU
else:
    # Warn: training without a GPU is far too slow
    print("WARNING: CUDA is not available. Enable a Kaggle GPU accelerator (e.g. T4) before training.")

# Remember the current versions, so we notice if installing changes them
# Load the two main math libraries
import numpy, scipy
# Write down their versions before installing anything
before_versions = {"numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__}
# An empty list for the libraries that are missing
missing = []
# Go through the libraries the project needs
for mod_name, spec in [
    # librosa: reads and changes audio
    ("librosa", "librosa>=0.10.2,<0.12"),
    # soundfile: reads and writes wav files
    ("soundfile", "soundfile>=0.12,<1"),
    # Cython: turns Python-like code into fast code
    ("Cython", "Cython>=3.0,<4"),
    # tensorboard: draws training graphs
    ("tensorboard", "tensorboard>=2.14,<3"),
    # huggingface_hub: saves the model online
    ("huggingface_hub", "huggingface_hub>=0.23,<1"),
]:
    # Try to load the library
    try:
        # Load it
        importlib.import_module(mod_name)
    # If it is not installed
    except ImportError:
        # Add it to the missing list
        missing.append(spec)
# Install only what is missing
# If something is missing
if missing:
    # Show what will be installed
    print("Installing missing packages:", missing)
    # Install the missing libraries with pip, quietly
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
# Stop if Kaggle's own libraries were changed
# Tell Python to look again for new libraries
importlib.invalidate_caches()
# Check the three main libraries again
for mod_name, prev_ver in before_versions.items():
    # Read the version now
    cur_ver = importlib.import_module(mod_name).__version__
    # If the version is not the same as before
    if cur_ver != prev_ver:
        # Stop with an error, because a changed version can break training
        raise RuntimeError(f"Core package {mod_name} changed ({prev_ver} -> {cur_ver}). Restart Kaggle session!")
# Everything is fine
print("[OK] Environment and dependencies verified.")
```

**You should see:** `[OK] Environment and dependencies verified.` and two Tesla T4 GPUs.

---

<a id="cell-5"></a>

## Cell 5: Get the project code

**Purpose:** Bring your code from GitHub into Kaggle.

**How it is done:**

1. Makes three folders: the code, the run files and the outputs.
2. Runs `git clone` if the code is not there.
3. Moves into the project folder.
4. **Note:** if the folder already exists, it does **not** download new changes.

**The code:**

```python
# Load tools for the operating system and for running commands
import os, subprocess
# Path is an easy way to work with folders and files
from pathlib import Path

# Folders: the code, the temporary run files and the final outputs
# Use the Kaggle working folder; on your own computer use the current folder
WORK_ROOT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path.cwd()
# Where the project code will be
PROJECT_DIR = WORK_ROOT / "vits_tts_project"
# Folder for temporary files of this run
RUN_DIR = WORK_ROOT / "vits_run"
# Folder for the results you want to keep
OUTPUT_DIR = WORK_ROOT / "amharic_vits_outputs"
# Create the run folder (no error if it exists)
RUN_DIR.mkdir(parents=True, exist_ok=True)
# Create the output folder
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Where the project code is on GitHub
# The address of the project on GitHub
REPO_URL = "https://github.com/yeab-B/vits_tts_project.git"

# Download the code only if it is not there yet
# Is the code already here? (check for train.py)
if (PROJECT_DIR / "train.py").is_file():
    # Yes: just say so
    print(f"Using existing project at {PROJECT_DIR}")
# No:
else:
    # Say that we are downloading
    print(f"Cloning {REPO_URL} -> {PROJECT_DIR}")
    # Download (clone) the code from GitHub
    subprocess.check_call(["git", "clone", REPO_URL, str(PROJECT_DIR)])

# Work inside the project folder, so its files can be imported
# Move into the project folder
os.chdir(PROJECT_DIR)
# If Python does not know this folder yet
if str(PROJECT_DIR) not in os.sys.path:
    # Add it, so "import" can find the project files
    os.sys.path.insert(0, str(PROJECT_DIR))
# Print the current folder
print("Working directory:", Path.cwd())
```

**You should see:** `Working directory: /kaggle/working/vits_tts_project`

---

<a id="cell-7"></a>

## Cell 7: Find the dataset

**Purpose:** Find the CSV file and the audio folder.

**How it is done:**

1. Searches `/kaggle/input`.
2. Chooses the augmented CSV file first if there is one (cell 13 removes the copies).
3. Chooses the `wav` folder next to it.

**The code:**

```python
# Tool for folders and files
from pathlib import Path

# Write a path here only if the data is not found by itself
# Empty means: find the dataset automatically
DATASET_DIR_OVERRIDE = ""  # Optional explicit path override

# Places to look for the data
# A list of places to search
search_roots = []
# If you gave your own path
if DATASET_DIR_OVERRIDE:
    # Search there
    search_roots.append(Path(DATASET_DIR_OVERRIDE))
# If we are on Kaggle
if Path("/kaggle/input").exists():
    # Search the folder where added datasets appear
    search_roots.append(Path("/kaggle/input"))
# If there is a dataset folder next to the code
if (Path.cwd() / "amharic_dataset").is_dir():
    # Search it too
    search_roots.append(Path.cwd() / "amharic_dataset")

# Print a title
print("=== FILESYSTEM DIAGNOSTIC ===")
# Will hold all CSV files found
all_csvs = []
# Will hold other text files found
all_other_meta = []
# Will hold all audio folders found
all_audio_dirs = []

# Look through every folder for CSV files and audio folders
# Search each place
for root in search_roots:
    # Show which place is being searched
    print(f"Scanning root: {root}")
    # If it is the Kaggle input folder
    if root == Path("/kaggle/input"):
        # Show the dataset names inside it
        print("  Top-level /kaggle/input entries:", [p.name for p in sorted(root.iterdir())])
    # Look at everything inside, also in sub-folders
    for p in sorted(root.rglob("*")):
        # If it is a file
        if p.is_file():
            # Get its ending, such as .csv, in small letters
            suf = p.suffix.lower()
            # If it is a CSV file
            if suf == ".csv":
                # Remember it
                all_csvs.append(p)
            # If it is another text table (but not a training list)
            elif suf in (".tsv", ".txt") and "filelist" not in str(p).lower():
                # Remember it too
                all_other_meta.append(p)
        # If it is a folder named wav, wavs or audio
        elif p.is_dir() and p.name.lower() in ("wav", "wavs", "audio"):
            # Count the wav files inside
            wav_cnt = sum(1 for _ in p.rglob("*.wav"))
            # Remember the folder and the count
            all_audio_dirs.append((p, wav_cnt))

# Print how many CSV files were found
print(f"Discovered CSV files ({len(all_csvs)}):")
# Go through them
for p in all_csvs:
    # Print each one
    print("  -", p)
# Print how many other text files were found
print(f"Discovered TSV/TXT files ({len(all_other_meta)}):")
# Show only the first 15
for p in all_other_meta[:15]:
    # Print each one
    print("  -", p)
# Print how many audio folders were found
print(f"Discovered audio dirs ({len(all_audio_dirs)}):")
# Go through them
for p, cnt in all_audio_dirs:
    # Print the folder and its number of audio files
    print(f"  - {p} ({cnt} .wav files)")

# No CSV file means no data: stop here
# If no CSV file was found
if not all_csvs:
    # Stop with an error
    raise FileNotFoundError(
        # The message: what is missing
        "No CSV metadata files found under /kaggle/input or ./amharic_dataset. "
        # The message: how to fix it
        "Attach the Amharic dataset in Kaggle Input or set DATASET_DIR_OVERRIDE."
    )

# Prefer CAC_DA_TTS_am_augmented.csv > CAC_DA_TTS_am.csv > single CSV
# Choose which CSV file to use
# No CSV chosen yet
DISCOVERED_CSV_FILE = None
# Try these file names, the most wanted first
for pref in ("cac_da_tts_am_augmented.csv", "cac_da_tts_am.csv", "metadata.csv"):
    # Find files with this name
    matches = [p for p in all_csvs if p.name.lower() == pref]
    # If there is exactly one
    if len(matches) == 1:
        # Choose it
        DISCOVERED_CSV_FILE = matches[0]
        # Stop searching
        break
# If none of those names was found
if DISCOVERED_CSV_FILE is None:
    # If there is only one CSV file
    if len(all_csvs) == 1:
        # Choose that one
        DISCOVERED_CSV_FILE = all_csvs[0]
    # If there are several
    else:
        # Stop and ask you to choose, so we do not guess
        raise ValueError(f"Ambiguous CSVs found: {[str(p) for p in all_csvs]}. Set DISCOVERED_CSV_FILE explicitly.")

# Choose the audio folder next to that CSV file
# The dataset folder is the folder of the CSV file
DATASET_DIR = DISCOVERED_CSV_FILE.parent
# Find matching audio directory near the CSV
# No audio folder chosen yet
DISCOVERED_AUDIO_DIR = None
# Go through the audio folders
for cand, cnt in all_audio_dirs:
    # If it is beside the CSV and has audio
    if cand.parent == DATASET_DIR and cnt > 0:
        # Choose it
        DISCOVERED_AUDIO_DIR = cand
        # Stop searching
        break
# If still not found but other audio folders exist
if DISCOVERED_AUDIO_DIR is None and all_audio_dirs:
    # Choose the one with the most audio files
    DISCOVERED_AUDIO_DIR = max(all_audio_dirs, key=lambda x: x[1])[0]
# If there is no audio folder at all
if DISCOVERED_AUDIO_DIR is None:
    # Use the dataset folder itself
    DISCOVERED_AUDIO_DIR = DATASET_DIR

# Show the chosen dataset folder
print("\nSelected DATASET_DIR       :", DATASET_DIR)
# Show the chosen CSV file
print("Selected DISCOVERED_CSV_FILE:", DISCOVERED_CSV_FILE)
# Show the chosen audio folder
print("Selected DISCOVERED_AUDIO_DIR:", DISCOVERED_AUDIO_DIR)
```

**You should see:** The three selected paths.

---

<a id="cell-9"></a>

## Cell 9: Check the Amharic text

**Purpose:** Make sure the model knows every character.

**How it is done:**

1. Cleans every sentence and looks for unknown characters.
2. Turns a sample sentence into numbers and back.
3. Checks the settings file.

**The code:**

```python
# Tool for JSON files (settings and reports)
import json
# Tool for folders and files
from pathlib import Path
# Project function that checks the Amharic text
from scripts.validate_amharic_text import validate_dataset_text
# Project function that checks the settings file
from scripts.validate_config import validate_config
# text_to_sequence: letters to numbers; sequence_to_text: numbers to letters
from text import text_to_sequence, sequence_to_text
# The list of all characters the model knows, and the number used for padding
from text.symbols import symbols, PAD_ID

# Check every sentence in the dataset
# Where to save the text report
text_report_path = RUN_DIR / "amharic_text_validation.json"
# Clean and check every sentence in the dataset
text_report = validate_dataset_text(DATASET_DIR, str(DISCOVERED_CSV_FILE), text_report_path)
# Print a title
print("Text Validation Summary:")
# Print the report (without the long character list)
print(json.dumps({k: v for k, v in text_report.items() if k != "top_30_characters"}, ensure_ascii=False, indent=2))
# Stop if any character is unknown to the model
# Stop if a character is unknown to the model
assert text_report["unsupported_character_count"] == 0, "Found unsupported characters!"
# Stop if text changes after going to numbers and back
assert text_report["round_trip_failures"] == 0, "Found text round-trip failures!"

# Test: text to numbers and back must give the same text
# A test sentence in Amharic
sample = "ሰላም፡ እንደምን አለህ፡ ይህ የአማርኛ ድምፅ ሙከራ ነው።"
# Letters to numbers and back must give the same sentence
assert sequence_to_text(text_to_sequence(sample, ["amharic_cleaners"])) == sample
# Say how many characters the model knows
print(f"[OK] Symbol inventory verified: {len(symbols)} symbols (PAD_ID={PAD_ID})")

# Check that the settings file makes sense
# Check the settings file without building the model
validate_config("configs/amharic_base.json", instantiate_model=False)
```

**You should see:** `[OK] Symbol inventory verified: 367 symbols`

---

<a id="cell-11"></a>

## Cell 11: Build the alignment code

**Purpose:** Prepare Monotonic Alignment Search, which finds which letter is in which frame.

**How it is done:**

1. Compiles `monotonic_align/core.pyx` into fast machine code.
2. Compares it with a simple Python version.

**The code:**

```python
# Load tools and PyTorch
import subprocess, sys, torch

# Build the fast alignment code (written in Cython)
# Compile the alignment code into fast machine code
subprocess.check_call([sys.executable, "monotonic_align/setup.py", "build_ext", "--inplace"])
# Load the compiled code
import monotonic_align

# Test it with random numbers
# Random scores: 2 sentences, 6 letters, 15 sound frames
neg_cent = torch.randn(2, 6, 15, dtype=torch.float32)
# A mask of ones: every position is real, none is padding
mask = torch.ones(2, 6, 15, dtype=torch.float32)
# Find the best letter-to-frame path with the fast version
path_cy = monotonic_align.maximum_path(neg_cent, mask)
# Find it again with the simple NumPy version
path_np = monotonic_align.maximum_path_numpy(neg_cent, mask)
# The fast version and the simple version must agree
# Both results must be exactly the same
assert torch.equal(path_cy, path_np), "Cython and NumPy monotonic_align outputs differ!"
# Say it works and show the shape
print("[OK] monotonic_align compiled and matched reference implementation:", path_cy.shape)
```

**You should see:** `[OK] monotonic_align compiled and matched`

---

<a id="cell-13"></a>

## Cell 13: Prepare the data

**Purpose:** Turn raw files into clean training lists.

**How it is done:**

1. Sets `DATASET_FRACTION` (10%).
2. Runs `scripts/prepare_amharic_dataset.py`: cleans text, converts audio to 16,000 Hz, removes `_fast`/`_slow` copies, splits 90% / 5% / 5%.
3. Writes the settings file with the real number of speakers.

**The code:**

```python
# Load tools for JSON, commands and the computer
import json, subprocess, sys
# Tool for folders and files
from pathlib import Path
# Tool to show audio players in the notebook
import IPython.display as ipd

# How much of the data to use
DATASET_FRACTION = 0.10  # Use 0.10 (10%) for fast pilot testing; set 1.0 for full dataset
# Where the prepared files will be written
# Folder for the converted audio
PREP_WAV_DIR = RUN_DIR / "prepared_wavs"
# Folder for saved sound pictures (spectrograms), to save time later
SPEC_CACHE_DIR = RUN_DIR / "spectrogram_cache"
# List of clips for training
TRAIN_FILELIST = RUN_DIR / "amharic_train.txt"
# List of clips for checking during training (validation)
VAL_FILELIST = RUN_DIR / "amharic_val.txt"
# List of clips for the final test
TEST_FILELIST = RUN_DIR / "amharic_test.txt"
# File that records which clip went to which list
SPLIT_MANIFEST_PATH = RUN_DIR / "split_manifest.json"
# File that gives each speaker a number
SPEAKER_MAP_PATH = RUN_DIR / "speaker_map.json"
# File for the preparation report
REPORT_PATH = RUN_DIR / "amharic_preprocessing_report.json"
# File listing the removed clips and why
EXCLUDED_PATH = RUN_DIR / "amharic_excluded_records.jsonl"
# The settings file made for this run
RUNTIME_CONFIG_PATH = RUN_DIR / "amharic_runtime.json"

# The command that runs the data preparation script
# Build the command as a list of words
cmd = [
    # Run the preparation script with Python
    sys.executable, "scripts/prepare_amharic_dataset.py",
    # Input: the dataset folder
    "--dataset-dir", str(DATASET_DIR),
    # Input: the CSV file
    "--csv-file", str(DISCOVERED_CSV_FILE),
    # Input: the audio folder
    "--audio-dir", str(DISCOVERED_AUDIO_DIR),
    # Output: where converted audio goes
    "--output-audio-dir", str(PREP_WAV_DIR),
    # Output: training list
    "--train-filelist", str(TRAIN_FILELIST),
    # Output: validation list
    "--val-filelist", str(VAL_FILELIST),
    # Output: test list
    "--test-filelist", str(TEST_FILELIST),
    # Output: the split record
    "--split-manifest-path", str(SPLIT_MANIFEST_PATH),
    # Output: the speaker numbers
    "--speaker-map-path", str(SPEAKER_MAP_PATH),
    # Output: the report
    "--report-path", str(REPORT_PATH),
    # Output: the removed clips
    "--excluded-path", str(EXCLUDED_PATH),
    # Use only this part of the data
    "--sample-fraction", str(DATASET_FRACTION),
    "--exclude-augmented",  # original recordings only, no _fast/_slow copies
    # 5% of the data for validation
    "--val-ratio", "0.05",
    # 5% of the data for the test
    "--test-ratio", "0.05",
    # Change all audio to 16,000 samples per second
    "--target-sr", "16000",
# End of the command
]

# Run it and keep its messages
# Run the command and keep what it prints
proc = subprocess.run(cmd, capture_output=True, text=True)
# If it failed, show everything and stop
# A code that is not 0 means it failed
if proc.returncode != 0:
    # Show the command
    print("COMMAND :", " ".join(cmd))
    # Show the dataset folder
    print("DATASET :", DATASET_DIR)
    # Show the CSV file
    print("CSV     :", DISCOVERED_CSV_FILE)
    # Show the audio folder
    print("AUDIO   :", DISCOVERED_AUDIO_DIR)
    # Show the normal messages
    print("STDOUT  :\n", proc.stdout)
    # Show the error messages
    print("STDERR  :\n", proc.stderr)
    # Stop the notebook
    raise RuntimeError(
        # The reason
        "Dataset preprocessing failed. Check the paths and stderr above before continuing."
    )
# It worked: print the messages
print(proc.stdout)

# Read the report: how many clips and speakers
# Read the report file
report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
# Print the report
print(json.dumps(report, ensure_ascii=False, indent=2))

# Make the settings for this run
# Read the basic settings
cfg = json.loads(Path("configs/amharic_base.json").read_text(encoding="utf-8"))
# Tell the settings where the training list is
cfg["data"]["training_files"] = str(TRAIN_FILELIST)
# Where the validation list is
cfg["data"]["validation_files"] = str(VAL_FILELIST)
# Where to keep the spectrograms
cfg["data"]["spec_cache_dir"] = str(SPEC_CACHE_DIR)
# Set the real number of speakers
cfg["data"]["n_speakers"] = int(report["n_speakers"])
# With many speakers give the model a voice code of 256 numbers, else none
cfg["model"]["gin_channels"] = 256 if int(report["n_speakers"]) > 1 else 0
# Save these settings to a new file
RUNTIME_CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

# Play two training clips, to hear that the data is right
# Take the first two training lines
for line in TRAIN_FILELIST.read_text(encoding="utf-8").splitlines()[:2]:
    # Print the line: audio path, speaker and text
    print("Sample:", line)
    # Show a player for that audio (the path is before the first "|")
    ipd.display(ipd.Audio(line.split("|")[0]))
```

**You should see:** A report with the number of clips and speakers, and two audio players.

---

<a id="cell-15"></a>

## Cell 15: Test the data loading

**Purpose:** Make sure a batch can be read.

**How it is done:**

1. Loads the validation list.
2. Takes up to 4 clips.
3. Checks that no number is broken.

**The code:**

```python
# Load PyTorch
import torch
# DataLoader gives the data in small groups (batches)
from torch.utils.data import DataLoader
# Project helper functions
import utils
# Project classes that read text and audio, for one or many speakers
from data_utils import TextAudioLoader, TextAudioCollate, TextAudioSpeakerLoader, TextAudioSpeakerCollate

# Load the settings
# Read the settings of this run
hps = utils.get_hparams_from_file(str(RUNTIME_CONFIG_PATH))
# True if there is more than one speaker
use_speakers = int(getattr(hps.data, "n_speakers", 0)) > 1
# Choose the data reader for one or many speakers
ds_cls = TextAudioSpeakerLoader if use_speakers else TextAudioLoader
# Choose the tool that pads clips to the same length
collate_fn = TextAudioSpeakerCollate() if use_speakers else TextAudioCollate()

# Take one small batch of real data
# Open the validation data
val_ds = ds_cls(hps.data.validation_files, hps.data)
# Make batches of up to 4 clips, in the same order
loader = DataLoader(val_ds, batch_size=min(4, len(val_ds)), shuffle=False, collate_fn=collate_fn)
# Take the first batch
batch = next(iter(loader))
# Check the shapes, and that there are no broken numbers
# Go through each part of the batch
for idx, tensor in enumerate(batch):
    # Stop if there is a broken number (not a number or infinity)
    assert torch.isfinite(tensor).all(), f"Non-finite value in batch[{idx}]"
    # Print its shape and number type
    print(f"  batch[{idx}]: shape={tuple(tensor.shape)}, dtype={tensor.dtype}")
# The data loading works
print("[OK] DataLoader verified.")
```

**You should see:** `[OK] DataLoader verified.`

---

<a id="cell-17"></a>

## Cell 17: Build the model

**Purpose:** Create the two networks.

**How it is done:**

1. `net_g`: the VITS model (the generator).
2. `net_d`: the judges (discriminators).
3. Counts their numbers.

**The code:**

```python
# Load PyTorch
import torch
# The VITS model and its judges
from models import SynthesizerTrn, MultiPeriodDiscriminator
# The character list
from text.symbols import symbols

# Use the GPU if there is one
# Use the GPU if there is one, else the processor
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Read the number of speakers
n_speakers = int(getattr(hps.data, "n_speakers", 0))

# Build the VITS model (it starts with random numbers)
# Build the VITS model (generator)
net_g = SynthesizerTrn(
    # Give it the number of characters and the size of the spectrogram
    len(symbols), hps.data.filter_length // 2 + 1,
    # The length, in frames, of the small audio piece it trains on
    hps.train.segment_size // hps.data.hop_length,
    # The number of speakers and the other model settings
    n_speakers=n_speakers, **hps.model,
# Move the model to the GPU
).to(device)
# Build the judges (discriminators)
# Build the judges and move them to the GPU
net_d = MultiPeriodDiscriminator(hps.model.use_spectral_norm).to(device)

# Show how big the two networks are
# Print the device, characters and speakers
print(f"Device={device}, n_symbols={len(symbols)}, n_speakers={n_speakers}")
# Count and print the numbers inside both networks
print(f"G_params={sum(p.numel() for p in net_g.parameters()):,}, D_params={sum(p.numel() for p in net_d.parameters()):,}")
```

**You should see:** The number of parameters of both.

---

<a id="cell-19"></a>

## Cell 19: Test the forward pass

**Purpose:** One batch goes through the model, only as a test.

**How it is done:**

1. Runs the model on real data.
2. Shows the shape of each result.
3. Gives the real and made sound to the judges.

**The code:**

```python
# Project helper functions for cutting and masking
import commons

# Helper: print the shape and range of a result
# A small helper that describes one result
def inspect_tensor(name, t):
    # Print its name, shape, type, smallest, largest and whether all numbers are good
    print(f"  {name:<10}: shape={str(tuple(t.shape)):<18} dtype={str(t.dtype):<14} min={t.min().item():.4f} max={t.max().item():.4f} finite={torch.isfinite(t).all().item()}")

# Run one real batch through the model
# Put both networks in training mode
net_g.train(); net_d.train()
# If there are many speakers
if use_speakers:
    # Move text, spectrogram, audio and speaker numbers to the GPU
    x, x_len, spec, spec_len, y, y_len, sid = [t.to(device) for t in batch]
    # Run the model, with the speaker number
    g_out = net_g(x, x_len, spec, spec_len, sid)
# If there is one speaker
else:
    # Move the data to the GPU
    x, x_len, spec, spec_len, y, y_len = [t.to(device) for t in batch]
    # No speaker number
    sid = None
    # Run the model
    g_out = net_g(x, x_len, spec, spec_len)

# Unpack everything the model returns
# Take apart the results: made audio, duration mistake, alignment, piece position, masks and hidden codes
y_hat, l_length, attn, ids_slice, x_mask, z_mask, (z, z_p, m_p, logs_p, m_q, logs_q) = g_out
# Cut the same piece from the real audio
y_slice = commons.slice_segments(y, ids_slice * hps.data.hop_length, hps.train.segment_size)
# Show the judges the real piece and the made piece
# The judges look at the real and the made piece (detach: do not change the model here)
y_d_hat_r, y_d_hat_g, fmap_r, fmap_g = net_d(y_slice, y_hat.detach())
# Go through the main results
for name, t in [("y_hat", y_hat), ("l_length", l_length), ("attn", attn), ("z", z), ("z_p", z_p)]:
    # Describe each one
    inspect_tensor(name, t)
# Say how many judges answered
print(f"[OK] Discriminator heads: {len(y_d_hat_r)}")
```

**You should see:** `finite=True` on every line.

---

<a id="cell-21"></a>

## Cell 21: Test the learning step

**Purpose:** Check that mistakes can be calculated and fixed.

**How it is done:**

1. Calculates the judges' mistake and updates them.
2. Calculates the mel, Kullback-Leibler, duration, adversarial and feature matching mistakes.
3. Updates the model once and proves it changed.

**The code:**

```python
# Ready-made mistake functions
import torch.nn.functional as F
# The project's mistake functions
from losses import discriminator_loss, feature_loss, generator_loss, kl_loss
# Functions that make mel spectrograms (sound pictures)
from mel_processing import mel_spectrogram_torch, spec_to_mel_torch

# The optimizers change the numbers inside the networks
# Optimizer of the model: it changes the model's numbers to reduce mistakes
optim_g = torch.optim.AdamW(net_g.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
# Optimizer of the judges
optim_d = torch.optim.AdamW(net_d.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
# Keep a copy, to check later that the numbers really changed
# Copy one set of model numbers before learning
g_before = next(net_g.parameters()).detach().clone()
# Copy one set of judge numbers
d_before = next(net_d.parameters()).detach().clone()

# First: the judges' mistake, then update the judges
# Judges' mistake: real should score 1, made should score 0
loss_disc, _, _ = discriminator_loss(y_d_hat_r, y_d_hat_g)
# Clear old learning directions
optim_d.zero_grad(set_to_none=True)
# Work out how each number caused the mistake
loss_disc.backward()
# Go through the judges' numbers
for p in net_d.parameters():
    # If it has a direction
    if p.grad is not None:
        # The direction must be a good number
        assert torch.isfinite(p.grad).all()
# Update the judges
optim_d.step()

# Make sound pictures of the real and the made audio
# Turn the real spectrogram into a mel spectrogram
mel = spec_to_mel_torch(spec, hps.data.filter_length, hps.data.n_mel_channels, hps.data.sampling_rate, hps.data.mel_fmin, hps.data.mel_fmax)
# Cut the same piece from it
y_mel = commons.slice_segments(mel, ids_slice, hps.train.segment_size // hps.data.hop_length)
# Make a mel spectrogram of the made audio
y_hat_mel = mel_spectrogram_torch(y_hat.squeeze(1), hps.data.filter_length, hps.data.n_mel_channels, hps.data.sampling_rate, hps.data.hop_length, hps.data.win_length, hps.data.mel_fmin, hps.data.mel_fmax)
# Ask the updated judges again, this time to teach the model
_, y_d_hat_g2, fmap_r2, fmap_g2 = net_d(y_slice, y_hat)
# Then: the five mistakes of the VITS model
# Duration mistake: wrong length for each letter
loss_dur = l_length.float().sum()
# Mel mistake: how different the sound pictures are, times 45
loss_mel = F.l1_loss(y_mel, y_hat_mel) * hps.train.c_mel
# Kullback-Leibler mistake: how far the text guess is from the real sound code
loss_kl = kl_loss(z_p, logs_q, m_p, logs_p, z_mask) * hps.train.c_kl
# Feature matching mistake: how different the judges' inner views are
loss_fm = feature_loss(fmap_r2, fmap_g2)
# Adversarial mistake: the model failed to fool the judges
loss_gen, _ = generator_loss(y_d_hat_g2)
# Add all five mistakes into one number
loss_gen_all = loss_gen + loss_fm + loss_mel + loss_dur + loss_kl

# Find what caused the mistakes and update the model
# Clear old learning directions
optim_g.zero_grad(set_to_none=True)
# Work out how each number caused the mistake
loss_gen_all.backward()
# Go through the model's numbers
for p in net_g.parameters():
    # If it has a direction
    if p.grad is not None:
        # The direction must be a good number
        assert torch.isfinite(p.grad).all()
# Update the model
optim_g.step()

# Prove that both networks changed
# The model's numbers must have changed
assert not torch.equal(g_before, next(net_g.parameters()))
# The judges' numbers must have changed
assert not torch.equal(d_before, next(net_d.parameters()))
# Print all the mistakes
print(f"[OK] Losses: disc={loss_disc.item():.4f}, gen={loss_gen.item():.4f}, fm={loss_fm.item():.4f}, mel={loss_mel.item():.4f}, kl={loss_kl.item():.4f}, dur={loss_dur.item():.4f}")
```

**You should see:** `[OK] Losses: disc=..., gen=..., mel=...`

---

<a id="cell-23"></a>

## Cell 23: Test saving and loading

**Purpose:** A saved model must come back exactly the same.

**How it is done:**

1. Saves both networks.
2. Loads into a new model.
3. Compares every number.

**The code:**

```python
# Save both networks to files
# Folder for the test save
ckpt_dir = RUN_DIR / "ckpt_test"
# Create it
ckpt_dir.mkdir(parents=True, exist_ok=True)
# File names for the model and the judges
g_ckpt, d_ckpt = ckpt_dir / "G_test.pth", ckpt_dir / "D_test.pth"
# Save the model, its optimizer, the learning rate and the epoch number
utils.save_checkpoint(net_g, optim_g, hps.train.learning_rate, 1, str(g_ckpt))
# Save the judges the same way
utils.save_checkpoint(net_d, optim_d, hps.train.learning_rate, 1, str(d_ckpt))

# Load into a new empty model
# Copy all model numbers, to compare later
g_ref = {k: v.detach().clone() for k, v in net_g.state_dict().items()}
# Build a new empty model
net_g2 = SynthesizerTrn(len(symbols), hps.data.filter_length // 2 + 1, hps.train.segment_size // hps.data.hop_length, n_speakers=n_speakers, **hps.model).to(device)
# Build its optimizer
optim_g2 = torch.optim.AdamW(net_g2.parameters(), hps.train.learning_rate, betas=hps.train.betas, eps=hps.train.eps)
# Load the saved file into the new model
utils.load_checkpoint(str(g_ckpt), net_g2, optim_g2)
# Every number must be exactly the same
# Go through every set of numbers
for k, v in net_g2.state_dict().items():
    # It must be equal to the original
    assert torch.equal(g_ref[k], v), f"Mismatch in {k}"
# Saving and loading work
print("[OK] Checkpoint save/reload verified.")
```

**You should see:** `[OK] Checkpoint save/reload verified.`

---

<a id="cell-25"></a>

## Cell 25: Short trial training

**Purpose:** Find problems in minutes, not after hours.

**How it is done:**

1. Frees GPU memory.
2. Takes 64 training and 16 validation clips.
3. Runs `train.py` for 5 epochs on one GPU.
4. Does **not** upload to Hugging Face.

**The code:**

```python
# Load tools: memory cleaner, JSON, system and commands
import gc, json, os, subprocess, sys
# Load PyTorch
import torch

# Free VRAM held by Sections 8-11 before launching subprocess training
# Free GPU memory used by the tests above
# Go through the big objects made by the tests
for _var in ("net_g", "net_g2", "net_d", "optim_g", "optim_g2", "optim_d", "y_hat", "y_slice", "batch"):
    # If it exists
    if _var in globals():
        # Delete it
        del globals()[_var]
# Clean the computer memory
gc.collect()
# If there is a GPU
if torch.cuda.is_available():
    # Free the GPU memory
    torch.cuda.empty_cache()

# A very small training run, to find errors early
# Use only 64 training clips
SMOKE_SUBSET_SIZE = 64
# And 16 validation clips
SMOKE_VAL_SIZE = 16
SMOKE_EPOCHS = 5  # Minimum 5 complete epochs for first experimental validation
# 2 clips in each step
SMOKE_BATCH_SIZE = 2

# Write short lists with only a few clips
# Folder for the short run
smoke_dir = RUN_DIR / "smoke"
# Create it
smoke_dir.mkdir(parents=True, exist_ok=True)
# Path of the small training list
smoke_train = smoke_dir / "train.txt"
# Path of the small validation list
smoke_val = smoke_dir / "val.txt"
# Copy the first 64 training lines into the small list
smoke_train.write_text("\n".join(TRAIN_FILELIST.read_text(encoding="utf-8").splitlines()[:SMOKE_SUBSET_SIZE]) + "\n", encoding="utf-8")
# Copy the first 16 validation lines
smoke_val.write_text("\n".join(VAL_FILELIST.read_text(encoding="utf-8").splitlines()[:SMOKE_VAL_SIZE]) + "\n", encoding="utf-8")

# Settings for this short run
# Read the run settings
smoke_cfg = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
# Use the small training list
smoke_cfg["data"]["training_files"] = str(smoke_train)
# Use the small validation list
smoke_cfg["data"]["validation_files"] = str(smoke_val)
# Set the batch size
smoke_cfg["train"]["batch_size"] = SMOKE_BATCH_SIZE
# Set the number of epochs
smoke_cfg["train"]["epochs"] = SMOKE_EPOCHS
# Print the mistakes every 5 steps
smoke_cfg["train"]["log_interval"] = 5
# Check and save by steps only every 1000 steps
smoke_cfg["train"]["eval_interval"] = 1000
smoke_cfg["train"]["hf_repo_id"] = None  # Never overwrite production HF repo during 5-epoch experiment
# Path of the settings for the short run
smoke_cfg_path = smoke_dir / "smoke_config.json"
# Save them
smoke_cfg_path.write_text(json.dumps(smoke_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

# Use one GPU and start the real training script
# Copy the environment and let the run see only the first GPU
smoke_env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}
# Start train.py with these settings; the model name is amharic_smoke
subprocess.check_call([sys.executable, "train.py", "-c", str(smoke_cfg_path), "-m", "amharic_smoke"], env=smoke_env)
# Say it finished
print(f"[OK] {SMOKE_EPOCHS}-epoch experimental run completed. Validation history:")
# The file with the validation results of each epoch
val_hist = Path("logs/amharic_smoke/val_history.jsonl")
# If it exists
if val_hist.is_file():
    # Print it
    print(val_hist.read_text(encoding="utf-8"))
```

**You should see:** The validation history for 5 epochs.

---

<a id="cell-27"></a>

## Cell 27: Listen to and test the trial model

**Purpose:** Check that the whole chain works, up to speech.

**How it is done:**

1. Makes five sentences.
2. Runs the test script and the graph script.
3. Copies the files into an export folder.
4. The sound is still **bad** here; this model trained very little.

**The code:**

```python
# Load tools for JSON, copying files and commands
import json, shutil, subprocess, sys
# Tool for folders and files
from pathlib import Path
# Tool for audio players and images
import IPython.display as ipd
# PyTorch and project helpers
import torch, utils
# Speech functions: test sentences, load the model, make speech, save wav
from infer_amharic import DEFAULT_TEST_SENTENCES, load_generator, synthesize_text, save_wav

# Take the model from the short run
# Where the short-run model is
sample_model_dir = Path("logs/amharic_smoke")
# Where its results go
sample_out_dir = OUTPUT_DIR / "sample_run"
# Create that folder
sample_out_dir.mkdir(parents=True, exist_ok=True)

# Prefer the best model, otherwise the newest
# The path of the best model
best_ckpt = sample_model_dir / "G_best.pth"
# Use the best model if it exists, else the newest saved one
sample_ckpt = str(best_ckpt) if best_ckpt.is_file() else utils.latest_checkpoint_path(str(sample_model_dir), "G_*.pth")
# The settings saved with the model
sample_cfg = str(sample_model_dir / "config.json")

# Use the GPU if there is one
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load the model for speaking
net_g_sample, sample_hps = load_generator(sample_cfg, sample_ckpt, device)

# Make speech for five test sentences
# Print a title
print("=== Sample Model Amharic Inference ===")
# Go through the test sentences, numbered from 1
for idx, sentence in enumerate(DEFAULT_TEST_SENTENCES, start=1):
    # Turn the sentence into sound, with speaker number 0
    audio = synthesize_text(net_g_sample, sample_hps, sentence, device, speaker_id=0)
    # The file name, such as amharic_sample_01.wav
    out_wav = sample_out_dir / f"amharic_sample_{idx:02d}.wav"
    # Save the sound as a wav file
    save_wav(audio, sample_hps.data.sampling_rate, out_wav)
    # Print the sentence, file and length in seconds
    print(f"[{idx}] {sentence} -> {out_wav} ({len(audio)/sample_hps.data.sampling_rate:.2f}s)")
    # Show a player
    ipd.display(ipd.Audio(str(out_wav)))

# Measure the model on the test clips
# Print a title
print("\n=== Sample Model Independent Test Evaluation ===")
# Folder for the test results
sample_test_eval_dir = sample_out_dir / "test_evaluation"
# Start another script
subprocess.check_call([
    # The test script
    sys.executable, "scripts/evaluate_amharic_test.py",
    # Give it the settings
    "-c", sample_cfg,
    # Give it the model
    "-m", sample_ckpt,
    # Give it the test clips, never used in training
    "--test-filelist", str(TEST_FILELIST),
    # Where to write the results
    "-o", str(sample_test_eval_dir),
    # Test only 5 clips, to be quick
    "--max-samples", "5",
# End of the command
])
# Read the test report
sample_test_report = json.loads((sample_test_eval_dir / "test_evaluation_report.json").read_text(encoding="utf-8"))
# Print the measured numbers
print(json.dumps(sample_test_report["objective_metrics"], indent=2))

# Draw graphs of the training
# Print a title
print("\n=== Epoch-to-Epoch Training & Validation Analysis ===")
# Folder for the graphs
sample_analysis_dir = sample_out_dir / "analysis"
# Start another script
subprocess.check_call([
    # The script that studies the training history
    sys.executable, "scripts/analyze_training_progress.py",
    # Give it the model folder
    "--model-dir", str(sample_model_dir),
    # Where to write the results
    "-o", str(sample_analysis_dir),
# End of the command
])
# Path of the graph picture
curve_png = sample_analysis_dir / "training_validation_curves.png"
# If it exists
if curve_png.is_file():
    # Show it
    ipd.display(ipd.Image(filename=str(curve_png)))

# Play the sample saved after each epoch
# Folder of the sounds saved during training
val_samples_dir = sample_model_dir / "val_samples"
# If the real reference sound is there
if (val_samples_dir / "gt_reference.wav").is_file():
    # Print a label
    print("Ground-Truth Validation Reference:")
    # Play the real recording
    ipd.display(ipd.Audio(str(val_samples_dir / "gt_reference.wav")))
# Go through the made sound of each epoch, in order
for ep_wav in sorted(val_samples_dir.glob("epoch_*.wav")):
    # Print its name
    print(f"Generated Validation Sample ({ep_wav.name}):")
    # Play it
    ipd.display(ipd.Audio(str(ep_wav)))

# Copy the important files into one folder
# Folder to collect the important files
sample_export_dir = sample_out_dir / "export_bundle"
# Create it
sample_export_dir.mkdir(parents=True, exist_ok=True)
# Go through this list of files
for src in (
    # Settings, model, report, split record and speaker numbers
    Path(sample_cfg), Path(sample_ckpt), REPORT_PATH, SPLIT_MANIFEST_PATH, SPEAKER_MAP_PATH,
    # Text report and the three lists
    RUN_DIR / "amharic_text_validation.json", TRAIN_FILELIST, VAL_FILELIST, TEST_FILELIST,
    # The training and validation history
    sample_model_dir / "train_history.jsonl", sample_model_dir / "val_history.jsonl",
    # Best score, test report, analysis and graph
    sample_model_dir / "best_metric.json", sample_test_eval_dir / "test_evaluation_report.json", sample_analysis_dir / "training_analysis_report.json", sample_analysis_dir / "training_validation_curves.png",
):
    # If the file exists
    if src.is_file():
        # Copy it into the folder
        shutil.copy2(src, sample_export_dir / src.name)
# Also copy the script that makes speech
shutil.copy2("infer_amharic.py", sample_export_dir / "infer_amharic.py")
# Show where the folder is
print("Sample export bundle ready at:", sample_export_dir)
```

**You should see:** Audio players, numbers and a graph.

---

<a id="cell-29"></a>

## Cell 29: The real training

**Purpose:** Train the model, save after every epoch and continue after a stop.

**How it is done:**

1. Sets batch size 2 and 15 epochs.
2. Reads the token from the Kaggle secret `vits_tts_small`.
3. Writes the settings.
4. Checks that it can write to Hugging Face.
5. Starts `train.py`, which does the learning.

**The code:**

```python
# Load tools for JSON, system, copying and commands
import json, os, shutil, subprocess, sys
# Tool for folders and files
from pathlib import Path

# The main settings of the real training
# 2 clips in one step on each GPU; small, so memory is enough
FULL_BATCH_SIZE = 2  # per GPU
# Go through all the training data 15 times
FULL_EPOCHS = 15
# 2 helpers that load data while the GPU works
NUM_WORKERS = 2
# Print the mistakes every 100 steps
LOG_INTERVAL = 100
# Check the model every 500 steps
EVAL_INTERVAL = 500
# Save after every epoch
SAVE_EVERY_EPOCH = True
KEEP_LAST_CHECKPOINTS = 1  # Keep only the most recent G_*.pth / D_*.pth pair (replaces old ones)
# Your online storage on Hugging Face
HF_REPO_ID = "yab12/vits_tts_small_clean"  # Private repo for per-epoch backup & resume
# Use half-size numbers (16 bit): faster and less memory
FP16_RUN = True
# A fixed random start, so a run can be repeated
SEED = 1234
# The name of this model and of its log folder
MODEL_NAME = "amharic_vits_clean"
# Put a folder here to continue from older saved files
RESUME_CKPT_DIR = ""  # Optional local/Kaggle dir
RUN_FULL_TRAINING = True  # Trains on DATASET_FRACTION of the data (Section 6)

# Load the token from the Kaggle secret "vits_tts_small" (Add-ons -> Secrets) if available
# Read the Hugging Face token from Kaggle Secrets
# If the token is not set yet
if not os.environ.get("HF_TOKEN"):
    # Try to read it
    try:
        # Load the Kaggle secrets tool
        from kaggle_secrets import UserSecretsClient
        # Read the secret named vits_tts_small
        tok = UserSecretsClient().get_secret("vits_tts_small")
        # If something was found
        if tok:
            # Keep it where the training script can read it
            os.environ["HF_TOKEN"] = tok
            # Say it worked (the token itself is not printed)
            print("[OK] Loaded the token from Kaggle secret vits_tts_small.")
    # If reading failed
    except Exception:
        # Show a warning
        print("[WARN] Could not read the Kaggle secret vits_tts_small.")

# Folder for the saved model
# Folder of this model
model_log_dir = Path("logs") / MODEL_NAME
# Create it
model_log_dir.mkdir(parents=True, exist_ok=True)
# If you gave a folder with old saved files
if RESUME_CKPT_DIR and Path(RESUME_CKPT_DIR).is_dir():
    # Look for all model files in it
    for ckpt in Path(RESUME_CKPT_DIR).rglob("*.pth"):
        # Only model (G) and judge (D) files
        if ckpt.name.startswith(("G_", "D_")):
            # Where to copy it
            dst = model_log_dir / ckpt.name
            # Do not overwrite an existing file
            if not dst.exists():
                # Copy it
                shutil.copy2(ckpt, dst)
                # Say it was copied
                print("Copied resume checkpoint:", dst)

# Write the settings file for the real training
# Read the run settings
prod_cfg = json.loads(RUNTIME_CONFIG_PATH.read_text(encoding="utf-8"))
# Set the batch size
prod_cfg["train"]["batch_size"] = FULL_BATCH_SIZE
# Set the number of epochs
prod_cfg["train"]["epochs"] = FULL_EPOCHS
# Set the number of data helpers
prod_cfg["train"]["num_workers"] = NUM_WORKERS
# Set how often to print
prod_cfg["train"]["log_interval"] = LOG_INTERVAL
# Set how often to check
prod_cfg["train"]["eval_interval"] = EVAL_INTERVAL
# Turn saving after every epoch on
prod_cfg["train"]["save_every_epoch"] = SAVE_EVERY_EPOCH
# Set how many saved files to keep
prod_cfg["train"]["keep_last_checkpoints"] = KEEP_LAST_CHECKPOINTS
# Set where to upload
prod_cfg["train"]["hf_repo_id"] = HF_REPO_ID
# Also upload the speaker numbers and the split record
prod_cfg["train"]["hf_extra_files"] = [str(SPEAKER_MAP_PATH), str(SPLIT_MANIFEST_PATH)]
# Set 16 bit mode
prod_cfg["train"]["fp16_run"] = FP16_RUN
# Set the random seed
prod_cfg["train"]["seed"] = SEED
# Path of the final settings file
prod_cfg_path = RUN_DIR / "amharic_prod.json"
# Save it
prod_cfg_path.write_text(json.dumps(prod_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

# Check that saving works, then start training
# If full training is switched on
if RUN_FULL_TRAINING:
    # Load the Hugging Face helper of the project
    import hf_sync
    # Check that the token can write to the storage
    hf_sync.check_write_access(HF_REPO_ID)  # fail now, not after an epoch of GPU time
    # Say it can
    print("[OK] Hugging Face token can write to", HF_REPO_ID)
    # START the real training: train.py does all the learning
    subprocess.check_call([sys.executable, "train.py", "-c", str(prod_cfg_path), "-m", MODEL_NAME])
# If it is switched off
else:
    # Only print what would happen
    print(f"Full training configured (hf_repo_id={HF_REPO_ID}, save_every_epoch=True, keep_last_checkpoints=1). Set RUN_FULL_TRAINING = True to start.")
```

**You should see:** `✅ Epoch N saved to Hugging Face` after each epoch.

---

<a id="cell-31"></a>

## Cell 31: Speak with the trained model

**Purpose:** Hear the result.

**How it is done:**

1. Loads `G_best.pth`.
2. Makes speech for five Amharic sentences.

**The code:**

```python
# Tool for folders and files
from pathlib import Path
# Tool for audio players
import IPython.display as ipd
# PyTorch and project helpers
import torch, utils
# Speech functions from the project
from infer_amharic import DEFAULT_TEST_SENTENCES, load_generator, synthesize_text, save_wav

# Take the fully trained model
# Folder of the fully trained model
full_model_dir = Path("logs/amharic_vits_clean")
# Folder for its results
full_out_dir = OUTPUT_DIR / "full_run"
# Create it
full_out_dir.mkdir(parents=True, exist_ok=True)

# Stop if there is no trained model
# If there is no saved model
if not list(full_model_dir.glob("G_*.pth")):
    # Stop and say what to do first
    raise FileNotFoundError("No full-training checkpoint in logs/amharic_vits_clean. Set RUN_FULL_TRAINING = True in Section 13 first.")

# Prefer the best model
# Path of the best model
best_cand = full_model_dir / "G_best.pth"
# Use the best model if it exists, else the newest
ckpt_path = str(best_cand) if best_cand.is_file() else utils.latest_checkpoint_path(str(full_model_dir), "G_*.pth")
# The settings saved with the model
cfg_path = str(full_model_dir / "config.json")

# Use the GPU if there is one
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Load the model for speaking
net_g, infer_hps = load_generator(cfg_path, ckpt_path, device)

# Make speech and play it
# Go through the test sentences
for idx, sentence in enumerate(DEFAULT_TEST_SENTENCES, start=1):
    # Turn the sentence into sound
    audio = synthesize_text(net_g, infer_hps, sentence, device, speaker_id=0)
    # The file name
    out_wav = full_out_dir / f"amharic_full_{idx:02d}.wav"
    # Save the sound
    save_wav(audio, infer_hps.data.sampling_rate, out_wav)
    # Print the sentence, file and length
    print(f"[{idx}] {sentence} -> {out_wav} ({len(audio)/infer_hps.data.sampling_rate:.2f}s)")
    # Show a player
    ipd.display(ipd.Audio(str(out_wav)))
```

**You should see:** Five audio players.

---

<a id="cell-33"></a>

## Cell 33: Final test and download folder

**Purpose:** Measure the model and collect the results.

**How it is done:**

1. Runs the test script on clips not used for training.
2. Draws graphs for every epoch.
3. Copies the model and reports into `export_bundle`.

**The code:**

```python
# Load tools for JSON, copying and commands
import json, shutil, subprocess, sys
# Tool for folders and files
from pathlib import Path

# Folder for the final results
# Folder for the full results
full_out_dir = OUTPUT_DIR / "full_run"
# Create it
full_out_dir.mkdir(parents=True, exist_ok=True)
# If there is no saved model
if not list(full_model_dir.glob("G_*.pth")):
    # Stop and say what to do first
    raise FileNotFoundError("No full-training checkpoint found. Run Section 13 first.")

# Measure the best model on the test clips
# Folder for the test results
test_eval_dir = full_out_dir / "test_evaluation"
# Start another script
subprocess.check_call([
    # The test script
    sys.executable, "scripts/evaluate_amharic_test.py",
    # Give it the settings
    "-c", str(full_model_dir / "config.json"),
    # Give it the model folder; it picks the best model
    "--model-dir", str(full_model_dir),
    # Give it the test clips
    "--test-filelist", str(TEST_FILELIST),
    # Where to write the results
    "-o", str(test_eval_dir),
    # Test 5 clips
    "--max-samples", "5",
# End of the command
])
# Read the test report
test_report = json.loads((test_eval_dir / "test_evaluation_report.json").read_text(encoding="utf-8"))
# Print a title
print("Full Model Independent Test Metrics:")
# Print the measured numbers
print(json.dumps(test_report["objective_metrics"], indent=2))

# Draw graphs for every epoch
# Print a title
print("\n=== Full Training Epoch-to-Epoch Analysis ===")
# Folder for the graphs
full_analysis_dir = full_out_dir / "analysis"
# Start another script
subprocess.check_call([
    # The analysis script
    sys.executable, "scripts/analyze_training_progress.py",
    # Give it the model folder
    "--model-dir", str(full_model_dir),
    # Where to write
    "-o", str(full_analysis_dir),
# End of the command
])
# Path of the graph
curve_png = full_analysis_dir / "training_validation_curves.png"
# If it exists
if curve_png.is_file():
    # Load the display tool
    import IPython.display as ipd
    # Show the graph
    ipd.display(ipd.Image(filename=str(curve_png)))

# Copy everything you need into one folder to download
# Folder for everything you want to download
export_dir = full_out_dir / "export_bundle"
# Create it
export_dir.mkdir(parents=True, exist_ok=True)
# Go through this list of files
for src in (
    # The settings
    full_model_dir / "config.json",
    # The best model
    full_model_dir / "G_best.pth",
    # Report, split record and speaker numbers
    REPORT_PATH, SPLIT_MANIFEST_PATH, SPEAKER_MAP_PATH,
    # Text report and the three lists
    RUN_DIR / "amharic_text_validation.json", TRAIN_FILELIST, VAL_FILELIST, TEST_FILELIST,
    # Training and validation history
    full_model_dir / "train_history.jsonl", full_model_dir / "val_history.jsonl",
    # Best score, test report, analysis and graph
    full_model_dir / "best_metric.json", test_eval_dir / "test_evaluation_report.json", full_analysis_dir / "training_analysis_report.json", full_analysis_dir / "training_validation_curves.png",
):
    # If the file exists
    if src.is_file():
        # Copy it
        shutil.copy2(src, export_dir / src.name)
# Copy the script that makes speech
shutil.copy2("infer_amharic.py", export_dir / "infer_amharic.py")
# Show where the folder is: download it from there
print("Full export bundle ready at:", export_dir)
```

**You should see:** `Full export bundle ready at: ...`

---

## What happens inside `train.py` (started by cell 29)

| Order | What | Line |
|---|---|---|
| 1 | Start one process for each GPU | [train.py:69](../train.py#L69) |
| 2 | Load the data | [train.py:111](../train.py#L111) |
| 3 | Build the model and judges | [train.py:225](../train.py#L225) |
| 4 | Continue from the last saved epoch, if there is one | [train.py:261](../train.py#L261) |
| 5 | For every batch: run the model | [train.py:543](../train.py#L543) |
| 6 | Train the judges | [train.py:574](../train.py#L574) |
| 7 | Add the mistakes and train the model | [train.py:599](../train.py#L599) |
| 8 | After each epoch: check, save, upload | [train.py:383](../train.py#L383) |

## If something goes wrong

| Message | What to do |
|---|---|
| `CUDA is not available` | Turn on **GPU T4 x2** |
| `No CSV metadata files found` | Add the dataset with **Add Input** |
| Hugging Face error `401` or `403` | Check the secret `vits_tts_small` and that the token can write |
| `CUDA out of memory` | Make `FULL_BATCH_SIZE` smaller |
| Session stopped | Run all cells again; training continues from the last saved epoch |

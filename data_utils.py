# Makes a short code from text, for unique file names
import hashlib
# Time tools
import time
# Folders and files
import os
# Random numbers
import random
# NumPy math
import numpy as np
# PyTorch
import torch
# PyTorch data tools
import torch.utils.data

# Project helpers
import commons 
# Turns sound into a spectrogram
from mel_processing import spectrogram_torch
# Reads wav files and list files
from utils import load_wav_to_torch, load_filepaths_and_text
# Turns text into numbers
from text import text_to_sequence, cleaned_text_to_sequence


# Decides where to save the spectrogram of a wav file
def _spectrogram_cache_path(filename, cache_dir=None):
    """Return a writable, collision-free cache path when configured, else keep legacy behavior."""
    # Use the given folder, or the one set on the computer
    cache_dir = cache_dir or os.environ.get("VITS_SPECTROGRAM_CACHE_DIR")
    # If there is a folder
    if cache_dir:
        # Create it
        os.makedirs(cache_dir, exist_ok=True)
        # A short code from the full path, so two files never share a name
        path_hash = hashlib.sha1(os.path.abspath(filename).encode("utf-8")).hexdigest()[:16]
        # The file name without .wav
        stem = os.path.splitext(os.path.basename(filename))[0]
        # Path inside the folder
        return os.path.join(cache_dir, f"{path_hash}_{stem}.spec.pt")
    # Otherwise save it next to the wav file
    return os.path.splitext(filename)[0] + ".spec.pt"


# Loads one wav file and checks it
def _prepare_audio_tensor(filename, max_wav_value, target_sr):
    """Load, validate, and normalize a mono audio tensor to [-1, 1] shape [1, T]."""
    # Read the sound and its sample rate
    audio, sampling_rate = load_wav_to_torch(filename)
    # The rate must match the settings
    if sampling_rate != target_sr:
        # Stop with an error
        raise ValueError(
            f"Sample rate mismatch for {filename}: got {sampling_rate} Hz, expected {target_sr} Hz"
        )
    # If there are two sound channels
    if audio.ndim > 1:
        # Average them into one
        audio = audio.mean(dim=-1)
    # If it is empty or broken
    if audio.numel() == 0 or not torch.isfinite(audio).all():
        # Stop
        raise ValueError(f"Audio file is empty or contains non-finite values: {filename}")
    # Scale the numbers to between -1 and 1
    audio_norm = (audio / max_wav_value).unsqueeze(0)
    # Give it back
    return audio_norm


# DATA READER for one speaker
class TextAudioLoader(torch.utils.data.Dataset):
    """
        1) loads audio, text pairs
        2) normalizes text and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """
    # Start: list file and settings
    def __init__(self, audiopaths_and_text, hparams):
        # Read the lines: audio path and text
        self.audiopaths_and_text = load_filepaths_and_text(audiopaths_and_text)
        # How to clean the text
        self.text_cleaners  = hparams.text_cleaners
        # Largest value in a 16 bit wav
        self.max_wav_value  = hparams.max_wav_value
        # Samples per second
        self.sampling_rate  = hparams.sampling_rate
        # FFT window size for the spectrogram
        self.filter_length  = hparams.filter_length 
        # Step between two frames, in samples
        self.hop_length     = hparams.hop_length 
        # Window length
        self.win_length     = hparams.win_length
        self.sampling_rate  = hparams.sampling_rate 
        # Folder for saved spectrograms
        self.spec_cache_dir = getattr(hparams, "spec_cache_dir", None)

        # Is the text already cleaned?
        self.cleaned_text = getattr(hparams, "cleaned_text", False)

        # Put a blank between characters?
        self.add_blank = hparams.add_blank
        # Shortest allowed text
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        # Longest allowed text
        self.max_text_len = getattr(hparams, "max_text_len", 190)

        # Fixed random start
        random.seed(1234)
        # Mix the order
        random.shuffle(self.audiopaths_and_text)
        # Remove unsuitable clips
        self._filter()


    # Keeps good clips and notes their length
    def _filter(self):
        """
        Filter text & store spec lengths
        """
        # Store spectrogram lengths for Bucketing
        # wav_length ~= file_size / (wav_channels * Bytes per dim) = file_size / (1 * 2)
        # spec_length = wav_length // hop_length

        # New list
        audiopaths_and_text_new = []
        # Lengths
        lengths = []
        # Each clip
        for audiopath, text in self.audiopaths_and_text:
            # The audio file must exist
            if not os.path.isfile(audiopath):
                # Stop if not
                raise FileNotFoundError(f"Audio file in filelist does not exist: {audiopath}")
            # Keep it if the text length is allowed
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                # Add it
                audiopaths_and_text_new.append([audiopath, text])
                # Estimate the number of frames from the file size
                lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        # Save the new list
        self.audiopaths_and_text = audiopaths_and_text_new
        # Save the lengths
        self.lengths = lengths

    # Gets one example
    def get_audio_text_pair(self, audiopath_and_text):
        # separate filename and text
        # Split the line
        audiopath, text = audiopath_and_text[0], audiopath_and_text[1]
        # Text into numbers
        text = self.get_text(text)
        # Sound and spectrogram
        spec, wav = self.get_audio(audiopath)
        # Give them back
        return (text, spec, wav)

    # Loads the sound and makes the spectrogram
    def get_audio(self, filename):
        # Load the audio
        audio_norm = _prepare_audio_tensor(filename, self.max_wav_value, self.sampling_rate)
        # Where the spectrogram is saved
        spec_filename = _spectrogram_cache_path(filename, self.spec_cache_dir)
        # If it was saved before
        if os.path.exists(spec_filename):
            # Load it, to save time
            spec = torch.load(spec_filename, map_location='cpu', weights_only=True)
        # Otherwise
        else:
            # Calculate it
            spec = spectrogram_torch(audio_norm, self.filter_length,
                # With these sizes
                self.sampling_rate, self.hop_length, self.win_length,
                # No extra padding at the edges
                center=False)
            # Remove the extra size
            spec = torch.squeeze(spec, 0)
            # Save it for next time
            torch.save(spec, spec_filename)
        # Give both back
        return spec, audio_norm

    # Turns text into numbers
    def get_text(self, text):
        # If already cleaned
        if self.cleaned_text:
            # Just convert
            text_norm = cleaned_text_to_sequence(text)
        # Otherwise
        else:
            # Clean, then convert
            text_norm = text_to_sequence(text, self.text_cleaners)
        # If blanks are wanted
        if self.add_blank:
            # Put 0 between all numbers, which helps the alignment
            text_norm = commons.intersperse(text_norm, 0)
        # Make it a PyTorch list
        text_norm = torch.LongTensor(text_norm)
        # Give it back
        return text_norm

    # Called when one example is asked for
    def __getitem__(self, index):
        # Return it
        return self.get_audio_text_pair(self.audiopaths_and_text[index])

    # Called to ask how many clips there are
    def __len__(self):
        # The number
        return len(self.audiopaths_and_text)


# PADDING TOOL for one speaker: makes all clips in a batch the same length
class TextAudioCollate():
    """ Zero-pads model inputs and targets
    """
    # Start
    def __init__(self, return_ids=False):
        # Also return the order?
        self.return_ids = return_ids

    # Called with a list of examples
    def __call__(self, batch):
        """Collate's training batch from normalized text and aduio
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized]
        """
        # Right zero-pad all one-hot text sequences to max input length
        # Sort the clips
        _, ids_sorted_decreasing = torch.sort(
            # By spectrogram length
            torch.LongTensor([x[1].size(1) for x in batch]),
            # Longest first
            dim=0, descending=True)

        # Longest text in the batch
        max_text_len = max([len(x[0]) for x in batch])
        # Longest spectrogram
        max_spec_len = max([x[1].size(1) for x in batch])
        # Longest audio
        max_wav_len = max([x[2].size(1) for x in batch])

        # Real text lengths
        text_lengths = torch.LongTensor(len(batch))
        # Real spectrogram lengths
        spec_lengths = torch.LongTensor(len(batch))
        # Real audio lengths
        wav_lengths = torch.LongTensor(len(batch))

        # Empty table for text
        text_padded = torch.LongTensor(len(batch), max_text_len)
        # Empty table for spectrograms
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        # Empty table for audio
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        # Fill with zeros
        text_padded.zero_()
        # Fill with zeros
        spec_padded.zero_()
        # Fill with zeros
        wav_padded.zero_()
        # Each clip
        for i in range(len(ids_sorted_decreasing)):
            # Take it in sorted order
            row = batch[ids_sorted_decreasing[i]]

            # Its text
            text = row[0]
            # Copy it into the table
            text_padded[i, :text.size(0)] = text
            # Note its length
            text_lengths[i] = text.size(0)

            # Its spectrogram
            spec = row[1]
            # Copy it
            spec_padded[i, :, :spec.size(1)] = spec
            # Note its length
            spec_lengths[i] = spec.size(1)

            # Its audio
            wav = row[2]
            # Copy it
            wav_padded[i, :, :wav.size(1)] = wav
            # Note its length
            wav_lengths[i] = wav.size(1)

        # If the order is wanted
        if self.return_ids:
            # Give it too
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, ids_sorted_decreasing
        # Give the padded batch
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths


"""Multi speaker version"""
# DATA READER for many speakers (same as above, plus the speaker number)
class TextAudioSpeakerLoader(torch.utils.data.Dataset):
    """
        1) loads audio, speaker_id, text pairs
        2) normalizes text and converts them to sequences of integers
        3) computes spectrograms from audio files.
    """
    # Start
    def __init__(self, audiopaths_sid_text, hparams):
        # Lines: audio path, speaker number, text
        self.audiopaths_sid_text = load_filepaths_and_text(audiopaths_sid_text)
        # How to clean text
        self.text_cleaners = hparams.text_cleaners
        # Largest wav value
        self.max_wav_value = hparams.max_wav_value
        # Sample rate
        self.sampling_rate = hparams.sampling_rate
        # FFT size
        self.filter_length  = hparams.filter_length
        # Step between frames
        self.hop_length     = hparams.hop_length
        # Window length
        self.win_length     = hparams.win_length
        self.sampling_rate  = hparams.sampling_rate
        # Spectrogram folder
        self.spec_cache_dir = getattr(hparams, "spec_cache_dir", None)

        # Already cleaned?
        self.cleaned_text = getattr(hparams, "cleaned_text", False)

        # Blank between characters?
        self.add_blank = hparams.add_blank
        # Shortest text
        self.min_text_len = getattr(hparams, "min_text_len", 1)
        # Longest text
        self.max_text_len = getattr(hparams, "max_text_len", 190)

        # Fixed random start
        random.seed(1234)
        # Mix
        random.shuffle(self.audiopaths_sid_text)
        # Filter
        self._filter()

    # Keeps good clips
    def _filter(self):
        """
        Filter text & store spec lengths
        """
        # Store spectrogram lengths for Bucketing
        # wav_length ~= file_size / (wav_channels * Bytes per dim) = file_size / (1 * 2)
        # spec_length = wav_length // hop_length

        # New list
        audiopaths_sid_text_new = []
        # Lengths
        lengths = []
        # Each clip
        for audiopath, sid, text in self.audiopaths_sid_text:
            # The audio must exist
            if not os.path.isfile(audiopath):
                # Stop if not
                raise FileNotFoundError(f"Audio file in filelist does not exist: {audiopath}")
            # Keep if the text length is allowed
            if self.min_text_len <= len(text) and len(text) <= self.max_text_len:
                # Add it
                audiopaths_sid_text_new.append([audiopath, sid, text])
                # Estimate the frames
                lengths.append(os.path.getsize(audiopath) // (2 * self.hop_length))
        # Save the list
        self.audiopaths_sid_text = audiopaths_sid_text_new
        # Save the lengths
        self.lengths = lengths

    # Gets one example
    def get_audio_text_speaker_pair(self, audiopath_sid_text):
        # separate filename, speaker_id and text
        # Split the line
        audiopath, sid, text = audiopath_sid_text[0], audiopath_sid_text[1], audiopath_sid_text[2]
        # Text into numbers
        text = self.get_text(text)
        # Sound and spectrogram
        spec, wav = self.get_audio(audiopath)
        # Speaker number
        sid = self.get_sid(sid)
        # Give all four
        return (text, spec, wav, sid)

    # Loads the sound and spectrogram
    def get_audio(self, filename):
        # Load the audio
        audio_norm = _prepare_audio_tensor(filename, self.max_wav_value, self.sampling_rate)
        # Where the spectrogram is saved
        spec_filename = _spectrogram_cache_path(filename, self.spec_cache_dir)
        # If saved before
        if os.path.exists(spec_filename):
            # Load it
            spec = torch.load(spec_filename, map_location='cpu', weights_only=True)
        # Otherwise
        else:
            # Calculate it
            spec = spectrogram_torch(audio_norm, self.filter_length,
                self.sampling_rate, self.hop_length, self.win_length,
                center=False)
            # Remove the extra size
            spec = torch.squeeze(spec, 0)
            # Save it
            torch.save(spec, spec_filename)
        # Give both back
        return spec, audio_norm

    # Text into numbers
    def get_text(self, text):
        # If already cleaned
        if self.cleaned_text:
            # Just convert
            text_norm = cleaned_text_to_sequence(text)
        # Otherwise
        else:
            # Clean, then convert
            text_norm = text_to_sequence(text, self.text_cleaners)
        # If blanks are wanted
        if self.add_blank:
            # Put 0 between numbers
            text_norm = commons.intersperse(text_norm, 0)
        # PyTorch list
        text_norm = torch.LongTensor(text_norm)
        # Give it back
        return text_norm

    # Speaker number
    def get_sid(self, sid):
        # Make it a PyTorch number
        sid = torch.LongTensor([int(sid)])
        # Give it back
        return sid

    # One example
    def __getitem__(self, index):
        # Return it
        return self.get_audio_text_speaker_pair(self.audiopaths_sid_text[index])

    # How many
    def __len__(self):
        # The number
        return len(self.audiopaths_sid_text)


# PADDING TOOL for many speakers
class TextAudioSpeakerCollate():
    """ Zero-pads model inputs and targets
    """
    # Start
    def __init__(self, return_ids=False):
        # Also return the order?
        self.return_ids = return_ids

    # Called with a list of examples
    def __call__(self, batch):
        """Collate's training batch from normalized text, audio and speaker identities
        PARAMS
        ------
        batch: [text_normalized, spec_normalized, wav_normalized, sid]
        """
        # Right zero-pad all one-hot text sequences to max input length
        # Sort
        _, ids_sorted_decreasing = torch.sort(
            # By spectrogram length
            torch.LongTensor([x[1].size(1) for x in batch]),
            # Longest first
            dim=0, descending=True)

        # Longest text
        max_text_len = max([len(x[0]) for x in batch])
        # Longest spectrogram
        max_spec_len = max([x[1].size(1) for x in batch])
        # Longest audio
        max_wav_len = max([x[2].size(1) for x in batch])

        # Text lengths
        text_lengths = torch.LongTensor(len(batch))
        # Spectrogram lengths
        spec_lengths = torch.LongTensor(len(batch))
        # Audio lengths
        wav_lengths = torch.LongTensor(len(batch))
        # Speaker numbers
        sid = torch.LongTensor(len(batch))

        # Empty text table
        text_padded = torch.LongTensor(len(batch), max_text_len)
        # Empty spectrogram table
        spec_padded = torch.FloatTensor(len(batch), batch[0][1].size(0), max_spec_len)
        # Empty audio table
        wav_padded = torch.FloatTensor(len(batch), 1, max_wav_len)
        # Zeros
        text_padded.zero_()
        # Zeros
        spec_padded.zero_()
        # Zeros
        wav_padded.zero_()
        # Each clip
        for i in range(len(ids_sorted_decreasing)):
            # In sorted order
            row = batch[ids_sorted_decreasing[i]]

            # Text
            text = row[0]
            # Copy
            text_padded[i, :text.size(0)] = text
            # Length
            text_lengths[i] = text.size(0)

            # Spectrogram
            spec = row[1]
            # Copy
            spec_padded[i, :, :spec.size(1)] = spec
            # Length
            spec_lengths[i] = spec.size(1)

            # Audio
            wav = row[2]
            # Copy
            wav_padded[i, :, :wav.size(1)] = wav
            # Length
            wav_lengths[i] = wav.size(1)

            # Speaker
            sid[i] = row[3]

        # If the order is wanted
        if self.return_ids:
            # Give it too
            return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid, ids_sorted_decreasing
        # Give the padded batch
        return text_padded, text_lengths, spec_padded, spec_lengths, wav_padded, wav_lengths, sid


# BATCH MAKER: puts clips of similar length together, so less padding is needed
class DistributedBucketSampler(torch.utils.data.distributed.DistributedSampler):
    """
    Maintain similar input lengths in a batch.
    Length groups are specified by boundaries.
    Ex) boundaries = [b1, b2, b3] -> any batch is included either {x | b1 < length(x) <=b2} or {x | b2 < length(x) <= b3}.
  
    It removes samples which are not included in the boundaries.
    Ex) boundaries = [b1, b2, b3] -> any x s.t. length(x) <= b1 or length(x) > b3 are discarded.
    """
    # Start: data, batch size and length limits
    def __init__(self, dataset, batch_size, boundaries, num_replicas=None, rank=None, shuffle=True):
        # Set up the parent class (shares data between GPUs)
        super().__init__(dataset, num_replicas=num_replicas, rank=rank, shuffle=shuffle)
        # Length of every clip
        self.lengths = dataset.lengths
        # Clips per batch
        self.batch_size = batch_size
        # Length limits
        self.boundaries = boundaries
  
        # Put the clips into length groups
        self.buckets, self.num_samples_per_bucket = self._create_buckets()
        # Total number
        self.total_size = sum(self.num_samples_per_bucket)
        # Number for each GPU
        self.num_samples = self.total_size // self.num_replicas
  
    # Makes the groups
    def _create_buckets(self):
        # One empty list per group
        buckets = [[] for _ in range(len(self.boundaries) - 1)]
        # Each clip
        for i in range(len(self.lengths)):
            # Its length
            length = self.lengths[i]
            # Find its group
            idx_bucket = self._bisect(length)
            # If it fits a group
            if idx_bucket != -1:
                # Put it there
                buckets[idx_bucket].append(i)
  
        # Go through the groups backwards
        for i in range(len(buckets) - 1, -1, -1):
            # If a group is empty
            if len(buckets[i]) == 0:
                # Remove it
                buckets.pop(i)
                # And its limit
                self.boundaries.pop(i + 1)

        # If nothing is left
        if not buckets:
            # Stop with an error
            raise ValueError(
                f"No samples matched DistributedBucketSampler boundaries {self.boundaries}."
            )
  
        # How many clips each group gives
        num_samples_per_bucket = []
        # Each group
        for i in range(len(buckets)):
            # Its size
            len_bucket = len(buckets[i])
            # Clips needed for one step on all GPUs
            total_batch_size = self.num_replicas * self.batch_size
            # How many extra are needed to fill the last batch
            rem = (total_batch_size - (len_bucket % total_batch_size)) % total_batch_size
            # The new size
            num_samples_per_bucket.append(len_bucket + rem)
        # Give back
        return buckets, num_samples_per_bucket
  
    # Makes the batches of one epoch
    def __iter__(self):
      # deterministically shuffle based on epoch
      # A random generator
      g = torch.Generator()
      # Seeded with the epoch, so each epoch is different but repeatable
      g.manual_seed(self.epoch)
  
      # Order inside the groups
      indices = []
      # If mixing
      if self.shuffle:
          # Each group
          for bucket in self.buckets:
              # Random order
              indices.append(torch.randperm(len(bucket), generator=g).tolist())
      # Otherwise
      else:
          # Each group
          for bucket in self.buckets:
              # Normal order
              indices.append(list(range(len(bucket))))
  
      # All batches
      batches = []
      # Each group
      for i in range(len(self.buckets)):
          # Its clips
          bucket = self.buckets[i]
          # Size
          len_bucket = len(bucket)
          # Its order
          ids_bucket = indices[i]
          # Wanted size
          num_samples_bucket = self.num_samples_per_bucket[i]
  
          # add extra samples to make it evenly divisible
          # Missing clips
          rem = num_samples_bucket - len_bucket
          # Repeat some clips to fill
          ids_bucket = ids_bucket + ids_bucket * (rem // len_bucket) + ids_bucket[:(rem % len_bucket)]
  
          # subsample
          # Take this GPU's share
          ids_bucket = ids_bucket[self.rank::self.num_replicas]
  
          # batching
          # Cut into batches
          for j in range(len(ids_bucket) // self.batch_size):
              # One batch
              batch = [bucket[idx] for idx in ids_bucket[j*self.batch_size:(j+1)*self.batch_size]]
              # Add it
              batches.append(batch)
  
      # If mixing
      if self.shuffle:
          # Random order of batches
          batch_ids = torch.randperm(len(batches), generator=g).tolist()
          # Apply it
          batches = [batches[i] for i in batch_ids]
      # Keep them
      self.batches = batches
  
      # Check the count
      assert len(self.batches) * self.batch_size == self.num_samples
      # Give them one by one
      return iter(self.batches)
  
    # Finds the length group of a clip (binary search)
    def _bisect(self, x, lo=0, hi=None):
      # First call
      if hi is None:
          # Last group
          hi = len(self.boundaries) - 1
  
      # If there is still a range
      if hi > lo:
          # Look in the middle
          mid = (hi + lo) // 2
          # If the length is in this group
          if self.boundaries[mid] < x and x <= self.boundaries[mid+1]:
              # Found
              return mid
          # If shorter
          elif x <= self.boundaries[mid]:
              # Search the left side
              return self._bisect(x, lo, mid)
          # Otherwise
          else:
              # Search the right side
              return self._bisect(x, mid + 1, hi)
      # Nothing left
      else:
          # No group fits
          return -1

    # Number of batches
    def __len__(self):
        # Return it
        return self.num_samples // self.batch_size

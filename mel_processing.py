# Math
import math
# Computer tools
import os
# Random numbers
import random
# PyTorch
import torch
# Neural network blocks
from torch import nn
# Ready-made functions
import torch.nn.functional as F
# Data tools
import torch.utils.data
# NumPy
import numpy as np
# librosa: audio tools
import librosa
# librosa helpers
import librosa.util as librosa_util
# librosa helpers
from librosa.util import normalize, pad_center, tiny
# Window shapes
from scipy.signal import get_window
# Read wav files
from scipy.io.wavfile import read
# Makes the mel filter table
from librosa.filters import mel as librosa_mel_fn

# Largest value of 16 bit sound
MAX_WAV_VALUE = 32768.0


# Takes the logarithm, so quiet and loud sounds are both visible
def dynamic_range_compression_torch(x, C=1, clip_val=1e-5):
    """
    PARAMS
    ------
    C: compression factor
    """
    # Logarithm, never of a number below the limit
    return torch.log(torch.clamp(x, min=clip_val) * C)


# Normalizes loudness values
def spectral_normalize_torch(magnitudes):
    # Apply the logarithm
    output = dynamic_range_compression_torch(magnitudes)
    # Give it back
    return output


# Saved mel filters
mel_basis = {}
# Saved windows
hann_window = {}


# SOUND to SPECTROGRAM (which pitches, at which time)
def spectrogram_torch(y, n_fft, sampling_rate, hop_size, win_size, center=False):
    # If the sound is below -1
    if torch.min(y) < -1.:
        # Warn
        print('min value is ', torch.min(y))
    # If above 1
    if torch.max(y) > 1.:
        # Warn
        print('max value is ', torch.max(y))

    # Use the saved windows
    global hann_window
    # Name of the number type and device
    dtype_device = str(y.dtype) + '_' + str(y.device)
    # Name including the window size
    wnsize_dtype_device = str(win_size) + '_' + dtype_device
    # If not made yet
    if wnsize_dtype_device not in hann_window:
        # Make a Hann window (smooth edges)
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)

    # Mirror the edges so the frame count is right
    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft-hop_size)/2), int((n_fft-hop_size)/2)), mode='reflect')
    # Remove the extra size
    y = y.squeeze(1)

    # Short-time Fourier transform: split into short windows and find the pitches
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window[wnsize_dtype_device],
                      # No extra centering
                      center=center, pad_mode='reflect', normalized=False, onesided=True,
                      # Result has two parts per value
                      return_complex=True)

    # Keep only the strength of each pitch
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-6)
    # Give the spectrogram
    return spec


# SPECTROGRAM to MEL (pitches grouped the way human ears hear)
def spec_to_mel_torch(spec, n_fft, num_mels, sampling_rate, fmin, fmax):
    # Use the saved filters
    global mel_basis
    # Name of type and device
    dtype_device = str(spec.dtype) + '_' + str(spec.device)
    # Name including the top frequency
    fmax_dtype_device = str(fmax) + '_' + dtype_device
    # If not made yet
    if fmax_dtype_device not in mel_basis:
        # Make the mel filter table
        mel = librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels,
                             # Lowest and highest frequency
                             fmin=fmin, fmax=fmax)
        # Save it
        mel_basis[fmax_dtype_device] = torch.from_numpy(mel).to(dtype=spec.dtype, device=spec.device)
    # Apply the filters
    spec = torch.matmul(mel_basis[fmax_dtype_device], spec)
    # Logarithm
    spec = spectral_normalize_torch(spec)
    # Give the mel spectrogram
    return spec


# SOUND to MEL directly (both steps)
def mel_spectrogram_torch(y, n_fft, num_mels, sampling_rate, hop_size, win_size, fmin, fmax, center=False):
    # Check the range
    if torch.min(y) < -1.:
        # Warn
        print('min value is ', torch.min(y))
    # Check the range
    if torch.max(y) > 1.:
        # Warn
        print('max value is ', torch.max(y))

    # Use the saved tables
    global mel_basis, hann_window
    # Name of type and device
    dtype_device = str(y.dtype) + '_' + str(y.device)
    # Name for filters
    fmax_dtype_device = str(fmax) + '_' + dtype_device
    # Name for windows
    wnsize_dtype_device = str(win_size) + '_' + dtype_device
    # If no filter yet
    if fmax_dtype_device not in mel_basis:
        # Make it
        mel = librosa_mel_fn(sr=sampling_rate, n_fft=n_fft, n_mels=num_mels,
                             fmin=fmin, fmax=fmax)
        # Save it
        mel_basis[fmax_dtype_device] = torch.from_numpy(mel).to(dtype=y.dtype, device=y.device)
    # If no window yet
    if wnsize_dtype_device not in hann_window:
        # Make it
        hann_window[wnsize_dtype_device] = torch.hann_window(win_size).to(dtype=y.dtype, device=y.device)

    # Mirror the edges
    y = torch.nn.functional.pad(y.unsqueeze(1), (int((n_fft-hop_size)/2), int((n_fft-hop_size)/2)), mode='reflect')
    # Remove the extra size
    y = y.squeeze(1)

    # Fourier transform
    spec = torch.stft(y, n_fft, hop_length=hop_size, win_length=win_size, window=hann_window[wnsize_dtype_device],
                      center=center, pad_mode='reflect', normalized=False, onesided=True,
                      return_complex=True)

    # Strength of each pitch
    spec = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-6)

    # Group into mel bands
    spec = torch.matmul(mel_basis[fmax_dtype_device], spec)
    # Logarithm
    spec = spectral_normalize_torch(spec)

    # Give it back
    return spec

# Math
import math
# NumPy
import numpy as np
# PyTorch
import torch
# Neural network blocks
from torch import nn
# Ready-made functions
from torch.nn import functional as F


# Sets starting numbers for a layer
def init_weights(m, mean=0.0, std=0.01):
  # The layer type name
  classname = m.__class__.__name__
  # If it is a convolution
  if classname.find("Conv") != -1:
    # Small random numbers
    m.weight.data.normal_(mean, std)


# How much padding keeps the length the same
def get_padding(kernel_size, dilation=1):
  # The formula
  return int((kernel_size*dilation - dilation)/2)


# Helper to change the padding format
def convert_pad_shape(pad_shape):
  # Reverse the order
  l = pad_shape[::-1]
  # Flatten the list
  pad_shape = [item for sublist in l for item in sublist]
  # Give it back
  return pad_shape


# Puts an item between all items: [a,b] becomes [0,a,0,b,0]
def intersperse(lst, item):
  # A list of blanks
  result = [item] * (len(lst) * 2 + 1)
  # Put the real items in the odd places
  result[1::2] = lst
  # Give it back
  return result


# Cuts a piece from each example
def slice_segments(x, ids_str, segment_size=4):
  # Empty result of the piece size
  ret = torch.zeros_like(x[:, :, :segment_size])
  # Each example
  for i in range(x.size(0)):
    # Where it starts
    idx_str = ids_str[i]
    # Where it ends
    idx_end = idx_str + segment_size
    # Copy the piece
    ret[i] = x[i, :, idx_str:idx_end]
  # Give it back
  return ret


# Cuts a random piece from each example
def rand_slice_segments(x, x_lengths=None, segment_size=4):
  # Sizes
  b, d, t = x.size()
  # If no lengths are given
  if x_lengths is None:
    # Use the full length
    x_lengths = t
  # The latest possible start
  ids_str_max = x_lengths - segment_size + 1
  # A random start
  ids_str = (torch.rand([b]).to(device=x.device) * ids_str_max).to(dtype=torch.long)
  # Cut the piece
  ret = slice_segments(x, ids_str, segment_size)
  # Give the piece and where it started
  return ret, ids_str


# Mask so a position cannot see later ones
def subsequent_mask(length):
  # Lower triangle of ones
  mask = torch.tril(torch.ones(length, length)).unsqueeze(0).unsqueeze(0)
  # Give it back
  return mask


# Compile this function so it runs faster
@torch.jit.script
# The gate used in WN
def fused_add_tanh_sigmoid_multiply(input_a, input_b, n_channels):
  # Number of channels
  n_channels_int = n_channels[0]
  # Add the input and the extra information
  in_act = input_a + input_b
  # First half through tanh
  t_act = torch.tanh(in_act[:, :n_channels_int, :])
  # Second half through sigmoid (the gate)
  s_act = torch.sigmoid(in_act[:, n_channels_int:, :])
  # Multiply them
  acts = t_act * s_act
  # Give it back
  return acts


# Mask: True for real positions, False for padding
def sequence_mask(length, max_length=None):
  # If no maximum is given
  if max_length is None:
    # Use the longest
    max_length = length.max()
  # Count 0, 1, 2, ...
  x = torch.arange(max_length, dtype=length.dtype, device=length.device)
  # True while smaller than the real length
  return x.unsqueeze(0) < length.unsqueeze(1)


# Builds the alignment from the durations (inference)
def generate_path(duration, mask):
  """
  duration: [b, 1, t_x]
  mask: [b, 1, t_y, t_x]
  """
  # CPU or GPU
  device = duration.device
  
  # Sizes
  b, _, t_y, t_x = mask.shape
  # Running total of the durations
  cum_duration = torch.cumsum(duration, -1)
  
  # One line per letter
  cum_duration_flat = cum_duration.view(b * t_x)
  # Ones up to each letter's end frame
  path = sequence_mask(cum_duration_flat, t_y).to(mask.dtype)
  # Restore the shape
  path = path.view(b, t_x, t_y)
  # Remove the earlier letters' frames, so each letter keeps only its own
  path = path - F.pad(path, convert_pad_shape([[0, 0], [1, 0], [0, 0]]))[:, :-1]
  # Arrange and remove padding
  path = path.unsqueeze(1).transpose(2,3) * mask
  # Give the alignment
  return path


# Measures (and optionally limits) the size of the learning directions
def clip_grad_value_(parameters, clip_value, norm_type=2):
  # If one item was given
  if isinstance(parameters, torch.Tensor):
    # Make it a list
    parameters = [parameters]
  # Keep only those with a direction
  parameters = list(filter(lambda p: p.grad is not None, parameters))
  # Kind of size measure
  norm_type = float(norm_type)
  # If a limit is given
  if clip_value is not None:
    # Make it a number
    clip_value = float(clip_value)

  # Start the total
  total_norm = 0
  # Each set of numbers
  for p in parameters:
    # Size of its direction
    param_norm = p.grad.data.norm(norm_type)
    # Add it
    total_norm += param_norm.item() ** norm_type
    # If a limit is given
    if clip_value is not None:
      # Cut too-large values
      p.grad.data.clamp_(min=-clip_value, max=clip_value)
  # Finish the calculation
  total_norm = total_norm ** (1. / norm_type)
  # Give the size
  return total_norm

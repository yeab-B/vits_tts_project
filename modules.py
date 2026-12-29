# Copying
import copy
# Math
import math
# NumPy
import numpy as np
# SciPy
import scipy
# PyTorch
import torch
# Neural network blocks
from torch import nn
# Ready-made functions
from torch.nn import functional as F

# Convolution layers
from torch.nn import Conv1d, ConvTranspose1d, AvgPool1d, Conv2d
# Helps the numbers learn smoothly
from torch.nn.utils.parametrizations import weight_norm
# Removes that helper
from torch.nn.utils.parametrize import remove_parametrizations


# Removes weight normalization from a layer
def remove_weight_norm(module):
  remove_parametrizations(module, "weight")

# Project helpers
import commons
# Starting numbers and padding size
from commons import init_weights, get_padding
# Curved (spline) transform used by the duration predictor
from transforms import piecewise_rational_quadratic_transform


# How much of a negative value is kept
LRELU_SLOPE = 0.1


# Keeps the numbers balanced across channels
class LayerNorm(nn.Module):
  # Start
  def __init__(self, channels, eps=1e-5):
    super().__init__()
    self.channels = channels
    self.eps = eps

    # Learned multiply
    self.gamma = nn.Parameter(torch.ones(channels))
    # Learned add
    self.beta = nn.Parameter(torch.zeros(channels))

  # Run
  def forward(self, x):
    # Move channels to the end
    x = x.transpose(1, -1)
    # Balance them
    x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
    # Move back
    return x.transpose(1, -1)

 
# Light convolution block
class DDSConv(nn.Module):
  """
  Dialted and Depth-Separable Convolution
  """
  # Start
  def __init__(self, channels, kernel_size, n_layers, p_dropout=0.):
    super().__init__()
    self.channels = channels
    self.kernel_size = kernel_size
    self.n_layers = n_layers
    self.p_dropout = p_dropout

    # Randomly turn off some numbers
    self.drop = nn.Dropout(p_dropout)
    # Lists of layers
    self.convs_sep = nn.ModuleList()
    self.convs_1x1 = nn.ModuleList()
    self.norms_1 = nn.ModuleList()
    self.norms_2 = nn.ModuleList()
    # Each layer
    for i in range(n_layers):
      # Wider view each time
      dilation = kernel_size ** i
      # Keep the same length
      padding = (kernel_size * dilation - dilation) // 2
      # One convolution per channel
      self.convs_sep.append(nn.Conv1d(channels, channels, kernel_size, 
          groups=channels, dilation=dilation, padding=padding
      ))
      # Mixes the channels
      self.convs_1x1.append(nn.Conv1d(channels, channels, 1))
      self.norms_1.append(LayerNorm(channels))
      self.norms_2.append(LayerNorm(channels))

  # Run
  def forward(self, x, x_mask, g=None):
    # If extra information is given
    if g is not None:
      # Add it
      x = x + g
    # Each layer
    for i in range(self.n_layers):
      # Look at neighbours
      y = self.convs_sep[i](x * x_mask)
      # Balance
      y = self.norms_1[i](y)
      # Activation
      y = F.gelu(y)
      # Mix channels
      y = self.convs_1x1[i](y)
      # Balance
      y = self.norms_2[i](y)
      # Activation
      y = F.gelu(y)
      # Dropout
      y = self.drop(y)
      # Add to the input (shortcut)
      x = x + y
    # Give back without padding
    return x * x_mask


# WN: the main network inside the posterior encoder and the flow
class WN(torch.nn.Module):
  # Start
  def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=0, p_dropout=0):
    super(WN, self).__init__()
    # The kernel size must be odd
    assert(kernel_size % 2 == 1)
    self.hidden_channels =hidden_channels
    self.kernel_size = kernel_size,
    self.dilation_rate = dilation_rate
    self.n_layers = n_layers
    self.gin_channels = gin_channels
    self.p_dropout = p_dropout

    # Convolution layers
    self.in_layers = torch.nn.ModuleList()
    # Shortcut layers
    self.res_skip_layers = torch.nn.ModuleList()
    self.drop = nn.Dropout(p_dropout)

    # If there is a speaker voice
    if gin_channels != 0:
      # Layer for the voice
      cond_layer = torch.nn.Conv1d(gin_channels, 2*hidden_channels*n_layers, 1)
      self.cond_layer = weight_norm(cond_layer, name='weight')

    # Each layer
    for i in range(n_layers):
      # How wide it looks
      dilation = dilation_rate ** i
      # Keep the same length
      padding = int((kernel_size * dilation - dilation) / 2)
      # A convolution with double output (for the gate)
      in_layer = torch.nn.Conv1d(hidden_channels, 2*hidden_channels, kernel_size,
                                 dilation=dilation, padding=padding)
      in_layer = weight_norm(in_layer, name='weight')
      self.in_layers.append(in_layer)

      # last one is not necessary
      # All layers except the last
      if i < n_layers - 1:
        # Make two halves: shortcut and output
        res_skip_channels = 2 * hidden_channels
      # The last layer
      else:
        # Only output
        res_skip_channels = hidden_channels

      # Small mixing layer
      res_skip_layer = torch.nn.Conv1d(hidden_channels, res_skip_channels, 1)
      res_skip_layer = weight_norm(res_skip_layer, name='weight')
      self.res_skip_layers.append(res_skip_layer)

  # Run
  def forward(self, x, x_mask, g=None, **kwargs):
    # Start the output at zero
    output = torch.zeros_like(x)
    n_channels_tensor = torch.IntTensor([self.hidden_channels])

    # With a speaker voice
    if g is not None:
      # Prepare it
      g = self.cond_layer(g)

    # Each layer
    for i in range(self.n_layers):
      # Convolution
      x_in = self.in_layers[i](x)
      # With a voice
      if g is not None:
        # Take the part for this layer
        cond_offset = i * 2 * self.hidden_channels
        g_l = g[:,cond_offset:cond_offset+2*self.hidden_channels,:]
      else:
        # Without: zeros
        g_l = torch.zeros_like(x_in)

      # Gate: tanh times sigmoid decides what passes
      acts = commons.fused_add_tanh_sigmoid_multiply(
          x_in,
          g_l,
          n_channels_tensor)
      # Dropout
      acts = self.drop(acts)

      # Mixing
      res_skip_acts = self.res_skip_layers[i](acts)
      # All except the last layer
      if i < self.n_layers - 1:
        # First half goes back to x
        res_acts = res_skip_acts[:,:self.hidden_channels,:]
        # Add the shortcut
        x = (x + res_acts) * x_mask
        # Second half goes to the output
        output = output + res_skip_acts[:,self.hidden_channels:,:]
      # Last layer
      else:
        # Add everything to the output
        output = output + res_skip_acts
    # Give the output
    return output * x_mask

  # Used after training
  def remove_weight_norm(self):
    if self.gin_channels != 0:
      remove_weight_norm(self.cond_layer)
    for l in self.in_layers:
      remove_weight_norm(l)
    for l in self.res_skip_layers:
      remove_weight_norm(l)


# Residual block of the decoder (bigger kind)
class ResBlock1(torch.nn.Module):
    # Start
    def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
        super(ResBlock1, self).__init__()
        # Three convolutions with wider and wider view
        self.convs1 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2],
                               padding=get_padding(kernel_size, dilation[2])))
        ])
        # Set starting numbers
        self.convs1.apply(init_weights)

        # Three normal convolutions
        self.convs2 = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1,
                               padding=get_padding(kernel_size, 1)))
        ])
        self.convs2.apply(init_weights)

    # Run
    def forward(self, x, x_mask=None):
        # Each pair
        for c1, c2 in zip(self.convs1, self.convs2):
            # Activation
            xt = F.leaky_relu(x, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            # Wide convolution
            xt = c1(xt)
            # Activation
            xt = F.leaky_relu(xt, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            # Normal convolution
            xt = c2(xt)
            # Add the shortcut
            x = xt + x
        if x_mask is not None:
            x = x * x_mask
        # Give back
        return x

    # Used after training
    def remove_weight_norm(self):
        for l in self.convs1:
            remove_weight_norm(l)
        for l in self.convs2:
            remove_weight_norm(l)


# Residual block, smaller kind
class ResBlock2(torch.nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=(1, 3)):
        super(ResBlock2, self).__init__()
        # Two convolutions
        self.convs = nn.ModuleList([
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0],
                               padding=get_padding(kernel_size, dilation[0]))),
            weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1],
                               padding=get_padding(kernel_size, dilation[1])))
        ])
        self.convs.apply(init_weights)

    # Run
    def forward(self, x, x_mask=None):
        # Each one
        for c in self.convs:
            # Activation
            xt = F.leaky_relu(x, LRELU_SLOPE)
            if x_mask is not None:
                xt = xt * x_mask
            # Convolution
            xt = c(xt)
            # Shortcut
            x = xt + x
        if x_mask is not None:
            x = x * x_mask
        # Give back
        return x

    def remove_weight_norm(self):
        for l in self.convs:
            remove_weight_norm(l)


# FLOW STEP: logarithm
class Log(nn.Module):
  def forward(self, x, x_mask, reverse=False, **kwargs):
    # Forward
    if not reverse:
      # Take the logarithm
      y = torch.log(torch.clamp_min(x, 1e-5)) * x_mask
      # How much it stretched
      logdet = torch.sum(-y, [1, 2])
      return y, logdet
    # Backward
    else:
      # Undo it
      x = torch.exp(x) * x_mask
      return x
    

# FLOW STEP: swap the two halves, so both get changed
class Flip(nn.Module):
  def forward(self, x, *args, reverse=False, **kwargs):
    # Flip the channel order
    x = torch.flip(x, [1])
    # Forward
    if not reverse:
      # Swapping does not stretch anything
      logdet = torch.zeros(x.size(0)).to(dtype=x.dtype, device=x.device)
      return x, logdet
    # Backward
    else:
      # Just give it back
      return x


# FLOW STEP: multiply and add
class ElementwiseAffine(nn.Module):
  def __init__(self, channels):
    super().__init__()
    self.channels = channels
    # Learned add
    self.m = nn.Parameter(torch.zeros(channels,1))
    # Learned multiply (stored as a logarithm)
    self.logs = nn.Parameter(torch.zeros(channels,1))

  # Run
  def forward(self, x, x_mask, reverse=False, **kwargs):
    # Forward
    if not reverse:
      # Multiply and add
      y = self.m + torch.exp(self.logs) * x
      y = y * x_mask
      # How much it stretched
      logdet = torch.sum(self.logs * x_mask, [1,2])
      return y, logdet
    # Backward
    else:
      # Subtract and divide: the exact opposite
      x = (x - self.m) * torch.exp(-self.logs) * x_mask
      return x


# FLOW STEP: half of the numbers is shifted, using the other half
class ResidualCouplingLayer(nn.Module):
  # Start
  def __init__(self,
      channels,
      hidden_channels,
      kernel_size,
      dilation_rate,
      n_layers,
      p_dropout=0,
      gin_channels=0,
      mean_only=False):
    # The number of channels must be even
    assert channels % 2 == 0, "channels should be divisible by 2"
    super().__init__()
    self.channels = channels
    self.hidden_channels = hidden_channels
    self.kernel_size = kernel_size
    self.dilation_rate = dilation_rate
    self.n_layers = n_layers
    # Half of them
    self.half_channels = channels // 2
    # True means only shift, no multiply
    self.mean_only = mean_only

    # Input layer
    self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
    # Main network
    self.enc = WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
    # Output layer: the shift
    self.post = nn.Conv1d(hidden_channels, self.half_channels * (2 - mean_only), 1)
    # Starts at zero, so at the beginning nothing changes
    self.post.weight.data.zero_()
    self.post.bias.data.zero_()

  # Run
  def forward(self, x, x_mask, g=None, reverse=False):
    # Split in two halves
    x0, x1 = torch.split(x, [self.half_channels]*2, 1)
    # Look at the first half
    h = self.pre(x0) * x_mask
    # Think about it
    h = self.enc(h, x_mask, g=g)
    # Make the shift
    stats = self.post(h) * x_mask
    # If it also multiplies
    if not self.mean_only:
      m, logs = torch.split(stats, [self.half_channels]*2, 1)
    # Only shift
    else:
      # The shift
      m = stats
      # Multiply by 1
      logs = torch.zeros_like(m)

    # Forward (training)
    if not reverse:
      # ADD the shift to the second half
      x1 = m + x1 * torch.exp(logs) * x_mask
      # Join again
      x = torch.cat([x0, x1], 1)
      # How much it stretched
      logdet = torch.sum(logs, [1,2])
      return x, logdet
    # Backward (inference)
    else:
      # SUBTRACT the shift: the exact opposite
      x1 = (x1 - m) * torch.exp(-logs) * x_mask
      # Join again
      x = torch.cat([x0, x1], 1)
      # Give back
      return x


# FLOW STEP with a curve, used by the duration predictor
class ConvFlow(nn.Module):
  # Start
  def __init__(self, in_channels, filter_channels, kernel_size, n_layers, num_bins=10, tail_bound=5.0):
    super().__init__()
    self.in_channels = in_channels
    self.filter_channels = filter_channels
    self.kernel_size = kernel_size
    self.n_layers = n_layers
    self.num_bins = num_bins
    self.tail_bound = tail_bound
    self.half_channels = in_channels // 2

    # Input layer
    self.pre = nn.Conv1d(self.half_channels, filter_channels, 1)
    # Small convolutions
    self.convs = DDSConv(filter_channels, kernel_size, n_layers, p_dropout=0.)
    # Output: the shape of the curve
    self.proj = nn.Conv1d(filter_channels, self.half_channels * (num_bins * 3 - 1), 1)
    # Start at zero
    self.proj.weight.data.zero_()
    self.proj.bias.data.zero_()

  # Run
  def forward(self, x, x_mask, g=None, reverse=False):
    # Split in halves
    x0, x1 = torch.split(x, [self.half_channels]*2, 1)
    # Look at the first half
    h = self.pre(x0)
    h = self.convs(h, x_mask, g=g)
    # Shape numbers
    h = self.proj(h) * x_mask

    # Sizes
    b, c, t = x0.shape
    # Arrange them
    h = h.reshape(b, c, -1, t).permute(0, 1, 3, 2) # [b, cx?, t] -> [b, c, t, ?]

    # Widths of the curve pieces
    unnormalized_widths = h[..., :self.num_bins] / math.sqrt(self.filter_channels)
    # Heights
    unnormalized_heights = h[..., self.num_bins:2*self.num_bins] / math.sqrt(self.filter_channels)
    # Slopes
    unnormalized_derivatives = h[..., 2 * self.num_bins:]

    # Apply the curve to the second half
    x1, logabsdet = piecewise_rational_quadratic_transform(x1,
        unnormalized_widths,
        unnormalized_heights,
        unnormalized_derivatives,
        inverse=reverse,
        tails='linear',
        tail_bound=self.tail_bound
    )

    # Join the halves
    x = torch.cat([x0, x1], 1) * x_mask
    # How much it stretched
    logdet = torch.sum(logabsdet * x_mask, [1,2])
    # Forward
    if not reverse:
        return x, logdet
    # Backward
    else:
        return x

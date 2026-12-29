# copy: copying objects
import copy
# math functions
import math
# PyTorch
import torch
# nn: building blocks of neural networks
from torch import nn
# F: ready-made functions
from torch.nn import functional as F

# Project helpers
import commons
# Project building blocks (flows, residual blocks)
import modules
# The attention (transformer) encoder
import attentions
# Monotonic Alignment Search: which letter belongs to which frame
import monotonic_align

# Convolution layers: they look at a few neighbours at a time
from torch.nn import Conv1d, ConvTranspose1d, AvgPool1d, Conv2d
# Keeps the judge's numbers stable
from torch.nn.utils import spectral_norm
# Helps the numbers learn smoothly
from torch.nn.utils.parametrizations import weight_norm
# Removes that helper after training
from torch.nn.utils.parametrize import remove_parametrizations


# Small function that removes weight normalization
def remove_weight_norm(module):
  # Remove it from the "weight" of the module
  remove_parametrizations(module, "weight")
# Helpers to set starting numbers and padding size
from commons import init_weights, get_padding


# DURATION PREDICTOR (random kind): guesses how long each letter lasts
class StochasticDurationPredictor(nn.Module):
  # Settings: sizes, dropout, number of flow steps, speaker code size
  def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, n_flows=4, gin_channels=0):
    # Set up the parent class
    super().__init__()
    # Use the same size as the input
    filter_channels = in_channels # it needs to be removed from future version.
    # Keep the settings
    self.in_channels = in_channels
    self.filter_channels = filter_channels
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.n_flows = n_flows
    self.gin_channels = gin_channels

    # A flow step that takes the logarithm
    self.log_flow = modules.Log()
    # List of flow steps
    self.flows = nn.ModuleList()
    # First step: simple add and scale
    self.flows.append(modules.ElementwiseAffine(2))
    # Repeat n_flows times
    for i in range(n_flows):
      # Add a flow step that changes half of the numbers
      self.flows.append(modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3))
      # Then swap the halves
      self.flows.append(modules.Flip())

    # The layers below are used only in training: they look at the real duration
    self.post_pre = nn.Conv1d(1, filter_channels, 1)
    self.post_proj = nn.Conv1d(filter_channels, filter_channels, 1)
    self.post_convs = modules.DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
    self.post_flows = nn.ModuleList()
    self.post_flows.append(modules.ElementwiseAffine(2))
    # Four flow steps for the real duration
    for i in range(4):
      self.post_flows.append(modules.ConvFlow(2, filter_channels, kernel_size, n_layers=3))
      self.post_flows.append(modules.Flip())

    # Input layer for the text information
    self.pre = nn.Conv1d(in_channels, filter_channels, 1)
    # Output layer
    self.proj = nn.Conv1d(filter_channels, filter_channels, 1)
    # Several small convolutions
    self.convs = modules.DDSConv(filter_channels, kernel_size, n_layers=3, p_dropout=p_dropout)
    # If there are many speakers
    if gin_channels != 0:
      # Layer that adds the speaker voice
      self.cond = nn.Conv1d(gin_channels, filter_channels, 1)

  # x: text info, w: real duration, reverse=True means inference
  def forward(self, x, x_mask, w=None, g=None, reverse=False, noise_scale=1.0):
    # Do not let this part change the text encoder
    x = torch.detach(x)
    # Input layer
    x = self.pre(x)
    # If there is a speaker voice
    if g is not None:
      g = torch.detach(g)
      # Add it to the text information
      x = x + self.cond(g)
    # Look at neighbouring letters
    x = self.convs(x, x_mask)
    # Output layer; ignore padding
    x = self.proj(x) * x_mask

    # TRAINING direction
    if not reverse:
      # Use the flow steps in normal order
      flows = self.flows
      # The real duration is needed
      assert w is not None

      # Running total of how much the flow stretched the numbers
      logdet_tot_q = 0 
      # Look at the real duration
      h_w = self.post_pre(w)
      h_w = self.post_convs(h_w, x_mask)
      h_w = self.post_proj(h_w) * x_mask
      # Random noise
      e_q = torch.randn(w.size(0), 2, w.size(2)).to(device=x.device, dtype=x.dtype) * x_mask
      # Start from the noise
      z_q = e_q
      # Pass it through the flow steps
      for flow in self.post_flows:
        # One step
        z_q, logdet_q = flow(z_q, x_mask, g=(x + h_w))
        # Add up the stretching
        logdet_tot_q += logdet_q
      # Split into two parts
      z_u, z1 = torch.split(z_q, [1, 1], 1) 
      # A value between 0 and 1
      u = torch.sigmoid(z_u) * x_mask
      # Make the whole-number duration into a smooth number
      z0 = (w - u) * x_mask
      # Count the stretching of this change too
      logdet_tot_q += torch.sum((F.logsigmoid(z_u) + F.logsigmoid(-z_u)) * x_mask, [1,2])
      # How likely this noise was
      logq = torch.sum(-0.5 * (math.log(2*math.pi) + (e_q**2)) * x_mask, [1,2]) - logdet_tot_q

      logdet_tot = 0
      # Take the logarithm of the duration
      z0, logdet = self.log_flow(z0, x_mask)
      logdet_tot += logdet
      # Join the two parts again
      z = torch.cat([z0, z1], 1)
      # Pass through the main flow steps
      for flow in flows:
        # One step
        z, logdet = flow(z, x_mask, g=x, reverse=reverse)
        # Add up the stretching
        logdet_tot = logdet_tot + logdet
      # How far the result is from simple noise
      nll = torch.sum(0.5 * (math.log(2*math.pi) + (z**2)) * x_mask, [1,2]) - logdet_tot
      # This is the duration mistake for each sentence
      return nll + logq # [b]
    # INFERENCE direction
    else:
      # Use the flow steps backwards
      flows = list(reversed(self.flows))
      # Skip one step that is not needed
      flows = flows[:-2] + [flows[-1]] # remove a useless vflow
      # Start from random noise
      z = torch.randn(x.size(0), 2, x.size(2)).to(device=x.device, dtype=x.dtype) * noise_scale
      # Pass it backwards through the steps
      for flow in flows:
        # One step
        z = flow(z, x_mask, g=x, reverse=reverse)
      # The first part is the answer
      z0, z1 = torch.split(z, [1, 1], 1)
      # The logarithm of the duration of each letter
      logw = z0
      return logw


# DURATION PREDICTOR (simple kind, not used by default)
class DurationPredictor(nn.Module):
  # Settings
  def __init__(self, in_channels, filter_channels, kernel_size, p_dropout, gin_channels=0):
    super().__init__()

    self.in_channels = in_channels
    self.filter_channels = filter_channels
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.gin_channels = gin_channels

    # Randomly turns off some numbers to avoid memorising
    self.drop = nn.Dropout(p_dropout)
    # First convolution
    self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size, padding=kernel_size//2)
    # Keeps the numbers balanced
    self.norm_1 = modules.LayerNorm(filter_channels)
    # Second convolution
    self.conv_2 = nn.Conv1d(filter_channels, filter_channels, kernel_size, padding=kernel_size//2)
    # Balance again
    self.norm_2 = modules.LayerNorm(filter_channels)
    # Makes one number for each letter
    self.proj = nn.Conv1d(filter_channels, 1, 1)

    # If there are many speakers
    if gin_channels != 0:
      # Speaker voice layer
      self.cond = nn.Conv1d(gin_channels, in_channels, 1)

  # Run it
  def forward(self, x, x_mask, g=None):
    # Do not change the text encoder
    x = torch.detach(x)
    if g is not None:
      g = torch.detach(g)
      x = x + self.cond(g)
    # First convolution
    x = self.conv_1(x * x_mask)
    # Keep only positive values
    x = torch.relu(x)
    x = self.norm_1(x)
    x = self.drop(x)
    x = self.conv_2(x * x_mask)
    x = torch.relu(x)
    x = self.norm_2(x)
    x = self.drop(x)
    # One number per letter
    x = self.proj(x * x_mask)
    # Give it back without padding
    return x * x_mask


# TEXT ENCODER: turns letters into information, plus a guess of the sound
class TextEncoder(nn.Module):
  # Settings
  def __init__(self,
      n_vocab,
      out_channels,
      hidden_channels,
      filter_channels,
      n_heads,
      n_layers,
      kernel_size,
      p_dropout):
    super().__init__()
    self.n_vocab = n_vocab
    self.out_channels = out_channels
    self.hidden_channels = hidden_channels
    self.filter_channels = filter_channels
    self.n_heads = n_heads
    self.n_layers = n_layers
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout

    # A list of numbers for every character
    self.emb = nn.Embedding(n_vocab, hidden_channels)
    # Start them as small random numbers
    nn.init.normal_(self.emb.weight, 0.0, hidden_channels**-0.5)

    # Transformer: every letter looks at the other letters
    self.encoder = attentions.Encoder(
      hidden_channels,
      filter_channels,
      n_heads,
      n_layers,
      kernel_size,
      p_dropout)
    # Projection: makes the average (m) and spread (logs)
    self.proj= nn.Conv1d(hidden_channels, out_channels * 2, 1)

  # x: letter numbers, x_lengths: real length of each sentence
  def forward(self, x, x_lengths):
    # Letter numbers become vectors
    x = self.emb(x) * math.sqrt(self.hidden_channels) # [b, t, h]
    # Change the order of the sizes
    x = torch.transpose(x, 1, -1) # [b, h, t]
    # Mask: 1 for real letters, 0 for padding
    x_mask = torch.unsqueeze(commons.sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)

    # The transformer
    x = self.encoder(x * x_mask, x_mask)
    # Projection
    stats = self.proj(x) * x_mask

    # Split into average and spread: the text guess (prior)
    m, logs = torch.split(stats, self.out_channels, dim=1)
    # Give back the text info, the guess and the mask
    return x, m, logs, x_mask


# NORMALIZING FLOW: changes the sound code so it matches the text guess
class ResidualCouplingBlock(nn.Module):
  # Settings
  def __init__(self,
      channels,
      hidden_channels,
      kernel_size,
      dilation_rate,
      n_layers,
      n_flows=4,
      gin_channels=0):
    super().__init__()
    self.channels = channels
    self.hidden_channels = hidden_channels
    self.kernel_size = kernel_size
    self.dilation_rate = dilation_rate
    self.n_layers = n_layers
    self.n_flows = n_flows
    self.gin_channels = gin_channels

    # List of flow steps
    self.flows = nn.ModuleList()
    # Four times
    for i in range(n_flows):
      # A step that shifts half of the numbers using the other half
      self.flows.append(modules.ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels, mean_only=True))
      # Then swap the halves
      self.flows.append(modules.Flip())

  # reverse=False in training, True in inference
  def forward(self, x, x_mask, g=None, reverse=False):
    # Forward
    if not reverse:
      # Each step in order
      for flow in self.flows:
        # Change the numbers
        x, _ = flow(x, x_mask, g=g, reverse=reverse)
    # Backward
    else:
      # Each step in the opposite order
      for flow in reversed(self.flows):
        # Undo the change
        x = flow(x, x_mask, g=g, reverse=reverse)
    # The changed numbers
    return x


# POSTERIOR ENCODER: listens to the real audio (training only)
class PosteriorEncoder(nn.Module):
  # Settings
  def __init__(self,
      in_channels,
      out_channels,
      hidden_channels,
      kernel_size,
      dilation_rate,
      n_layers,
      gin_channels=0):
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.hidden_channels = hidden_channels
    self.kernel_size = kernel_size
    self.dilation_rate = dilation_rate
    self.n_layers = n_layers
    self.gin_channels = gin_channels

    # Input layer for the spectrogram
    self.pre = nn.Conv1d(in_channels, hidden_channels, 1)
    # Sixteen layers of wide-view convolutions
    self.enc = modules.WN(hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels)
    # Projection to average and spread
    self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

  # x: real spectrogram
  def forward(self, x, x_lengths, g=None):
    # Mask for real frames
    x_mask = torch.unsqueeze(commons.sequence_mask(x_lengths, x.size(2)), 1).to(x.dtype)
    # Input layer
    x = self.pre(x) * x_mask
    # Main layers
    x = self.enc(x, x_mask, g=g)
    # Make average and spread
    stats = self.proj(x) * x_mask
    # Split them
    m, logs = torch.split(stats, self.out_channels, dim=1)
    # Pick the sound code z: average plus random noise times spread
    z = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
    # Give back z, average, spread and mask
    return z, m, logs, x_mask


# DECODER (HiFi-GAN): turns the sound code into real sound
class Generator(torch.nn.Module):
    # Settings
    def __init__(self, initial_channel, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels=0):
        super(Generator, self).__init__()
        # How many residual blocks per step
        self.num_kernels = len(resblock_kernel_sizes)
        # How many stretching steps
        self.num_upsamples = len(upsample_rates)
        # First layer
        self.conv_pre = Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
        # Choose the kind of residual block
        resblock = modules.ResBlock1 if resblock == '1' else modules.ResBlock2

        # List of stretching layers
        self.ups = nn.ModuleList()
        # For each step
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            # A layer that makes the signal longer
            self.ups.append(weight_norm(
                ConvTranspose1d(upsample_initial_channel//(2**i), upsample_initial_channel//(2**(i+1)),
                                k, u, padding=(k-u)//2)))

        # List of blocks that add fine detail
        self.resblocks = nn.ModuleList()
        # For each stretching step
        for i in range(len(self.ups)):
            # Number of channels here
            ch = upsample_initial_channel//(2**(i+1))
            # For each kernel size
            for j, (k, d) in enumerate(zip(resblock_kernel_sizes, resblock_dilation_sizes)):
                # Add a block
                self.resblocks.append(resblock(ch, k, d))

        # Last layer: one channel of sound
        self.conv_post = Conv1d(ch, 1, 7, 1, padding=3, bias=False)
        # Set the starting numbers
        self.ups.apply(init_weights)

        # If there are many speakers
        if gin_channels != 0:
            # Speaker voice layer
            self.cond = nn.Conv1d(gin_channels, upsample_initial_channel, 1)

    # x: sound code, g: speaker voice
    def forward(self, x, g=None):
        # First layer
        x = self.conv_pre(x)
        # With a speaker
        if g is not None:
          # Add the voice
          x = x + self.cond(g)

        # Each stretching step
        for i in range(self.num_upsamples):
            # Activation: keeps a little of the negative values
            x = F.leaky_relu(x, modules.LRELU_SLOPE)
            # Make it longer
            x = self.ups[i](x)
            # Sum of the blocks
            xs = None
            # Each block
            for j in range(self.num_kernels):
                # First one
                if xs is None:
                    # Use it
                    xs = self.resblocks[i*self.num_kernels+j](x)
                # The others
                else:
                    # Add them
                    xs += self.resblocks[i*self.num_kernels+j](x)
            # Take the average
            x = xs / self.num_kernels
        # Activation
        x = F.leaky_relu(x)
        # Make the sound
        x = self.conv_post(x)
        # Keep values between -1 and 1
        x = torch.tanh(x)

        # The finished sound
        return x

    # Used after training
    def remove_weight_norm(self):
        # Say what is happening
        print('Removing weight norm...')
        # Each stretching layer
        for l in self.ups:
            # Remove the helper
            remove_weight_norm(l)
        # Each block
        for l in self.resblocks:
            # Remove the helper
            l.remove_weight_norm()


# JUDGE that looks at every n-th sample (period)
class DiscriminatorP(torch.nn.Module):
    # Settings
    def __init__(self, period, kernel_size=5, stride=3, use_spectral_norm=False):
        super(DiscriminatorP, self).__init__()
        # The period: 2, 3, 5, 7 or 11
        self.period = period
        self.use_spectral_norm = use_spectral_norm
        # Choose the kind of weight helper
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        # Its layers
        self.convs = nn.ModuleList([
            norm_f(Conv2d(1, 32, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(Conv2d(32, 128, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(Conv2d(128, 512, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(Conv2d(512, 1024, (kernel_size, 1), (stride, 1), padding=(get_padding(kernel_size, 1), 0))),
            norm_f(Conv2d(1024, 1024, (kernel_size, 1), 1, padding=(get_padding(kernel_size, 1), 0))),
        ])
        # Last layer: the score
        self.conv_post = norm_f(Conv2d(1024, 1, (3, 1), 1, padding=(1, 0)))

    # x: a piece of sound
    def forward(self, x):
        # Stores the inner views for feature matching
        fmap = []

        # 1d to 2d
        # Batch, channel, length
        b, c, t = x.shape
        # If the length does not divide by the period
        if t % self.period != 0: # pad first
            # How much is missing
            n_pad = self.period - (t % self.period)
            # Fill it by mirroring the end
            x = F.pad(x, (0, n_pad), "reflect")
            # The new length
            t = t + n_pad
        # Fold the line of sound into a table
        x = x.view(b, c, t // self.period, self.period)

        # Each layer
        for l in self.convs:
            # Apply it
            x = l(x)
            # Activation
            x = F.leaky_relu(x, modules.LRELU_SLOPE)
            # Keep the inner view
            fmap.append(x)
        # The score
        x = self.conv_post(x)
        # Keep it too
        fmap.append(x)
        # Make it one line
        x = torch.flatten(x, 1, -1)

        # Score and inner views
        return x, fmap


# JUDGE that looks at the whole sound piece (scale)
class DiscriminatorS(torch.nn.Module):
    # Settings
    def __init__(self, use_spectral_norm=False):
        super(DiscriminatorS, self).__init__()
        # Choose the weight helper
        norm_f = weight_norm if use_spectral_norm == False else spectral_norm
        # Its layers
        self.convs = nn.ModuleList([
            norm_f(Conv1d(1, 16, 15, 1, padding=7)),
            norm_f(Conv1d(16, 64, 41, 4, groups=4, padding=20)),
            norm_f(Conv1d(64, 256, 41, 4, groups=16, padding=20)),
            norm_f(Conv1d(256, 1024, 41, 4, groups=64, padding=20)),
            norm_f(Conv1d(1024, 1024, 41, 4, groups=256, padding=20)),
            norm_f(Conv1d(1024, 1024, 5, 1, padding=2)),
        ])
        # The score layer
        self.conv_post = norm_f(Conv1d(1024, 1, 3, 1, padding=1))

    # x: a piece of sound
    def forward(self, x):
        # Inner views
        fmap = []

        # Each layer
        for l in self.convs:
            # Apply it
            x = l(x)
            # Activation
            x = F.leaky_relu(x, modules.LRELU_SLOPE)
            # Keep the view
            fmap.append(x)
        # The score
        x = self.conv_post(x)
        fmap.append(x)
        x = torch.flatten(x, 1, -1)

        # Score and inner views
        return x, fmap


# All judges together: 1 whole-sound judge and 5 period judges
class MultiPeriodDiscriminator(torch.nn.Module):
    # Settings
    def __init__(self, use_spectral_norm=False):
        super(MultiPeriodDiscriminator, self).__init__()
        # The periods
        periods = [2,3,5,7,11]

        # The whole-sound judge
        discs = [DiscriminatorS(use_spectral_norm=use_spectral_norm)]
        # Add the period judges
        discs = discs + [DiscriminatorP(i, use_spectral_norm=use_spectral_norm) for i in periods]
        # Keep them in a list
        self.discriminators = nn.ModuleList(discs)

    # y: real sound, y_hat: made sound
    def forward(self, y, y_hat):
        # Scores for real
        y_d_rs = []
        # Scores for made
        y_d_gs = []
        # Inner views for real
        fmap_rs = []
        # Inner views for made
        fmap_gs = []
        # Each judge
        for i, d in enumerate(self.discriminators):
            # Judge the real sound
            y_d_r, fmap_r = d(y)
            # Judge the made sound
            y_d_g, fmap_g = d(y_hat)
            # Keep the results
            y_d_rs.append(y_d_r)
            y_d_gs.append(y_d_g)
            fmap_rs.append(fmap_r)
            fmap_gs.append(fmap_g)

        # Give all results back
        return y_d_rs, y_d_gs, fmap_rs, fmap_gs



# THE WHOLE VITS MODEL
class SynthesizerTrn(nn.Module):
  """
  Synthesizer for Training
  """

  # All its settings
  def __init__(self, 
    n_vocab,
    spec_channels,
    segment_size,
    inter_channels,
    hidden_channels,
    filter_channels,
    n_heads,
    n_layers,
    kernel_size,
    p_dropout,
    resblock, 
    resblock_kernel_sizes, 
    resblock_dilation_sizes, 
    upsample_rates, 
    upsample_initial_channel, 
    upsample_kernel_sizes,
    n_speakers=0,
    gin_channels=0,
    use_sdp=True,
    **kwargs):

    # Set up the parent class
    super().__init__()
    # Keep the settings
    self.n_vocab = n_vocab
    self.spec_channels = spec_channels
    self.inter_channels = inter_channels
    self.hidden_channels = hidden_channels
    self.filter_channels = filter_channels
    self.n_heads = n_heads
    self.n_layers = n_layers
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.resblock = resblock
    self.resblock_kernel_sizes = resblock_kernel_sizes
    self.resblock_dilation_sizes = resblock_dilation_sizes
    self.upsample_rates = upsample_rates
    self.upsample_initial_channel = upsample_initial_channel
    self.upsample_kernel_sizes = upsample_kernel_sizes
    self.segment_size = segment_size
    self.n_speakers = n_speakers
    self.gin_channels = gin_channels

    # Use the random duration predictor
    self.use_sdp = use_sdp

    # Part 1: text encoder
    self.enc_p = TextEncoder(n_vocab,
        inter_channels,
        hidden_channels,
        filter_channels,
        n_heads,
        n_layers,
        kernel_size,
        p_dropout)
    # Part 2: decoder that makes the sound
    self.dec = Generator(inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels=gin_channels)
    # Part 3: posterior encoder that listens to real audio
    self.enc_q = PosteriorEncoder(spec_channels, inter_channels, hidden_channels, 5, 1, 16, gin_channels=gin_channels)
    # Part 4: normalizing flow
    self.flow = ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 4, gin_channels=gin_channels)

    # Part 5: duration predictor
    if use_sdp:
      # The random kind
      self.dp = StochasticDurationPredictor(hidden_channels, 192, 3, 0.5, 4, gin_channels=gin_channels)
    # Otherwise
    else:
      # The simple kind
      self.dp = DurationPredictor(hidden_channels, 256, 3, 0.5, gin_channels=gin_channels)

    # If there are many speakers
    if n_speakers > 1:
      # A voice code for each speaker
      self.emb_g = nn.Embedding(n_speakers, gin_channels)

  # TRAINING: x is text, y is the real spectrogram, sid is the speaker
  def forward(self, x, x_lengths, y, y_lengths, sid=None):

    # Step 1: text encoder gives the text guess
    x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
    # With speakers
    if self.n_speakers > 0:
      # Look up the speaker voice
      g = self.emb_g(sid).unsqueeze(-1) # [b, h, 1]
    # Without
    else:
      # No voice code
      g = None

    # Step 2: posterior encoder makes the sound code z from real audio
    z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g)
    # Step 3: the flow changes z into z_p
    z_p = self.flow(z, y_mask, g=g)

    # Step 4: find the alignment (no learning here)
    with torch.no_grad():
      # negative cross-entropy
      # 1 divided by the spread squared
      s_p_sq_r = torch.exp(-2 * logs_p) # [b, d, t]
      # Part 1 of the score "how well does this frame fit this letter"
      neg_cent1 = torch.sum(-0.5 * math.log(2 * math.pi) - logs_p, [1], keepdim=True) # [b, 1, t_s]
      # Part 2
      neg_cent2 = torch.matmul(-0.5 * (z_p ** 2).transpose(1, 2), s_p_sq_r) # [b, t_t, d] x [b, d, t_s] = [b, t_t, t_s]
      # Part 3
      neg_cent3 = torch.matmul(z_p.transpose(1, 2), (m_p * s_p_sq_r)) # [b, t_t, d] x [b, d, t_s] = [b, t_t, t_s]
      # Part 4
      neg_cent4 = torch.sum(-0.5 * (m_p ** 2) * s_p_sq_r, [1], keepdim=True) # [b, 1, t_s]
      # The full score table: frames by letters
      neg_cent = neg_cent1 + neg_cent2 + neg_cent3 + neg_cent4

      # Where alignment is allowed (not on padding)
      attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
      # Monotonic Alignment Search picks the best path, always moving forward
      attn = monotonic_align.maximum_path(neg_cent, attn_mask.squeeze(1)).unsqueeze(1).detach()

    # Step 5: count the frames of each letter (real duration)
    w = attn.sum(2)
    # With the random predictor
    if self.use_sdp:
      # Calculate the duration mistake
      l_length = self.dp(x, x_mask, w, g=g)
      # Average it
      l_length = l_length / torch.sum(x_mask)
    # With the simple predictor
    else:
      # Logarithm of the real duration
      logw_ = torch.log(w + 1e-6) * x_mask
      # Guessed duration
      logw = self.dp(x, x_mask, g=g)
      # The difference squared
      l_length = torch.sum((logw - logw_)**2, [1,2]) / torch.sum(x_mask) # for averaging 

    # expand prior
    # Step 6: repeat each letter's average for its frames
    m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2)
    # And its spread
    logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2)

    # Step 7: cut a small random piece of z (saves memory)
    z_slice, ids_slice = commons.rand_slice_segments(z, y_lengths, self.segment_size)
    # Step 8: the decoder turns the piece into sound
    o = self.dec(z_slice, g=g)
    # Give everything back to train.py
    return o, l_length, attn, ids_slice, x_mask, y_mask, (z, z_p, m_p, logs_p, m_q, logs_q)

  # INFERENCE: only text goes in
  def infer(self, x, x_lengths, sid=None, noise_scale=1, length_scale=1, noise_scale_w=1., max_len=None):
    # Step 1: text encoder
    x, m_p, logs_p, x_mask = self.enc_p(x, x_lengths)
    # With speakers
    if self.n_speakers > 0:
      # Speaker voice
      g = self.emb_g(sid).unsqueeze(-1) # [b, h, 1]
    # Without
    else:
      # No voice code
      g = None

    # Step 2: guess the duration
    if self.use_sdp:
      # Run the predictor backwards from noise
      logw = self.dp(x, x_mask, g=g, reverse=True, noise_scale=noise_scale_w)
    # Simple predictor
    else:
      # Guess
      logw = self.dp(x, x_mask, g=g)
    # Undo the logarithm; length_scale makes speech slower or faster
    w = torch.exp(logw) * x_mask * length_scale
    # Round up to whole frames
    w_ceil = torch.ceil(w)
    # Total number of frames
    y_lengths = torch.clamp_min(torch.sum(w_ceil, [1, 2]), 1).long()
    # Mask for the frames
    y_mask = torch.unsqueeze(commons.sequence_mask(y_lengths, None), 1).to(x_mask.dtype)
    # Where alignment is allowed
    attn_mask = torch.unsqueeze(x_mask, 2) * torch.unsqueeze(y_mask, -1)
    # Step 3: build the alignment from the durations
    attn = commons.generate_path(w_ceil, attn_mask)

    # Step 4: stretch the averages to all frames
    m_p = torch.matmul(attn.squeeze(1), m_p.transpose(1, 2)).transpose(1, 2) # [b, t', t], [b, t, d] -> [b, d, t']
    # Stretch the spreads
    logs_p = torch.matmul(attn.squeeze(1), logs_p.transpose(1, 2)).transpose(1, 2) # [b, t', t], [b, t, d] -> [b, d, t']

    # Step 5: add noise (noise_scale = how much variety)
    z_p = m_p + torch.randn_like(m_p) * torch.exp(logs_p) * noise_scale
    # Step 6: run the flow backwards to get the sound code
    z = self.flow(z_p, y_mask, g=g, reverse=True)
    # Step 7: the decoder makes the sound
    o = self.dec((z * y_mask)[:,:,:max_len], g=g)
    # Give it back
    return o, attn, y_mask, (z, z_p, m_p, logs_p)

  # Change one speaker's voice into another (not used in this project)
  def voice_conversion(self, y, y_lengths, sid_src, sid_tgt):
    # Needs many speakers
    assert self.n_speakers > 0, "n_speakers have to be larger than 0."
    # Voice of the source speaker
    g_src = self.emb_g(sid_src).unsqueeze(-1)
    # Voice of the target speaker
    g_tgt = self.emb_g(sid_tgt).unsqueeze(-1)
    # Sound code of the source audio
    z, m_q, logs_q, y_mask = self.enc_q(y, y_lengths, g=g_src)
    # Remove the source voice
    z_p = self.flow(z, y_mask, g=g_src)
    # Add the target voice
    z_hat = self.flow(z_p, y_mask, g=g_tgt, reverse=True)
    # Make the sound
    o_hat = self.dec(z_hat * y_mask, g=g_tgt)
    # Give it back
    return o_hat, y_mask, (z, z_p, z_hat)


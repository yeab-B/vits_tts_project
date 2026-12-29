# Copying
import copy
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

# Project helpers
import commons
# Project building blocks
import modules
# Balancing layer
from modules import LayerNorm
   

# TRANSFORMER ENCODER: the heart of the text encoder
class Encoder(nn.Module):
  # Settings: sizes, heads, layers
  def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0., window_size=4, **kwargs):
    # Start
    super().__init__()
    self.hidden_channels = hidden_channels
    self.filter_channels = filter_channels
    self.n_heads = n_heads
    self.n_layers = n_layers
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.window_size = window_size

    # Dropout
    self.drop = nn.Dropout(p_dropout)
    # Attention layers
    self.attn_layers = nn.ModuleList()
    # Balance after attention
    self.norm_layers_1 = nn.ModuleList()
    # Small networks after attention
    self.ffn_layers = nn.ModuleList()
    # Balance after them
    self.norm_layers_2 = nn.ModuleList()
    # Each layer
    for i in range(self.n_layers):
      # Attention: letters look at each other
      self.attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, window_size=window_size))
      # Balance
      self.norm_layers_1.append(LayerNorm(hidden_channels))
      # Feed forward network
      self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout))
      # Balance
      self.norm_layers_2.append(LayerNorm(hidden_channels))

  # Run
  def forward(self, x, x_mask):
    # Which letter may look at which (not padding)
    attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
    # Remove padding
    x = x * x_mask
    # Each layer
    for i in range(self.n_layers):
      # Attention
      y = self.attn_layers[i](x, x, attn_mask)
      # Dropout
      y = self.drop(y)
      # Add to the input and balance
      x = self.norm_layers_1[i](x + y)

      # Feed forward
      y = self.ffn_layers[i](x, x_mask)
      # Dropout
      y = self.drop(y)
      # Add and balance
      x = self.norm_layers_2[i](x + y)
    # Remove padding
    x = x * x_mask
    # Text information
    return x


# TRANSFORMER DECODER (not used by this VITS model)
class Decoder(nn.Module):
  # Settings
  def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0., proximal_bias=False, proximal_init=True, **kwargs):
    # Start
    super().__init__()
    self.hidden_channels = hidden_channels
    self.filter_channels = filter_channels
    self.n_heads = n_heads
    self.n_layers = n_layers
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.proximal_bias = proximal_bias
    self.proximal_init = proximal_init

    # Dropout
    self.drop = nn.Dropout(p_dropout)
    # Lists of layers
    self.self_attn_layers = nn.ModuleList()
    self.norm_layers_0 = nn.ModuleList()
    self.encdec_attn_layers = nn.ModuleList()
    self.norm_layers_1 = nn.ModuleList()
    self.ffn_layers = nn.ModuleList()
    self.norm_layers_2 = nn.ModuleList()
    # Each layer
    for i in range(self.n_layers):
      # Attention on itself
      self.self_attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout, proximal_bias=proximal_bias, proximal_init=proximal_init))
      self.norm_layers_0.append(LayerNorm(hidden_channels))
      # Attention on the encoder output
      self.encdec_attn_layers.append(MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout=p_dropout))
      self.norm_layers_1.append(LayerNorm(hidden_channels))
      # Feed forward
      self.ffn_layers.append(FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout=p_dropout, causal=True))
      self.norm_layers_2.append(LayerNorm(hidden_channels))

  # Run
  def forward(self, x, x_mask, h, h_mask):
    """
    x: decoder input
    h: encoder output
    """
    # Cannot see the future
    self_attn_mask = commons.subsequent_mask(x_mask.size(2)).to(device=x.device, dtype=x.dtype)
    # May look at all encoder positions
    encdec_attn_mask = h_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
    # Remove padding
    x = x * x_mask
    # Each layer
    for i in range(self.n_layers):
      # Attention on itself
      y = self.self_attn_layers[i](x, x, self_attn_mask)
      y = self.drop(y)
      x = self.norm_layers_0[i](x + y)

      # Attention on the encoder
      y = self.encdec_attn_layers[i](x, h, encdec_attn_mask)
      y = self.drop(y)
      x = self.norm_layers_1[i](x + y)
      
      # Feed forward
      y = self.ffn_layers[i](x, x_mask)
      y = self.drop(y)
      x = self.norm_layers_2[i](x + y)
    x = x * x_mask
    # Give result
    return x


# MULTI-HEAD ATTENTION: several "heads" look at different relations
class MultiHeadAttention(nn.Module):
  # Settings
  def __init__(self, channels, out_channels, n_heads, p_dropout=0., window_size=None, heads_share=True, block_length=None, proximal_bias=False, proximal_init=False):
    # Start
    super().__init__()
    # The size must split evenly between heads
    assert channels % n_heads == 0

    self.channels = channels
    self.out_channels = out_channels
    self.n_heads = n_heads
    self.p_dropout = p_dropout
    self.window_size = window_size
    self.heads_share = heads_share
    self.block_length = block_length
    self.proximal_bias = proximal_bias
    self.proximal_init = proximal_init
    self.attn = None

    # Size of one head
    self.k_channels = channels // n_heads
    # Query: what I am looking for
    self.conv_q = nn.Conv1d(channels, channels, 1)
    # Key: what I offer
    self.conv_k = nn.Conv1d(channels, channels, 1)
    # Value: the information I give
    self.conv_v = nn.Conv1d(channels, channels, 1)
    # Output mix
    self.conv_o = nn.Conv1d(channels, out_channels, 1)
    # Dropout
    self.drop = nn.Dropout(p_dropout)

    # If nearby positions are special
    if window_size is not None:
      # Heads can share the position numbers
      n_heads_rel = 1 if heads_share else n_heads
      # Small starting size
      rel_stddev = self.k_channels**-0.5
      # Learned position keys
      self.emb_rel_k = nn.Parameter(torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev)
      # Learned position values
      self.emb_rel_v = nn.Parameter(torch.randn(n_heads_rel, window_size * 2 + 1, self.k_channels) * rel_stddev)

    # Good starting numbers
    nn.init.xavier_uniform_(self.conv_q.weight)
    # Same for keys
    nn.init.xavier_uniform_(self.conv_k.weight)
    # Same for values
    nn.init.xavier_uniform_(self.conv_v.weight)
    # Optionally start keys equal to queries
    if proximal_init:
      # Without learning
      with torch.no_grad():
        # Copy weights
        self.conv_k.weight.copy_(self.conv_q.weight)
        # Copy bias
        self.conv_k.bias.copy_(self.conv_q.bias)
      
  # Run
  def forward(self, x, c, attn_mask=None):
    # Make queries
    q = self.conv_q(x)
    # Make keys
    k = self.conv_k(c)
    # Make values
    v = self.conv_v(c)
    
    # Do the attention
    x, self.attn = self.attention(q, k, v, mask=attn_mask)

    # Mix the heads
    x = self.conv_o(x)
    # Give it back
    return x

  # The attention calculation
  def attention(self, query, key, value, mask=None):
    # reshape [b, d, t] -> [b, n_h, t, d_k]
    # Sizes
    b, d, t_s, t_t = (*key.size(), query.size(2))
    # Split queries into heads
    query = query.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
    # Split keys
    key = key.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
    # Split values
    value = value.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

    # Score: how much each letter matches each other letter
    scores = torch.matmul(query / math.sqrt(self.k_channels), key.transpose(-2, -1))
    # With position information
    if self.window_size is not None:
      # Only for self-attention
      assert t_s == t_t, "Relative attention is only available for self-attention."
      # Get the position keys
      key_relative_embeddings = self._get_relative_embeddings(self.emb_rel_k, t_s)
      # Score them
      rel_logits = self._matmul_with_relative_keys(query /math.sqrt(self.k_channels), key_relative_embeddings)
      # Put them in normal positions
      scores_local = self._relative_position_to_absolute_position(rel_logits)
      # Add to the score
      scores = scores + scores_local
    # Optional: prefer close positions
    if self.proximal_bias:
      # Self-attention only
      assert t_s == t_t, "Proximal bias is only available for self-attention."
      # Add that preference
      scores = scores + self._attention_bias_proximal(t_s).to(device=scores.device, dtype=scores.dtype)
    # If there is a mask
    if mask is not None:
      # Block the padding
      scores = scores.masked_fill(mask == 0, -1e4)
      # Optional: limit how far to look
      if self.block_length is not None:
        # Self-attention only
        assert t_s == t_t, "Local attention is only available for self-attention."
        # The allowed band
        block_mask = torch.ones_like(scores).triu(-self.block_length).tril(self.block_length)
        # Block the rest
        scores = scores.masked_fill(block_mask == 0, -1e4)
    # Turn scores into percentages
    p_attn = F.softmax(scores, dim=-1) # [b, n_h, t_t, t_s]
    # Dropout
    p_attn = self.drop(p_attn)
    # Mix the values by these percentages
    output = torch.matmul(p_attn, value)
    # With position information
    if self.window_size is not None:
      # Change to relative positions
      relative_weights = self._absolute_position_to_relative_position(p_attn)
      # Get position values
      value_relative_embeddings = self._get_relative_embeddings(self.emb_rel_v, t_s)
      # Add them
      output = output + self._matmul_with_relative_values(relative_weights, value_relative_embeddings)
    # Join the heads again
    output = output.transpose(2, 3).contiguous().view(b, d, t_t) # [b, n_h, t_t, d_k] -> [b, d, t_t]
    # Give output and percentages
    return output, p_attn

  # Multiply with position values
  def _matmul_with_relative_values(self, x, y):
    """
    x: [b, h, l, m]
    y: [h or 1, m, d]
    ret: [b, h, l, d]
    """
    # Multiply
    ret = torch.matmul(x, y.unsqueeze(0))
    # Give back
    return ret

  # Multiply with position keys
  def _matmul_with_relative_keys(self, x, y):
    """
    x: [b, h, l, d]
    y: [h or 1, m, d]
    ret: [b, h, l, m]
    """
    # Multiply
    ret = torch.matmul(x, y.unsqueeze(0).transpose(-2, -1))
    # Give back
    return ret

  # Takes the position numbers needed for this length
  def _get_relative_embeddings(self, relative_embeddings, length):
    # How many positions exist
    max_relative_position = 2 * self.window_size + 1
    # Pad first before slice to avoid using cond ops.
    # Padding needed for long text
    pad_length = max(length - (self.window_size + 1), 0)
    # Where to start
    slice_start_position = max((self.window_size + 1) - length, 0)
    # Where to end
    slice_end_position = slice_start_position + 2 * length - 1
    # If padding is needed
    if pad_length > 0:
      # Pad
      padded_relative_embeddings = F.pad(
          relative_embeddings,
          commons.convert_pad_shape([[0, 0], [pad_length, pad_length], [0, 0]]))
    # Otherwise
    else:
      # Use as they are
      padded_relative_embeddings = relative_embeddings
    # Cut the needed part
    used_relative_embeddings = padded_relative_embeddings[:,slice_start_position:slice_end_position]
    # Give it back
    return used_relative_embeddings

  # Changes "distance from me" into "position in the sentence"
  def _relative_position_to_absolute_position(self, x):
    """
    x: [b, h, l, 2*l-1]
    ret: [b, h, l, l]
    """
    # Sizes
    batch, heads, length, _ = x.size()
    # Concat columns of pad to shift from relative to absolute indexing.
    # Add one extra column
    x = F.pad(x, commons.convert_pad_shape([[0,0],[0,0],[0,0],[0,1]]))

    # Concat extra elements so to add up to shape (len+1, 2*len-1).
    # Flatten
    x_flat = x.view([batch, heads, length * 2 * length])
    # Add padding
    x_flat = F.pad(x_flat, commons.convert_pad_shape([[0,0],[0,0],[0,length-1]]))

    # Reshape and slice out the padded elements.
    # Reshape and cut
    x_final = x_flat.view([batch, heads, length+1, 2*length-1])[:, :, :length, length-1:]
    # Give back
    return x_final

  # The opposite change
  def _absolute_position_to_relative_position(self, x):
    """
    x: [b, h, l, l]
    ret: [b, h, l, 2*l-1]
    """
    # Sizes
    batch, heads, length, _ = x.size()
    # padd along column
    # Pad
    x = F.pad(x, commons.convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, length-1]]))
    # Flatten
    x_flat = x.view([batch, heads, length**2 + length*(length -1)])
    # add 0's in the beginning that will skew the elements after reshape
    # Pad at the start
    x_flat = F.pad(x_flat, commons.convert_pad_shape([[0, 0], [0, 0], [length, 0]]))
    # Reshape
    x_final = x_flat.view([batch, heads, length, 2*length])[:,:,:,1:]
    # Give back
    return x_final

  # Preference for near positions
  def _attention_bias_proximal(self, length):
    """Bias for self-attention to encourage attention to close positions.
    Args:
      length: an integer scalar.
    Returns:
      a Tensor with shape [1, 1, length, length]
    """
    # Positions 0, 1, 2, ...
    r = torch.arange(length, dtype=torch.float32)
    # Distance between every two
    diff = torch.unsqueeze(r, 0) - torch.unsqueeze(r, 1)
    # Bigger distance, smaller score
    return torch.unsqueeze(torch.unsqueeze(-torch.log1p(torch.abs(diff)), 0), 0)


# FEED FORWARD network: processes each position after attention
class FFN(nn.Module):
  # Settings
  def __init__(self, in_channels, out_channels, filter_channels, kernel_size, p_dropout=0., activation=None, causal=False):
    # Start
    super().__init__()
    self.in_channels = in_channels
    self.out_channels = out_channels
    self.filter_channels = filter_channels
    self.kernel_size = kernel_size
    self.p_dropout = p_dropout
    self.activation = activation
    self.causal = causal

    # Choose padding: only past, or both sides
    if causal:
      # Past only
      self.padding = self._causal_padding
    # Otherwise
    else:
      # Both sides
      self.padding = self._same_padding

    # First convolution
    self.conv_1 = nn.Conv1d(in_channels, filter_channels, kernel_size)
    # Second convolution
    self.conv_2 = nn.Conv1d(filter_channels, out_channels, kernel_size)
    # Dropout
    self.drop = nn.Dropout(p_dropout)

  # Run
  def forward(self, x, x_mask):
    # First convolution
    x = self.conv_1(self.padding(x * x_mask))
    # Activation type
    if self.activation == "gelu":
      # GELU
      x = x * torch.sigmoid(1.702 * x)
    # Otherwise
    else:
      # ReLU: keep positive values
      x = torch.relu(x)
    # Dropout
    x = self.drop(x)
    # Second convolution
    x = self.conv_2(self.padding(x * x_mask))
    # Remove padding
    return x * x_mask
  
  # Padding on the left only
  def _causal_padding(self, x):
    # No padding needed for size 1
    if self.kernel_size == 1:
      # Return
      return x
    # Left amount
    pad_l = self.kernel_size - 1
    # Right amount
    pad_r = 0
    # Build it
    padding = [[0, 0], [0, 0], [pad_l, pad_r]]
    # Apply
    x = F.pad(x, commons.convert_pad_shape(padding))
    # Give back
    return x

  # Padding on both sides
  def _same_padding(self, x):
    # No padding needed for size 1
    if self.kernel_size == 1:
      # Return
      return x
    # Left
    pad_l = (self.kernel_size - 1) // 2
    # Right
    pad_r = self.kernel_size // 2
    # Build it
    padding = [[0, 0], [0, 0], [pad_l, pad_r]]
    # Apply
    x = F.pad(x, commons.convert_pad_shape(padding))
    # Give back
    return x

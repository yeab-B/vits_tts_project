# NumPy
import numpy as np
# PyTorch
import torch
# Try to load the compiled code
try:
  # The extension is built in this package directory by setup.py.
  # The fast Cython version
  from .core import maximum_path_c
  # No error
  _CORE_IMPORT_ERROR = None
# If it is not compiled
except ImportError as exc:
  # Mark it missing
  maximum_path_c = None
  # Remember why
  _CORE_IMPORT_ERROR = exc


# MONOTONIC ALIGNMENT SEARCH: the best path from letters to frames
def maximum_path(neg_cent, mask):
  """ Cython optimized version.
  neg_cent: [b, t_t, t_s]
  mask: [b, t_t, t_s]
  """
  # If not compiled
  if maximum_path_c is None:
    # Stop with instructions
    raise ImportError(
        "The monotonic alignment extension is not built. Run "
        "`python monotonic_align/setup.py build_ext --inplace` from the project root."
    ) from _CORE_IMPORT_ERROR
  # Where the data is (GPU)
  device = neg_cent.device
  # Its number type
  dtype = neg_cent.dtype
  # Move the scores to the CPU
  neg_cent = neg_cent.data.cpu().numpy().astype(np.float32)
  # Empty path
  path = np.zeros(neg_cent.shape, dtype=np.int32)

  # Real number of frames
  t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
  # Real number of letters
  t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
  # Run the fast search
  maximum_path_c(path, neg_cent, t_t_max, t_s_max)
  # Move the result back
  return torch.from_numpy(path).to(device=device, dtype=dtype)


# The same search in plain NumPy, for checking
def maximum_path_numpy(neg_cent, mask, max_neg_val=-1e9):
  """Reference NumPy implementation of monotonic maximum path alignment."""
  # Device
  device = neg_cent.device
  # Type
  dtype = neg_cent.dtype
  # Scores on the CPU
  values = neg_cent.detach().cpu().numpy().astype(np.float32).copy()
  # Mask on the CPU
  mask_np = mask.detach().cpu().numpy()
  # Empty path
  path = np.zeros(values.shape, dtype=np.int32)
  # Frames
  t_t_max = mask_np.sum(1)[:, 0].astype(np.int32)
  # Letters
  t_s_max = mask_np.sum(2)[:, 0].astype(np.int32)

  # Each sentence
  for b in range(values.shape[0]):
    # Its frames
    t_y = int(t_t_max[b])
    # Its letters
    t_x = int(t_s_max[b])
    # If empty
    if t_y <= 0 or t_x <= 0:
      # Skip
      continue
    # Its scores
    val = values[b]
    # Each frame
    for y in range(t_y):
      # Each letter allowed at this frame
      for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
        # Score of staying on the same letter
        v_cur = max_neg_val if x == y else val[y - 1, x]
        # First letter
        if x == 0:
          # Score of coming from the previous letter
          v_prev = 0.0 if y == 0 else max_neg_val
        # Otherwise
        else:
          # Previous letter
          v_prev = val[y - 1, x - 1]
        # Add the better of the two
        val[y, x] += max(v_prev, v_cur)
    # Start from the last letter
    index = t_x - 1
    # Walk backwards through the frames
    for y in range(t_y - 1, -1, -1):
      # Mark this letter for this frame
      path[b, y, index] = 1
      # Should we move to the letter before?
      if index != 0 and (index == y or val[y - 1, index] < val[y - 1, index - 1]):
        # Move
        index -= 1
  # Give the path
  return torch.from_numpy(path).to(device=device, dtype=dtype)

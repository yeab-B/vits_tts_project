import numpy as np
import torch
try:
  # The extension is built in this package directory by setup.py.
  from .core import maximum_path_c
  _CORE_IMPORT_ERROR = None
except ImportError as exc:
  maximum_path_c = None
  _CORE_IMPORT_ERROR = exc


def maximum_path(neg_cent, mask):
  """ Cython optimized version.
  neg_cent: [b, t_t, t_s]
  mask: [b, t_t, t_s]
  """
  if maximum_path_c is None:
    raise ImportError(
        "The monotonic alignment extension is not built. Run "
        "`python monotonic_align/setup.py build_ext --inplace` from the project root."
    ) from _CORE_IMPORT_ERROR
  device = neg_cent.device
  dtype = neg_cent.dtype
  neg_cent = neg_cent.data.cpu().numpy().astype(np.float32)
  path = np.zeros(neg_cent.shape, dtype=np.int32)

  t_t_max = mask.sum(1)[:, 0].data.cpu().numpy().astype(np.int32)
  t_s_max = mask.sum(2)[:, 0].data.cpu().numpy().astype(np.int32)
  maximum_path_c(path, neg_cent, t_t_max, t_s_max)
  return torch.from_numpy(path).to(device=device, dtype=dtype)


def maximum_path_numpy(neg_cent, mask, max_neg_val=-1e9):
  """Reference NumPy implementation of monotonic maximum path alignment."""
  device = neg_cent.device
  dtype = neg_cent.dtype
  values = neg_cent.detach().cpu().numpy().astype(np.float32).copy()
  mask_np = mask.detach().cpu().numpy()
  path = np.zeros(values.shape, dtype=np.int32)
  t_t_max = mask_np.sum(1)[:, 0].astype(np.int32)
  t_s_max = mask_np.sum(2)[:, 0].astype(np.int32)

  for b in range(values.shape[0]):
    t_y = int(t_t_max[b])
    t_x = int(t_s_max[b])
    if t_y <= 0 or t_x <= 0:
      continue
    val = values[b]
    for y in range(t_y):
      for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
        v_cur = max_neg_val if x == y else val[y - 1, x]
        if x == 0:
          v_prev = 0.0 if y == 0 else max_neg_val
        else:
          v_prev = val[y - 1, x - 1]
        val[y, x] += max(v_prev, v_cur)
    index = t_x - 1
    for y in range(t_y - 1, -1, -1):
      path[b, y, index] = 1
      if index != 0 and (index == y or val[y - 1, index] < val[y - 1, index - 1]):
        index -= 1
  return torch.from_numpy(path).to(device=device, dtype=dtype)

# Cython tools
cimport cython
# Loop that can use many CPU cores
from cython.parallel import prange


# Do not check limits (faster)
@cython.boundscheck(False)
@cython.wraparound(False)
# The search for ONE sentence: value = scores, path = answer
cdef void maximum_path_each(int[:,::1] path, float[:,::1] value, int t_y, int t_x, float max_neg_val=-1e9) nogil noexcept:
  # x = letter position
  cdef int x
  # y = sound frame position
  cdef int y
  # Best score from the previous letter
  cdef float v_prev
  # Best score from the same letter
  cdef float v_cur
  # Temporary number
  cdef float tmp
  # Start at the last letter
  cdef int index = t_x - 1

  # Forward: each frame
  for y in range(t_y):
    # Each possible letter
    for x in range(max(0, t_x + y - t_y), min(t_x, y + 1)):
      # A letter cannot stay if it could not start earlier
      if x == y:
        # Very small score
        v_cur = max_neg_val
      # Otherwise
      else:
        # Score of staying
        v_cur = value[y-1, x]
      # First letter
      if x == 0:
        # First frame
        if y == 0:
          # Start at zero
          v_prev = 0.
        # Otherwise
        else:
          # Not possible
          v_prev = max_neg_val
      # Other letters
      else:
        # Score of moving from the previous letter
        v_prev = value[y-1, x-1]
      # Add the better one to this cell
      value[y, x] += max(v_prev, v_cur)

  # Backward: from the last frame to the first
  for y in range(t_y - 1, -1, -1):
    # Choose this letter
    path[y, index] = 1
    # If it is better to come from the previous letter
    if index != 0 and (index == y or value[y-1, index] < value[y-1, index-1]):
      # Go one letter back
      index = index - 1


# No limit checks
@cython.boundscheck(False)
@cython.wraparound(False)
# The search for a whole batch
cpdef void maximum_path_c(int[:,:,::1] paths, float[:,:,::1] values, int[::1] t_ys, int[::1] t_xs) nogil noexcept:
  # Number of sentences
  cdef int b = paths.shape[0]
  # Counter
  cdef int i
  # Sentences run in parallel
  for i in prange(b, nogil=True):
    # Search one sentence
    maximum_path_each(paths[i], values[i], t_ys[i], t_xs[i])

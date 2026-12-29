# Python build tool
from setuptools import setup
# Turns Cython into C
from Cython.Build import cythonize
# Describes a compiled module
from setuptools.extension import Extension
# NumPy
import numpy
# File paths
from pathlib import Path

# The folder of this file
HERE = Path(__file__).resolve().parent
# The Cython source file
SOURCE = HERE / "core.pyx"

# Build
setup(
  # Module name
  name='monotonic_align',
  # Compile
  ext_modules=cythonize(
      # What to compile
      [Extension("monotonic_align.core", [str(SOURCE)])],
      # Use Python 3 rules
      compiler_directives={"language_level": "3"}),
  # Where NumPy's C headers are
  include_dirs=[numpy.get_include()],
)

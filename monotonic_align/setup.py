from setuptools import setup
from Cython.Build import cythonize
from setuptools.extension import Extension
import numpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "core.pyx"

setup(
  name='monotonic_align',
  ext_modules=cythonize(
      [Extension("monotonic_align.core", [str(SOURCE)])],
      compiler_directives={"language_level": "3"}),
  include_dirs=[numpy.get_include()],
)

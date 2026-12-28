"""Build the portable C++ SERS assembly kernels."""

import sys

import numpy
from setuptools import Extension, setup


setup(ext_modules=[
    Extension(
        "matrix_trinity._sers_native",
        ["src/matrix_trinity/native/sers_kernels.cpp"],
        include_dirs=[numpy.get_include()],
        language="c++",
        extra_compile_args=(
            ["/std:c++17", "/O2"] if sys.platform == "win32"
            else ["-std=c++17", "-O3", "-ffp-contract=off"]
        ),
    )
])

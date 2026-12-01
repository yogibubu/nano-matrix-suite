"""Build the optional portable MIFUNE numerical extension."""

from __future__ import annotations

import os
import sys

import numpy
from setuptools import Extension, setup


openmp_prefix = os.environ.get("MATRIX_OPENMP_PREFIX")
openmp_request = os.environ.get("MATRIX_ENABLE_OPENMP", "auto").strip().lower()
if openmp_request not in {"auto", "0", "1", "false", "true"}:
    raise ValueError("MATRIX_ENABLE_OPENMP must be auto, 0/false, or 1/true")
enable_openmp = (
    openmp_request in {"1", "true"}
    or (
        openmp_request == "auto"
        and (sys.platform.startswith("linux") or sys.platform == "win32")
    )
)
compile_args = (
    ["/O2", "/std:c++17"]
    if sys.platform == "win32"
    else ["-O3", "-std=c++17"]
)
link_args: list[str] = []
include_dirs = [numpy.get_include()]
library_dirs: list[str] = []
if enable_openmp:
    if sys.platform == "win32":
        compile_args.append("/openmp")
    elif sys.platform == "darwin":
        compile_args.extend(["-Xpreprocessor", "-fopenmp"])
        link_args.append("-lomp")
        if openmp_prefix:
            include_dirs.append(os.path.join(openmp_prefix, "include"))
            library_dirs.append(os.path.join(openmp_prefix, "lib"))
            link_args.append(f"-Wl,-rpath,{os.path.join(openmp_prefix, 'lib')}")
    else:
        compile_args.append("-fopenmp")
        link_args.append("-fopenmp")


setup(
    ext_modules=[
        Extension(
            "matrix_mifune._mifune_native",
            ["src/matrix_mifune/_mifune_native.cpp"],
            include_dirs=include_dirs,
            library_dirs=library_dirs,
            language="c++",
            optional=False,
            extra_compile_args=compile_args,
            extra_link_args=link_args,
        )
    ]
)

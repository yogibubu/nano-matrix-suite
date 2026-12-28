"""Optional response kernels using the existing Python/SciPy buffer interfaces."""
import sys
from setuptools import Extension,setup

compile_args=['/std:c++17','/O2'] if sys.platform=='win32' else ['-std=c++17','-O3','-ffp-contract=off']
link_args=[]
if sys.platform.startswith('linux'):
    compile_args.append('-fopenmp');link_args.append('-fopenmp')
setup(ext_modules=[Extension('matrix_pyscf._df_response_native',
    ['src/matrix_pyscf/_df_response_native.cpp'],language='c++',optional=True,
    extra_compile_args=compile_args,extra_link_args=link_args)])

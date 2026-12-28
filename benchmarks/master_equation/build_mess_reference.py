"""Compile unmodified official MESS sources in an isolated Mac Studio build.

Only a platform-specific external CMake wrapper is generated. The MESS checkout
is never patched. GSL and Netlib SLATEC are isolated reference dependencies.
"""
from pathlib import Path
import hashlib
import ctypes
import json
import re
import subprocess


def main():
    if subprocess.check_output(['scutil','--get','ComputerName'],text=True).strip()!='Mac Studio di Vincenzo':
        raise SystemExit('verified Mac Studio required')
    root=Path(__file__).resolve().parents[2]
    reference=root/'reference';source=reference/'MESS'
    wrapper=reference/'mess-portable-build';wrapper.mkdir(exist_ok=True)
    text=(source/'CMakeLists.txt').read_text()
    library=re.search(r'add_library\(messlibs(.*?)\n\)',text,re.S).group(1)
    names=[]
    for line in library.splitlines():
        if line.strip().startswith('#'):
            continue
        found=re.search(r'\$\{PROJECT_SOURCE_DIR\}/(src/[^\s)]+)',line)
        if found:
            names.append(str(source/found.group(1)))
    gsl=reference/'mess-deps'
    blas=gsl/'lib/libopenblas64_.0.dylib'
    loaded=ctypes.CDLL(str(blas))
    config_function=loaded.openblas_get_config64_;config_function.restype=ctypes.c_char_p
    blas_config=config_function().decode()
    if 'USE64BITINT' not in blas_config:
        raise RuntimeError('MESS int64_t requires a verified ILP64 BLAS')
    symbols=set()
    for name in ('lapack.h','blas.h'):
        symbols.update(re.findall(r'\b([a-zA-Z]\w*_)\s*\(', (source/'src/libmess'/name).read_text()))
    aliases=wrapper/'blas_ilp64_aliases.hh'
    for symbol in symbols:
        getattr(loaded,symbol+'64_')
    aliases.write_text('#pragma once\n'+''.join('#define '+name+' '+name+'64_\n' for name in sorted(symbols)))
    cmake='''cmake_minimum_required(VERSION 3.16)
project(MESS_reference LANGUAGES CXX Fortran)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenMP REQUIRED)
file(GLOB SLATEC_SOURCES "'''+str(reference/'slatec-source/src/*.f')+'''")
add_library(slatec_reference STATIC ${SLATEC_SOURCES})
target_compile_options(slatec_reference PRIVATE -std=legacy -fallow-argument-mismatch -fno-range-check)
add_library(mess_reference STATIC
'''+ '\n'.join(names)+'''
)
target_include_directories(mess_reference PUBLIC "'''+str(source/'src')+'" "'+str(gsl/'include')+'''")
target_compile_options(mess_reference PRIVATE -fPIC -fno-strict-aliasing)
target_compile_options(mess_reference PUBLIC -include "'''+str(aliases)+'''")
target_link_libraries(mess_reference PUBLIC OpenMP::OpenMP_CXX slatec_reference
"'''+str(gsl/'lib/libgsl.dylib')+'" "'+str(gsl/'lib/libgslcblas.dylib')+'''"
"'''+str(blas)+'''")
add_executable(mess "'''+str(source/'src/mess_driver.cc')+'''")
target_link_libraries(mess PRIVATE mess_reference)
add_executable(mess_spectrum_reference "'''+str(root/'benchmarks/master_equation/mess_spectrum_reference.cc')+'''")
target_link_libraries(mess_spectrum_reference PRIVATE mess_reference)
add_executable(mess_abi_probe "'''+str(root/'benchmarks/master_equation/mess_abi_probe.cc')+'''")
target_link_libraries(mess_abi_probe PRIVATE mess_reference)
'''
    (wrapper/'CMakeLists.txt').write_text(cmake)
    build=wrapper/'build'
    with (wrapper/'configure.log').open('w') as log:
        subprocess.run(['/opt/homebrew/bin/cmake','-S',str(wrapper),'-B',str(build),
            '-DCMAKE_BUILD_TYPE=Release','-DCMAKE_CXX_COMPILER=/opt/homebrew/bin/g++-16',
            '-DCMAKE_Fortran_COMPILER=/opt/homebrew/bin/gfortran'],stdout=log,stderr=subprocess.STDOUT,check=True)
    with (wrapper/'build.log').open('w') as log:
        subprocess.run(['/opt/homebrew/bin/cmake','--build',str(build),'--parallel','8'],stdout=log,stderr=subprocess.STDOUT,check=True)
    revision=subprocess.check_output(['git','-C',str(source),'rev-parse','HEAD'],text=True).strip()
    status=subprocess.check_output(['git','-C',str(source),'status','--porcelain'],text=True)
    if status:
        raise RuntimeError('reference sources changed: '+status)
    probe=json.loads(subprocess.check_output([str(build/'mess_abi_probe')],text=True))
    identity=dict(blas_integer_bytes=8,blas_config=blas_config,abi_probe=probe,
        blas_sha256=hashlib.sha256(blas.read_bytes()).hexdigest(),
        integer_symbol_aliases_sha256=hashlib.sha256(aliases.read_bytes()).hexdigest(),
        repository='https://github.com/Auto-Mech/MESS',revision=revision,unmodified=True,
        wrapper_sha256=hashlib.sha256(cmake.encode()).hexdigest(),
        spectrum_adapter_sha256=hashlib.sha256((root/'benchmarks/master_equation/mess_spectrum_reference.cc').read_bytes()).hexdigest(),
        spectrum_executable_sha256=hashlib.sha256((build/'mess_spectrum_reference').read_bytes()).hexdigest(),
        executable_sha256=hashlib.sha256((build/'mess').read_bytes()).hexdigest(),
        compiler=subprocess.check_output(['/opt/homebrew/bin/g++-16','--version'],text=True).splitlines()[0],
        slatec_archive_sha256=hashlib.sha256((reference/'slatec_src.tgz').read_bytes()).hexdigest())
    (wrapper/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    print(json.dumps(identity,indent=2),flush=True)


if __name__=='__main__':
    main()

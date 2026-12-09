# Copyright (C) 2022-2025 Beijing QBoson Quantum Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
import os
import sys
from pathlib import Path
from setuptools import setup, Extension
from Cython.Build import cythonize
import numpy
HERE = Path(__file__).resolve().parent
ENV_KEY = 'KAIWU_DEV_CLASSICAL'

def resolve_sources():
    override = os.environ.get(ENV_KEY)
    if override:
        base = Path(override).expanduser().resolve()
        (cpp, header_dir) = (base / 'src' / 'sa.cpp', base / 'src')
        if not cpp.exists():
            (cpp, header_dir) = (base / 'sa.cpp', base)
    else:
        (cpp, header_dir) = (HERE / 'vendor' / 'sa.cpp', HERE / 'vendor')
    if not cpp.exists() or not (header_dir / 'sa.h').exists():
        sys.exit(f"FastSA kernel source not found:\n  expected {HERE / 'vendor' / 'sa.cpp'} and sa.h (shipped with the repository),\n  or set {ENV_KEY}=<kaiwu_dev>/src/kaiwu/classical to point to an external source tree.\n  Resolved path: {cpp}")
    return (cpp, header_dir)
(SA_CPP, SA_INC) = resolve_sources()
ext = Extension('fastsa_c', sources=['fastsa_c.pyx', str(SA_CPP)], include_dirs=[numpy.get_include(), str(SA_INC)], language='c++', extra_compile_args=['-std=c++17', '-O3'], extra_link_args=['-std=c++17'])
setup(name='fastsa_c', ext_modules=cythonize([ext], language_level=3))

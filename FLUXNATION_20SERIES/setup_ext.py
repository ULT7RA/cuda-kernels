"""
Build script for flux_ext FP16 PyTorch C++/CUDA extension — 20-series (SM 75, Turing).

Usage:
    py -3.10 setup_ext.py install

Compiles the FP16-only FLUXNATION kernel (no FP8, no CUTLASS).
Compatible with RTX 2060, 2070, 2080, 2080 Ti.
"""

import os

os.environ["CUDA_HOME"] = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
os.environ["CUDA_PATH"] = os.environ["CUDA_HOME"]

from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

ROOT = os.path.dirname(os.path.abspath(__file__))

setup(
    name="flux_ext",
    ext_modules=[
        CUDAExtension(
            name="flux_ext",
            sources=[
                os.path.join(ROOT, "csrc", "FLUXPATCH_FP16.cpp"),
                os.path.join(ROOT, "csrc", "FLUXNATION_FP16.cu"),
                os.path.join(ROOT, "flux_opt_fp16.cu"),
            ],
            include_dirs=[
                ROOT,  # SINGLE_STREAM_BLOCK_FP16.H
            ],
            extra_compile_args={
                "cxx": ["/O2", "/std:c++17", "/EHsc", "/MD"],
                "nvcc": [
                    "-O3",
                    "-std=c++17",
                    "-arch=sm_75",
                    "-DFLUX_TORCH_EXT=1",
                    "--allow-unsupported-compiler",
                    "-diag-suppress=20013",
                    "-diag-suppress=20015",
                    "-Xcompiler", "/MD",
                    "-Xcompiler", "/EHsc",
                    "-Xcompiler", "/Zc:preprocessor",
                ],
            },
            libraries=["cublas"],
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import os
import torch
import glob

from setuptools import find_packages, setup

from torch.utils.cpp_extension import (
    CppExtension,
    CUDAExtension,
    BuildExtension,
    CUDA_HOME,
)

library_name = "spmm_package"

if torch.__version__ >= "2.6.0":
    py_limited_api = True
else:
    py_limited_api = False


def get_extensions():
    debug_mode = os.getenv("DEBUG", "0") == "1"
    # use_cuda = os.getenv("USE_CUDA", "1") == "1"
    use_cuda = True 
    if debug_mode:
        print("Compiling in debug mode")

    use_cuda = use_cuda and torch.cuda.is_available() and CUDA_HOME is not None
    extension = CUDAExtension if use_cuda else CppExtension

    # Compute capabilities are automatically detected
    # SMS = [80, 86, 89]

    extra_link_args = []
    extra_compile_args = {
        "cxx": [
            "-O3" if not debug_mode else "-O0",
            "-fdiagnostics-color=always",
            "-DPy_LIMITED_API=0x03090000",  # min CPython version 3.9
        ],
        "nvcc": [
            "-O3" if not debug_mode else "-O0",
            # " ".join([f"-gencode arch=compute_{sm},code=sm_{sm}" for sm in SMS]),
            "-U__CUDA_NO_HALF_OPERATORS__",
            "-U__CUDA_NO_HALF2_OPERATORS__",    
            "-U__CUDA_NO_HALF_CONVERSIONS__",
            "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
            "--expt-relaxed-constexpr",
            "-std=c++17",
            "-lineinfo"
        ],
    }
    if debug_mode:
        extra_compile_args["cxx"].append("-g")
        extra_compile_args["nvcc"].append("-g")
        extra_link_args.extend(["-O0", "-g"])

    # this_dir = os.path.dirname(os.path.curdir)
    # extensions_dir = os.path.join(this_dir, library_name, "csrc")
    # sources = list(glob.glob(os.path.join(extensions_dir, "*.cpp")))
    sources = [f"{os.path.curdir}/spmm_package/csrc/spdp_wrapper.cu"]

    SPMM_PATH = os.environ["SPMM_PATH"]
    includes = [f"{SPMM_PATH}/build"]
    lib_dir = [f"{SPMM_PATH}/build"]
    lib = ["SpMM_API", "cublas"]

    ext_modules = [
        extension(
            f"{library_name}.spmm_module",
            sources,
            include_dirs=includes,
            library_dirs=lib_dir,
            libraries=lib,
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
            py_limited_api=py_limited_api,
        )
    ]

    return ext_modules


setup(
    name=library_name,
    version="0.1.0",
    packages=find_packages(),
    ext_modules=get_extensions(),
    install_requires=["torch"],
    description="Example of PyTorch C++ and CUDA extensions",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/pytorch/extension-cpp",
    cmdclass={"build_ext": BuildExtension},
    options={"bdist_wheel": {"py_limited_api": "cp39"}} if py_limited_api else {},
)

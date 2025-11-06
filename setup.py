import os

from setuptools import setup
from torch.utils.cpp_extension import (
    BuildExtension,
    CUDAExtension,
)


def get_extensions():
    debug_mode = os.getenv("DEBUG", "0") == "1"
    if debug_mode:
        print("Compiling in debug mode")

    extra_link_args = []
    extra_compile_args = {
        "nvcc": [
            "-O3" if not debug_mode else "-O0",
        ],
    }
    if debug_mode:
        extra_compile_args["nvcc"].append("-g")
        extra_link_args.extend(["-O0", "-g"])

    ext_modules = [
        CUDAExtension(
            "patchmatch._C",
            ["src/patchmatch/patchmatch.cu"],
            extra_compile_args=extra_compile_args,
            extra_link_args=extra_link_args,
        )
    ]

    return ext_modules


setup(
    packages=["patchmatch"],
    package_dir={"": "src"},
    py_modules=["patchmatch.ops"],
    ext_modules=get_extensions(),
    cmdclass={"build_ext": BuildExtension},
)

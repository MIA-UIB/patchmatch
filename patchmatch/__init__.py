"""PatchMatch k-nearest patch search: a PyTorch custom operator (CUDA kernels on the LibTorch stable ABI). See
patch_match for the semantics."""

from pathlib import Path

import torch

_library = Path(__file__).with_name("_C.abi3.so")
if not _library.is_file():
    raise ImportError(f"{_library} is missing: patchmatch was not built (see the README, Building from source)")
torch.ops.load_library(str(_library))  # the operator schema and its CUDA kernel

from .ops import K, PATCH_SIZES, patch_match, stack_matches  # noqa: E402
from .reference import patch_match_reference  # noqa: E402

__all__ = ["K", "PATCH_SIZES", "patch_match", "patch_match_reference", "stack_matches"]

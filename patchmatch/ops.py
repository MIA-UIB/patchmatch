"""Python API and registrations of the patchmatch operator.

The schema and the CUDA kernel come from the compiled extension (csrc/), loaded by __init__.py. This module registers
what the LibTorch stable ABI leaves to Python: the fake kernel used by torch.compile, and a CPU kernel that raises.
"""

import torch
from torch import Tensor

__all__ = ["K", "PATCH_SIZES", "patch_match", "stack_matches"]

K = 15  # matches per pixel (csrc/cuda/patchmatch.cuh)
PATCH_SIZES = tuple(range(1, 24, 2))  # supported patch sizes (csrc/cuda/patchmatch_kernel.cu, kMaxPatchSize)
_INT32_MAX = 2**31 - 1

_ops = torch.ops.patchmatch


def patch_match(
    a: Tensor, b: Tensor, patch_size: int = 3, n_iters: int = 10, *, seed: int | None = None
) -> tuple[Tensor, Tensor]:
    """For every pixel of a, finds K = 15 approximate nearest patches in b with PatchMatch (Barnes et al.,
    "PatchMatch: A randomized correspondence algorithm for structural image editing", SIGGRAPH 2009, Sec. 3).

    The distance between the patch of a at pixel (y, x) and the patch of b at position (yb, xb) is the sum of squared
    differences over the C channels and the patch_size x patch_size window centred on each pixel:
        cost = sum_{c, i, j} (a[n, c, y + i, x + j] - b[n, c, yb + i, xb + j])^2,  -r <= i, j <= r, r = patch_size // 2,
    with replicate padding (coordinates outside an image are clamped to its border), so every pixel of a gets matches
    and every position of b can be a match.

    The search starts from K distinct random positions and alternates n_iters times propagation (the best match of
    the neighbours at distances 1, 2, 4 and 8 in the four directions, shifted back by the same displacement) and
    random search (one candidate per radius max(Hb, Wb), max(Hb, Wb) / 2, ..., 1 around the best match). The K matches
    of a pixel are distinct, but they are approximate: not necessarily the K nearest patches (patch_match_reference
    computes those exactly, by brute force).

    Args:
        a: (B, C, H, W), float32, float64, float16 or bfloat16, on a CUDA device.
        b: (B, C, Hb, Wb), the dtype and device of a, with Hb * Wb >= K. b may be a (self-similarity).
        patch_size: odd, from 1 to 23 (one compiled kernel per size).
        n_iters: propagation and random search iterations (0: random matches only).
        seed: seed of the random draws, an int or a 0-dim int64 CPU tensor. None (default) draws one from torch's
            default CPU generator, so the results follow torch.manual_seed (in eager mode; under torch.compile the
            draw is part of the graph and uses its random number generation).

    Returns:
        shift_map: (B, 2, K, H, W) int64, the matches as absolute (row, col) positions in b:
            shift_map[n, :, k, y, x] = (yb, xb), with 0 <= yb < Hb and 0 <= xb < Wb.
        cost_map: (B, K, H, W), the patch distance of every match, float64 for float64 inputs and float32 otherwise
            (distances accumulate in float32 for float16/bfloat16 inputs).
        The matches of every pixel are sorted by increasing cost (ties by position), so k = 0 is the best one; with
        b = a, that is the pixel itself (cost 0) once the search has found it.

    Notes:
        - Deterministic given the seed: the random draws depend only on (seed, iteration, pixel), and propagation
          reads the best matches of the previous step, not those being updated. The draws do not depend on the batch
          index either, so the result of an image does not depend on the rest of the batch.
        - Not differentiable: the inputs are detached. Gradients flow through stack_matches (the matched values),
          with the matches treated as constants.
        - CUDA only (a CPU tensor raises NotImplementedError). Supports torch.compile, also with fullgraph=True and
          seed=None (the seed is a tensor: changing it does not recompile; a changing int seed recompiles once,
          then is dynamic), and torch.library.opcheck.
        - NaN or infinite inputs give NaN/infinite costs, and the order of such matches is arbitrary.
    """
    if seed is None:
        seed = torch.randint(-(2**63), 2**63 - 1, (), dtype=torch.int64)  # torch's default CPU generator
    elif not isinstance(seed, Tensor):
        seed = torch.tensor(seed, dtype=torch.int64)
    return _ops.patch_match.default(a.detach(), b.detach(), patch_size, n_iters, seed)


def stack_matches(values: Tensor, shift_map: Tensor) -> Tensor:
    """Gathers the values at the matched positions: output[n, c * K + k, y, x] = values[n, c, yb, xb], with
    (yb, xb) = shift_map[n, :, k, y, x].

    Args:
        values: (B, C, Hb, Wb), any dtype, on the grid of b (e.g. b itself, or features aligned with it).
        shift_map: (B, 2, K, H, W) integer (row, col) positions in values, e.g. from patch_match (any K). They must
            lie inside values (not checked, to avoid a device synchronization): a row outside makes gather fail, but
            a column outside silently wraps to the next or previous row. values must have the width of b.

    Returns:
        (B, C * K, H, W), channels ordered (c, k). Differentiable w.r.t. values (the gradient adds into the matched
        positions); the positions are constants.
    """
    if values.dim() != 4:
        raise ValueError(f"stack_matches: values must be 4D (B, C, Hb, Wb), got {values.dim()}D")
    if shift_map.dim() != 5 or shift_map.size(1) != 2:
        raise ValueError(f"stack_matches: shift_map must be (B, 2, K, H, W), got {tuple(shift_map.shape)}")
    if shift_map.is_floating_point() or shift_map.is_complex():
        raise ValueError(f"stack_matches: shift_map must be an integer tensor, got {shift_map.dtype}")
    torch._check(values.size(0) == shift_map.size(0), lambda: "stack_matches: values and shift_map batch sizes differ")
    batch, channels, _, width_b = values.shape
    _, _, k, height, width = shift_map.shape
    index = (shift_map[:, 0] * width_b + shift_map[:, 1]).long().reshape(batch, 1, k * height * width)
    stacked = values.flatten(2).gather(2, index.expand(batch, channels, -1))
    return stacked.reshape(batch, channels * k, height, width)


def _cost_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.float64 if dtype == torch.float64 else torch.float32


def _check_arguments(a: Tensor, b: Tensor, patch_size: int, n_iters: int) -> None:
    """The checks of the CUDA kernel (csrc/cuda/patchmatch_kernel.cu, check_arguments), for the fake kernel."""
    torch._check(a.dim() == 4, lambda: f"patch_match: a must be 4D (B, C, H, W), got {a.dim()}D")
    torch._check(b.dim() == 4, lambda: f"patch_match: b must be 4D (B, C, Hb, Wb), got {b.dim()}D")
    torch._check(a.device == b.device, lambda: "patch_match: a and b must be on the same device")
    torch._check(
        a.dtype in (torch.float32, torch.float64, torch.float16, torch.bfloat16),
        lambda: f"patch_match: unsupported dtype {a.dtype}",
    )
    torch._check(b.dtype == a.dtype, lambda: "patch_match: a and b must have the same dtype")
    torch._check(a.size(0) == b.size(0), lambda: f"patch_match: a has batch size {a.size(0)}, b has {b.size(0)}")
    torch._check(a.size(1) == b.size(1), lambda: f"patch_match: a has {a.size(1)} channels, b has {b.size(1)}")
    torch._check(a.size(1) > 0, lambda: "patch_match: a and b must have at least one channel")
    torch._check(
        patch_size in PATCH_SIZES,
        lambda: f"patch_match: patch_size must be odd and between 1 and {PATCH_SIZES[-1]}, got {patch_size}",
    )
    torch._check(n_iters >= 0, lambda: f"patch_match: n_iters must be non-negative, got {n_iters}")
    torch._check(
        b.size(2) * b.size(3) >= K,
        lambda: f"patch_match: b must have at least K = {K} pixels, got {b.size(2)} x {b.size(3)}",
    )
    channels, height, width = a.shape[1:]
    torch._check(
        channels * height * width <= _INT32_MAX
        and channels * b.size(2) * b.size(3) <= _INT32_MAX
        and 2 * K * height * width <= _INT32_MAX,
        lambda: "patch_match: the images are too large",
    )
    torch._check(height <= 8 * 65535, lambda: f"patch_match: a is too tall ({height} rows)")  # grid y limit (.cu)


def _check_seed(seed: Tensor) -> None:
    torch._check(
        seed.device.type == "cpu" and seed.dim() == 0 and seed.dtype == torch.int64,
        lambda: "patch_match: seed must be a 0-dim int64 CPU tensor",
    )


@torch.library.register_fake("patchmatch::patch_match")
def _(a, b, patch_size, n_iters, seed):
    _check_arguments(a, b, patch_size, n_iters)
    _check_seed(seed)
    batch, _, height, width = a.shape
    shift_map = a.new_empty((batch, 2, K, height, width), dtype=torch.int64)
    cost_map = a.new_empty((batch, K, height, width), dtype=_cost_dtype(a.dtype))
    return shift_map, cost_map


@torch.library.register_kernel("patchmatch::patch_match", "cpu")
def _(a, b, patch_size, n_iters, seed):
    raise NotImplementedError(
        "patchmatch::patch_match has no CPU implementation: move a and b to a CUDA device (patch_match_reference "
        "computes the exact K nearest patches by brute force, for small images)"
    )

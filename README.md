# patchmatch

Approximate k-nearest patch search with PatchMatch (Barnes et al., SIGGRAPH 2009) as a PyTorch custom operator:
CUDA kernels on the LibTorch stable ABI (one binary for every torch >= 2.14 and CPython >= 3.10), with a fake kernel
for `torch.compile`.

## What it computes

For every pixel of `a` (B, C, H, W), `patch_match` finds K = 15 patches of `b` (B, C, Hb, Wb) with a small patch
distance: the sum of squared differences over the C channels and the P x P windows centred on both pixels,

    cost = sum_{c, i, j} (a[n, c, y + i, x + j] - b[n, c, yb + i, xb + j])^2,   -P//2 <= i, j <= P//2,

with replicate padding (coordinates outside an image are clamped to its border), so every pixel of `a` gets matches
and every position of `b` can be one. The search starts from K distinct random positions and alternates `n_iters`
times propagation (the best match of the neighbours at distances 1, 2, 4 and 8, shifted back) and random search
(candidates in windows of halving radius around the best match). `b` may be `a` (self-similarity).

## API

```python
import torch
from patchmatch import patch_match, stack_matches

x = torch.randn(4, 64, 128, 128, device="cuda")
shift_map, cost_map = patch_match(x, x, patch_size=3, n_iters=5)  # seed=None: drawn from torch's CPU generator
blocks = stack_matches(x, shift_map)  # (4, 64 * 15, 128, 128), differentiable w.r.t. x
```

- `patch_match(a, b, patch_size=3, n_iters=10, *, seed=None) -> (shift_map, cost_map)`
  - `a`, `b`: CUDA tensors of the same dtype (float32, float64, float16 or bfloat16), batch size and channels;
    `Hb * Wb >= K`.
  - `patch_size`: odd, 1 to 23 (`patchmatch.PATCH_SIZES`).
  - `shift_map`: (B, 2, K, H, W) int64, absolute (row, col) positions in `b`.
  - `cost_map`: (B, K, H, W), float64 for float64 inputs, float32 otherwise.
  - The K matches of a pixel are distinct and sorted by increasing cost (ties by position), so k = 0 is the best;
    with `b = a`, that is the pixel itself (cost 0) once found.
- `stack_matches(values, shift_map) -> (B, C * K, H, W)`: `values` (B, C, Hb, Wb) gathered at the matches, channels
  ordered (c, k): `out[n, c * K + k, y, x] = values[n, c, *shift_map[n, :, k, y, x]]`. Works for any K.
- `patch_match_reference(a, b, patch_size)`: the exact K nearest patches by brute force (pure PyTorch, any device),
  with the same outputs and order. Time and memory grow with H W Hb Wb: for tests and small images.

## Notes and limitations

- **Approximate.** The matches are not necessarily the K nearest patches; more iterations get closer. On smooth
  32 x 32 test images about 60 % (P = 3, 5 iterations) to 80 % (P = 7, 10 iterations) of the exact 15 nearest
  patches are found, and the best match is almost always exact.
- **Deterministic given the seed.** The random draws depend only on (seed, iteration, pixel), and propagation reads
  the best matches of the previous step (not those being updated in the same kernel, the usual race of GPU
  PatchMatch). An image's result does not depend on the rest of the batch.
- **Not differentiable.** `patch_match` detaches its inputs; gradients flow through `stack_matches`, with the
  matches as constants.
- **CUDA only.** CPU tensors raise `NotImplementedError` (use `patch_match_reference` for small images).
- **torch.compile.** Supported; `seed=None` draws the seed outside the graph (a graph break): pass an `int` seed to
  compile with `fullgraph=True`.
- K = 15 is fixed at compile time (the min-max heap needs K = 2^n - 1).
- Each image must have fewer than 2^31 elements (and 2 K H W < 2^31).

## Installation

Prebuilt wheels (Linux x86_64, CUDA 13, any PyTorch >= 2.14 built for CUDA 13, any CPython >= 3.10) are attached to
the [GitHub releases](https://github.com/MIA-UIB/patchmatch/releases). With uv:

```toml
[tool.uv.sources]
patchmatch = { url = "https://github.com/MIA-UIB/patchmatch/releases/download/v1.0.0rc1/patchmatch-1.0.0rc1-cp310-abi3-manylinux_2_28_x86_64.whl" }
```

or `pip install <wheel URL>`.

To build from source, install a CUDA toolkit with the same major version as your torch (`torch.version.cuda`), then

```bash
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9" MAX_JOBS=4 pip install --no-build-isolation .
```

- `TORCH_CUDA_ARCH_LIST`: the GPU architectures to compile (default: `7.5;8.0;8.6;8.9;9.0;10.0;12.0+PTX`; one
  architecture builds much faster).
- `MAX_JOBS`: parallel compilation jobs.
- `DEBUG=1`: `-O0 -g` build.

## Development

```bash
CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9" python setup.py build_ext --inplace
PYTHONPATH=. python -m pytest tests   # pip install -e ".[test]" for the test dependencies
```

Layout: `patchmatch/csrc/patchmatch.cpp` (operator schema), `patchmatch/csrc/cuda/` (kernels and device helpers),
`patchmatch/ops.py` (Python API, fake and CPU kernels), `patchmatch/reference.py` (brute-force reference).

## Origin and license

- Algorithm: C. Barnes, E. Shechtman, A. Finkelstein, D. B. Goldman, "PatchMatch: A randomized correspondence
  algorithm for structural image editing", ACM Transactions on Graphics 28(3), SIGGRAPH 2009.
- The CUDA kernels and the min-max heap are modified from [ncherel/psal](https://github.com/ncherel/psal)
  (Copyright (c) 2022 Nicolas Cherel, MIT license; the notice is kept in `patchmatch/csrc/cuda/`).
- This package: MIT license, see [LICENSE](LICENSE).

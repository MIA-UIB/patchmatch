"""Tests of patch_match and stack_matches: registration (opcheck), output contract (shapes, dtypes, ranges, costs,
order, distinct matches), search quality against the brute-force reference, seeds, batches, layouts, dtypes, edge
cases, errors and torch.compile. patch_match tests are skipped without a GPU."""

import pytest
import torch
import torch.nn.functional as F
from torch.library import opcheck

from patchmatch import K, PATCH_SIZES, patch_match, patch_match_reference, stack_matches
from patchmatch.reference import patch_costs

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
DEVICES = ["cpu", pytest.param("cuda", marks=cuda)]

# (B, C, H, W, Hb, Wb, patch_size, n_iters)
CONFIGS = [
    (1, 1, 9, 11, 9, 11, 1, 3),
    (2, 3, 16, 12, 16, 12, 3, 5),
    (2, 4, 13, 17, 9, 23, 5, 4),
    (3, 8, 10, 10, 12, 8, 7, 2),
    (1, 2, 4, 6, 3, 5, 9, 3),  # b with exactly K pixels, patches larger than the images
]


def structured(batch, channels, height, width, *, seed=0, device="cuda", dtype=torch.float32):
    """Smooth random images with some noise: patch neighbourhoods with spatial coherence, as in natural images."""
    g = torch.Generator().manual_seed(seed)
    x = sum(
        F.interpolate(torch.randn(batch, channels, s, s, generator=g), size=(height, width), mode="bilinear")
        for s in (2, 4, 8)
    )
    x = x + 0.05 * torch.randn(x.shape, generator=g)
    return x.to(device, dtype)


def make_inputs(config, *, dtype=torch.float32, seed=0):
    batch, channels, height, width, height_b, width_b, _, _ = config
    a = structured(batch, channels, height, width, seed=seed, dtype=dtype)
    b = structured(batch, channels, height_b, width_b, seed=seed + 1, dtype=dtype)
    return a, b


def positions(shift_map, width_b):
    return shift_map[:, 0] * width_b + shift_map[:, 1]  # (B, K, H, W)


def assert_valid(a, b, patch_size, shift_map, cost_map):
    """The output contract: shapes, dtypes, positions inside b, distinct matches sorted by cost, exact costs."""
    batch, _, height, width = a.shape
    height_b, width_b = b.shape[2:]
    assert shift_map.shape == (batch, 2, K, height, width) and shift_map.dtype == torch.int64
    cost_dtype = torch.float64 if a.dtype == torch.float64 else torch.float32
    assert cost_map.shape == (batch, K, height, width) and cost_map.dtype == cost_dtype
    assert shift_map.device == cost_map.device == a.device
    assert (shift_map[:, 0] >= 0).all() and (shift_map[:, 0] < height_b).all()
    assert (shift_map[:, 1] >= 0).all() and (shift_map[:, 1] < width_b).all()
    pos = positions(shift_map, width_b)
    assert (pos.sort(dim=1).values.diff(dim=1) != 0).all(), "the K matches of a pixel must be distinct"
    assert (cost_map.diff(dim=1) >= 0).all(), "the matches must be sorted by increasing cost"
    tol = 1e-10 if cost_dtype == torch.float64 else 1e-5
    torch.testing.assert_close(cost_map, patch_costs(a, b, shift_map, patch_size), rtol=tol, atol=tol)


def recall(shift_map, reference_shift_map, width_b):
    """Fraction of the exact K nearest patches that were found."""
    found = positions(shift_map, width_b).unsqueeze(2)  # (B, K, 1, H, W)
    exact = positions(reference_shift_map, width_b).unsqueeze(1)  # (B, 1, K, H, W)
    return (found == exact).any(dim=1).double().mean().item()


@cuda
@pytest.mark.parametrize("config", CONFIGS)
def test_opcheck(config):
    a, b = make_inputs(config)
    opcheck(torch.ops.patchmatch.patch_match.default, (a, b, config[6], config[7], torch.tensor(1234)))


@cuda
@pytest.mark.parametrize("config", CONFIGS)
def test_output_contract(config):
    a, b = make_inputs(config)
    shift_map, cost_map = patch_match(a, b, config[6], config[7], seed=0)
    assert_valid(a, b, config[6], shift_map, cost_map)


@cuda
@pytest.mark.parametrize("patch_size", PATCH_SIZES)
def test_every_patch_size(patch_size):
    a = structured(1, 2, 12, 14)
    shift_map, cost_map = patch_match(a, a, patch_size, 2, seed=0)
    assert_valid(a, a, patch_size, shift_map, cost_map)


@cuda
@pytest.mark.parametrize("dtype", [torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("channels", [3, 16])
def test_dtypes(dtype, channels):
    """Costs are computed in float32 (float64 for float64) from the values as stored, through the scalar path and the
    16-byte vector loads (16 channels: a multiple of every vector width)."""
    batch, _, height, width, height_b, width_b, patch_size, n_iters = CONFIGS[2]
    config = (batch, channels, height, width, height_b, width_b, patch_size, n_iters)
    a, b = make_inputs(config, dtype=dtype)
    shift_map, cost_map = patch_match(a, b, patch_size, n_iters, seed=0)
    assert_valid(a, b, patch_size, shift_map, cost_map)


@cuda
@pytest.mark.parametrize("shape_b", [(1, 15), (15, 1)])
def test_b_with_exactly_k_pixels_in_a_line(shape_b):
    a = structured(1, 2, 6, 7)
    b = structured(1, 2, *shape_b, seed=1)
    shift_map, cost_map = patch_match(a, b, 3, 3, seed=0)
    assert_valid(a, b, 3, shift_map, cost_map)


@cuda
def test_self_matching():
    """With b = a every pixel finds itself (cost 0), as its best match: noise has no other zero-cost patch."""
    a = torch.randn(2, 4, 20, 24, device="cuda")
    shift_map, cost_map = patch_match(a, a, 3, 10, seed=0)
    rows = torch.arange(20, device="cuda").view(20, 1).expand(20, 24)
    cols = torch.arange(24, device="cuda").view(1, 24).expand(20, 24)
    assert (shift_map[:, 0, 0] == rows).all() and (shift_map[:, 1, 0] == cols).all()
    assert (cost_map[:, 0] == 0).all() and (cost_map[:, 1] > 0).all()


@cuda
@pytest.mark.parametrize("patch_size, n_iters, min_recall", [(3, 5, 0.55), (5, 10, 0.72), (7, 10, 0.74)])
def test_recall_against_reference(patch_size, n_iters, min_recall):
    """PatchMatch approximates the exact K nearest patches: the thresholds are about 0.04 below the lowest recall
    over seeds 0 to 9 (0.59, 0.76, 0.78). More iterations reduce the costs, and the best match is almost always the
    exact one."""
    a = structured(2, 3, 32, 32, seed=1)
    reference_shift_map, reference_cost = patch_match_reference(a, a, patch_size)
    shift_map, cost_map = patch_match(a, a, patch_size, n_iters, seed=0)
    assert recall(shift_map, reference_shift_map, 32) > min_recall
    _, initial_cost = patch_match(a, a, patch_size, 0, seed=0)
    assert cost_map.sum() < 0.5 * initial_cost.sum()
    assert (cost_map >= reference_cost * (1 - 1e-5) - 1e-6).all(), "no match can beat the exact k-th neighbour"
    assert (cost_map[:, 0] <= reference_cost[:, 0] + 1e-6).double().mean() > 0.99


@cuda
def test_exact_when_b_has_k_pixels():
    """With exactly K positions in b, the K matches are all of them: the result is exact."""
    a, b = make_inputs(CONFIGS[4])
    for n_iters in (0, 3):
        shift_map, cost_map = patch_match(a, b, 9, n_iters, seed=0)
        reference_shift_map, reference_cost = patch_match_reference(a, b, 9)
        assert torch.equal(shift_map, reference_shift_map)
        torch.testing.assert_close(cost_map, reference_cost)


@cuda
def test_seeds():
    """The same seed reproduces the result bitwise, other seeds change it, and seed=None follows torch.manual_seed."""
    a, b = make_inputs(CONFIGS[1])
    first = patch_match(a, b, 3, 5, seed=7)
    assert all(torch.equal(x, y) for x, y in zip(first, patch_match(a, b, 3, 5, seed=7)))
    assert not torch.equal(first[0], patch_match(a, b, 3, 5, seed=8)[0])
    assert not torch.equal(first[0], patch_match(a, b, 3, 5, seed=-7)[0])
    torch.manual_seed(0)
    unseeded = patch_match(a, b, 3, 5)
    assert not torch.equal(unseeded[0], patch_match(a, b, 3, 5)[0])
    torch.manual_seed(0)
    assert all(torch.equal(x, y) for x, y in zip(unseeded, patch_match(a, b, 3, 5)))


@cuda
def test_batch_independence():
    """Each image of a batch gets the result it would get alone (the random draws do not depend on the batch
    index), and different images get different matches."""
    a = structured(5, 3, 15, 18, seed=3)
    b = structured(5, 3, 14, 11, seed=4)
    shift_map, cost_map = patch_match(a, b, 5, 4, seed=11)
    assert_valid(a, b, 5, shift_map, cost_map)
    for i in range(5):
        alone = patch_match(a[i : i + 1], b[i : i + 1], 5, 4, seed=11)
        assert torch.equal(alone[0], shift_map[i : i + 1]) and torch.equal(alone[1], cost_map[i : i + 1])
    assert not torch.equal(shift_map[0], shift_map[1])


@cuda
def test_layouts():
    """NCHW, channels-last and unaligned inputs (the scalar, not vectorized, channel loop) give the same result."""
    a, b = make_inputs((2, 8, 12, 13, 11, 10, 3, 4), dtype=torch.float64)
    want = patch_match(a, b, 3, 4, seed=5)
    got = patch_match(a.to(memory_format=torch.channels_last), b.to(memory_format=torch.channels_last), 3, 4, seed=5)
    assert all(torch.equal(x, y) for x, y in zip(got, want))

    def unaligned(x):  # channels-last contiguous, at an odd element offset
        n, c, h, w = x.shape
        buffer = torch.empty(n * c * h * w + 1, dtype=x.dtype, device=x.device)[1:]
        view = buffer.view(n, h, w, c).permute(0, 3, 1, 2)
        view.copy_(x)
        return view

    got = patch_match(unaligned(a), unaligned(b), 3, 4, seed=5)
    assert torch.equal(got[0], want[0])
    torch.testing.assert_close(got[1], want[1], rtol=1e-12, atol=1e-12)
    got = patch_match(a[:, 1:4], b[:, 1:4], 3, 4, seed=5)  # non-contiguous, C = 3
    assert_valid(a[:, 1:4], b[:, 1:4], 3, *got)


@cuda
def test_empty():
    for shape in [(0, 3, 8, 8), (2, 3, 0, 8), (2, 3, 8, 0)]:
        a = torch.randn(shape, device="cuda")
        b = torch.randn(shape[0], 3, 4, 4, device="cuda")
        shift_map, cost_map = patch_match(a, b, 3, 2, seed=0)
        assert shift_map.shape == (shape[0], 2, K, *shape[2:]) and cost_map.shape == (shape[0], K, *shape[2:])


@cuda
def test_no_gradients():
    """The outputs are constants; gradients flow through stack_matches."""
    a = torch.randn(1, 2, 8, 8, device="cuda", requires_grad=True)
    shift_map, cost_map = patch_match(a, a, 3, 2, seed=0)
    assert not shift_map.requires_grad and not cost_map.requires_grad
    stack_matches(a, shift_map).sum().backward()
    assert a.grad is not None and a.grad.sum() == 2 * K * 64  # C K H W ones


@cuda
def test_argument_errors():
    a = torch.randn(1, 3, 8, 8, device="cuda")
    for patch_size in [0, 2, -1, 25]:
        with pytest.raises(RuntimeError, match="patch_size"):
            patch_match(a, a, patch_size, seed=0)
    with pytest.raises(RuntimeError, match="channels"):
        patch_match(a, torch.randn(1, 4, 8, 8, device="cuda"), seed=0)
    with pytest.raises(RuntimeError, match="batch size"):
        patch_match(a, torch.randn(2, 3, 8, 8, device="cuda"), seed=0)
    with pytest.raises(RuntimeError, match="dtype"):
        patch_match(a, a.double(), seed=0)
    with pytest.raises(RuntimeError, match="must be float"):
        patch_match(a.int(), a.int(), seed=0)
    with pytest.raises(RuntimeError, match="at least K"):
        patch_match(a, a[..., :2, :7], seed=0)
    with pytest.raises(RuntimeError, match="n_iters"):
        patch_match(a, a, 3, -1, seed=0)
    with pytest.raises(RuntimeError, match="4D"):
        patch_match(a[0], a[0], seed=0)
    with pytest.raises(RuntimeError, match="CUDA"):
        patch_match(a, a.cpu(), seed=0)
    with pytest.raises(NotImplementedError, match="CUDA"):
        patch_match(a.cpu(), a.cpu(), seed=0)


@cuda
def test_torch_compile_fullgraph():
    a = structured(2, 4, 12, 12)

    def fn(x):
        shift_map, cost_map = patch_match(x, x, 3, 4, seed=3)
        return stack_matches(x, shift_map) * 2, cost_map

    compiled = torch.compile(fn, fullgraph=True, dynamic=False)
    x = a.clone().requires_grad_()
    got = compiled(x)
    got[0].square().sum().backward()
    y = a.clone().requires_grad_()
    want = fn(y)
    want[0].square().sum().backward()
    for g, w in zip([*got, x.grad], [*want, y.grad]):
        torch.testing.assert_close(g, w)


@cuda
def test_torch_compile_seeds_do_not_recompile():
    """The seed is a tensor: with seed=None (drawn inside the graph) or many different int seeds, a fullgraph
    compilation runs without hitting the recompilation limit (8), and int seeds give the eager results."""
    a = structured(1, 3, 12, 12)
    torch._dynamo.reset()
    unseeded = torch.compile(lambda x: patch_match(x, x, 3, 2), fullgraph=True)
    for _ in range(12):
        assert_valid(a, a, 3, *unseeded(a))
    seeded = torch.compile(lambda x, seed: patch_match(x, x, 3, 2, seed=seed), fullgraph=True)
    for seed in range(12):
        got = seeded(a, torch.tensor(seed))
        assert all(torch.equal(x, y) for x, y in zip(got, patch_match(a, a, 3, 2, seed=seed)))
    torch._dynamo.reset()


@pytest.mark.parametrize("device", DEVICES)
def test_stack_matches_semantics(device):
    """output[n, c * K + k, y, x] = values[n, c, shift_map[n, 0, k, y, x], shift_map[n, 1, k, y, x]], for any K."""
    g = torch.Generator().manual_seed(0)
    values = torch.randn(2, 3, 5, 7, generator=g).to(device)
    shift_map = torch.stack(
        [torch.randint(0, 5, (2, 4, 6, 4), generator=g), torch.randint(0, 7, (2, 4, 6, 4), generator=g)], dim=1
    ).to(device)
    out = stack_matches(values, shift_map)
    assert out.shape == (2, 3 * 4, 6, 4)
    want = torch.empty_like(out)
    for n in range(2):
        for c in range(3):
            for k in range(4):
                want[n, c * 4 + k] = values[n, c][shift_map[n, 0, k], shift_map[n, 1, k]]
    assert torch.equal(out, want)
    assert torch.equal(stack_matches(values, shift_map.int()), want)


@pytest.mark.parametrize("device", DEVICES)
def test_stack_matches_gradcheck(device):
    g = torch.Generator().manual_seed(0)
    values = torch.randn(2, 3, 4, 5, generator=g, dtype=torch.float64).to(device).requires_grad_()
    shift_map = torch.stack(
        [torch.randint(0, 4, (2, 6, 3, 3), generator=g), torch.randint(0, 5, (2, 6, 3, 3), generator=g)], dim=1
    ).to(device)
    assert torch.autograd.gradcheck(lambda v: stack_matches(v, shift_map), (values,), nondet_tol=1e-12)


@pytest.mark.parametrize("device", DEVICES)
def test_reference(device):
    """The brute-force oracle against a direct loop over all positions."""
    a = torch.randn(1, 2, 4, 5, dtype=torch.float64, device=device)
    b = torch.randn(1, 2, 3, 6, dtype=torch.float64, device=device)
    shift_map, cost = patch_match_reference(a, b, 3, max_elements=100)  # several chunks
    pa = F.pad(a, (1, 1, 1, 1), mode="replicate")
    pb = F.pad(b, (1, 1, 1, 1), mode="replicate")
    for y in range(4):
        for x in range(5):
            patch = pa[0, :, y : y + 3, x : x + 3]
            windows = [pb[0, :, i : i + 3, j : j + 3] for i in range(3) for j in range(6)]
            d = torch.stack([(patch - window).square().sum() for window in windows])
            d, order = torch.sort(d, stable=True)
            torch.testing.assert_close(cost[0, :, y, x], d[:K])
            assert torch.equal(shift_map[0, 0, :, y, x] * 6 + shift_map[0, 1, :, y, x], order[:K])

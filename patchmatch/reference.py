"""Exact pure-PyTorch counterparts of patch_match (brute force, any device), for tests and small images."""

import torch
import torch.nn.functional as F
from torch import Tensor

from .ops import K, PATCH_SIZES, _cost_dtype, stack_matches

__all__ = ["patch_costs", "patch_match_reference"]


def _patches(x: Tensor, patch_size: int) -> Tensor:
    """(B, C, H, W) -> (B, C * P * P, H, W) float64 patches centred on every pixel, with replicate padding."""
    r = patch_size // 2
    batch, _, height, width = x.shape
    padded = F.pad(x.double(), (r, r, r, r), mode="replicate") if r > 0 else x.double()
    return F.unfold(padded, patch_size).reshape(batch, -1, height, width)


def patch_costs(a: Tensor, b: Tensor, shift_map: Tensor, patch_size: int) -> Tensor:
    """The patch distances of the given matches (the cost_map of patch_match for its shift_map), computed in
    float64 and returned in the cost dtype of patch_match: (B, K', H, W) for shift_map (B, 2, K', H, W)."""
    patches_a = _patches(a, patch_size)  # (B, C P^2, H, W)
    matched = stack_matches(_patches(b, patch_size), shift_map)  # (B, C P^2 K', H, W)
    matched = matched.reshape(patches_a.size(0), patches_a.size(1), -1, *patches_a.shape[2:])
    return (matched - patches_a.unsqueeze(2)).square().sum(1).to(_cost_dtype(a.dtype))


def patch_match_reference(
    a: Tensor, b: Tensor, patch_size: int = 3, *, max_elements: int = 2**25
) -> tuple[Tensor, Tensor]:
    """The exact K nearest patches of every pixel of a in b, by brute force: what patch_match approximates, with the
    same distance, outputs and order (increasing cost, ties by position row * Wb + col). Computed in float64 in
    chunks of at most max_elements differences; time and memory grow with H W Hb Wb C patch_size^2, so it is meant
    for small images."""
    torch._check(patch_size in PATCH_SIZES, lambda: f"patch_match_reference: unsupported patch_size {patch_size}")
    torch._check(a.dim() == 4 and b.dim() == 4 and a.shape[:2] == b.shape[:2], lambda: "a and b must be (B, C, ., .)")
    torch._check(b.size(2) * b.size(3) >= K, lambda: f"patch_match_reference: b must have at least {K} pixels")
    batch, _, height, width = a.shape
    width_b = b.size(3)
    queries = _patches(a, patch_size).flatten(2)  # (B, C P^2, H W)
    keys = _patches(b, patch_size).flatten(2)  # (B, C P^2, Hb Wb)
    chunk = max(1, max_elements // max(1, batch * keys.size(1) * keys.size(2)))
    costs, positions = [], []
    for start in range(0, height * width, chunk):
        q = queries[:, :, start : start + chunk]
        d = (q.unsqueeze(3) - keys.unsqueeze(2)).square().sum(1)  # (B, chunk, Hb Wb)
        d, order = torch.sort(d, dim=2, stable=True)
        costs.append(d[..., :K])
        positions.append(order[..., :K])
    cost = torch.cat(costs, 1).transpose(1, 2).reshape(batch, K, height, width)
    position = torch.cat(positions, 1).transpose(1, 2).reshape(batch, K, height, width)
    shift_map = torch.stack([position // width_b, position % width_b], dim=1)
    return shift_map, cost.to(_cost_dtype(a.dtype))

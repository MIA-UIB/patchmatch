import torch
from torch import Tensor

__all__ = ["patch_match"]


def patch_match(
    t1: Tensor,
    t2: Tensor,
    patch_size: int = 3,
    n_iters: int = 10
) -> Tensor:
    return torch.ops.patchmatch.patch_match.default(
        t1, t2, patch_size, n_iters
    )


@torch.library.register_fake("patchmatch::patch_match")
def _(t1, t2, patch_size, n_iters):
    torch._check(t1.ndimension() == 4)
    torch._check(t2.ndimension() == 4)
    torch._check(t1.size(1) == t2.size(1))
    torch._check(n_iters > 0)
    torch._check(patch_size > 0 and patch_size < 25 and patch_size % 2 == 1)

    torch._check(t1.dtype == t2.dtype)
    torch._check(t1.device == t2.device)

    k_neighbours = 3
    out_h = t1.size(2)
    out_w = t2.size(3)

    shift_map = torch.empty((t1.size(0), 2, k_neighbours, out_h, out_w), dtype=torch.int32, device=t1.device)
    cost_map = torch.empty((t1.size(0), k_neighbours, out_h, out_w), dtype=t1.dtype, device=t1.device)
    return shift_map, cost_map


def _backward(ctx, shift_map_grad, cost_map_grad):
    t1, t2, shift_map = ctx.saved_tensors
    grad_t1, grad_t2 = None, None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        grad_t1, grad_t2 = (
            torch.ops.patchmatch.patch_match_backward.default(
                t1,
                t2,
                shift_map,
                cost_map_grad,
                ctx.patch_size
            )
        )
    return grad_t1, grad_t2, None, None


def _setup_context(ctx, inputs, output):
    (
        t1,
        t2,
        patch_size,
        n_iters,
    ) = inputs
    (shift_map, cost_map) = output
    ctx.patch_size = patch_size
    saved_t1, saved_t2, saved_shifts = None, None, None
    if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
        saved_t1 = t1
        saved_t2 = t2
        saved_shifts = shift_map
    ctx.save_for_backward(saved_t1, saved_t2, saved_shifts)


torch.library.register_autograd(
    "patchmatch::patch_match",
    _backward,
    setup_context=_setup_context,
)


@torch.library.register_fake("patchmatch::patch_match_backward")
def _(
    t1,
    t2,
    shift_map,
    cost_map_grad,
    patch_size
):
    grad_t1 = torch.empty_like(t1)
    grad_t2 = torch.empty_like(t2)
    return grad_t1, grad_t2

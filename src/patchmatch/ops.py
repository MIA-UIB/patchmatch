import torch
from einops import rearrange, repeat
from torch.autograd import Function

from ._C import backward, patchmatch


class PatchMatch(Function):
    @staticmethod
    def forward(a, b, patch_size=3, n_iters=10):
        shift_map, cost_map = patchmatch(a, b, patch_size, n_iters=n_iters)
        torch.cuda.synchronize()
        return shift_map, cost_map

    @staticmethod
    def backward(ctx, shift_map_grad, cost_map_grad):
        a, b, shift_map = ctx.saved_tensors
        patch_size = ctx.patch_size
        grad_a, grad_b = backward(a, b, shift_map, cost_map_grad, patch_size)
        torch.cuda.synchronize()
        return grad_a, grad_b, None, None

    @staticmethod
    def setup_context(ctx, inputs, output):
        a, b, patch_size, n_iters = inputs
        shift_map, cost_map = output
        shift_map = shift_map.type(torch.int64)
        ctx.save_for_backward(a, b, shift_map)
        ctx.patch_size = patch_size

    @staticmethod
    def vmap(info, in_dims, a, b, patch_size, n_iters):
        a_bdim, b_bdim, _, _ = in_dims

        a = a.movedim(a_bdim, 0)
        b = b.movedim(b_bdim, 0)

        shift_maps = []
        cost_maps = []
        for i in range(info.batch_size):
            ai, bi = a[i], b[i]
            shift_map_i, cost_map_i = PatchMatch.apply(ai, bi, patch_size, n_iters)
            shift_maps.append(shift_map_i)
            cost_maps.append(cost_map_i)

        shift_maps = torch.stack(shift_maps, dim=0).to(torch.int64)
        cost_maps = torch.stack(cost_maps, dim=0).to(torch.float32)
        return (shift_maps, cost_maps), (0, 0)


patch_match = torch.vmap(PatchMatch.apply, in_dims=(0, 0, None, None))


def stack_matches(values, shift_map):
    batch_size, channels, height, width = values.shape
    neighbours = shift_map.shape[2]
    linear_indices = shift_map[:, 0] * width + shift_map[:, 1]
    linear_indices = rearrange(linear_indices, "b k h w -> b k (h w)", b=batch_size, k=neighbours, h=height, w=width)
    linear_indices = repeat(linear_indices, "b k l -> b c k l", c=channels)
    values_flat = rearrange(values, "b c h w -> b c (h w)", b=batch_size, c=channels, h=height, w=width)
    values_flat = repeat(values_flat, "b c l -> b c k l", k=neighbours)
    value_stack = torch.gather(values_flat, dim=-1, index=linear_indices)
    value_stack = rearrange(value_stack, "b c k (h w) -> b (c k) h w", b=batch_size, c=channels, k=neighbours, h=height, w=width)

    return value_stack

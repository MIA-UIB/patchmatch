// Schema of the patchmatch operator (LibTorch stable ABI).
//
// The CUDA kernel is registered in cuda/patchmatch_kernel.cu. The fake (meta) kernel for torch.compile and the CPU
// kernel (an error) are registered in Python (ops.py). The outputs are not differentiable: no autograd formula.

#include <torch/csrc/stable/library.h>

STABLE_TORCH_LIBRARY(patchmatch, m) {
  // Returns (shift_map int64 (B, 2, K, H, W), cost_map (B, K, H, W)).
  // seed: a 0-dim int64 CPU tensor (a tensor, not an int, so that torch.compile neither specializes nor recompiles
  // on its value, and can draw it inside the graph).
  m.def("patch_match(Tensor a, Tensor b, int patch_size, int n_iters, Tensor seed) -> (Tensor, Tensor)");
}

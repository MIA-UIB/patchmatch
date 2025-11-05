#include "patchmatch.h"

#include <ATen/core/dispatch/Dispatcher.h>
#include <torch/extension.h>
#include <torch/library.h>
#include <torch/types.h>


namespace patchmatch {

std::tuple<at::Tensor, at::Tensor> patch_match(const at::Tensor &t1,
                                               const at::Tensor &t2,
                                               int64_t patch_size,
                                               int64_t n_iters) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(
              "patchmatch::patch_match", "")
          .typed<decltype(patch_match)>();
  return op.call(t1, t2, patch_size, n_iters);
}

std::tuple<at::Tensor, at::Tensor> patch_match_symint(const at::Tensor &t1,
                                                      const at::Tensor &t2,
                                                      c10::SymInt patch_size,
                                                      c10::SymInt n_iters) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(
              "patchmatch::patch_match", "")
          .typed<decltype(patch_match_symint)>();
  return op.call(t1, t2, patch_size, n_iters);
}

std::tuple<at::Tensor, at::Tensor> patch_match_backward(const at::Tensor &t1,
                                                        const at::Tensor &t2,
                                                        const at::Tensor &shift_map,
                                                        const at::Tensor &cost_map_grad,
                                                        int64_t patch_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(
              "patchmatch::patch_match_backward",
              "")
          .typed<decltype(patch_match_backward)>();
  return op.call(t1, t2, shift_map, cost_map_grad, patch_size);
}

std::tuple<at::Tensor, at::Tensor> patch_match_backward_symint(const at::Tensor &t1,
                                                               const at::Tensor &t2,
                                                               const at::Tensor &shift_map,
                                                               const at::Tensor &cost_map_grad,
                                                               c10::SymInt patch_size) {
  static auto op =
      c10::Dispatcher::singleton()
          .findSchemaOrThrow(
              "patchmatch::patch_match_backward",
              "")
          .typed<decltype(patch_match_backward_symint)>();
  return op.call(t1, t2, shift_map, cost_map_grad, patch_size);
}

// Registers _C as a Python extension module.
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {}

TORCH_LIBRARY(patchmatch, m) {
  m.def(TORCH_SELECTIVE_SCHEMA(
      "patchmatch::patch_match(Tensor t1, Tensor t2, SymInt patch_size, SymInt n_iters) -> (Tensor, Tensor)"));
  m.def(TORCH_SELECTIVE_SCHEMA(
      "patchmatch::patch_match_backward(Tensor t1, Tensor t2, Tensor shift_map, Tensor cost_map_grad, SymInt patch_size) -> (Tensor, Tensor)"));
}

} // namespace patchmatch

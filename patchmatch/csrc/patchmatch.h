#pragma once

#include <ATen/ATen.h>

namespace patchmatch {

std::tuple<at::Tensor, at::Tensor> patch_match(const at::Tensor &t1, const at::Tensor &t2, int64_t patch_size, int64_t n_iters);

std::tuple<at::Tensor, at::Tensor> patch_match_symint(const at::Tensor &t1, const at::Tensor &t2, c10::SymInt patch_size, c10::SymInt n_iters);

std::tuple<at::Tensor, at::Tensor> patch_match_backward(const at::Tensor &t1, const at::Tensor &t2, const at::Tensor &shift_map, const at::Tensor &cost_map_grad, int64_t patch_size);

std::tuple<at::Tensor, at::Tensor> patch_match_backward_symint(const at::Tensor &t1, const at::Tensor &t2, const at::Tensor &shift_map, const at::Tensor &cost_map_grad, c10::SymInt patch_size);

} // namespace patchmatch

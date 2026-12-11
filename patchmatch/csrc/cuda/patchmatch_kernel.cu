// CUDA kernels of patchmatch::patch_match.
//
// Built against the LibTorch stable ABI (torch/csrc/stable, torch/headeronly): the binary runs on every torch >= the
// TORCH_TARGET_VERSION of setup.py.
//
// PatchMatch (Barnes et al., "PatchMatch: A randomized correspondence algorithm for structural image editing", ACM
// TOG 28(3), SIGGRAPH 2009, Sec. 3) for the K nearest patches of every pixel of a among the patches of b. Modified
// from https://github.com/ncherel/psal/blob/3359234d823d1ae5a61b72a5ac4795789395e782/src/patchmatch.cu (MIT license,
// see patchmatch.cuh).
//
// Distance: the sum of squared differences over the C channels and the P x P patches centred on the two pixels, with
// replicate padding (coordinates clamped into each image), so every pixel of a and every position of b is valid.
// One thread per pixel of a, the whole batch in one launch per kernel (images on gridDim.z):
//   1. init: K distinct random positions in b, arranged as a min-max heap of their costs;
//   2. n_iters times:
//      - propagation (Sec. 3.2): the best match of the neighbours at distances 1, 2, 4 and 8 in the 4 directions,
//        shifted back by the same displacement. Neighbours are read from a snapshot of the best matches written by
//        the previous kernel, so the result does not depend on the thread schedule;
//      - random search (Sec. 3.2, eq. 1 with alpha = 1/2): one candidate per radius w = max(Hb, Wb), w/2, ..., 1
//        around the best match, uniform in the window clipped to b;
//   3. finalize: sorts the K matches by increasing cost and writes (row, col) as int64.
// A candidate already in the heap is skipped, so the K matches stay distinct. The random draws depend only on
// (seed, stream, pixel): the result is deterministic given the seed, and an image's result does not depend on the
// rest of the batch.

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>

#include <torch/csrc/stable/accelerator.h>
#include <torch/csrc/stable/library.h>
#include <torch/csrc/stable/macros.h>
#include <torch/csrc/stable/ops.h>
#include <torch/csrc/stable/tensor.h>
#include <torch/headeronly/core/Dispatch_v2.h>
#include <torch/headeronly/core/MemoryFormat.h>
#include <torch/headeronly/core/ScalarType.h>
#include <torch/headeronly/util/BFloat16.h>
#include <torch/headeronly/util/Exception.h>
#include <torch/headeronly/util/Half.h>

#include "patchmatch.cuh"

namespace patchmatch {
namespace {

using torch::headeronly::ScalarType;
using torch::stable::Tensor;

constexpr int kMaxPatchSize = 23;  // patch sizes: odd, 1 to kMaxPatchSize (one kernel instance each)
constexpr int kBlockX = 32, kBlockY = 8;
constexpr int kMinBlocks = 3;  // per SM: caps the registers (80 for 256 threads on 64K registers) for occupancy
constexpr int kMaxGridYZ = 65535;
constexpr int kPropagationSteps = 4;  // propagation distances 1, 2, 4, 8

// Arithmetic type of a storage type: float for float/half/bfloat16, double for double.
template <typename T>
using opmath_t = std::conditional_t<std::is_same_v<T, double>, double, float>;

template <typename scalar_t>
struct Problem {
  const scalar_t* a;  // (B, H, W, C), channels last
  const scalar_t* b;  // (B, Hb, Wb, C), channels last
  int32_t batch, channels, height, width, height_b, width_b;
  bool vectorized;  // channels read kVec at a time: C is a multiple of kVec and a, b are 16-byte aligned
};

template <typename acc_t>
struct State {
  acc_t* cost;    // (B, K, H, W): the output costs
  int32_t* pos;   // (B, K, H, W): positions row * Wb + col in b
  int32_t* best;  // (B, H, W): the best position, written by init and random search, read by propagation
};

__device__ __forceinline__ int clamp_index(int i, int size) { return min(max(i, 0), size - 1); }

// 16-byte loads: kVec channels at once.
template <typename scalar_t>
constexpr int kVec = 16 / sizeof(scalar_t);

template <typename scalar_t>
struct alignas(16) Vec {
  scalar_t v[kVec<scalar_t>];
};

// Squared distance between the C channels of two pixels.
template <typename scalar_t, typename acc_t>
__device__ __forceinline__ acc_t pixel_distance(const scalar_t* pa, const scalar_t* pb, int channels, bool vectorized) {
  acc_t d = 0;
  if (vectorized) {
    for (int c = 0; c < channels; c += kVec<scalar_t>) {
      const Vec<scalar_t> va = *reinterpret_cast<const Vec<scalar_t>*>(pa + c);
      const Vec<scalar_t> vb = *reinterpret_cast<const Vec<scalar_t>*>(pb + c);
#pragma unroll
      for (int v = 0; v < kVec<scalar_t>; ++v) {
        const acc_t diff = static_cast<acc_t>(va.v[v]) - static_cast<acc_t>(vb.v[v]);
        d += diff * diff;
      }
    }
  } else {
    for (int c = 0; c < channels; ++c) {
      const acc_t diff = static_cast<acc_t>(pa[c]) - static_cast<acc_t>(pb[c]);
      d += diff * diff;
    }
  }
  return d;
}

// Sum of squared differences between the patch of a at (y, x) and the patch of b at position q (replicate padding).
// Stops early, returning a partial sum above cutoff, once the sum exceeds cutoff (checked after every pixel).
template <int P, typename scalar_t, typename acc_t = opmath_t<scalar_t>>
__device__ acc_t patch_distance(const Problem<scalar_t>& p, const scalar_t* a, const scalar_t* b, int y, int x,
                                int32_t q, acc_t cutoff) {
  constexpr int R = P / 2;
  const int yb = q / p.width_b, xb = q - yb * p.width_b;
  acc_t d = 0;
  for (int i = -R; i <= R; ++i) {
    const int row_a = clamp_index(y + i, p.height) * p.width;
    const int row_b = clamp_index(yb + i, p.height_b) * p.width_b;
    for (int j = -R; j <= R; ++j) {
      const scalar_t* pa = a + (row_a + clamp_index(x + j, p.width)) * p.channels;
      const scalar_t* pb = b + (row_b + clamp_index(xb + j, p.width_b)) * p.channels;
      d += pixel_distance<scalar_t, acc_t>(pa, pb, p.channels, p.vectorized);
      if (d > cutoff) {
        return d;
      }
    }
  }
  return d;
}

template <typename acc_t>
__device__ void load_heap(const State<acc_t>& s, int64_t base, int plane, acc_t* cost, int32_t* pos) {
#pragma unroll
  for (int k = 0; k < K; ++k) {
    cost[k] = s.cost[base + k * plane];
    pos[k] = s.pos[base + k * plane];
  }
}

template <typename acc_t>
__device__ void store_heap(const State<acc_t>& s, int64_t base, int plane, const acc_t* cost, const int32_t* pos) {
#pragma unroll
  for (int k = 0; k < K; ++k) {
    s.cost[base + k * plane] = cost[k];
    s.pos[base + k * plane] = pos[k];
  }
}

// Inserts candidate q if it is new and better than the worst match.
template <int P, typename scalar_t, typename acc_t>
__device__ void try_candidate(const Problem<scalar_t>& p, const scalar_t* a, const scalar_t* b, int y, int x, int32_t q,
                              acc_t* cost, int32_t* pos, acc_t& worst) {
  if (contains(pos, K, q)) {
    return;
  }
  const acc_t d = patch_distance<P>(p, a, b, y, x, q, worst);
  if (d < worst) {
    replace_worst(cost, pos, d, q);
    worst = worst_cost(cost);
  }
}

// One thread per pixel (y, x) of a: calls f(n, y, x, pixel, plane) for every image n of the batch.
template <typename scalar_t, typename F>
__device__ __forceinline__ void for_each_pixel(const Problem<scalar_t>& p, F&& f) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= p.width || y >= p.height) {
    return;
  }
  for (int64_t n = blockIdx.z; n < p.batch; n += gridDim.z) {
    f(n, y, x, y * p.width + x, p.height * p.width);
  }
}

template <int P, typename scalar_t>
__global__ void __launch_bounds__(kBlockX * kBlockY, kMinBlocks)
    init_kernel(const Problem<scalar_t> p, const State<opmath_t<scalar_t>> s, const uint64_t seed) {
  using acc_t = opmath_t<scalar_t>;
  const int32_t positions = p.height_b * p.width_b;  // >= K, checked on the host
  for_each_pixel(p, [&](int64_t n, int y, int x, int pixel, int plane) {
    const scalar_t* a = p.a + n * plane * p.channels;
    const scalar_t* b = p.b + n * positions * p.channels;
    Rng rng(seed, 0, pixel);
    acc_t cost[K];
    int32_t pos[K];
    for (int k = 0; k < K; ++k) {
      int32_t q = rng.below(positions);
      while (contains(pos, k, q)) {  // next free position: terminates because positions >= K
        q = q + 1 == positions ? 0 : q + 1;
      }
      pos[k] = q;
      cost[k] = patch_distance<P>(p, a, b, y, x, q, std::numeric_limits<acc_t>::infinity());
    }
    make_heap(cost, pos);
    const int64_t base = n * K * plane + pixel;
    store_heap(s, base, plane, cost, pos);
    s.best[n * plane + pixel] = pos[0];
  });
}

template <int P, typename scalar_t>
__global__ void __launch_bounds__(kBlockX * kBlockY, kMinBlocks)
    propagation_kernel(const Problem<scalar_t> p, const State<opmath_t<scalar_t>> s) {
  using acc_t = opmath_t<scalar_t>;
  const int dys[4] = {0, 1, 0, -1}, dxs[4] = {1, 0, -1, 0};
  for_each_pixel(p, [&](int64_t n, int y, int x, int pixel, int plane) {
    const scalar_t* a = p.a + n * plane * p.channels;
    const scalar_t* b = p.b + n * p.height_b * p.width_b * p.channels;
    const int32_t* best = s.best + n * plane;
    const int64_t base = n * K * plane + pixel;
    acc_t cost[K];
    int32_t pos[K];
    load_heap(s, base, plane, cost, pos);
    acc_t worst = worst_cost(cost);
    for (int step = 0; step < kPropagationSteps; ++step) {
      for (int dir = 0; dir < 4; ++dir) {
        const int dy = dys[dir] << step, dx = dxs[dir] << step;
        const int ny = y + dy, nx = x + dx;
        if (ny < 0 || ny >= p.height || nx < 0 || nx >= p.width) {
          continue;
        }
        const int32_t q = best[ny * p.width + nx];
        const int qy = q / p.width_b - dy, qx = q % p.width_b - dx;
        if (qy < 0 || qy >= p.height_b || qx < 0 || qx >= p.width_b) {
          continue;
        }
        try_candidate<P>(p, a, b, y, x, qy * p.width_b + qx, cost, pos, worst);
      }
    }
    store_heap(s, base, plane, cost, pos);
  });
}

template <int P, typename scalar_t>
__global__ void __launch_bounds__(kBlockX * kBlockY, kMinBlocks)
    random_search_kernel(const Problem<scalar_t> p, const State<opmath_t<scalar_t>> s, const uint64_t seed,
                         const int64_t iteration) {
  using acc_t = opmath_t<scalar_t>;
  for_each_pixel(p, [&](int64_t n, int y, int x, int pixel, int plane) {
    const scalar_t* a = p.a + n * plane * p.channels;
    const scalar_t* b = p.b + n * p.height_b * p.width_b * p.channels;
    const int64_t base = n * K * plane + pixel;
    acc_t cost[K];
    int32_t pos[K];
    load_heap(s, base, plane, cost, pos);
    acc_t worst = worst_cost(cost);
    Rng rng(seed, 1 + iteration, pixel);
    const int by = pos[0] / p.width_b, bx = pos[0] % p.width_b;
    for (int w = max(p.height_b, p.width_b); w >= 1; w /= 2) {
      const int y0 = max(by - w, 0), y1 = min(by + w, p.height_b - 1);
      const int x0 = max(bx - w, 0), x1 = min(bx + w, p.width_b - 1);
      const int qy = y0 + rng.below(y1 - y0 + 1);
      const int qx = x0 + rng.below(x1 - x0 + 1);
      try_candidate<P>(p, a, b, y, x, qy * p.width_b + qx, cost, pos, worst);
    }
    store_heap(s, base, plane, cost, pos);
    s.best[n * plane + pixel] = pos[0];
  });
}

// Sorts the matches by increasing (cost, position) and writes the positions as (row, col).
template <typename scalar_t>
__global__ void __launch_bounds__(kBlockX * kBlockY, kMinBlocks)
    finalize_kernel(const Problem<scalar_t> p, const State<opmath_t<scalar_t>> s, int64_t* __restrict__ shift) {
  using acc_t = opmath_t<scalar_t>;
  for_each_pixel(p, [&](int64_t n, int y, int x, int pixel, int plane) {
    const int64_t base = n * K * plane + pixel;
    acc_t cost[K];
    int32_t pos[K];
    load_heap(s, base, plane, cost, pos);
    for (int i = 1; i < K; ++i) {  // insertion sort
      const acc_t c = cost[i];
      const int32_t q = pos[i];
      int j = i - 1;
      while (j >= 0 && (cost[j] > c || (cost[j] == c && pos[j] > q))) {
        cost[j + 1] = cost[j];
        pos[j + 1] = pos[j];
        --j;
      }
      cost[j + 1] = c;
      pos[j + 1] = q;
    }
    int64_t* rows = shift + 2 * n * K * plane + pixel;  // shift (B, 2, K, H, W)
    int64_t* cols = rows + K * plane;
#pragma unroll
    for (int k = 0; k < K; ++k) {
      s.cost[base + k * plane] = cost[k];
      rows[k * plane] = pos[k] / p.width_b;
      cols[k * plane] = pos[k] % p.width_b;
    }
  });
}

// Calls f(std::integral_constant<int, patch_size>) for an odd patch_size in [1, kMaxPatchSize].
template <typename F, int... I>
bool dispatch_patch_size(int64_t patch_size, F&& f, std::integer_sequence<int, I...>) {
  return ((patch_size == 2 * I + 1 && (f(std::integral_constant<int, 2 * I + 1>{}), true)) || ...);
}

bool fits_int32(int64_t value) { return value <= std::numeric_limits<int32_t>::max(); }

// The same checks as the fake kernel in ops.py (_check_arguments).
void check_arguments(const Tensor& a, const Tensor& b, int64_t patch_size, int64_t n_iters) {
  STD_TORCH_CHECK(a.dim() == 4, "patch_match: a must be 4D (B, C, H, W), got ", a.dim(), "D");
  STD_TORCH_CHECK(b.dim() == 4, "patch_match: b must be 4D (B, C, Hb, Wb), got ", b.dim(), "D");
  STD_TORCH_CHECK(a.is_cuda() && b.is_cuda(), "patch_match: a and b must be CUDA tensors");
  STD_TORCH_CHECK(a.get_device_index() == b.get_device_index(), "patch_match: a and b must be on the same device");
  const ScalarType dtype = a.scalar_type();
  STD_TORCH_CHECK(dtype == ScalarType::Float || dtype == ScalarType::Double || dtype == ScalarType::Half ||
                      dtype == ScalarType::BFloat16,
                  "patch_match: a must be float, double, half or bfloat16");
  STD_TORCH_CHECK(b.scalar_type() == dtype, "patch_match: a and b must have the same dtype");
  STD_TORCH_CHECK(a.size(0) == b.size(0), "patch_match: a has batch size ", a.size(0), ", b has ", b.size(0));
  STD_TORCH_CHECK(a.size(1) == b.size(1), "patch_match: a has ", a.size(1), " channels, b has ", b.size(1));
  STD_TORCH_CHECK(a.size(1) > 0, "patch_match: a and b must have at least one channel");
  STD_TORCH_CHECK(patch_size >= 1 && patch_size <= kMaxPatchSize && patch_size % 2 == 1,
                  "patch_match: patch_size must be odd and between 1 and ", kMaxPatchSize, ", got ", patch_size);
  STD_TORCH_CHECK(n_iters >= 0, "patch_match: n_iters must be non-negative, got ", n_iters);
  STD_TORCH_CHECK(b.size(2) * b.size(3) >= K, "patch_match: b must have at least K = ", K, " pixels, got ", b.size(2),
                  " x ", b.size(3));
  const int64_t channels = a.size(1), height = a.size(2), width = a.size(3);
  STD_TORCH_CHECK(fits_int32(channels * height * width) && fits_int32(channels * b.size(2) * b.size(3)) &&
                      fits_int32(2 * K * height * width),
                  "patch_match: the images are too large (each image must have fewer than 2^31 elements, and 2 K H W "
                  "< 2^31)");
  STD_TORCH_CHECK((height + kBlockY - 1) / kBlockY <= kMaxGridYZ, "patch_match: a is too tall (", height, " rows)");
}

template <int P, typename scalar_t>
void launch(const Problem<scalar_t>& p, const State<opmath_t<scalar_t>>& s, int64_t* shift, int64_t n_iters,
            uint64_t seed, cudaStream_t stream) {
  const dim3 block(kBlockX, kBlockY);
  const dim3 grid((p.width + kBlockX - 1) / kBlockX, (p.height + kBlockY - 1) / kBlockY,
                  std::min<int32_t>(p.batch, kMaxGridYZ));
  init_kernel<P><<<grid, block, 0, stream>>>(p, s, seed);
  STD_CUDA_KERNEL_LAUNCH_CHECK();
  for (int64_t i = 0; i < n_iters; ++i) {
    propagation_kernel<P><<<grid, block, 0, stream>>>(p, s);
    STD_CUDA_KERNEL_LAUNCH_CHECK();
    random_search_kernel<P><<<grid, block, 0, stream>>>(p, s, seed, i);
    STD_CUDA_KERNEL_LAUNCH_CHECK();
  }
  finalize_kernel<<<grid, block, 0, stream>>>(p, s, shift);
  STD_CUDA_KERNEL_LAUNCH_CHECK();
}

template <typename scalar_t>
bool vectorized(const Tensor& a, const Tensor& b) {
  const auto aligned = [](const void* ptr) { return reinterpret_cast<uintptr_t>(ptr) % 16 == 0; };
  return a.size(1) % kVec<scalar_t> == 0 && aligned(a.const_data_ptr()) && aligned(b.const_data_ptr());
}

template <typename scalar_t>
void run(const Tensor& a, const Tensor& b, Tensor& shift, Tensor& cost, Tensor& pos, Tensor& best, int64_t patch_size,
         int64_t n_iters, int64_t seed, cudaStream_t stream) {
  using acc_t = opmath_t<scalar_t>;
  const Problem<scalar_t> p{a.const_data_ptr<scalar_t>(),    b.const_data_ptr<scalar_t>(),
                            static_cast<int32_t>(a.size(0)), static_cast<int32_t>(a.size(1)),
                            static_cast<int32_t>(a.size(2)), static_cast<int32_t>(a.size(3)),
                            static_cast<int32_t>(b.size(2)), static_cast<int32_t>(b.size(3)),
                            vectorized<scalar_t>(a, b)};
  const State<acc_t> s{cost.mutable_data_ptr<acc_t>(), pos.mutable_data_ptr<int32_t>(),
                       best.mutable_data_ptr<int32_t>()};
  int64_t* shift_ptr = shift.mutable_data_ptr<int64_t>();
  dispatch_patch_size(
      patch_size,
      [&](auto size) {
        launch<decltype(size)::value>(p, s, shift_ptr, n_iters, static_cast<uint64_t>(seed), stream);
      },
      std::make_integer_sequence<int, (kMaxPatchSize + 1) / 2>{});
}

std::tuple<Tensor, Tensor> patch_match_cuda(const Tensor& a_, const Tensor& b_, int64_t patch_size, int64_t n_iters,
                                            const Tensor& seed_) {
  check_arguments(a_, b_, patch_size, n_iters);
  STD_TORCH_CHECK(seed_.is_cpu() && seed_.dim() == 0 && seed_.scalar_type() == ScalarType::Long,
                  "patch_match: seed must be a 0-dim int64 CPU tensor");
  const int64_t seed = *seed_.const_data_ptr<int64_t>();
  torch::stable::accelerator::DeviceGuard guard(a_.get_device_index());
  const Tensor a = torch::stable::contiguous(a_, torch::headeronly::MemoryFormat::ChannelsLast);
  const Tensor b = torch::stable::contiguous(b_, torch::headeronly::MemoryFormat::ChannelsLast);
  const int64_t batch = a.size(0), height = a.size(2), width = a.size(3);
  const ScalarType cost_dtype = a.scalar_type() == ScalarType::Double ? ScalarType::Double : ScalarType::Float;
  Tensor shift = torch::stable::new_empty(a, {batch, 2, K, height, width}, ScalarType::Long);
  Tensor cost = torch::stable::new_empty(a, {batch, K, height, width}, cost_dtype);
  if (batch == 0 || height == 0 || width == 0) {
    return std::make_tuple(shift, cost);
  }
  Tensor pos = torch::stable::new_empty(a, {batch, K, height, width}, ScalarType::Int);
  Tensor best = torch::stable::new_empty(a, {batch, height, width}, ScalarType::Int);
  const auto stream = static_cast<cudaStream_t>(
      torch::stable::accelerator::getCurrentStream(a.get_device_index()).nativeHandle());
  THO_DISPATCH_V2(
      a.scalar_type(), "patch_match",
      AT_WRAP([&] { run<scalar_t>(a, b, shift, cost, pos, best, patch_size, n_iters, seed, stream); }),
      AT_EXPAND(AT_FLOATING_TYPES), ScalarType::Half, ScalarType::BFloat16);
  return std::make_tuple(shift, cost);
}

}  // namespace

STABLE_TORCH_LIBRARY_IMPL(patchmatch, CUDA, m) { m.impl("patch_match", TORCH_BOX(&patch_match_cuda)); }

}  // namespace patchmatch

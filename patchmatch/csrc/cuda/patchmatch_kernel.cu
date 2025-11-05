/*!
 **** MIT LICENSE
 *
 * Copyright (c) 2022 Nicolas Cherel
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 * 
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 * 
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
*/

// modified from 
// https://github.com/ncherel/psal/blob/3359234d823d1ae5a61b72a5ac4795789395e782/src/patchmatch.cu

#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <ATen/native/cuda/KernelUtils.cuh>
#include <c10/cuda/CUDAGuard.h>
#include <torch/torch.h>
#include <torch/extension.h>
#include <torch/library.h>

#include <cmath>

#include <cuda.h>
#include <cuda_runtime.h>

#define K 3

namespace patchmatch {

namespace {

/* Random integer generation on gpu [a, b] */
inline __device__ int randint(int a, int b, int64_t *seed) {
    *seed = (*seed ^ 61) ^ (*seed >> 16);
    *seed *= 9;
    *seed = *seed ^ (*seed >> 4);
    *seed *= 668265261;
    *seed = *seed ^ (*seed >> 15);
    return (*seed) % (b - a) + a;
}


template<typename T>
inline __device__ void swap(T* array, int idx1, int idx2) {
  auto temp = array[idx2];
  array[idx2] = array[idx1];
  array[idx1] = temp;
}

// /*Implementation of a min-max heap for the best and worst neighbors*/
// inline __device__ int level(int index) {
//   // TODO: replace by __clz
//   return static_cast<int>(logf(index + 1) / logf(2));
// }

inline __device__ int level(int index) {
    return 32 - __clz(index + 1) - 1;
}

template <typename T>
inline __device__ void push_down(T *heap, int *shifts, int idx) {
  while (idx < K / 2) {
    auto lvl = level(idx);
    // Min level
    if (lvl % 2 == 0) {
      // Check the children to see if we need to swap
      auto left = idx * 2 + 1;
      auto right = (idx + 1) * 2;

      auto smallest = (heap[left] < heap[right]) ? left : right;

      // Assuming K = 2^N-1
      if (idx < K / 4) {
        // Check grand children as well
        auto grand_left_left = left * 2 + 1;
        auto grand_left_right = (left + 1) * 2;
        auto grand_right_left = right * 2 + 1;
        auto grand_right_right = (right + 1) * 2;

        auto grand_left_min = (heap[grand_left_left] < heap[grand_left_right])
                                  ? grand_left_left
                                  : grand_left_right;
        auto grand_right_min =
            (heap[grand_right_left] < heap[grand_right_right])
                ? grand_right_left
                : grand_right_right;
        auto grand_smallest = (heap[grand_left_min] < heap[grand_right_min])
                                  ? grand_left_min
                                  : grand_right_min;
        smallest =
            (heap[smallest] < heap[grand_smallest]) ? smallest : grand_smallest;
      }

      // Swap with child
      if (heap[smallest] < heap[idx]) {
        swap(heap, smallest, idx);
        swap(shifts, 2 * smallest, 2 * idx);
        swap(shifts, 2 * smallest + 1, 2 * idx + 1);

        // Grand child is the smallest but i is also larger than parent
        if (smallest > right) {
          auto parent_smallest = static_cast<int>((smallest - 1) / 2);
          if (heap[smallest] > heap[parent_smallest]) {
            swap(heap, smallest, parent_smallest);
            swap(shifts, 2 * smallest, 2 * parent_smallest);
            swap(shifts, 2 * smallest + 1, 2 * parent_smallest + 1);
          }
        }

        // Change working index
        idx = smallest;
      }

      // Stop propagation
      else {
        break;
      }
    }

    // Max level
    else {
      // Check the children to see if we need to swap
      auto left = idx * 2 + 1;
      auto right = (idx + 1) * 2;

      auto largest = (heap[left] > heap[right]) ? left : right;

      // Assuming K = 2^N-1
      if (idx < K / 4) {
        // Check grand children as well
        auto grand_left_left = left * 2 + 1;
        auto grand_left_right = (left + 1) * 2;
        auto grand_right_left = right * 2 + 1;
        auto grand_right_right = (right + 1) * 2;

        auto grand_left_min = (heap[grand_left_left] > heap[grand_left_right])
                                  ? grand_left_left
                                  : grand_left_right;
        auto grand_right_min =
            (heap[grand_right_left] > heap[grand_right_right])
                ? grand_right_left
                : grand_right_right;
        auto grand_largest = (heap[grand_left_min] > heap[grand_right_min])
                                 ? grand_left_min
                                 : grand_right_min;
        largest =
            (heap[largest] > heap[grand_largest]) ? largest : grand_largest;
      }

      // Swap with child
      if (heap[largest] > heap[idx]) {
        swap(heap, largest, idx);
        swap(shifts, 2 * largest, 2 * idx);
        swap(shifts, 2 * largest + 1, 2 * idx + 1);

        // Grand child is the largest but i is also smaller than parent
        if (largest > (idx + 1) * 2) {
          auto parent_largest = static_cast<int>((largest - 1) / 2);
          if (heap[largest] < heap[parent_largest]) {
            swap(heap, largest, parent_largest);
            swap(shifts, 2 * largest, 2 * parent_largest);
            swap(shifts, 2 * largest + 1, 2 * parent_largest + 1);
          }
        }

        // Change working index
        idx = largest;
      }

      // Stop propagation
      else {
        break;
      }
    }
  }
}

template <typename T>
inline __device__ void make_heap(T* heap, int* shifts) {
  for (int i = static_cast<int>(K/2) - 1; i >= 0; i--) {
    push_down(heap, shifts, i);
  }
}

template<typename T>
inline __device__ void insert_new_max(T* heap, int* shifts, T value, int ii, int jj) {
  auto largest = (heap[1] > heap[2]) ? 1 : 2;

  // If smaller than root put root in the largest node
  if(value < heap[0]) {
    heap[largest] = heap[0];
    shifts[2*largest] = shifts[2*0];
    shifts[2*largest + 1] = shifts[2*0+1];

    heap[0] = value;
    shifts[2*0] = ii;
    shifts[2*0+1] = jj;
  }

  else {
    heap[largest] = value;
    shifts[2*largest] = ii;
    shifts[2*largest + 1] = jj;
  }

  push_down(heap, shifts, largest);
}


inline __device__ bool in_heap(int* shifts, int ii, int jj) {
  for(int k=0; k < K; k++) {
    if(shifts[2*k] == ii && shifts[2*k+1] == jj) {
      return true;
    }
  }
  return false;
}


template <typename T, size_t N, int PSZ>
inline __device__ bool is_in_inner_boundaries(at::PackedTensorAccessor32<T, N, torch::RestrictPtrTraits> t, int x, int y) {
  return (PSZ/2 <= x) && (x < t.size(1) - PSZ/2) && (PSZ/2 <= y) && (y < t.size(2) - PSZ/2);
}

template <typename T, int PSZ>
inline __device__ bool is_valid_match(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t, int x, int y) {
  return is_in_inner_boundaries<T, 3, PSZ>(t, x, y);
}

template <typename T, int PSZ>
__device__ T dist(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
		  at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
		  int32_t x1, int32_t y1,
		  int32_t x2, int32_t y2,
		  T cutoff=1e10);

template <typename T, int PSZ>
__global__ void initialise_shift_map(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
				     at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
				     at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
				     at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map,
				     at::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> states);
template <typename T, int PSZ>
__global__ void propagation(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
			    at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
			    at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
			    at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map);

template <typename T, int PSZ>
__global__ void random_search(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
			      at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map,
			      at::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> states);

template <typename T, int PSZ>
__global__ void backward_kernel(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
				at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
				at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> grad_t1,
				at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> grad_t2,
				at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
				at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map);

void patchmatch_forward(const at::Tensor &t1,
                const at::Tensor &t2,
                int patch_size=3,
                int n_iters=10,
                at::Tensor shift_map,
                at::Tensor cost_map) {
    at::cuda::CUDAGuard device_guard(t1.get_device());

    auto H = t1.size(1);
    auto W = t1.size(2);

    // Must make the grid large enough to cover all pixels
    const dim3 blocks(4, 4);
    const dim3 grid(int(t1.size(1) / blocks.x) + 1, int(t1.size(2) / blocks.y) + 1);

    // Initialise the random states
    auto states = torch::randint(2 << 16, { H, W }, t1.options().dtype(torch::kInt64));

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16, t1.scalar_type(),
        "patchmatch_forward", ([&] {
        auto shift_map_accessor = shift_map.packed_accessor32<int32_t, 4, torch::RestrictPtrTraits>();
        auto cost_map_accessor = cost_map.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto t1_accessor = t1.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto t2_accessor = t2.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto states_accessor = states.packed_accessor32<int64_t, 2, torch::RestrictPtrTraits>();

        // Alternative to macro is the cpp index sequence but this requires a templated lambda
        // only possible with recent c++ and gcc versions
        // We keep this version for the time being
        #define patch_match_n(psize) { \
            initialise_shift_map<scalar_t, psize><<<grid, blocks>>>(t1_accessor, t2_accessor, shift_map_accessor, cost_map_accessor, states_accessor); \
            for(int i = 0; i < n_iters; i++) { \
                propagation<scalar_t, psize><<<grid, blocks>>>(t1_accessor, t2_accessor, shift_map_accessor, cost_map_accessor); \
                random_search<scalar_t, psize><<<grid, blocks>>>(t1_accessor, t2_accessor, shift_map_accessor, cost_map_accessor, states_accessor); \
        } }

        // Dispatch to template
        if (patch_size == 1) patch_match_n(1)
        if (patch_size == 3) patch_match_n(3)
        if (patch_size == 5) patch_match_n(5)
        if (patch_size == 7) patch_match_n(7)
        if (patch_size == 9) patch_match_n(9)
        if (patch_size == 11) patch_match_n(11)
        if (patch_size == 12) patch_match_n(13)
        if (patch_size == 15) patch_match_n(15)
        if (patch_size == 17) patch_match_n(17)
        if (patch_size == 19) patch_match_n(19)
        if (patch_size == 21) patch_match_n(21)
        if (patch_size == 23) patch_match_n(23)

  }));
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // return {shift_map, cost_map};
    // return std::make_tuple(std::move(shift_map), std::move(cost_map));
}

void patchmatch_backward(const at::Tensor &t1,
				         const at::Tensor &t2,
				         const at::Tensor &shift_map,
				         const at::Tensor &cost_map_grad,
				         int patch_size=3,
                         at::Tensor grad_t1,
                         at::Tensor grad_t2) {
    at::cuda::CUDAGuard device_guard(t1.get_device());

    // Must make the grid large enough to cover all pixels
    const dim3 blocks(4, 4);
    const dim3 grid(int(t1.size(1) / blocks.x) + 1, int(t1.size(2) / blocks.y) + 1);

    AT_DISPATCH_FLOATING_TYPES_AND2(
        at::ScalarType::Half, at::ScalarType::BFloat16,
        t1.scalar_type(), "patchmatch_backward", ([&] {
        auto t1_accessor = t1.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto t2_accessor = t2.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto grad_t1_accessor = grad_t1.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto grad_t2_accessor = grad_t2.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();
        auto shift_map_accessor = shift_map.packed_accessor32<int32_t, 4, torch::RestrictPtrTraits>();
        auto cost_map_accessor = cost_map_grad.packed_accessor32<scalar_t, 3, torch::RestrictPtrTraits>();

        #define backward_n(psize) {backward_kernel<scalar_t, psize><<<grid, blocks>>>(t1_accessor, t2_accessor, grad_t1_accessor, grad_t2_accessor, shift_map_accessor, cost_map_accessor);}

        // Dispatch to template
        if (patch_size == 1) backward_n(1)
        if (patch_size == 3) backward_n(3)
        if (patch_size == 5) backward_n(5)
        if (patch_size == 7) backward_n(7)
        if (patch_size == 9) backward_n(9)
        if (patch_size == 11) backward_n(11)
        if (patch_size == 12) backward_n(13)
        if (patch_size == 15) backward_n(15)
        if (patch_size == 17) backward_n(17)
        if (patch_size == 19) backward_n(19)
        if (patch_size == 21) backward_n(21)
        if (patch_size == 23) backward_n(23)
    }));

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    // return {grad_t1, grad_t2};
    // return std::make_tuple(std::move(grad_t1), std::move(grad_t2));
}

template <typename T, int PSZ>
__global__ void initialise_shift_map(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
				     at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
				     at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
				     at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map,
				     at::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> states) {
  int32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  int32_t j = blockDim.y * blockIdx.y + threadIdx.y;

  if (is_in_inner_boundaries<T, 3, PSZ>(t1, i, j)) {
    auto local_state = states[i][j];
    T local_heap[K];
    int32_t local_heap_shift[K*2];

    for(int k=0; k < K; k++) {
      auto ii = randint(PSZ/2, t2.size(1) - PSZ/2, &local_state);
      auto jj = randint(PSZ/2, t2.size(2) - PSZ/2, &local_state);

      while (!is_valid_match<T, PSZ>(t2, ii, jj)) {
	ii = randint(PSZ/2, t2.size(1) - PSZ/2, &local_state);
	jj = randint(PSZ/2, t2.size(2) - PSZ/2, &local_state);
      }

      auto distance = dist<T,PSZ>(t1, t2, i, j, ii, jj);
      local_heap[k] = distance;
      local_heap_shift[k*2] = ii;
      local_heap_shift[k*2 + 1] = jj;
    }

    make_heap(local_heap, local_heap_shift);

    // Write to memory
    for(int k=0; k < K; k++) {
      shift_map[0][k][i][j] = local_heap_shift[2*k];
      shift_map[1][k][i][j] = local_heap_shift[2*k+1];
      cost_map[k][i][j] = local_heap[k];
    }
    states[i][j] = local_state;
  }
  else if(i < t1.size(1) && j < t1.size(2)) {
    // For pixel at the borders, draw random shifts but do not compute
    // the distances as they are invalid
    auto local_state = states[i][j];
    for(int k=0; k < K; k++) {
      shift_map[0][k][i][j] = randint(PSZ/2, t2.size(1) - PSZ/2, &local_state);
      shift_map[1][k][i][j] = randint(PSZ/2, t2.size(2) - PSZ/2, &local_state);
      cost_map[k][i][j] = 0.0;
    }
    states[i][j] = local_state;
  }
}


/*
  Compute the distance between patches
 */
template <typename T, int PSZ>
__device__ T dist(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
		  at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
		  int32_t x1, int32_t y1,
		  int32_t x2, int32_t y2,
		  T cutoff) {
  T dist = 0.0;
  for(int c=0; c < t1.size(0); c++) {
    for(int i = -PSZ/2; i < PSZ/2 + 1; i++) {
      for(int j = -PSZ/2; j < PSZ/2 + 1; j++) {
	auto diff = t1[c][x1+i][y1+j] - t2[c][x2+i][y2+j];
	dist += diff * diff;
      }

      // Early return if already worse than current
      if (dist > cutoff) {
	return dist;
      }
    }
  }
  return dist;
}


template <typename T, int PSZ>
__global__ void propagation(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
			    at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
			    at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
			    at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map) {
  int32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  int32_t j = blockDim.y * blockIdx.y + threadIdx.y;

  const int dis[4] = { 0, 1, 0, -1 };
  const int djs[4] = { 1, 0, -1, 0 };

  if(is_in_inner_boundaries<T, 3, PSZ>(t1, i, j)) {
    T local_heap[K];
    int local_shift[2*K];
    
    // Read heap from global memory
    for(int k=0; k < K; k++) {
      local_heap[k] = cost_map[k][i][j];
      local_shift[2*k] = shift_map[0][k][i][j];
      local_shift[2*k+1] = shift_map[1][k][i][j];
    }

    auto worst_distance = max(local_heap[1], local_heap[2]);

    for(int step_length=1; step_length <= 8; step_length *= 2) {
      for(int index = 0; index < 4; index++) {
	auto di = dis[index] * step_length;
	auto dj = djs[index] * step_length;

	if (!is_in_inner_boundaries<T, 3, PSZ>(t1, i+di, j+dj)) {
	  continue;
	}

	auto ii = shift_map[0][0][i+di][j+dj] - di;
	auto jj = shift_map[1][0][i+di][j+dj] - dj;
      
	if(is_valid_match<T, PSZ>(t2, ii, jj) && !in_heap(local_shift, ii, jj)) {
	  auto distance = dist<T, PSZ>(t1, t2, i, j, ii, jj, worst_distance);
	  if(distance < worst_distance) {
	    insert_new_max(local_heap, local_shift, distance, ii, jj);
	    worst_distance = max(local_heap[1], local_heap[2]);
	  }
	}
      }
    }

    // Write to memory
    for(int k=0; k < K; k++) {
      shift_map[0][k][i][j] = local_shift[2*k];
      shift_map[1][k][i][j] = local_shift[2*k+1];
      cost_map[k][i][j] = local_heap[k];
    }
  }
}

template <typename T, int PSZ>
__global__ void random_search(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
			      at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map,
			      at::PackedTensorAccessor32<int64_t, 2, torch::RestrictPtrTraits> states) {
  int32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  int32_t j = blockDim.y * blockIdx.y + threadIdx.y;
  
  if(is_in_inner_boundaries<T, 3, PSZ>(t1, i, j)) {
    T local_heap[K];
    int local_shift[2*K];
    
    // Read heap from global memory
    for(int k=0; k < K; k++) {
      local_heap[k] = cost_map[k][i][j];
      local_shift[2*k] = shift_map[0][k][i][j];
      local_shift[2*k+1] = shift_map[1][k][i][j];
    }

    auto local_state = states[i][j];

    // Sample around current best
    auto best_ii = local_shift[2*0];
    auto best_jj = local_shift[2*0+1];

    // Worst match
    auto worst_distance = max(local_heap[1], local_heap[2]);

    const auto alpha = 0.5;
    auto wmax = max(t2.size(1), t2.size(2));
    int zmax = - logf(wmax) / logf(alpha);

    // Sample around the current match with a uniform window
    for(int z=0; z < zmax; z++) {
      int w = wmax * powf(alpha, z);
      int ii = randint(best_ii - w, best_ii + w, &local_state);
      int jj = randint(best_jj - w, best_jj + w, &local_state);
      
      if(is_valid_match<T,PSZ>(t2, ii, jj) && !in_heap(local_shift, ii, jj)) {
	auto distance = dist<T,PSZ>(t1, t2, i, j, ii, jj, worst_distance);
	if (distance < worst_distance) {
	  insert_new_max(local_heap, local_shift, distance, ii, jj);
	  worst_distance = max(local_heap[1], local_heap[2]);
	}
      }
    }

    // Write to memory
    for(int k=0; k < K; k++) {
      shift_map[0][k][i][j] = local_shift[2*k];
      shift_map[1][k][i][j] = local_shift[2*k+1];
      cost_map[k][i][j] = local_heap[k];
    }
    states[i][j] = local_state;
  }
}

template <typename T, int PSZ>
__global__ void backward_kernel(at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t1,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> t2,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> grad_t1,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> grad_t2,
			      at::PackedTensorAccessor32<int32_t, 4, torch::RestrictPtrTraits> shift_map,
			      at::PackedTensorAccessor32<T, 3, torch::RestrictPtrTraits> cost_map) {
  int32_t i = blockDim.x * blockIdx.x + threadIdx.x;
  int32_t j = blockDim.y * blockIdx.y + threadIdx.y;

  // Compute the gradients using the patches that contain the given pixel (to avoid race conditions)
  if(is_in_inner_boundaries<T,3,PSZ>(t1, i, j)) {
    for(int k=0; k < K; k++) {
      for(int di=-PSZ/2; di < PSZ/2 + 1; di++) {
	for(int dj=-PSZ/2; dj < PSZ/2 + 1; dj++) {
	  // Shifted positions
	  auto ii = shift_map[0][k][i+di][j+dj];
	  auto jj = shift_map[1][k][i+di][j+dj];

	  for(int c=0; c < t1.size(0); c++) {
	    grad_t1[c][i][j] += 2 * (t1[c][i][j] - t2[c][ii-di][jj-dj]) * cost_map[k][i+di][j+dj];

	    // Race condition for grad_t2
	    grad_t2[c][ii-di][jj-dj] += 2 * (t2[c][ii-di][jj-dj] - t1[c][i][j]) * cost_map[k][i+di][j+dj];
	  }
	}
      }
    }
  }
}

std::tuple<at::Tensor, at::Tensor> patchmatch_forward_kernel(const at::Tensor &t1,
                                                             const at::Tensor &t2,
                                                             int patch_size=3,
                                                             int n_iters=10) {

    at::Tensor t1_c = t1.contiguous();
    at::Tensor t2_c = t2.contiguous();

    TORCH_CHECK(t1_c.ndimension() == 4);
    TORCH_CHECK(t2_c.ndimension() == 4);
    TORCH_CHECK(t1_c.size(0) == t2_c.size(0));
    TORCH_CHECK(t1_c.size(1) == t2_c.size(1));
    TORCH_CHECK(t1_c.is_cuda(), "Input must be a CUDA tensor");

    at::DeviceGuard guard(input_c.device());

    const int batch_sz = t1_c.size(0);
    const int in_channels = t1_c.size(1);
    const int in_h = t1_c.size(2);
    const int in_w = t1_c.size(3);

    auto shift_map = torch::full({batch_sz, 2, K, in_h, in_w}, -1, t1_c.options().dtype(torch::kInt32));
    auto cost_map = torch::full({batch_sz, K, in_h, in_w}, 0.0, t1_c.options());

    for (int b = 0; b < batch_sz; b++) {
        patchmatch_forward(t1_c[b], t2_c[b], patch_size, n_iters, shift_map[b], cost_map[b]);
    }

    shift_map = shift_map.contiguous();
    cost_map = cost_map.contiguous();
    return std::make_tuple(std::move(shift_map), std::move(cost_map));
}

std::tuple<at::Tensor, at::Tensor> patchmatch_backward_kernel(const at::Tensor &t1,
				                                              const at::Tensor &t2,
				                                              const at::Tensor &shift_map,
				                                              const at::Tensor &cost_map_grad,
				                                              int patch_size=3) {
    at::Tensor t1_c = t1.contiguous();
    at::Tensor t2_c = t2.contiguous();

    at::DeviceGuard guard(t1.device());

    const int batch_sz = t1_c.size(0);

    auto grad_t1 = torch::zeros_like(t1_c);
    auto grad_t2 = torch::zeros_like(t2_c);

    for (int b = 0; b < batch_sz; b++) {
        patchmatch_backward(t1_c[b], t2_c[b], shift_map[b], cost_map_grad[b], patch_size, grad_t1[b], grad_t2[b]);
    }

    // return {grad_t1, grad_t2};
    return std::make_tuple(std::move(grad_t1), std::move(grad_t2));
}

} // namespace

TORCH_LIBRARY_IMPL(patchmatch, CUDA, m) {
  m.impl(TORCH_SELECTIVE_NAME(
             "patchmatch::patch_match"),
         TORCH_FN(patchmatch_forward_kernel));
  m.impl(TORCH_SELECTIVE_NAME(
             "patchmatch::patch_match_backward"),
         TORCH_FN(patchmatch_backward_kernel));
}

} // namespace patchmatch

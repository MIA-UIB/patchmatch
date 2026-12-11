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

// Device helpers of the PatchMatch kernels: the random generator and the min-max heap of the K best matches.
//
// The min-max heap is modified from
// https://github.com/ncherel/psal/blob/3359234d823d1ae5a61b72a5ac4795789395e782/src/patchmatch.h
// (min-max heap: Atkinson et al., "Min-max heaps and generalized priority queues", CACM 29(10), 1986). Changes: one
// linear position per entry instead of (row, col), K a constexpr, the level from __clz, a counter-based generator.

#pragma once

#include <cstdint>

namespace patchmatch {

// Matches per pixel. The heap code assumes a complete binary tree (K = 2^n - 1): nodes below K / 2 have children,
// nodes below K / 4 have grandchildren.
constexpr int K = 15;
static_assert(K >= 3 && ((K + 1) & K) == 0, "K must be 2^n - 1");

// Counter-based generator: SplitMix64 (Steele et al., "Fast splittable pseudorandom number generators", OOPSLA
// 2014). Every (seed, stream, pixel) has its own sequence, so the draws do not depend on the launch configuration.
__device__ __forceinline__ uint64_t mix64(uint64_t z) {
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

struct Rng {
  uint64_t state;

  __device__ Rng(uint64_t seed, uint64_t stream, uint64_t pixel) : state(mix64(seed ^ mix64(stream ^ mix64(pixel)))) {}

  __device__ uint32_t next() {
    state += 0x9e3779b97f4a7c15ULL;
    return static_cast<uint32_t>(mix64(state) >> 32);
  }

  // Uniform integer in [0, n), n >= 1 (multiply-shift; the bias, below n / 2^32, is negligible here).
  __device__ int32_t below(uint32_t n) { return static_cast<int32_t>((static_cast<uint64_t>(next()) * n) >> 32); }
};

template <typename T>
__device__ __forceinline__ void swap_entries(T* cost, int32_t* pos, int i, int j) {
  const T c = cost[i];
  cost[i] = cost[j];
  cost[j] = c;
  const int32_t p = pos[i];
  pos[i] = pos[j];
  pos[j] = p;
}

// Min-max heap of K (cost, position) entries: even levels are min levels, odd levels max levels. The root is the
// best match, the worst one is the larger of entries 1 and 2.
__device__ __forceinline__ int heap_level(int index) { return 31 - __clz(index + 1); }

template <typename T>
__device__ void push_down(T* cost, int32_t* pos, int idx) {
  while (idx < K / 2) {
    const int left = 2 * idx + 1, right = 2 * idx + 2;
    if (heap_level(idx) % 2 == 0) {  // min level: move the smallest descendant up
      int smallest = cost[left] < cost[right] ? left : right;
      if (idx < K / 4) {
        const int gl = cost[2 * left + 1] < cost[2 * left + 2] ? 2 * left + 1 : 2 * left + 2;
        const int gr = cost[2 * right + 1] < cost[2 * right + 2] ? 2 * right + 1 : 2 * right + 2;
        const int grand = cost[gl] < cost[gr] ? gl : gr;
        smallest = cost[smallest] < cost[grand] ? smallest : grand;
      }
      if (!(cost[smallest] < cost[idx])) {
        break;
      }
      swap_entries(cost, pos, smallest, idx);
      if (smallest > right) {  // a grandchild: it must also stay below its (max level) parent
        const int parent = (smallest - 1) / 2;
        if (cost[smallest] > cost[parent]) {
          swap_entries(cost, pos, smallest, parent);
        }
      }
      idx = smallest;
    } else {  // max level: move the largest descendant up
      int largest = cost[left] > cost[right] ? left : right;
      if (idx < K / 4) {
        const int gl = cost[2 * left + 1] > cost[2 * left + 2] ? 2 * left + 1 : 2 * left + 2;
        const int gr = cost[2 * right + 1] > cost[2 * right + 2] ? 2 * right + 1 : 2 * right + 2;
        const int grand = cost[gl] > cost[gr] ? gl : gr;
        largest = cost[largest] > cost[grand] ? largest : grand;
      }
      if (!(cost[largest] > cost[idx])) {
        break;
      }
      swap_entries(cost, pos, largest, idx);
      if (largest > right) {  // a grandchild: it must also stay above its (min level) parent
        const int parent = (largest - 1) / 2;
        if (cost[largest] < cost[parent]) {
          swap_entries(cost, pos, largest, parent);
        }
      }
      idx = largest;
    }
  }
}

template <typename T>
__device__ void make_heap(T* cost, int32_t* pos) {
  for (int i = K / 2 - 1; i >= 0; --i) {
    push_down(cost, pos, i);
  }
}

template <typename T>
__device__ __forceinline__ T worst_cost(const T* cost) {
  return cost[1] > cost[2] ? cost[1] : cost[2];
}

// Replaces the worst entry with (value, p); value must be smaller than the worst cost.
template <typename T>
__device__ void replace_worst(T* cost, int32_t* pos, T value, int32_t p) {
  const int largest = cost[1] > cost[2] ? 1 : 2;
  if (value < cost[0]) {  // the new best: the old root moves to the max level
    cost[largest] = cost[0];
    pos[largest] = pos[0];
    cost[0] = value;
    pos[0] = p;
  } else {
    cost[largest] = value;
    pos[largest] = p;
  }
  push_down(cost, pos, largest);
}

__device__ __forceinline__ bool contains(const int32_t* pos, int count, int32_t p) {
  for (int k = 0; k < count; ++k) {
    if (pos[k] == p) {
      return true;
    }
  }
  return false;
}

}  // namespace patchmatch

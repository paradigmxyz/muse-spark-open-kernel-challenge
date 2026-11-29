// Copyright 2023-2026 SGLang Team
// Licensed under the Apache License, Version 2.0.
// Copy an optional prefix [0, head) and pad [head, cols) on the last axis of int64 slots (three mrope_positions rows).
#pragma once

#include <sgl_kernel/utils.cuh>

#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/extra/stl.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace sglang::graph_input_pad {

// Graph capture copies these descriptors by value. Sixteen fit CUDA's kernel-argument budget.
constexpr int kMaxFields = 16;
struct Field {
  int64_t* dst;
  const void* src;
  int64_t ds0, ds1, ss0, ss1, value;
  int size, cols, head, src_bits;
};
struct Parameters {
  Field fields[kMaxFields];
};
static_assert(sizeof(Parameters) < 4096);

__global__ void copy_pad(Parameters parameters) {
  const auto& f = parameters.fields[blockIdx.x];
  const int offset = blockIdx.y * blockDim.x + threadIdx.x;
  if (offset >= f.size) return;
  const int row = offset / f.cols;
  const int col = offset % f.cols;
  int64_t value = f.value;
  if (col < f.head) {
    if (!f.src_bits) return;
    const int64_t i = row * f.ss0 + col * f.ss1;
    value = f.src_bits == 64 ? static_cast<const int64_t*>(f.src)[i] : static_cast<const int32_t*>(f.src)[i];
  }
  f.dst[row * f.ds0 + col * f.ds1] = value;
}

inline int int_bits(tvm::ffi::TensorView t) {
  const auto dtype = t.dtype();
  return dtype.code == kDLInt && dtype.lanes == 1 && (dtype.bits == 32 || dtype.bits == 64) ? dtype.bits : 0;
}

struct Range {
  uintptr_t first, last;
  bool overlaps(Range other) const {
    return first < other.last && other.first < last;
  }
};

inline Range range(tvm::ffi::TensorView t, int bits) {
  const auto first = reinterpret_cast<uintptr_t>(t.data_ptr());
  int64_t extent = 1;
  for (int d = 0; d < t.dim(); ++d) {
    if (t.size(d) == 0) return {first, first};
    extent += (t.size(d) - 1) * t.stride(d);
  }
  return {first, first + extent * (bits / 8)};
}

inline bool same_cuda(DLDevice a, DLDevice b) {
  return a.device_type == kDLCUDA && a.device_id == b.device_id;
}

// Batch checks avoid per-slot Python checks. False returns to the registry's ordered phases before launch.
inline bool
run(std::vector<tvm::ffi::TensorView> destinations,
    std::vector<tvm::ffi::TensorView> sources,
    std::vector<int64_t> metadata) {
  const int count = destinations.size();
  if (count < 1 || count > kMaxFields || sources.size() != count || metadata.size() != count * 4) return false;
  const auto device = destinations[0].device();
  Parameters parameters{};
  std::array<Range, kMaxFields> dst_ranges{}, src_ranges{};
  int largest = 0;
  for (int i = 0; i < count; ++i) {
    const auto d = destinations[i], s = sources[i];
    const int64_t raw = metadata[4 * i], end = metadata[4 * i + 1];
    const int flags = metadata[4 * i + 2];
    const int last = flags & 1;  // Axis 1 for column slices.
    if (int_bits(d) != 64 || d.dim() != last + 1 || !same_cuda(d.device(), device)) return false;
    const int64_t rows = last ? d.size(0) : 1, cols = d.size(last);
    if (rows * cols > 8192 || raw < 0 || end < raw || end > cols) return false;
    const int64_t ds0 = last ? d.stride(0) : 0, ds1 = d.stride(last);
    if (ds1 <= 0 || (last && ds0 < cols * ds1)) return false;
    int64_t ss0 = 0, ss1 = 0;
    const int sb = (flags & 2) ? int_bits(s) : 0;
    if (flags & 2) {
      if (!sb || s.dim() != d.dim() || !same_cuda(s.device(), device)) return false;
      if (s.size(last) != raw || (last && s.size(0) != rows)) return false;
      ss0 = last ? s.stride(0) : 0;
      ss1 = s.stride(last);
      src_ranges[i] = range(s, sb);
    }
    dst_ranges[i] = range(d, 64);
    const int size = rows * end;
    parameters.fields[i] = Field{
        static_cast<int64_t*>(d.data_ptr()),
        s.data_ptr(),
        ds0,
        ds1,
        ss0,
        ss1,
        metadata[4 * i + 3],
        size,
        std::max<int>(end, 1),
        static_cast<int>(raw),
        sb};
    largest = std::max(largest, size);
  }
  for (int i = 0; i < count; ++i) {
    for (int j = 0; j < count; ++j) {
      if (!dst_ranges[i].overlaps(src_ranges[j])) continue;
      const auto& f = parameters.fields[i];
      if (i != j || f.dst != f.src || f.src_bits != 64 || f.ds0 != f.ss0 || f.ds1 != f.ss1) return false;
    }
    for (int j = 0; j < i; ++j) {
      if (dst_ranges[i].overlaps(dst_ranges[j])) return false;
    }
  }
  host::LaunchKernel(dim3(count, (largest + 255) / 256), 256, device)(copy_pad, parameters);
  return true;
}

}  // namespace sglang::graph_input_pad

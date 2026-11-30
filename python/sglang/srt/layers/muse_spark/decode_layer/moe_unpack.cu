// Inverse of the decode-layer MoE WGS weight layout (see moe_layout.py): restores one
// matrix's native FP4 codes and FP8 block scales for every local expert, so the stock
// Marlin preparation can be rebuilt when a batch is too large for the decode kernel.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>

namespace {

constexpr int kStageBytes = 8192;  // codes of one (unit, stage, warpgroup) piece

// bit position of (register, up, code bit) inside a stored word; must match moe_layout._stored_pos
__host__ __device__ __forceinline__ int stored_pos(int reg, int up, int b) {
  const int out_bit = (b == 0 ? 6 : b == 1 ? 7 : b == 2 ? 8 : 15) + 16 * up;
  int d;
  if (reg == 0) d = 0;
  else if (reg == 1) d = 28;
  else if (reg == 2) d = 22;
  else d = (b == 2) ? 18 : 26;
  return (out_bit + d) & 31;
}

// One thread per native code byte (two nibbles: k even in the low half, k odd in the high half).
__global__ void unpack_codes(const uint8_t* __restrict__ blob, const int* __restrict__ row_inv,
                             const int* __restrict__ k_inv, uint8_t* __restrict__ out, long long blob_stride,
                             int rows, int kbytes, int scale_bytes, long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int e = (int)(i / ((long long)rows * kbytes));
  const long long rem = i - (long long)e * rows * kbytes;
  const int r0 = (int)(rem / kbytes);
  const int kb = (int)(rem - (long long)r0 * kbytes);
  const int r = row_inv[r0];
  const int k_even = 2 * kb;
  const int stage = k_even >> 8;
  const int p = (stage << 8) + k_inv[k_even & 255];  // position in the stage-permuted K order
  const int w = p >> 9, c = (p >> 6) & 7, s = (p >> 4) & 3, q = (p >> 3) & 1, t = (p >> 1) & 3;
  const int rb = r >> 4, h = (r >> 3) & 1, g = r & 7;
  const int ks = w * 32 + c * 4 + s;
  const int rbl = rb & 15, ub = rb >> 4;
  const int qq = rbl >> 2, warp = rbl & 3;
  const int st = ks >> 4, grp = (ks >> 2) & 3, j = ks & 3;
  const int lane = g * 4 + t;
  const long long piece = ((long long)ub * 16 + st) * 4 + qq;
  const long long word = (((long long)(grp * 4 + warp) * 32 + lane) * 4 + j);
  const uint32_t v = *reinterpret_cast<const uint32_t*>(blob + (long long)e * blob_stride +
                                                         piece * (kStageBytes + scale_bytes) + word * 4);
  const int reg = h + 2 * q;
  uint32_t lo = 0, hi = 0;
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    lo |= ((v >> stored_pos(reg, 0, b)) & 1u) << b;
    hi |= ((v >> stored_pos(reg, 1, b)) & 1u) << b;
  }
  out[i] = (uint8_t)(lo | (hi << 4));
}

// One thread per native scale byte.
__global__ void unpack_scales(const uint8_t* __restrict__ blob, const int* __restrict__ row_inv,
                              uint8_t* __restrict__ out, long long blob_stride, int rows, int kblocks,
                              int sc6, long long total) {
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= total) return;
  const int scale_bytes = sc6 ? 768 : 1024;
  const int e = (int)(i / ((long long)rows * kblocks));
  const long long rem = i - (long long)e * rows * kblocks;
  const int r0 = (int)(rem / kblocks);
  const int blk = (int)(rem - (long long)r0 * kblocks);
  const int r = row_inv[r0];
  const int ub = r >> 8, rl = r & 255;
  const int qq = rl >> 6, warp = (rl >> 4) & 3, h = (rl >> 3) & 1, g = rl & 7;
  const int st = blk >> 4, t = (blk >> 2) & 3, j = blk & 3;
  const long long piece = ((long long)ub * 16 + st) * 4 + qq;
  const uint8_t* sb = blob + (long long)e * blob_stride + piece * (kStageBytes + scale_bytes) + kStageBytes;
  const int idx = (((warp * 8 + g) * 4 + t) * 4 + j) * 2 + h;
  if (!sc6) { out[i] = sb[idx]; return; }
  const int th = idx >> 3, n = idx & 7;
  auto piece_of = [&](int k) -> int { return k < 4 ? (sb[th * 4 + k] & 3) : (sb[512 + th * 2 + (k - 4)] & 3); };
  int v;
  if (n < 4) v = sb[th * 4 + n] >> 2;
  else if (n < 6) v = sb[512 + th * 2 + (n - 4)] >> 2;
  else if (n == 6) v = piece_of(0) | (piece_of(1) << 2) | (piece_of(2) << 4);
  else v = piece_of(3) | (piece_of(4) << 2) | (piece_of(5) << 4);
  out[i] = (uint8_t)(v + 0x40);
}

}  // namespace

void wgs_unpack(torch::Tensor blob, torch::Tensor row_inv, torch::Tensor k_inv, torch::Tensor codes,
                torch::Tensor scales, int64_t sc6) {
  TORCH_CHECK(blob.is_cuda() && blob.is_contiguous() && blob.scalar_type() == torch::kUInt8, "blob: contiguous uint8 CUDA");
  TORCH_CHECK(codes.scalar_type() == torch::kUInt8 && scales.scalar_type() == torch::kUInt8, "outputs are uint8");
  const int64_t experts = codes.size(0), rows = codes.size(1), kbytes = codes.size(2), kblocks = scales.size(2);
  TORCH_CHECK(kbytes * 2 == kblocks * 16 && rows % 256 == 0 && kbytes * 2 % 256 == 0, "unsupported matrix shape");
  const int scale_bytes = sc6 ? 768 : 1024;
  const int64_t per_expert = (rows / 256) * 16 * 4 * (int64_t)(kStageBytes + scale_bytes);
  TORCH_CHECK(blob.numel() == experts * per_expert, "blob size mismatch");
  auto stream = at::cuda::getCurrentCUDAStream();
  const long long n_codes = experts * rows * kbytes, n_scales = experts * rows * kblocks;
  unpack_codes<<<(unsigned)((n_codes + 255) / 256), 256, 0, stream>>>(
      blob.data_ptr<uint8_t>(), row_inv.data_ptr<int>(), k_inv.data_ptr<int>(), codes.data_ptr<uint8_t>(), per_expert,
      (int)rows, (int)kbytes, scale_bytes, n_codes);
  unpack_scales<<<(unsigned)((n_scales + 255) / 256), 256, 0, stream>>>(
      blob.data_ptr<uint8_t>(), row_inv.data_ptr<int>(), scales.data_ptr<uint8_t>(), per_expert, (int)rows,
      (int)kblocks, (int)sc6, n_scales);
}

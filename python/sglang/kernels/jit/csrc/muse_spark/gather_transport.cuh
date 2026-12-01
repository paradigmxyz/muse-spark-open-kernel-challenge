#pragma once

#include <sgl_kernel/distributed/communicator.cuh>

#include <cstdint>

namespace sglang::muse_gather {

inline constexpr uint32_t kVec = 8;
inline constexpr uint32_t kPayloadBytes = 16;
inline constexpr uint32_t kReadyBytes = sizeof(uint32_t);
inline constexpr uint32_t kVectorBytes = kPayloadBytes + kReadyBytes;

constexpr int64_t slot_bytes(int64_t num_elements) {
  return num_elements / kVec * kVectorBytes;
}

// Keep the dense payload prefix and readiness tail independent of the call's
// shape, so changing row counts cannot leave flags inside the next payload.
constexpr uint32_t ready_offset(uint32_t half_bytes) {
  return half_bytes / kVectorBytes * kPayloadBytes;
}

SGL_DEVICE void store_payload(void* dst, uint4 raw) {
  asm volatile("st.relaxed.sys.global.v4.b32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(dst), "r"(raw.x), "r"(raw.y), "r"(raw.z), "r"(raw.w)
               : "memory");
}

SGL_DEVICE void store_release(uint32_t* dst, uint32_t value) {
  asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(dst), "r"(value) : "memory");
}

// Data and flags use the same unicast aliases and memory proxy, so the
// release/acquire pair orders the raw payload without changing any BF16 bits.
template <uint32_t kWorld>
SGL_DEVICE void
publish_vector(uint8_t* const* peers, uint32_t half_off, uint32_t ready_off, uint32_t index, uint4 raw) {
#pragma unroll
  for (uint32_t peer = 0; peer < kWorld; ++peer) {
    auto base = peers[peer] + half_off;
    store_payload(base + index * kPayloadBytes, raw);
    store_release(reinterpret_cast<uint32_t*>(base + ready_off) + index, 1);
  }
}

SGL_DEVICE uint4 take_vector(uint8_t* base, uint32_t ready_off, uint32_t index) {
  auto flag = reinterpret_cast<uint32_t*>(base + ready_off) + index;
  while (device::ptx::load_acquire_sys(flag) == 0) {
  }
  uint4 raw;
  device::ptx::ld_relaxed_16B(raw, base, index);
  // Stock push collectives reuse these bytes with their own slot layout.
  store_payload(base + index * kPayloadBytes, uint4{0, 0, 0, 0});
  store_release(flag, 0);
  return raw;
}

// Callers retain the push plane's phase counters and PDL wait. Reusing a half
// requires every peer's intervening producer, after that peer cleared this half.

}  // namespace sglang::muse_gather

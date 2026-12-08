// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Origin: store_kernel / octave_cache_store from vllm-project/vllm
// csrc/attention/octave_attn.cu at commit
// 16d57e9e7d2d5457a5b29bacac00e422a5ed405c (Apache-2.0).
// Modified for octave-cuda (CUDA sm_86):
//  * HIP intrinsics and types replaced (__shfl_xor -> __shfl_xor_sync,
//    __hip_bfloat16 -> __nv_bfloat16, ROCm guard removed);
//  * every per-element step follows the PyTorch reference op by op
//    (x / rms * MULT instead of x * (MULT / rms), NaN-propagating clamp,
//    bucketize semantics for NaN), so bytes only depend on the summation
//    order of the two block reductions (see docs/WRITEUP.md);
//  * fp32 keys/values accepted; arbitrary input strides; byte-wise stores
//    for caches whose slots are not 4-byte aligned.
// Build with -fmad=false: the reference rounds every product separately.
//
// Store: grid (num_tokens, num_kv_heads), block 32 = one warp per slot, each
// lane owns DPL = 8 consecutive dims.

#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include "octave/format.cuh"
#include "octave/warp.cuh"

namespace octave {

// Reference _quantize_lut for one group of 2^k lanes (MASK = lanes - 1):
//   ss = sum x^2; rms = clamp_min(sqrt(ss / n), 1e-12)  (NaN propagates)
//   code = bucketize(x / rms * MULT, midpoints)          (NaN -> top code)
//   dot = sum x * LUT[code]
//   scale = (dot > 0 ? ss / max(dot, 1e-30) : 0) * LUT_ONE
// `four` may differ between lane groups; all 32 lanes must call this
// (it shuffles with a full mask).
template <int MASK>
__device__ __forceinline__ float quantize_group(const float (&x)[DPL],
                                                int (&codes)[DPL],
                                                float group_dims, bool four) {
  float ss = 0.f;
#pragma unroll
  for (int i = 0; i < DPL; ++i) ss = __fadd_rn(ss, __fmul_rn(x[i], x[i]));
  ss = xor_sum<MASK>(ss);
  float rms = __fsqrt_rn(__fdiv_rn(ss, group_dims));
  rms = isnan(rms) ? rms : fmaxf(rms, 1e-12f);
  const float mult = four ? 46.0f : 59.0f;
  float dot = 0.f;
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    const float y = __fmul_rn(__fdiv_rn(x[i], rms), mult);
    int c = 0;
    if (four) {
#pragma unroll
      for (int k = 0; k < 15; ++k) c += !(y <= kThr4[k]) ? 1 : 0;
    } else {
#pragma unroll
      for (int k = 0; k < 7; ++k) c += !(y <= kThr3[k]) ? 1 : 0;
    }
    codes[i] = c;
    dot = __fadd_rn(dot, __fmul_rn(x[i], four ? kLut4[c] : kLut3[c]));
  }
  dot = xor_sum<MASK>(dot);
  const float s = dot > 0.f ? __fdiv_rn(ss, fmaxf(dot, 1e-30f)) : 0.f;
  return __fmul_rn(s, LUT_ONE);
}

// 4-bit: one word per 8 dims (lane-local). 3-bit: this lane's contribution to
// the 2-bit plane word (16 dims, 2 lanes) and the 1-bit plane word (32 dims,
// 4 lanes); callers OR across lanes.
__device__ __forceinline__ uint32_t pack4(const int (&c)[DPL]) {
  uint32_t w = 0;
#pragma unroll
  for (int i = 0; i < DPL; ++i)
    w |= (uint32_t)c[i] << (8 * (i & 3) + 4 * (i >> 2));
  return w;
}
__device__ __forceinline__ void pack3(const int (&c)[DPL], int idx,
                                      uint32_t& lo, uint32_t& hi) {
  lo = 0;
  hi = 0;
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    const int e16 = (idx & 1) * DPL + i;  // dim within the 16-dim lo word
    const int e32 = (idx & 3) * DPL + i;  // dim within the 32-dim hi word
    lo |= (uint32_t)(c[i] & 3) << (8 * (e16 & 3) + 2 * (e16 >> 2));
    hi |= (uint32_t)(c[i] >> 2) << (8 * (e32 & 3) + (e32 >> 2));
  }
}

__device__ __forceinline__ void put_u32(uint8_t* p, uint32_t w, bool aligned) {
  if (aligned) {
    *reinterpret_cast<uint32_t*>(p) = w;
  } else {
#pragma unroll
    for (int b = 0; b < 4; ++b) p[b] = (uint8_t)(w >> (8 * b));
  }
}
__device__ __forceinline__ void put_u16(uint8_t* p, uint16_t w, bool aligned) {
  if (aligned) {
    *reinterpret_cast<uint16_t*>(p) = w;
  } else {
    p[0] = (uint8_t)w;
    p[1] = (uint8_t)(w >> 8);
  }
}

template <int VB, bool KC, typename KT>
__global__ void __launch_bounds__(32)
    store_kernel(const KT* __restrict__ key, const KT* __restrict__ value,
                 uint8_t* __restrict__ cache,
                 const int64_t* __restrict__ slot_mapping,
                 const int* __restrict__ k_signs,
                 const int* __restrict__ v_signs, int block_size, int64_t sk0,
                 int64_t sk1, int64_t sk2, int64_t sv0, int64_t sv1,
                 int64_t sv2, int64_t scb, int64_t sch, int64_t sct,
                 bool aligned) {
  using F = Format<VB, KC>;
  const int t = blockIdx.x;
  const int h = blockIdx.y;
  const int lane = threadIdx.x;
  const int64_t slot = slot_mapping[t];
  if (slot < 0) return;
  uint8_t* dst =
      cache + (slot / block_size) * scb + h * sch + (slot % block_size) * sct;

  float k[DPL], v[DPL];
#pragma unroll
  for (int i = 0; i < DPL; ++i) {
    const int64_t d = lane * DPL + i;
    k[i] = to_f<KT>(key[t * sk0 + h * sk1 + d * sk2]);
    v[i] = to_f<KT>(value[t * sv0 + h * sv1 + d * sv2]);
  }

  // K, block layout: rotate per 64-dim block, quantize per block (8 lanes):
  // the RoPE block at 4 bits, the NoPE blocks at 3. Compact layout: rotate
  // over all dims like V, 3 bits, one scale.
  const bool rope_lane = !KC && lane < R / DPL;
  int kc[DPL];
  float k_scale;
  if constexpr (KC) {
    rotate<16>(k, lane, k_signs);
    k_scale = quantize_group<16>(k, kc, (float)D, false);
  } else {
    rotate<4>(k, lane, k_signs);
    k_scale = quantize_group<4>(k, kc, 64.f, rope_lane);
  }
  const int nl = lane - F::KR / DPL;  // 3-bit lane index (valid when >= 0)
  {
    uint32_t lo, hi;
    pack3(kc, nl & 3, lo, hi);
    lo = xor_or<1>(lo);
    hi = xor_or<2>(hi);
    if (rope_lane) {
      put_u32(dst + 4 * lane, pack4(kc), aligned);
    } else {
      if ((nl & 1) == 0) put_u32(dst + F::OFF_KN + 4 * (nl >> 1), lo, aligned);
      if ((nl & 3) == 0)
        put_u32(dst + F::OFF_KN + F::KN / 4 + 4 * (nl >> 2), hi, aligned);
    }
  }

  // V: rotate all 256 dims, one scale.
  rotate<16>(v, lane, v_signs);
  int vc[DPL];
  const float v_scale = quantize_group<16>(v, vc, (float)D, VB == 4);
  if constexpr (VB == 4) {
    put_u32(dst + F::OFF_V + 4 * lane, pack4(vc), aligned);
  } else {
    uint32_t lo, hi;
    pack3(vc, lane, lo, hi);
    lo = xor_or<1>(lo);
    hi = xor_or<2>(hi);
    if ((lane & 1) == 0) put_u32(dst + F::OFF_V + 4 * (lane >> 1), lo, aligned);
    if ((lane & 3) == 0)
      put_u32(dst + F::OFF_V + D / 4 + 4 * (lane >> 2), hi, aligned);
  }

  uint8_t* sc = dst + F::OFF_SC;
  if (KC ? lane == 0 : (lane & 7) == 0)
    put_u16(sc + 2 * (lane >> 3), f_to_half_bits(k_scale), aligned);
  if (lane == 0) put_u16(sc + 2 * F::NUM_KSC, f_to_half_bits(v_scale), aligned);
  // Pad bytes after the scales are zero, as in the reference (upstream HIP
  // leaves them untouched).
  constexpr int PAD0 = F::OFF_SC + 2 * F::NUM_SC;
  if (lane < F::SLOT - PAD0) dst[PAD0 + lane] = 0;
}

// Probe: maps every byte-code word through lut3/lut4 (tests the __byte_perm
// selector encoding for all codes).
__global__ void lut_probe_kernel(const uint32_t* __restrict__ in,
                                 uint32_t* __restrict__ out3,
                                 uint32_t* __restrict__ out4, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    out3[i] = lut3(in[i] & 0x07070707u);
    out4[i] = lut4(in[i] & 0x0F0F0F0Fu);
  }
}

}  // namespace octave

using namespace octave;

int64_t octave_slot_bytes(int64_t fmt) {
  switch (fmt) {
    case 3:
      return Format<3, false>::SLOT;
    case 4:
      return Format<4, false>::SLOT;
    case 3 + kCompactFlag:
      return Format<3, true>::SLOT;
  }
  TORCH_CHECK(false, "octave: unknown format id ", fmt);
  return 0;
}

void octave_cache_store(torch::Tensor key, torch::Tensor value,
                        torch::Tensor cache, torch::Tensor slot_mapping,
                        torch::Tensor k_signs, torch::Tensor v_signs,
                        int64_t fmt) {
  const int64_t slot = octave_slot_bytes(fmt);
  TORCH_CHECK(cache.dtype() == at::kByte && cache.dim() == 4,
              "octave: cache must be uint8 [blocks, heads, block_size, slot]");
  TORCH_CHECK(cache.size(3) == slot && cache.stride(3) == 1,
              "octave: slot size mismatch, expected ", slot, " got ",
              cache.size(3));
  TORCH_CHECK(key.dim() == 3 && value.dim() == 3,
              "octave: key/value must be [tokens, kv_heads, head_size]");
  TORCH_CHECK(key.sizes() == value.sizes(), "octave: key/value shape mismatch");
  TORCH_CHECK(key.size(2) == D, "octave: head_size must be ", D);
  TORCH_CHECK(key.size(1) == cache.size(1), "octave: kv_heads mismatch");
  TORCH_CHECK(key.dtype() == value.dtype(), "octave: key/value dtype mismatch");
  TORCH_CHECK(slot_mapping.dtype() == at::kLong && slot_mapping.dim() == 1 &&
                  slot_mapping.is_contiguous(),
              "octave: slot_mapping must be contiguous int64 [tokens]");
  TORCH_CHECK(slot_mapping.size(0) == key.size(0),
              "octave: slot_mapping length != tokens");
  TORCH_CHECK(k_signs.dtype() == at::kInt && v_signs.dtype() == at::kInt &&
                  k_signs.numel() == D / 32 && v_signs.numel() == D / 32 &&
                  k_signs.is_contiguous() && v_signs.is_contiguous(),
              "octave: signs must be contiguous int32 [", D / 32, "]");
  for (const auto* t : {&key, &value, &cache, &slot_mapping, &k_signs, &v_signs})
    TORCH_CHECK(t->is_cuda() && t->device() == key.device(),
                "octave: all tensors must be on the same CUDA device");
  const int n = key.size(0);
  if (n == 0) return;
  const int hkv = cache.size(1);
  TORCH_CHECK(hkv <= 65535, "octave: too many kv heads");
  const bool aligned = (reinterpret_cast<uintptr_t>(cache.data_ptr()) & 3) == 0 &&
                       cache.stride(0) % 4 == 0 && cache.stride(1) % 4 == 0 &&
                       cache.stride(2) % 4 == 0;
  const at::cuda::OptionalCUDAGuard guard(device_of(key));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  dim3 grid(n, hkv);
#define OCT_STORE(B, KC, T)                                                  \
  store_kernel<B, KC, T><<<grid, 32, 0, stream>>>(                           \
      (const T*)key.data_ptr(), (const T*)value.data_ptr(),                  \
      (uint8_t*)cache.data_ptr(), slot_mapping.data_ptr<int64_t>(),          \
      k_signs.data_ptr<int>(), v_signs.data_ptr<int>(), cache.size(2),       \
      key.stride(0), key.stride(1), key.stride(2), value.stride(0),          \
      value.stride(1), value.stride(2), cache.stride(0), cache.stride(1),    \
      cache.stride(2), aligned)
#define OCT_STORE_T(B, KC)                                                   \
  if (key.dtype() == at::kBFloat16)                                          \
    OCT_STORE(B, KC, __nv_bfloat16);                                         \
  else if (key.dtype() == at::kHalf)                                         \
    OCT_STORE(B, KC, half);                                                  \
  else if (key.dtype() == at::kFloat)                                        \
    OCT_STORE(B, KC, float);                                                 \
  else                                                                       \
    TORCH_CHECK(false, "octave: key dtype must be fp16, bf16 or fp32")
  if (fmt == 4) {
    OCT_STORE_T(4, false);
  } else if (fmt == 3) {
    OCT_STORE_T(3, false);
  } else {
    OCT_STORE_T(3, true);
  }
#undef OCT_STORE_T
#undef OCT_STORE
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void octave_lut_probe(torch::Tensor in, torch::Tensor out3,
                      torch::Tensor out4) {
  TORCH_CHECK(in.dtype() == at::kInt && out3.dtype() == at::kInt &&
                  out4.dtype() == at::kInt && in.is_contiguous() &&
                  out3.is_contiguous() && out4.is_contiguous() &&
                  in.numel() == out3.numel() && in.numel() == out4.numel() &&
                  in.is_cuda(),
              "octave: lut probe expects contiguous int32 CUDA tensors");
  const int n = in.numel();
  if (n == 0) return;
  const at::cuda::OptionalCUDAGuard guard(device_of(in));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  lut_probe_kernel<<<(n + 127) / 128, 128, 0, stream>>>(
      (const uint32_t*)in.data_ptr(), (uint32_t*)out3.data_ptr(),
      (uint32_t*)out4.data_ptr(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

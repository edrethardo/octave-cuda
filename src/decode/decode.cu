// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Origin: decode_kernel / reduce_kernel / octave_decode from vllm-project/vllm
// csrc/attention/octave_attn.cu at commit
// 16d57e9e7d2d5457a5b29bacac00e422a5ed405c (Apache-2.0).
// Modified for octave-cuda (CUDA sm_86, P2), reference-grade variant:
//  * default: the query is rotated like K but stays fp32 (no int8 query, no
//    dot4); codes are unpacked one at a time by byte loads + shift/mask
//    (format.cuh code3_at/code4_at), so any slot alignment works;
//  * qint8 = true: upstream's int8 query per 64-dim block, K scores by
//    __dp4a over __byte_perm codebook lookups (byte-composed 32-bit loads);
//  * one block per (query token, KV head, split) serving all G query heads
//    of the KV head; every query token has its own causal length (verify
//    for 1..8 tokens per request is the same path as decode);
//  * reduce: scalar loads (the mid_o row of D + 2 floats is not 16-byte
//    aligned), padding rows written as exact 0;
//  * schema without query_group/use_wmma (no WMMA tier on CUDA).
// Performance work (query groups sharing K/V loads, vector loads, mma.sync)
// is P3.
//
// Stage 1: grid (num_q, num_kv_heads, num_splits), block 128 = 4 warps. A
// chunk of 128 tokens: thread = token for the scores, online softmax per
// row (warp per row), then P @ V with thread = 2 output dims.
// Stage 2: grid (num_q, num_q_heads), block 256 = one thread per dim; merges
// the splits with a stable max/sum and applies the inverse V rotation.
//
// OCTAVE_SAN_CONTROL (sanitizer positive control build only, never in the
// normal build): drops the block-table range guard and the barrier between
// scores and softmax, so memcheck and racecheck must report errors.

#include <cstdint>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <torch/all.h>

#include "octave/format.cuh"
#include "octave/warp.cuh"

namespace octave {

constexpr int WARPS = 4;
constexpr int CHUNK = 32 * WARPS;  // tokens per chunk, one per thread
constexpr int MAX_SPLITS = 1024;

template <typename T>
__device__ __forceinline__ T from_f(float x);
template <>
__device__ __forceinline__ float from_f<float>(float x) {
  return x;
}
template <>
__device__ __forceinline__ half from_f<half>(float x) {
  return __float2half_rn(x);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_f<__nv_bfloat16>(float x) {
  return __float2bfloat16_rn(x);
}

template <int BITS>
__device__ __forceinline__ float lut_f(int c) {
  if constexpr (BITS == 4)
    return kLut4[c];
  else
    return kLut3[c];
}

// V code of dim d of a slot.
template <int VB, bool KC>
__device__ __forceinline__ int v_code(const uint8_t* slot, int d) {
  using F = Format<VB, KC>;
  if constexpr (VB == 4)
    return code4_at(slot + F::OFF_V, d);
  else
    return code3_at(slot + F::OFF_V, D, d);
}

// Aligned-agnostic little-endian 32-bit load (slots may sit at any address).
__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

// Q8 = false: fp32 query, scalar unpack (reference-grade, default).
// Q8 = true: query quantized to int8 per 64-dim block as upstream, K scores
// by __dp4a over __byte_perm codebook lookups (lut3/lut4 of format.cuh), V
// codes by __byte_perm too. Adds the query quantization error (measured
// separately, docs/WRITEUP.md).
template <int VB, bool KC, int G, typename QT, bool Q8>
__global__ void __launch_bounds__(CHUNK)
    decode_kernel(const QT* __restrict__ Q, const uint8_t* __restrict__ cache,
                  const int* __restrict__ block_table,
                  const int* __restrict__ q_to_req,
                  const int* __restrict__ q_to_klen, float* __restrict__ mid_o,
                  const int* __restrict__ k_signs, float sm_scale_log2,
                  int block_size, int max_blocks, int64_t sbt, int num_reqs,
                  int num_phys_blocks, int num_splits, int64_t sq0,
                  int64_t sq1, int64_t sq2, int64_t scb, int64_t sch,
                  int64_t sct, int64_t smo, int64_t smh, int64_t sms) {
  using F = Format<VB, KC>;
  __shared__ float qs[G][D];      // rotated query rows (fp32)
  __shared__ int q8[G][D / 4];    // Q8: int8 query, 4 dims per word
  __shared__ float q_bs[G][NKB];  // Q8: query scale per 64-dim block
  __shared__ float S[G][CHUNK];   // scores, then probabilities
  __shared__ float m_s[G], l_s[G], alpha_s[G];
  __shared__ const uint8_t* tok_ptr[CHUNK];
  __shared__ float tok_vs[CHUNK];

  const int qi = blockIdx.x, kvh = blockIdx.y, si = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

  const int req = q_to_req[qi];
  const bool req_ok = req >= 0 && req < num_reqs;
  int klen = req_ok ? q_to_klen[qi] : 0;
  klen = min(max(klen, 0), max_blocks * block_size);
  const int tps = (klen + num_splits - 1) / num_splits;
  const int start = si * tps;
  const int end = min(start + tps, klen);

  if (start >= end) {  // empty split or padding query (block-uniform)
    for (int g = 0; g < G; ++g) {
      float* op = mid_o + qi * smo + (kvh * G + g) * smh + si * sms;
      for (int d = tid; d < D; d += CHUNK) op[d] = 0.f;
      if (tid == 0) {
        op[D] = -INFINITY;
        op[D + 1] = 0.f;
      }
    }
    return;
  }

  // Query rows: rotate like K (signs, then WHT over 64-dim blocks or over all
  // 256 dims for compact K). Warp-uniform loop: all lanes shuffle.
  for (int g = warp; g < G; g += WARPS) {
    float x[DPL];
    const QT* qp = Q + qi * sq0 + (kvh * G + g) * sq1;
#pragma unroll
    for (int i = 0; i < DPL; ++i) x[i] = to_f<QT>(qp[(lane * DPL + i) * sq2]);
    if constexpr (KC)
      rotate<16>(x, lane, k_signs);
    else
      rotate<4>(x, lane, k_signs);
#pragma unroll
    for (int i = 0; i < DPL; ++i) qs[g][lane * DPL + i] = x[i];
    if constexpr (Q8) {  // upstream: one scale per 64 dims (8 lanes)
      float amax = 0.f;
#pragma unroll
      for (int i = 0; i < DPL; ++i) amax = fmaxf(amax, fabsf(x[i]));
      const float qsc = fmaxf(xor_max<4>(amax), 1e-20f) / 127.0f;
      uint32_t wq[2] = {0, 0};
#pragma unroll
      for (int i = 0; i < DPL; ++i) {
        const int v = min(max(__float2int_rn(x[i] / qsc), -127), 127);
        wq[i >> 2] |= (uint32_t)(v & 0xFF) << (8 * (i & 3));
      }
      q8[g][2 * lane] = (int)wq[0];
      q8[g][2 * lane + 1] = (int)wq[1];
      if ((lane & 7) == 0) q_bs[g][lane >> 3] = qsc;
    }
  }
  if (tid < G) {
    m_s[tid] = -INFINITY;
    l_s[tid] = 0.f;
  }
  __syncthreads();

  float o0[G], o1[G];  // this thread's two V dims (rotated space)
#pragma unroll
  for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.f;
  const int my_d = 2 * tid;

  for (int base = start; base < end; base += CHUNK) {
    // ---- scores: thread = token ----
    const int tok = base + tid;
    if (tok < end) {
      const int lb = tok / block_size;
      int pb = block_table[req * sbt + lb];
#ifndef OCTAVE_SAN_CONTROL
      if (pb < 0 || pb >= num_phys_blocks) pb = 0;  // as upstream
#endif
      const uint8_t* p = cache + (int64_t)pb * scb + kvh * sch +
                         (int64_t)(tok - lb * block_size) * sct;
      tok_ptr[tid] = p;
      const uint8_t* sc = p + F::OFF_SC;
      tok_vs[tid] = scale_at(sc, F::NUM_KSC) * (1.0f / LUT_ONE);
      float acc[G];
#pragma unroll
      for (int g = 0; g < G; ++g) acc[g] = 0.f;
      if constexpr (Q8) {
        constexpr int KW = F::OFF_V / 4;  // K code words
        uint32_t kw[KW];
#pragma unroll
        for (int i = 0; i < KW; ++i) kw[i] = ld_u32(p + 4 * i);
        const uint32_t* kn = kw + F::OFF_KN / 4;
        float ks[NKB];
#pragma unroll
        for (int b = 0; b < NKB; ++b) ks[b] = scale_at(sc, KC ? 0 : b);
#pragma unroll 2
        for (int g = 0; g < G; ++g) {
          const int* qr = q8[g];
          float sk = 0.f;
          if constexpr (F::KR > 0) {
            int dr = 0;
#pragma unroll
            for (int u = 0; u < F::KR / 8; ++u) {
              const uint32_t wd = kw[u];
              dr = __dp4a(qr[2 * u], (int)lut4(wd & 0x0F0F0F0Fu), dr);
              dr = __dp4a(qr[2 * u + 1], (int)lut4((wd >> 4) & 0x0F0F0F0Fu),
                          dr);
            }
            sk = q_bs[g][0] * ks[0] * (float)dr;
          }
#pragma unroll
          for (int b = 0; b < F::KN / 64; ++b) {
            constexpr int B0 = F::KR / 64;  // first 3-bit block
            int dn = 0;
#pragma unroll
            for (int v = 0; v < 4; ++v) {  // 2-bit plane word: 16 dims
              const uint32_t lo = kn[4 * b + v];
              const uint32_t hi = kn[F::KN / 16 + 2 * b + (v >> 1)];
#pragma unroll
              for (int i = 0; i < 4; ++i) {
                const uint32_t c =
                    ((lo >> (2 * i)) & 0x03030303u) |
                    (((hi >> (4 * (v & 1) + i)) & 0x01010101u) << 2);
                dn = __dp4a(qr[F::KR / 4 + 16 * b + 4 * v + i], (int)lut3(c),
                            dn);
              }
            }
            sk += q_bs[g][B0 + b] * ks[B0 + b] * (float)dn;
          }
          acc[g] = sk;
        }
      } else {
#pragma unroll
      for (int b = 0; b < NKB; ++b) {
        const float ks = scale_at(sc, KC ? 0 : b);
        float part[G];
#pragma unroll
        for (int g = 0; g < G; ++g) part[g] = 0.f;
        for (int d = 64 * b; d < 64 * b + 64; ++d) {
          float kv;
          if (!KC && b == 0)
            kv = lut_f<4>(code4_at(p, d));
          else
            kv = lut_f<3>(code3_at(p + F::OFF_KN, F::KN, d - F::KR));
#pragma unroll
          for (int g = 0; g < G; ++g) part[g] += qs[g][d] * kv;
        }
#pragma unroll
        for (int g = 0; g < G; ++g) acc[g] += part[g] * ks;
      }
      }  // Q8
#pragma unroll
      for (int g = 0; g < G; ++g)
        S[g][tid] = acc[g] * (sm_scale_log2 / LUT_ONE);
    } else {
#pragma unroll
      for (int g = 0; g < G; ++g) S[g][tid] = -INFINITY;
    }
#ifndef OCTAVE_SAN_CONTROL
    __syncthreads();
#endif

    // ---- online softmax (log2 domain): warp per row ----
    for (int r = warp; r < G; r += WARPS) {
      float x[CHUNK / 32];
      float mx = -INFINITY;
#pragma unroll
      for (int c = 0; c < CHUNK / 32; ++c) {
        x[c] = S[r][32 * c + lane];
        mx = fmaxf(mx, x[c]);
      }
      mx = xor_max<16>(mx);
      // Only lane 0 touches m_s/l_s; the others get m_old by shuffle (no
      // intra-warp read/write pair on shared memory for racecheck).
      const float m_old = __shfl_sync(0xffffffffu, lane == 0 ? m_s[r] : 0.f, 0);
      const float m_new = fmaxf(m_old, mx);
      float ps = 0.f;
#pragma unroll
      for (int c = 0; c < CHUNK / 32; ++c) {
        const float pr = x[c] == -INFINITY ? 0.f : exp2f(x[c] - m_new);
        S[r][32 * c + lane] = pr;
        ps += pr;
      }
      ps = xor_sum<16>(ps);
      if (lane == 0) {
        const float a = m_old == -INFINITY ? 0.f : exp2f(m_old - m_new);
        alpha_s[r] = a;
        l_s[r] = l_s[r] * a + ps;
        m_s[r] = m_new;
      }
    }
    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; ++g) {
      o0[g] *= alpha_s[g];
      o1[g] *= alpha_s[g];
    }

    // ---- P @ V: thread = dims my_d, my_d + 1 ----
    const int n_valid = min(CHUNK, end - base);
    for (int t = 0; t < n_valid; ++t) {
      const uint8_t* p = tok_ptr[t];
      const float vs = tok_vs[t];
      float v0, v1;
      if constexpr (Q8) {  // both codes into bytes 0, 1, then __byte_perm
        const uint32_t c = (uint32_t)v_code<VB, KC>(p, my_d) |
                           ((uint32_t)v_code<VB, KC>(p, my_d + 1) << 8);
        const uint32_t val = lut<VB>(c);
        v0 = (float)(int8_t)(val & 0xFF) * vs;
        v1 = (float)(int8_t)((val >> 8) & 0xFF) * vs;
      } else {
        v0 = lut_f<VB>(v_code<VB, KC>(p, my_d)) * vs;
        v1 = lut_f<VB>(v_code<VB, KC>(p, my_d + 1)) * vs;
      }
#pragma unroll
      for (int g = 0; g < G; ++g) {
        o0[g] += S[g][t] * v0;
        o1[g] += S[g][t] * v1;
      }
    }
    __syncthreads();  // S, tok_ptr, alpha_s are rewritten by the next chunk
  }

#pragma unroll
  for (int g = 0; g < G; ++g) {
    float* op = mid_o + qi * smo + (kvh * G + g) * smh + si * sms;
    op[my_d] = o0[g];
    op[my_d + 1] = o1[g];
    if (tid == 0) {
      op[D] = m_s[g];
      op[D + 1] = l_s[g];
    }
  }
}

// Stage 2: merge splits (weights exp2(m_s - max m)), divide by the merged
// sum, rotate V back (WHT over 256 dims, then signs). Rows without any token
// (all splits empty) are written as exact 0. gate != nullptr (P5b): the
// output is multiplied by sigmoid(gate) in fp32 before the one rounding (the
// Qwen4 QSA output gate, fused here instead of four elementwise launches).
template <typename OutT>
__global__ void __launch_bounds__(256)
    reduce_kernel(const float* __restrict__ mid_o, OutT* __restrict__ out,
                  const int* __restrict__ v_signs, int num_splits, int64_t smo,
                  int64_t smh, int64_t sms, int64_t so0, int64_t so1,
                  int64_t so2, const OutT* __restrict__ gate, int64_t sg0,
                  int64_t sg1, int64_t sg2) {
  __shared__ float sw[MAX_SPLITS], swm[8], swl[8];
  __shared__ float x[D];
  const int qi = blockIdx.x, hi = blockIdx.y;
  const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
  const float* base = mid_o + qi * smo + hi * smh;

  float ms[MAX_SPLITS / 256], ls[MAX_SPLITS / 256];
  float m = -INFINITY;
#pragma unroll
  for (int k = 0; k < MAX_SPLITS / 256; ++k) {
    const int s = tid + 256 * k;
    ms[k] = s < num_splits ? base[s * sms + D] : -INFINITY;
    ls[k] = s < num_splits ? base[s * sms + D + 1] : 0.f;
    m = fmaxf(m, ms[k]);
  }
  m = xor_max<16>(m);
  if (lane == 0) swm[w] = m;
  __syncthreads();
  float mg = swm[0];
#pragma unroll
  for (int i = 1; i < 8; ++i) mg = fmaxf(mg, swm[i]);
  float l = 0.f;
#pragma unroll
  for (int k = 0; k < MAX_SPLITS / 256; ++k) {
    const float a = ms[k] == -INFINITY ? 0.f : exp2f(ms[k] - mg);
    sw[tid + 256 * k] = a;
    l += ls[k] * a;
  }
  l = xor_sum<16>(l);
  if (lane == 0) swl[w] = l;
  __syncthreads();
  float lg = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) lg += swl[i];

  float acc = 0.f;
  for (int s = 0; s < num_splits; ++s) {
    const float a = sw[s];
    if (a != 0.f) acc += base[s * sms + tid] * a;
  }
  x[tid] = acc;
  __syncthreads();
  for (int hh = 1; hh < D; hh <<= 1) {
    float a = 0.f, b = 0.f;
    const bool lo = (tid & hh) == 0;
    if (lo) {
      a = x[tid];
      b = x[tid + hh];
    }
    __syncthreads();
    if (lo) {
      x[tid] = a + b;
      x[tid + hh] = a - b;
    }
    __syncthreads();
  }
  float r =
      lg > 0.f ? x[tid] * 0.0625f * sign_of(v_signs, tid) * (1.0f / lg) : 0.f;
  if (gate != nullptr && lg > 0.f) {
    const float gv = to_f<OutT>(gate[qi * sg0 + hi * sg1 + tid * sg2]);
    r *= 1.0f / (1.0f + __expf(-gv));
  }
  out[qi * so0 + hi * so1 + tid * so2] = from_f<OutT>(r);
}

}  // namespace octave

using namespace octave;

int64_t octave_slot_bytes(int64_t fmt);
bool octave_decode_mma(const void* q, int qdtype, const uint8_t* cache,
                       const int* bt, const int* q_to_req,
                       const int* q_to_klen, float* mid_o, const int* k_signs,
                       float sl2, int block_size, int max_blocks, int64_t sbt,
                       int num_reqs, int nphys, int ns, int num_q, int qg,
                       int aligned4, int hkv, int g, int fmt,
                       const int64_t* st, const int* sel_ids,
                       int64_t sel_stride, const int* sel_pos, int sel_pstr, int sel_topk,
                       int sel_cr, int tq, int* ws_b, uint32_t* ws_m,
                       int* ws_s, cudaStream_t stream);
int octave_qsa_tile(int g, int qg, int num_q, int hkv, int ns, int topk);

template <int VB, bool KC, int G, typename QT, bool Q8>
static void launch_decode(const torch::Tensor& query,
                          const torch::Tensor& cache,
                          const torch::Tensor& block_table,
                          const torch::Tensor& q_to_req,
                          const torch::Tensor& q_to_klen,
                          torch::Tensor& mid_o, const torch::Tensor& k_signs,
                          float sl2, int ns, cudaStream_t stream) {
  dim3 grid(query.size(0), cache.size(1), ns);
  decode_kernel<VB, KC, G, QT, Q8><<<grid, CHUNK, 0, stream>>>(
      (const QT*)query.data_ptr(), (const uint8_t*)cache.data_ptr(),
      block_table.data_ptr<int>(), q_to_req.data_ptr<int>(),
      q_to_klen.data_ptr<int>(), mid_o.data_ptr<float>(),
      k_signs.data_ptr<int>(), sl2, cache.size(2), block_table.size(1),
      block_table.stride(0), block_table.size(0), cache.size(0), ns,
      query.stride(0), query.stride(1), query.stride(2), cache.stride(0),
      cache.stride(1), cache.stride(2), mid_o.stride(0), mid_o.stride(1),
      mid_o.stride(2));
}

template <int VB, bool KC, typename QT>
static void dispatch_group(int g, bool q8, const torch::Tensor& query,
                           const torch::Tensor& cache,
                           const torch::Tensor& block_table,
                           const torch::Tensor& q_to_req,
                           const torch::Tensor& q_to_klen, torch::Tensor& mid_o,
                           const torch::Tensor& k_signs, float sl2, int ns,
                           cudaStream_t stream) {
#define OCT_G(GG)                                                          \
  if (g == GG) {                                                           \
    if (q8)                                                                \
      launch_decode<VB, KC, GG, QT, true>(query, cache, block_table,       \
                                          q_to_req, q_to_klen, mid_o,      \
                                          k_signs, sl2, ns, stream);       \
    else                                                                   \
      launch_decode<VB, KC, GG, QT, false>(query, cache, block_table,      \
                                           q_to_req, q_to_klen, mid_o,     \
                                           k_signs, sl2, ns, stream);      \
    return;                                                                \
  }
  OCT_G(1);
  OCT_G(2);
  OCT_G(4);
  OCT_G(8);
#undef OCT_G
  TORCH_CHECK(false, "octave_decode: unsupported GQA group ", g);
}

template <int VB, bool KC>
static void dispatch_qtype(int g, bool q8, const torch::Tensor& query,
                           const torch::Tensor& cache,
                           const torch::Tensor& block_table,
                           const torch::Tensor& q_to_req,
                           const torch::Tensor& q_to_klen, torch::Tensor& mid_o,
                           const torch::Tensor& k_signs, float sl2, int ns,
                           cudaStream_t stream) {
  if (query.dtype() == at::kBFloat16)
    dispatch_group<VB, KC, __nv_bfloat16>(g, q8, query, cache, block_table,
                                          q_to_req, q_to_klen, mid_o, k_signs,
                                          sl2, ns, stream);
  else if (query.dtype() == at::kHalf)
    dispatch_group<VB, KC, half>(g, q8, query, cache, block_table, q_to_req,
                                 q_to_klen, mid_o, k_signs, sl2, ns, stream);
  else
    dispatch_group<VB, KC, float>(g, q8, query, cache, block_table, q_to_req,
                                  q_to_klen, mid_o, k_signs, sl2, ns, stream);
}

// Shared body of octave_decode and octave_decode_sparse. sel_ids == nullptr:
// dense (columns = the request's first q_to_klen tokens); else the sparse QSA
// selection of decode_mma.cu (tensor-core kernel only).
static void decode_body(torch::Tensor& out, const torch::Tensor& query,
                        const torch::Tensor& cache,
                        const torch::Tensor& block_table,
                        const torch::Tensor& q_to_req,
                        const torch::Tensor& q_to_klen, torch::Tensor& mid_o,
                        const torch::Tensor& k_signs,
                        const torch::Tensor& v_signs, double sm_scale,
                        int64_t num_kv_splits, int64_t fmt, bool qint8,
                        int64_t query_group, const int* sel_ids,
                        int64_t sel_stride, const int* sel_pos, int sel_pstr, int sel_topk,
                        int sel_cr, const torch::Tensor* gate = nullptr) {
  const int64_t slot = octave_slot_bytes(fmt);
  TORCH_CHECK(cache.dtype() == at::kByte && cache.dim() == 4 &&
                  cache.size(3) == slot && cache.stride(3) == 1,
              "octave_decode: cache must be uint8 [blocks, kv_heads, "
              "block_size, ", slot, "] with contiguous slots");
  TORCH_CHECK(query.dim() == 3 && query.size(2) == D,
              "octave_decode: query must be [num_q, q_heads, ", D, "]");
  TORCH_CHECK(query.dtype() == at::kHalf || query.dtype() == at::kBFloat16 ||
                  query.dtype() == at::kFloat,
              "octave_decode: query dtype must be fp16, bf16 or fp32");
  TORCH_CHECK(out.sizes() == query.sizes() && out.dtype() == query.dtype(),
              "octave_decode: out must match query in shape and dtype");
  const int64_t num_q = query.size(0), hq = query.size(1),
                hkv = cache.size(1);
  TORCH_CHECK(hkv > 0 && hkv <= 65535 && hq % hkv == 0,
              "octave_decode: q_heads must be a multiple of kv_heads");
  TORCH_CHECK(block_table.dtype() == at::kInt && block_table.dim() == 2 &&
                  block_table.stride(1) == 1,
              "octave_decode: block_table must be int32 [reqs, max_blocks]");
  for (const auto* t : {&q_to_req, &q_to_klen})
    TORCH_CHECK(t->dtype() == at::kInt && t->dim() == 1 &&
                    t->is_contiguous() && t->size(0) == num_q,
                "octave_decode: q_to_req/q_to_klen must be contiguous int32 "
                "[num_q]");
  TORCH_CHECK(query_group >= 0 && query_group <= 64,
              "octave_decode: query_group must be in [0, 64]");
  TORCH_CHECK(num_kv_splits >= 1 && num_kv_splits <= MAX_SPLITS,
              "octave_decode: num_kv_splits must be in [1, ", MAX_SPLITS, "]");
  TORCH_CHECK(mid_o.dtype() == at::kFloat && mid_o.dim() == 4 &&
                  mid_o.size(0) >= num_q && mid_o.size(1) >= hq &&
                  mid_o.size(2) >= num_kv_splits && mid_o.size(3) >= D + 2 &&
                  mid_o.stride(3) == 1,
              "octave_decode: mid_o must be fp32 [>=num_q, >=q_heads, "
              ">=splits, >=", D + 2, "] with contiguous last dim");
  TORCH_CHECK(k_signs.dtype() == at::kInt && v_signs.dtype() == at::kInt &&
                  k_signs.numel() == D / 32 && v_signs.numel() == D / 32 &&
                  k_signs.is_contiguous() && v_signs.is_contiguous(),
              "octave_decode: signs must be contiguous int32 [", D / 32, "]");
  for (const torch::Tensor* t : std::initializer_list<const torch::Tensor*>{&out, &query, &cache, &block_table, &q_to_req,
                        &q_to_klen, &mid_o, &k_signs, &v_signs})
    TORCH_CHECK(t->is_cuda() && t->device() == query.device(),
                "octave_decode: all tensors must be on the same CUDA device");
  TORCH_CHECK(cache.size(2) > 0 && block_table.size(1) > 0 &&
                  (int64_t)block_table.size(1) * cache.size(2) < (1LL << 31),
              "octave_decode: block_size * max_blocks out of range");
  if (num_q == 0) return;
  const int g = (int)(hq / hkv);
  const int ns = (int)num_kv_splits;
  const float sl2 = (float)(sm_scale * 1.4426950408889634);
  const at::cuda::OptionalCUDAGuard guard(device_of(query));
  auto stream = at::cuda::getCurrentCUDAStream().stream();
  const bool use_mma = !qint8 && query_group >= 1;
  TORCH_CHECK(use_mma || sel_ids == nullptr,
              "octave_decode_sparse: needs the tensor-core kernel "
              "(query_group >= 1, qint8 = False)");
  if (use_mma) {
    const int64_t st[9] = {query.stride(0), query.stride(1), query.stride(2),
                           cache.stride(0), cache.stride(1), cache.stride(2),
                           mid_o.stride(0), mid_o.stride(1), mid_o.stride(2)};
    const int aligned4 =
        (reinterpret_cast<uintptr_t>(cache.data_ptr()) % 4 == 0) &&
        cache.stride(0) % 4 == 0 && cache.stride(1) % 4 == 0 &&
        cache.stride(2) % 4 == 0;
    const int qdt = query.dtype() == at::kHalf       ? 0
                    : query.dtype() == at::kBFloat16 ? 1
                                                     : 2;
    // P6c: prefill-sized sparse launches take the tile kernel (two
    // query tokens per block over the union of their selections); workspace
    // for the union entries from the caching allocator.
    const int tq = sel_ids != nullptr
                       ? octave_qsa_tile(g, (int)query_group, (int)num_q,
                                         (int)hkv, ns, sel_topk)
                       : 0;
    torch::Tensor ws;
    int *ws_b = nullptr, *ws_s = nullptr;
    uint32_t* ws_m = nullptr;
    if (tq > 0) {
      const int64_t tiles = (num_q + tq - 1) / tq, ecap = tq * (sel_topk + 1);
      ws = torch::empty({tiles * (2 * ecap + 2 * tq)},
                        query.options().dtype(at::kInt));
      ws_b = ws.data_ptr<int>();
      ws_m = reinterpret_cast<uint32_t*>(ws_b + tiles * ecap);
      ws_s = ws_b + 2 * tiles * ecap;
    }
    const bool ok = octave_decode_mma(
        query.data_ptr(), qdt, (const uint8_t*)cache.data_ptr(),
        block_table.data_ptr<int>(), q_to_req.data_ptr<int>(),
        q_to_klen.data_ptr<int>(), mid_o.data_ptr<float>(),
        k_signs.data_ptr<int>(), sl2, cache.size(2), block_table.size(1),
        block_table.stride(0), block_table.size(0), cache.size(0), ns,
        (int)num_q, (int)query_group, aligned4, (int)hkv, g, (int)fmt, st,
        sel_ids, sel_stride, sel_pos, sel_pstr, sel_topk, sel_cr, tq, ws_b,
        ws_m, ws_s, stream);
    TORCH_CHECK(ok, "octave_decode: unsupported GQA group ", g);
  } else if (fmt == 4)
    dispatch_qtype<4, false>(g, qint8, query, cache, block_table, q_to_req, q_to_klen,
                             mid_o, k_signs, sl2, ns, stream);
  else if (fmt == 3)
    dispatch_qtype<3, false>(g, qint8, query, cache, block_table, q_to_req, q_to_klen,
                             mid_o, k_signs, sl2, ns, stream);
  else
    dispatch_qtype<3, true>(g, qint8, query, cache, block_table, q_to_req, q_to_klen,
                            mid_o, k_signs, sl2, ns, stream);
  C10_CUDA_KERNEL_LAUNCH_CHECK();

  dim3 grid(num_q, hq);
  if (gate != nullptr)
    TORCH_CHECK(gate->dim() == 3 && gate->size(0) == num_q &&
                    gate->size(1) == hq && gate->size(2) == D &&
                    gate->dtype() == out.dtype() && gate->is_cuda() &&
                    gate->device() == query.device(),
                "octave_decode_sparse: output_gate must match out in shape, "
                "dtype and device");
#define OCT_RED(T)                                                          \
  reduce_kernel<T><<<grid, 256, 0, stream>>>(                               \
      mid_o.data_ptr<float>(), (T*)out.data_ptr(), v_signs.data_ptr<int>(), \
      ns, mid_o.stride(0), mid_o.stride(1), mid_o.stride(2), out.stride(0), \
      out.stride(1), out.stride(2),                                         \
      gate != nullptr ? (const T*)gate->data_ptr() : nullptr,               \
      gate != nullptr ? gate->stride(0) : 0,                                \
      gate != nullptr ? gate->stride(1) : 0,                                \
      gate != nullptr ? gate->stride(2) : 0)
  if (out.dtype() == at::kBFloat16)
    OCT_RED(__nv_bfloat16);
  else if (out.dtype() == at::kHalf)
    OCT_RED(half);
  else
    OCT_RED(float);
#undef OCT_RED
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void octave_decode(torch::Tensor out, torch::Tensor query, torch::Tensor cache,
                   torch::Tensor block_table, torch::Tensor q_to_req,
                   torch::Tensor q_to_klen, torch::Tensor mid_o,
                   torch::Tensor k_signs, torch::Tensor v_signs,
                   double sm_scale, int64_t num_kv_splits, int64_t fmt,
                   bool qint8, int64_t query_group) {
  decode_body(out, query, cache, block_table, q_to_req, q_to_klen, mid_o,
              k_signs, v_signs, sm_scale, num_kv_splits, fmt, qint8,
              query_group, nullptr, 0, nullptr, 1, 0, 1);
}

// Sparse QSA decode/verify (P5): query token i attends to the columns of
// vLLM's qsa_selected_tokens for (block_ids[i], positions[i]) in the block
// table row token_to_req[i]; gathered inside the kernel.
void octave_decode_sparse(torch::Tensor out, torch::Tensor query,
                          torch::Tensor cache, torch::Tensor block_ids,
                          torch::Tensor positions, torch::Tensor token_to_req,
                          torch::Tensor block_table, torch::Tensor mid_o,
                          torch::Tensor k_signs, torch::Tensor v_signs,
                          double sm_scale, int64_t num_kv_splits, int64_t fmt,
                          int64_t compress_ratio, int64_t query_group,
                          const std::optional<torch::Tensor>& output_gate) {
  const int64_t num_q = query.dim() == 3 ? query.size(0) : -1;
  TORCH_CHECK(block_ids.dtype() == at::kInt && block_ids.dim() == 2 &&
                  block_ids.size(0) == num_q && block_ids.size(1) >= 1 &&
                  block_ids.stride(1) == 1 && block_ids.is_cuda() &&
                  block_ids.device() == query.device(),
              "octave_decode_sparse: block_ids must be int32 [num_q, topk] "
              "with contiguous rows on the query device");
  TORCH_CHECK((positions.dtype() == at::kInt || positions.dtype() == at::kLong) &&
                  positions.dim() == 1 &&
                  positions.is_contiguous() && positions.size(0) == num_q &&
                  positions.is_cuda() && positions.device() == query.device(),
              "octave_decode_sparse: positions must be contiguous int32/int64 "
              "[num_q] on the query device");
  TORCH_CHECK(compress_ratio >= 1 && compress_ratio <= 64,
              "octave_decode_sparse: compress_ratio must be in [1, 64]");
  TORCH_CHECK(block_ids.size(1) * compress_ratio + compress_ratio < (1LL << 30),
              "octave_decode_sparse: selection width out of range");
  TORCH_CHECK(query_group >= 1,
              "octave_decode_sparse: query_group must be >= 1");
  decode_body(out, query, cache, block_table, token_to_req, token_to_req,
              mid_o, k_signs, v_signs, sm_scale, num_kv_splits, fmt, false,
              query_group, block_ids.data_ptr<int>(), block_ids.stride(0),
              static_cast<const int*>(positions.data_ptr()),
              positions.dtype() == at::kLong ? 2 : 1, (int)block_ids.size(1),
              (int)compress_ratio,
              output_gate.has_value() ? &output_gate.value() : nullptr);
}

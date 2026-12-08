// SPDX-License-Identifier: Apache-2.0
// Op registration of the octave-cuda extension (namespace _octave_cuda_C).
// Schema of octave_cache_store follows vLLM's _C::octave_cache_store
// (csrc/attention/octave_torch_bindings.cpp at 16d57e9e7d2d).
#include <torch/all.h>
#include <torch/library.h>

int64_t octave_slot_bytes(int64_t fmt);
void octave_cache_store(torch::Tensor key, torch::Tensor value,
                        torch::Tensor cache, torch::Tensor slot_mapping,
                        torch::Tensor k_signs, torch::Tensor v_signs,
                        int64_t fmt);
void octave_lut_probe(torch::Tensor in, torch::Tensor out3, torch::Tensor out4);
void octave_decode(torch::Tensor out, torch::Tensor query, torch::Tensor cache,
                   torch::Tensor block_table, torch::Tensor q_to_req,
                   torch::Tensor q_to_klen, torch::Tensor mid_o,
                   torch::Tensor k_signs, torch::Tensor v_signs,
                   double sm_scale, int64_t num_kv_splits, int64_t fmt,
                   bool qint8, int64_t query_group);
void octave_decode_sparse(torch::Tensor out, torch::Tensor query,
                          torch::Tensor cache, torch::Tensor block_ids,
                          torch::Tensor positions, torch::Tensor token_to_req,
                          torch::Tensor block_table, torch::Tensor mid_o,
                          torch::Tensor k_signs, torch::Tensor v_signs,
                          double sm_scale, int64_t num_kv_splits, int64_t fmt,
                          int64_t compress_ratio, int64_t query_group,
                          const std::optional<torch::Tensor>& output_gate);

// Feature level of this build (P5b): 1 = octave_decode_sparse takes
// output_gate and int64 positions. vLLM checks it before relying on either.
static int64_t octave_feature_level() { return 1; }

TORCH_LIBRARY(_octave_cuda_C, m) {
  m.def("octave_feature_level() -> int", &octave_feature_level);
  // fmt: V bits (3 or 4), plus 16 for compact K.
  m.def("octave_slot_bytes(int fmt) -> int", &octave_slot_bytes);
  m.def(
      "octave_cache_store(Tensor key, Tensor value, Tensor! cache, "
      "Tensor slot_mapping, Tensor k_signs, Tensor v_signs, int fmt) -> ()");
  m.impl("octave_cache_store", torch::kCUDA, &octave_cache_store);
  m.def("octave_lut_probe(Tensor input, Tensor! out3, Tensor! out4) -> ()");
  m.impl("octave_lut_probe", torch::kCUDA, &octave_lut_probe);
  // Decode / multi-token verify (P2). vLLM's _C::octave_decode schema
  // without query_group and use_wmma; mid_o is the split workspace
  // [num_q, q_heads, splits, head_size + 2] (fp32). qint8: int8 query +
  // __dp4a/__byte_perm scores (adds query quantization error).
  // query_group (P3): >= 1 = tensor-core kernel (decode_mma.cu), up to
  // query_group consecutive query tokens share one block and its K/V loads;
  // 0 = the P2 reference kernel (one block per query token). qint8 always
  // uses the P2 kernel.
  m.def(
      "octave_decode(Tensor! out, Tensor query, Tensor cache, "
      "Tensor block_table, Tensor q_to_req, Tensor q_to_klen, Tensor! mid_o, "
      "Tensor k_signs, Tensor v_signs, float sm_scale, int num_kv_splits, "
      "int fmt, bool qint8=False, int query_group=8) -> ()");
  m.impl("octave_decode", torch::kCUDA, &octave_decode);
  // Sparse QSA decode/verify (P5): per query token the selection of
  // vLLM's qsa_selected_tokens (block_ids [num_q, topk] int32, -1 padded;
  // positions [num_q]; token_to_req [num_q] -> block_table row), gathered in
  // the tensor-core kernel. Duplicates are read as often as selected.
  // output_gate (P5b, optional, like out): out *= sigmoid(gate) in the
  // merge kernel (Qwen4 QSA output gate).
  m.def(
      "octave_decode_sparse(Tensor! out, Tensor query, Tensor cache, "
      "Tensor block_ids, Tensor positions, Tensor token_to_req, "
      "Tensor block_table, Tensor! mid_o, Tensor k_signs, Tensor v_signs, "
      "float sm_scale, int num_kv_splits, int fmt, int compress_ratio, "
      "int query_group=8, Tensor? output_gate=None) -> ()");
  m.impl("octave_decode_sparse", torch::kCUDA, &octave_decode_sparse);
}

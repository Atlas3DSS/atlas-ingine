#include "model/deepseek/tiered_weights.h"

#include "core/plovl_store.h"
#include "engine/log.h"
#include "model/deepseek/engram.h"
#include "model/deepseek/ggml_tables.h"
#include "model/deepseek/scalar_ops.h"

#include <nlohmann/json.hpp>

#include <errno.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <unordered_map>
#include <unordered_set>

namespace ingine::model::deepseek {
namespace {

bool fail_msg(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

uint64_t align_up_u64(uint64_t v, uint64_t align) noexcept {
  return (v + (align - 1)) & ~(align - 1);
}

std::string blk_name(int32_t layer_idx, const char* suffix) {
  return "blk." + std::to_string(layer_idx) + "." + suffix;
}

bool require_tensor(const GgufPack& pack,
                    const std::string& name,
                    const GgufTensorInfo** out,
                    std::string* err) {
  const GgufTensorInfo* t = pack.find_tensor(name);
  if (!t) return fail_msg(err, "DeepSeek GGUF pack missing required tensor: " + name);
  if (out) *out = t;
  return true;
}

bool add_dense_tensor(const GgufPack& pack,
                      const std::string& name,
                      int32_t layer_idx,
                      std::vector<DeepSeekTensorPlacementEntry>* entries,
                      uint64_t* sum_bytes,
                      std::string* err) {
  const GgufTensorInfo* t = nullptr;
  if (!require_tensor(pack, name, &t, err)) return false;
  if (t->byte_size > std::numeric_limits<uint64_t>::max() - *sum_bytes) {
    return fail_msg(err, "VRAM dense byte size overflow at " + name);
  }
  *sum_bytes += t->byte_size;
  entries->push_back(DeepSeekTensorPlacementEntry{name, DeepSeekTierRole::VramFixedDense, t->byte_size, layer_idx});
  return true;
}

bool compute_expert_slice_bytes(const GgufTensorInfo& info,
                                int32_t expected_in,
                                int32_t expected_out,
                                int32_t expected_experts,
                                uint64_t* out_per_expert_bytes,
                                std::string* err) {
  if (info.dims.size() != 3) {
    return fail_msg(err, "Expected 3D routed expert tensor: " + info.name);
  }
  if (static_cast<int64_t>(info.dims[0]) != expected_in ||
      static_cast<int64_t>(info.dims[1]) != expected_out ||
      static_cast<int64_t>(info.dims[2]) != expected_experts) {
    return fail_msg(err, "Unexpected dims on routed expert tensor: " + info.name);
  }
  bool ok = false;
  const uint64_t per_exp = compute_tensor_bytes(info.type, {info.dims[0], info.dims[1]}, &ok);
  if (!ok || per_exp == 0 || per_exp * info.dims[2] != info.byte_size) {
    return fail_msg(err, "Invalid GGML byte size on routed expert tensor: " + info.name);
  }
  *out_per_expert_bytes = per_exp;
  return true;
}

void zero_expert_slot_padding(const DeepSeekLayerExpertLayout& lay, uint8_t* slot_ptr) noexcept {
  if (lay.up_off > lay.gate_off + lay.gate_bytes) {
    std::memset(slot_ptr + lay.gate_off + lay.gate_bytes, 0,
                static_cast<size_t>(lay.up_off - (lay.gate_off + lay.gate_bytes)));
  }
  if (lay.down_off > lay.up_off + lay.up_bytes) {
    std::memset(slot_ptr + lay.up_off + lay.up_bytes, 0,
                static_cast<size_t>(lay.down_off - (lay.up_off + lay.up_bytes)));
  }
  if (lay.slot_bytes > lay.down_off + lay.down_bytes) {
    std::memset(slot_ptr + lay.down_off + lay.down_bytes, 0,
                static_cast<size_t>(lay.slot_bytes - (lay.down_off + lay.down_bytes)));
  }
}

bool pread_fd_exact(int fd, uint64_t offset, uint64_t bytes, void* dst, std::string* err) {
  if (bytes == 0) return true;
  if (!dst) return fail_msg(err, "pread_fd_exact: null dst");
  auto* out = static_cast<uint8_t*>(dst);
  uint64_t done = 0;
  while (done < bytes) {
    const size_t chunk = static_cast<size_t>(std::min<uint64_t>(bytes - done, 64ULL << 20));
    const off_t off = static_cast<off_t>(offset + done);
    const ssize_t r = ::pread(fd, out + done, chunk, off);
    if (r < 0) {
      if (errno == EINTR) continue;
      return fail_msg(err, "pread failed at offset " + std::to_string(offset + done) + ": " + std::strerror(errno));
    }
    if (r == 0) return fail_msg(err, "unexpected EOF during pread");
    done += static_cast<uint64_t>(r);
  }
  return true;
}

uint64_t splitmix64(uint64_t& s) noexcept {
  s += 0x9e3779b97f4a7c15ULL;
  uint64_t z = s;
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

float rand_sym(uint64_t& rng, float scale) noexcept {
  const uint64_t r = splitmix64(rng);
  const double u = static_cast<double>(r & 0xFFFFFFFFULL) / static_cast<double>(0x100000000ULL);
  return static_cast<float>((2.0 * u - 1.0) * scale);
}

void write_le16(uint8_t* p, uint16_t v) noexcept {
  p[0] = static_cast<uint8_t>(v & 0xFFU);
  p[1] = static_cast<uint8_t>((v >> 8) & 0xFFU);
}

uint16_t f32_to_fp16_rne_host(float val) noexcept {
  if (val == 0.0f) return 0U;
  uint32_t bits = 0;
  std::memcpy(&bits, &val, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000U;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFU) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFU;
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
  if (exp <= 0) return static_cast<uint16_t>(sign);
  const uint32_t round_bit = (mant >> 12) & 1U;
  mant = (mant >> 13) + round_bit;
  if (mant >= 0x400U) {
    mant = 0U;
    ++exp;
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFU);
  }
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant & 0x3FFU));
}

bool encode_synthetic_tensor_bytes(GgmlType type,
                                   const std::vector<uint64_t>& dims,
                                   uint64_t& rng,
                                   float scale,
                                   bool unit_ones_1d,
                                   bool zero_init,
                                   std::vector<uint8_t>* out,
                                   std::string* err) {
  bool ok = false;
  const uint64_t total_bytes = compute_tensor_bytes(type, dims, &ok);
  if (!ok || total_bytes == 0) {
    return fail_msg(err, "encode_synthetic_tensor_bytes: invalid dims/type (type=" +
                             std::to_string(static_cast<uint32_t>(type)) + ", dims0=" +
                             (dims.empty() ? std::string("empty") : std::to_string(dims[0])) + ")");
  }
  out->assign(static_cast<size_t>(total_bytes), 0U);
  if (zero_init) return true;

  const GgmlTypeTraits* tr = ggml_type_traits(type);
  if (!tr) return fail_msg(err, "unknown ggml type");
  uint64_t rows = 1;
  for (size_t i = 1; i < dims.size(); ++i) rows *= dims[i];
  const uint64_t blocks_per_row = dims[0] / tr->block_size;
  const uint64_t total_blocks = rows * blocks_per_row;

  if (type == GgmlType::F32) {
    for (uint64_t i = 0; i < total_blocks; ++i) {
      const float v = unit_ones_1d ? 1.0f : rand_sym(rng, scale);
      std::memcpy(out->data() + i * 4ULL, &v, sizeof(float));
    }
    return true;
  }
  if (type == GgmlType::BF16) {
    for (uint64_t i = 0; i < total_blocks; ++i) {
      const float v = unit_ones_1d ? 1.0f : rand_sym(rng, scale);
      const uint16_t bf = f32_to_bf16_rne(v);
      write_le16(out->data() + i * 2ULL, bf);
    }
    return true;
  }
  if (type == GgmlType::F16) {
    for (uint64_t i = 0; i < total_blocks; ++i) {
      const float v = unit_ones_1d ? 1.0f : rand_sym(rng, scale);
      write_le16(out->data() + i * 2ULL, f32_to_fp16_rne_host(v));
    }
    return true;
  }
  if (type == GgmlType::Q8_0) {
    const uint16_t d = f32_to_fp16_rne_host(scale / 64.0f);
    for (uint64_t b = 0; b < total_blocks; ++b) {
      uint8_t* blk = out->data() + b * 34ULL;
      write_le16(blk, d);
      for (int i = 0; i < 32; ++i) {
        const int8_t q = static_cast<int8_t>((splitmix64(rng) % 61ULL) - 30ULL);
        blk[2 + i] = static_cast<uint8_t>(q);
      }
    }
    return true;
  }
  if (type == GgmlType::MXFP4) {
    for (uint64_t b = 0; b < total_blocks; ++b) {
      uint8_t* blk = out->data() + b * 17ULL;
      blk[0] = 123U;  // E8M0 exponent ~ 2^(-4) = 0.0625
      for (int i = 1; i < 17; ++i) blk[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    }
    return true;
  }
  if (type == GgmlType::IQ4_NL) {
    const uint16_t d = f32_to_fp16_rne_host(scale / 32.0f);
    for (uint64_t b = 0; b < total_blocks; ++b) {
      uint8_t* blk = out->data() + b * 18ULL;
      write_le16(blk, d);
      for (int i = 2; i < 18; ++i) blk[i] = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    }
    return true;
  }
  // Q5_K, Q6_K, IQ2_XXS, IQ2_S, IQ3_S: finite FP16 super-block scale(s) + deterministic payload.
  const uint16_t d = f32_to_fp16_rne_host(scale / 64.0f);
  for (uint64_t b = 0; b < total_blocks; ++b) {
    uint8_t* blk = out->data() + b * tr->type_size;
    for (uint32_t k = 0; k < tr->type_size; ++k) blk[k] = static_cast<uint8_t>(splitmix64(rng) & 0xFFU);
    if (type == GgmlType::Q6_K) {
      write_le16(blk + 208U, d);  // d at end of Q6_K block
    } else if (type == GgmlType::Q5_K) {
      write_le16(blk + 0U, d);
      write_le16(blk + 2U, f32_to_fp16_rne_host(scale / 128.0f));
    } else {
      // IQ2_XXS, IQ2_S, IQ3_S start with FP16 d
      write_le16(blk, d);
    }
  }
  return true;
}

class RawFileWriter {
 public:
  explicit RawFileWriter(int fd) : fd_(fd) {}
  bool write_bytes(const void* data, size_t n, std::string* err) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t done = 0;
    while (done < n) {
      const ssize_t w = ::write(fd_, p + done, n - done);
      if (w < 0) {
        if (errno == EINTR) continue;
        return fail_msg(err, "GGUF write failed");
      }
      done += static_cast<size_t>(w);
      bytes_written_ += static_cast<uint64_t>(w);
    }
    return true;
  }
  bool pad_to(uint64_t align, std::string* err) {
    const uint64_t rem = bytes_written_ % align;
    if (rem == 0) return true;
    std::vector<uint8_t> zeros(static_cast<size_t>(align - rem), 0U);
    return write_bytes(zeros.data(), zeros.size(), err);
  }
  template <typename T>
  bool write_val(const T& v, std::string* err) {
    return write_bytes(&v, sizeof(T), err);
  }
  bool write_gguf_str(const std::string& s, std::string* err) {
    const uint64_t len = static_cast<uint64_t>(s.size());
    return write_val(len, err) && (len == 0 || write_bytes(s.data(), len, err));
  }
  uint64_t pos() const noexcept { return bytes_written_; }

 private:
  int fd_ = -1;
  uint64_t bytes_written_ = 0;
};

struct GgufKvWriterItem {
  enum Kind { U32, I32, F32, BOOL, STR, U16, I32_ARR, U64_ARR, I64_ARR, F32_ARR, STR_ARR };
  std::string key;
  Kind kind = U32;
  uint32_t u32 = 0;
  int32_t i32 = 0;
  uint16_t u16 = 0;
  float f32 = 0.0f;
  bool b = false;
  std::string s;
  std::vector<int32_t> i32_arr;
  std::vector<uint64_t> u64_arr;
  std::vector<int64_t> i64_arr;
  std::vector<float> f32_arr;
  std::vector<std::string> str_arr;

  bool write(RawFileWriter& w, std::string* err) const {
    if (!w.write_gguf_str(key, err)) return false;
    auto wt = [&](uint32_t t) { return w.write_val(t, err); };
    switch (kind) {
      case U16: return wt(2U) && w.write_val(u16, err);
      case U32: return wt(4U) && w.write_val(u32, err);
      case I32: return wt(5U) && w.write_val(i32, err);
      case F32: return wt(6U) && w.write_val(f32, err);
      case BOOL: {
        const uint8_t vb = b ? 1U : 0U;
        return wt(7U) && w.write_val(vb, err);
      }
      case STR: return wt(8U) && w.write_gguf_str(s, err);
      case I32_ARR: {
        if (!wt(9U) || !wt(5U)) return false;
        const uint64_t cnt = i32_arr.size();
        if (!w.write_val(cnt, err)) return false;
        return cnt == 0 || w.write_bytes(i32_arr.data(), cnt * sizeof(int32_t), err);
      }
      case U64_ARR: {
        if (!wt(9U) || !wt(10U)) return false;
        const uint64_t cnt = u64_arr.size();
        if (!w.write_val(cnt, err)) return false;
        return cnt == 0 || w.write_bytes(u64_arr.data(), cnt * sizeof(uint64_t), err);
      }
      case I64_ARR: {
        if (!wt(9U) || !wt(11U)) return false;
        const uint64_t cnt = i64_arr.size();
        if (!w.write_val(cnt, err)) return false;
        return cnt == 0 || w.write_bytes(i64_arr.data(), cnt * sizeof(int64_t), err);
      }
      case F32_ARR: {
        if (!wt(9U) || !wt(6U)) return false;
        const uint64_t cnt = f32_arr.size();
        if (!w.write_val(cnt, err)) return false;
        return cnt == 0 || w.write_bytes(f32_arr.data(), cnt * sizeof(float), err);
      }
      case STR_ARR: {
        if (!wt(9U) || !wt(8U)) return false;
        const uint64_t cnt = str_arr.size();
        if (!w.write_val(cnt, err)) return false;
        for (const auto& str : str_arr) {
          if (!w.write_gguf_str(str, err)) return false;
        }
        return true;
      }
    }
    return false;
  }
};

struct SyntheticTensorBlob {
  std::string name;
  GgmlType type = GgmlType::F32;
  std::vector<uint64_t> dims;
  std::vector<uint8_t> raw;
  uint32_t shard_index = 0;
  uint64_t rel_offset = 0;
};

bool read_tensor_slice_from_pack(const DeepSeekTieredHostStore& store,
                                 const GgufPack& pack,
                                 const std::string& name,
                                 DeepSeekTensorSlice* out,
                                 std::string* err) {
  const GgufTensorInfo* info = nullptr;
  if (!require_tensor(pack, name, &info, err)) return false;
  out->name = name;
  out->ggml_type = info->type;
  out->dims.clear();
  for (uint64_t d : info->dims) out->dims.push_back(static_cast<int64_t>(d));
  out->raw_bytes.clear();
  if (pack.source_format == PackSourceFormat::Safetensors) {
    if (!store.read_tensor_raw(name, &out->raw_bytes, nullptr, err)) return false;
  } else {
    if (!read_gguf_tensor_slice_open_fd(pack, name, 0ULL, info->byte_size, &out->raw_bytes, err)) {
      return false;
    }
  }
  out->sha256 = sha256_bytes(out->raw_bytes.data(), out->raw_bytes.size());
  return true;
}

}  // namespace

bool build_deepseek_tier_placement_plan(const GgufPack& pack,
                                        const DeepSeekPlacementOptions& opts,
                                        bool require_verified_pack,
                                        DeepSeekTierPlacementPlan* out,
                                        std::string* err) {
  if (!out) return fail_msg(err, "build_deepseek_tier_placement_plan: null output");
  if (require_verified_pack && !pack.is_verified_for_reuse()) {
    return fail_msg(err, "DeepSeek GGUF pack is not cryptographically verified (fail-closed)");
  }
  std::string cfg_err;
  if (!pack.config.validate(&cfg_err)) {
    return fail_msg(err, "DeepSeek config invalid: " + cfg_err);
  }
  const auto& cfg = pack.config;
  if (pack.shards.empty()) return fail_msg(err, "DeepSeek GGUF pack has zero shards");

  DeepSeekTierPlacementPlan plan;
  plan.pack_id = !pack.shards[0].path.empty()
                     ? std::filesystem::path(pack.shards[0].path).parent_path().filename().string()
                     : "deepseek_v41";
  plan.weight_manifest_sha256 = pack.weight_manifest_sha256;
  plan.shard_set_sha256 = pack.shard_set_sha256;
  plan.options = opts;
  plan.vram_kv_workspace_bytes = opts.kv_workspace_reserve_bytes;

  // 1. Dense fixed backbone + embed/output.
  if (opts.keep_embeddings_in_vram) {
    if (!add_dense_tensor(pack, "token_embd.weight", -1, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
      return false;
    }
  }
  if (!add_dense_tensor(pack, "output_norm.weight", -1, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
      !add_dense_tensor(pack, "output.weight", -1, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
    return false;
  }

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const std::array<const char*, 21> common_dense = {
        "attn_norm.weight",      "attn_q_a.weight",     "attn_q_a_norm.weight", "attn_q_b.weight",
        "attn_kv.weight",        "attn_kv_a_norm.weight", "attn_sinks.weight",  "attn_output_a.weight",
        "attn_output_b.weight",  "hc_attn_fn.weight",   "hc_attn_base.weight",  "hc_attn_scale.weight",
        "hc_ffn_fn.weight",      "hc_ffn_base.weight",  "hc_ffn_scale.weight",  "ffn_norm.weight",
        "ffn_gate_inp.weight",   "exp_probs_b.bias",    "ffn_gate_shexp.weight","ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
    };
    for (const char* suf : common_dense) {
      if (!add_dense_tensor(pack, blk_name(l, suf), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
        return false;
      }
    }
    if (cfg.is_kv_source_layer(l)) {
      if (!add_dense_tensor(pack, blk_name(l, "attn_compressor_norm.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
          !add_dense_tensor(pack, blk_name(l, "attn_compressor_kv.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
          !add_dense_tensor(pack, blk_name(l, "indexer.k_norm.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
          !add_dense_tensor(pack, blk_name(l, "indexer.attn_k.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
        return false;
      }
      const int32_t ratio = (static_cast<size_t>(l) < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 1;
      if (ratio > 1) {
        if (!add_dense_tensor(pack, blk_name(l, "attn_compressor_gate.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
          return false;
        }
      }
    }
    if (cfg.is_index_source_layer(l)) {
      if (!add_dense_tensor(pack, blk_name(l, "indexer.attn_q_b.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
          !add_dense_tensor(pack, blk_name(l, "indexer.proj.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
        return false;
      }
    }
    if (cfg.is_engram_layer(l)) {
      if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) {
        if (!add_dense_tensor(pack, blk_name(l, "engram_wkv.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
            !add_dense_tensor(pack, blk_name(l, "engram_q.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
            !add_dense_tensor(pack, blk_name(l, "engram_k.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
          return false;
        }
      } else {
        if (!add_dense_tensor(pack, blk_name(l, "engram_kv.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err) ||
            !add_dense_tensor(pack, blk_name(l, "engram_gate.weight"), l, &plan.summary_entries, &plan.vram_dense_bytes, err)) {
          return false;
        }
      }
    }

    // Routed experts for layer l.
    const GgufTensorInfo* g_exps = nullptr;
    const GgufTensorInfo* u_exps = nullptr;
    const GgufTensorInfo* d_exps = nullptr;
    if (!require_tensor(pack, blk_name(l, "ffn_gate_exps.weight"), &g_exps, err) ||
        !require_tensor(pack, blk_name(l, "ffn_up_exps.weight"), &u_exps, err) ||
        !require_tensor(pack, blk_name(l, "ffn_down_exps.weight"), &d_exps, err)) {
      return false;
    }

    DeepSeekLayerExpertLayout lay;
    lay.layer_idx = l;
    lay.n_experts = cfg.n_routed_experts;
    lay.in_features = cfg.hidden_size;
    lay.moe_inter = cfg.moe_intermediate_size;
    lay.gate_type = g_exps->type;
    lay.up_type = u_exps->type;
    lay.down_type = d_exps->type;
    if (!compute_expert_slice_bytes(*g_exps, cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts, &lay.gate_bytes, err) ||
        !compute_expert_slice_bytes(*u_exps, cfg.hidden_size, cfg.moe_intermediate_size, cfg.n_routed_experts, &lay.up_bytes, err) ||
        !compute_expert_slice_bytes(*d_exps, cfg.moe_intermediate_size, cfg.hidden_size, cfg.n_routed_experts, &lay.down_bytes, err)) {
      return false;
    }
    lay.gate_off = 0ULL;
    lay.up_off = align_up_u64(lay.gate_bytes, 256ULL);
    lay.down_off = align_up_u64(lay.up_off + lay.up_bytes, 256ULL);
    lay.slot_bytes = align_up_u64(lay.down_off + lay.down_bytes, 256ULL);
    plan.vram_lru_slot_bytes = std::max(plan.vram_lru_slot_bytes, lay.slot_bytes);
    plan.total_expert_triples += static_cast<uint64_t>(cfg.n_routed_experts);
    plan.layer_experts.push_back(lay);
  }

  // 2. Optional overflow static VRAM layer pinning + dynamic VRAM LRU slab capacity for routed experts.
  const uint64_t fixed_vram = plan.vram_dense_bytes + plan.vram_kv_workspace_bytes;
  if (fixed_vram >= opts.vram_budget_bytes || plan.vram_lru_slot_bytes == 0) {
    plan.feasible = false;
    plan.feasibility_reason =
        "VRAM budget exhausted by fixed dense backbone + KV workspace (" +
        std::to_string(fixed_vram) + " >= " + std::to_string(opts.vram_budget_bytes) + ")";
    *out = std::move(plan);
    return true;
  }
  uint64_t lru_budget = opts.vram_budget_bytes - fixed_vram;
  const uint64_t min_needed = std::max<uint64_t>(opts.min_lru_slots, static_cast<uint64_t>(cfg.num_experts_per_tok));
  if (min_needed > std::numeric_limits<uint64_t>::max() / plan.vram_lru_slot_bytes ||
      lru_budget / plan.vram_lru_slot_bytes < min_needed) {
    plan.feasible = false;
    plan.feasibility_reason =
        "Insufficient VRAM headroom for min_lru_slots (" + std::to_string(lru_budget / plan.vram_lru_slot_bytes) +
        " < " + std::to_string(min_needed) + ")";
    *out = std::move(plan);
    return true;
  }
  const uint64_t min_lru_bytes = min_needed * plan.vram_lru_slot_bytes;

  if (opts.pin_overflow_layers_in_vram) {
    uint64_t total_routed_bytes = 0;
    for (const auto& lay : plan.layer_experts) {
      total_routed_bytes += lay.slot_bytes * static_cast<uint64_t>(lay.n_experts);
    }
    uint64_t remaining_unpinned = total_routed_bytes;
    for (auto& lay : plan.layer_experts) {
      if (remaining_unpinned <= opts.host_ram_budget_bytes) break;
      const uint64_t layer_packed_bytes = lay.slot_bytes * static_cast<uint64_t>(lay.n_experts);
      if (plan.vram_static_routed_bytes + layer_packed_bytes + min_lru_bytes > lru_budget) break;
      lay.placed_in_vram_static = true;
      lay.vram_static_base_offset = plan.vram_static_routed_bytes;
      plan.vram_static_routed_bytes += layer_packed_bytes;
      plan.vram_static_expert_triples += static_cast<uint64_t>(lay.n_experts);
      remaining_unpinned -= layer_packed_bytes;
    }
  }

  const uint64_t remaining_lru_budget = lru_budget - plan.vram_static_routed_bytes;
  const uint64_t max_slots_fit = remaining_lru_budget / plan.vram_lru_slot_bytes;
  if (max_slots_fit < min_needed) {
    plan.feasible = false;
    plan.feasibility_reason =
        "Insufficient VRAM headroom for min_lru_slots (" + std::to_string(max_slots_fit) +
        " < " + std::to_string(min_needed) + ")";
    *out = std::move(plan);
    return true;
  }
  const uint64_t dynamic_triples = plan.total_expert_triples - plan.vram_static_expert_triples;
  plan.vram_lru_num_slots = std::min<uint64_t>(dynamic_triples, max_slots_fit);
  plan.vram_lru_total_bytes = plan.vram_lru_num_slots * plan.vram_lru_slot_bytes;
  plan.vram_total_planned_bytes = fixed_vram + plan.vram_static_routed_bytes + plan.vram_lru_total_bytes;

  // 3. Tier 1 Host RAM vs Tier 2 NVMe fallback for cold routed experts.
  for (auto& lay : plan.layer_experts) {
    if (lay.placed_in_vram_static) {
      lay.placed_in_host_ram = false;
      lay.host_region_base_offset = 0ULL;
      continue;
    }
    const uint64_t layer_packed_bytes = lay.slot_bytes * static_cast<uint64_t>(lay.n_experts);
    if (plan.host_routed_bytes + layer_packed_bytes <= opts.host_ram_budget_bytes) {
      lay.placed_in_host_ram = true;
      lay.host_region_base_offset = plan.host_routed_bytes;
      plan.host_routed_bytes += layer_packed_bytes;
      plan.host_expert_triples += static_cast<uint64_t>(lay.n_experts);
    } else {
      lay.placed_in_host_ram = false;
      lay.host_region_base_offset = 0ULL;
      plan.nvme_routed_bytes += layer_packed_bytes;
      plan.nvme_expert_triples += static_cast<uint64_t>(lay.n_experts);
    }
  }
  if (plan.nvme_routed_bytes > 0 && !opts.allow_routed_nvme_mmap) {
    plan.feasible = false;
    plan.feasibility_reason =
        "Routed experts exceed host_ram_budget_bytes and allow_routed_nvme_mmap=false";
    *out = std::move(plan);
    return true;
  }

  // 4. Tier 2 NVMe mmap for Engram PLE tables.
  if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) {
    for (int32_t l : cfg.engram_layer_ids) {
      const GgufTensorInfo* te = nullptr;
      if (!require_tensor(pack, blk_name(l, "engram_embd.weight"), &te, err)) return false;
      plan.nvme_engram_bytes += te->byte_size;
      plan.summary_entries.push_back(DeepSeekTensorPlacementEntry{te->name, DeepSeekTierRole::NvmeMmapEngram, te->byte_size, l});
    }
  } else {
    const GgufTensorInfo* ple = nullptr;
    if (!require_tensor(pack, "per_layer_token_embd.weight", &ple, err)) return false;
    plan.nvme_engram_bytes += ple->byte_size;
    plan.summary_entries.push_back(DeepSeekTensorPlacementEntry{ple->name, DeepSeekTierRole::NvmeMmapEngram, ple->byte_size, -1});
  }
  if (plan.nvme_engram_bytes > 0 && !opts.allow_engram_nvme_mmap) {
    plan.feasible = false;
    plan.feasibility_reason = "Engram tables require allow_engram_nvme_mmap=true";
    *out = std::move(plan);
    return true;
  }

  plan.feasible = true;
  plan.feasibility_reason = "ok";
  *out = std::move(plan);
  return true;
}

struct DeepSeekTieredHostStore::EngramRuntimeState {
  static constexpr std::size_t kCacheWays = 4u;

  std::size_t cache_sets = 0;
  std::size_t cache_slots = 0;
  std::uint64_t cache_alloc_bytes = 0;
  int row_dim = 0;
  std::uint64_t total_rows = 0;
  std::uint64_t total_mmap_bytes = 0;

  mutable std::mutex cache_mu;
  mutable std::vector<std::uint64_t> cache_tags;
  mutable std::vector<std::uint8_t> cache_rr;
  mutable std::vector<float> cache_data;

  mutable std::mutex overlay_mu;
  std::shared_ptr<const ingine::core::PlovlSnapshot> overlay;

  mutable std::atomic<std::uint64_t> lookups{0};
  mutable std::atomic<std::uint64_t> overlay_hits{0};
  mutable std::atomic<std::uint64_t> cache_hits{0};
  mutable std::atomic<std::uint64_t> cache_misses{0};
  mutable std::atomic<std::uint64_t> cache_evictions{0};
  mutable std::atomic<std::uint64_t> lookup_ns_total{0};

  void ensure_cache_allocated_locked() const {
    if (!cache_tags.empty() || cache_slots == 0 || row_dim <= 0) return;
    cache_tags.assign(cache_slots, ~0ULL);
    cache_rr.assign(cache_sets, 0u);
    cache_data.assign(cache_slots * static_cast<std::size_t>(row_dim), 0.0f);
  }
};

DeepSeekTieredHostStore::DeepSeekTieredHostStore() = default;

DeepSeekTieredHostStore::~DeepSeekTieredHostStore() { close(); }

DeepSeekTieredHostStore::DeepSeekTieredHostStore(DeepSeekTieredHostStore&& other) noexcept
    : initialized_(other.initialized_),
      pack_(std::move(other.pack_)),
      plan_(std::move(other.plan_)),
      shard_fds_(std::move(other.shard_fds_)),
      engram_mmaps_(std::move(other.engram_mmaps_)),
      page_size_bytes_(other.page_size_bytes_),
      engram_rss_upper_bound_bytes_(other.engram_rss_upper_bound_bytes_.exchange(0ULL, std::memory_order_relaxed)),
      engram_smaps_scan_count_(other.engram_smaps_scan_count_.exchange(0ULL, std::memory_order_relaxed)),
      engram_rt_(std::move(other.engram_rt_)) {
  other.initialized_ = false;
  other.shard_fds_.clear();
  other.engram_mmaps_.clear();
}

DeepSeekTieredHostStore& DeepSeekTieredHostStore::operator=(DeepSeekTieredHostStore&& other) noexcept {
  if (this != &other) {
    close();
    initialized_ = other.initialized_;
    pack_ = std::move(other.pack_);
    plan_ = std::move(other.plan_);
    shard_fds_ = std::move(other.shard_fds_);
    engram_mmaps_ = std::move(other.engram_mmaps_);
    page_size_bytes_ = other.page_size_bytes_;
    engram_rss_upper_bound_bytes_.store(other.engram_rss_upper_bound_bytes_.exchange(0ULL, std::memory_order_relaxed),
                                        std::memory_order_relaxed);
    engram_smaps_scan_count_.store(other.engram_smaps_scan_count_.exchange(0ULL, std::memory_order_relaxed),
                                   std::memory_order_relaxed);
    engram_rt_ = std::move(other.engram_rt_);
    other.initialized_ = false;
    other.shard_fds_.clear();
    other.engram_mmaps_.clear();
  }
  return *this;
}

void DeepSeekTieredHostStore::close() noexcept {
  engram_rt_.reset();
  for (auto& e : engram_mmaps_) {
    if (e.map_addr && e.map_addr != MAP_FAILED && e.map_len > 0) {
      ::munmap(e.map_addr, e.map_len);
    }
    if (e.scale_map_addr && e.scale_map_addr != MAP_FAILED && e.scale_map_len > 0) {
      ::munmap(e.scale_map_addr, e.scale_map_len);
    }
  }
  engram_mmaps_.clear();
  for (int fd : shard_fds_) {
    if (fd >= 0) ::close(fd);
  }
  shard_fds_.clear();
  engram_rss_upper_bound_bytes_.store(0ULL, std::memory_order_relaxed);
  engram_smaps_scan_count_.store(0ULL, std::memory_order_relaxed);
  initialized_ = false;
}

bool DeepSeekTieredHostStore::init(const GgufPack& pack,
                                   const DeepSeekPlacementOptions& opts,
                                   bool require_verified_pack,
                                   std::string* err) {
  close();
  if (!build_deepseek_tier_placement_plan(pack, opts, require_verified_pack, &plan_, err)) {
    return false;
  }
  if (!plan_.feasible) {
    return fail_msg(err, "DeepSeekTieredHostStore placement infeasible: " + plan_.feasibility_reason);
  }
  pack_ = pack;

  shard_fds_.assign(pack_.shards.size(), -1);
  for (size_t i = 0; i < pack_.shards.size(); ++i) {
    const int fd = ::open(pack_.shards[i].path.c_str(), O_RDONLY);
    if (fd < 0) {
      close();
      return fail_msg(err, "Cannot open shard: " + pack_.shards[i].path);
    }
    shard_fds_[i] = fd;
  }

  const long pg_sz_long = ::sysconf(_SC_PAGESIZE);
  const uint64_t pg_sz = (pg_sz_long > 0) ? static_cast<uint64_t>(pg_sz_long) : 4096ULL;
  page_size_bytes_ = pg_sz;

  auto map_engram_tensor = [&](int32_t slot_index, const GgufTensorInfo& t) -> bool {
    if (t.dims.size() != 2 || t.shard_index >= shard_fds_.size()) {
      return fail_msg(err, "Invalid Engram tensor shape or shard index: " + t.name);
    }
    bool ok = false;
    const uint64_t rb = compute_tensor_bytes(t.type, {t.dims[0]}, &ok);
    if (!ok || rb == 0 || rb * t.dims[1] != t.byte_size) {
      return fail_msg(err, "Invalid Engram tensor row size: " + t.name);
    }
    const uint64_t disk_bytes =
        (t.hf_encoding != HfTensorEncoding::RawNative && t.hf_raw_bytes > 0) ? t.hf_raw_bytes : t.byte_size;
    const uint64_t aligned_off = (t.file_data_offset / pg_sz) * pg_sz;
    const size_t head_delta = static_cast<size_t>(t.file_data_offset - aligned_off);
    const size_t map_len = static_cast<size_t>(head_delta + disk_bytes);
    void* addr = ::mmap(nullptr, map_len, PROT_READ, MAP_SHARED, shard_fds_[t.shard_index], static_cast<off_t>(aligned_off));
    if (addr == MAP_FAILED) {
      return fail_msg(err, "mmap failed on Engram tensor " + t.name + ": " + std::strerror(errno));
    }
    if (opts.advise_engram_random) {
      (void)::posix_madvise(addr, map_len, POSIX_MADV_RANDOM);
    }
    EngramMappedSlice sl;
    sl.slot_index = slot_index;
    sl.shard_index = t.shard_index;
    sl.map_addr = addr;
    sl.map_len = map_len;
    sl.tensor_offset_in_map = head_delta;
    sl.tensor_bytes = t.byte_size;
    sl.row_bytes = rb;
    sl.hf_raw_row_bytes = disk_bytes / t.dims[1];
    sl.num_rows = static_cast<int64_t>(t.dims[1]);
    sl.row_dim = static_cast<int64_t>(t.dims[0]);
    sl.file_data_offset = t.file_data_offset;
    sl.ggml_type = t.type;
    sl.hf_encoding = t.hf_encoding;

    if (t.hf_encoding == HfTensorEncoding::HfFp8Row32 || t.hf_encoding == HfTensorEncoding::HfMxfp4) {
      const uint64_t expected_raw_rb =
          (t.hf_encoding == HfTensorEncoding::HfFp8Row32) ? t.dims[0] : (t.dims[0] / 2ULL);
      const uint64_t expected_sc_rb = t.dims[0] / 32ULL;
      if ((t.dims[0] % 32ULL) != 0 || t.dims[1] == 0 || sl.hf_raw_row_bytes != expected_raw_rb ||
          t.scale_shard_index >= shard_fds_.size() || t.scale_byte_size != t.dims[1] * expected_sc_rb) {
        ::munmap(addr, map_len);
        return fail_msg(err, "Invalid HF Engram raw or scale byte_size for " + t.name);
      }
      const uint64_t s_aligned = (t.scale_file_offset / pg_sz) * pg_sz;
      const size_t s_delta = static_cast<size_t>(t.scale_file_offset - s_aligned);
      const size_t s_len = static_cast<size_t>(s_delta + t.scale_byte_size);
      void* s_addr = ::mmap(nullptr, s_len, PROT_READ, MAP_SHARED,
                            shard_fds_[t.scale_shard_index], static_cast<off_t>(s_aligned));
      if (s_addr == MAP_FAILED) {
        ::munmap(addr, map_len);
        return fail_msg(err, "mmap failed on HF Engram scale tensor " + t.name + ": " + std::strerror(errno));
      }
      if (opts.advise_engram_random) {
        (void)::posix_madvise(s_addr, s_len, POSIX_MADV_RANDOM);
      }
      sl.scale_shard_index = t.scale_shard_index;
      sl.scale_map_addr = s_addr;
      sl.scale_map_len = s_len;
      sl.scale_offset_in_map = s_delta;
      sl.scale_file_offset = t.scale_file_offset;
      sl.scale_row_bytes = t.scale_byte_size / t.dims[1];
    }
    engram_mmaps_.push_back(sl);
    return true;
  };

  if (pack_.config.schema_kind == GgufSchemaKind::SchemaA_Engram) {
    for (size_t s = 0; s < pack_.config.engram_layer_ids.size(); ++s) {
      const GgufTensorInfo* t = pack_.find_tensor(blk_name(pack_.config.engram_layer_ids[s], "engram_embd.weight"));
      if (!t || !map_engram_tensor(static_cast<int32_t>(s), *t)) {
        close();
        return false;
      }
    }
  } else {
    const GgufTensorInfo* t = pack_.find_tensor("per_layer_token_embd.weight");
    if (!t || !map_engram_tensor(-1, *t)) {
      close();
      return false;
    }
  }

  auto rt = std::make_unique<EngramRuntimeState>();
  uint64_t flat_cursor = 0ULL;
  uint64_t mmap_bytes_total = 0ULL;
  int head_dim = 0;
  for (auto& sl : engram_mmaps_) {
    if (sl.row_dim <= 0 || sl.num_rows <= 0) {
      close();
      return fail_msg(err, "DeepSeekTieredHostStore: invalid Engram slice dimensions");
    }
    if (head_dim == 0) {
      head_dim = static_cast<int>(sl.row_dim);
    } else if (head_dim != static_cast<int>(sl.row_dim)) {
      close();
      return fail_msg(err, "DeepSeekTieredHostStore: inconsistent Engram row_dim across slots");
    }
    sl.flat_row_base = flat_cursor;
    flat_cursor += static_cast<uint64_t>(sl.num_rows);
    mmap_bytes_total += sl.tensor_bytes;
    if (sl.scale_map_addr != nullptr) {
      mmap_bytes_total += static_cast<uint64_t>(sl.num_rows) * sl.scale_row_bytes;
    }
  }
  rt->row_dim = head_dim;
  rt->total_rows = flat_cursor;
  rt->total_mmap_bytes = mmap_bytes_total;
  if (head_dim > 0 && flat_cursor > 0) {
    const auto geom = ingine::core::plovl_compute_cache_geometry(head_dim, opts.engram_cache_bytes, flat_cursor);
    rt->cache_sets = geom.num_sets;
    rt->cache_slots = geom.num_slots;
    rt->cache_alloc_bytes = geom.alloc_bytes;
  }
  engram_rt_ = std::move(rt);

  initialized_ = true;
  return true;
}

bool DeepSeekTieredHostStore::pread_exact(uint32_t shard_index,
                                          uint64_t file_offset,
                                          uint64_t bytes,
                                          void* dst,
                                          std::string* err) const {
  if (!initialized_ || shard_index >= shard_fds_.size()) {
    return fail_msg(err, "DeepSeekTieredHostStore: uninitialized or bad shard_index");
  }
  return pread_fd_exact(shard_fds_[shard_index], file_offset, bytes, dst, err);
}

bool DeepSeekTieredHostStore::read_tensor_raw(const std::string& tensor_name,
                                              std::vector<uint8_t>* out_bytes,
                                              GgufTensorInfo* out_info,
                                              std::string* err) const {
  if (!initialized_) return fail_msg(err, "DeepSeekTieredHostStore not initialized");
  const GgufTensorInfo* t = pack_.find_tensor(tensor_name);
  if (!t) return fail_msg(err, "Missing tensor in pack: " + tensor_name);
  if (out_info) *out_info = *t;

  if (t->hf_virtual_routed_stack) {
    if (t->dims.size() != 3) {
      return fail_msg(err, "Virtual HF routed stack expected 3D dims: " + tensor_name);
    }
    bool ok = false;
    const uint64_t per_exp = compute_tensor_bytes(t->type, {t->dims[0], t->dims[1]}, &ok);
    if (!ok || per_exp * t->dims[2] != t->byte_size) {
      return fail_msg(err, "Invalid virtual HF routed stack size: " + tensor_name);
    }
    out_bytes->resize(static_cast<size_t>(t->byte_size));
    for (uint64_t e = 0; e < t->dims[2]; ++e) {
      if (!pread_routed_expert_matrix(tensor_name, static_cast<int32_t>(e), per_exp,
                                      out_bytes->data() + e * per_exp, err)) {
        return false;
      }
    }
    return true;
  }

  if (t->hf_encoding == HfTensorEncoding::RawNative) {
    out_bytes->resize(static_cast<size_t>(t->byte_size));
    return pread_exact(t->shard_index, t->file_data_offset, t->byte_size, out_bytes->data(), err);
  }

  if (t->dims.size() != 2) {
    return fail_msg(err, "Encoded HF tensor expected 2D dims: " + tensor_name);
  }
  const uint64_t in_f = t->dims[0];
  const uint64_t out_f = t->dims[1];
  const uint64_t dst_rb = compute_tensor_bytes(t->type, {in_f});
  if (dst_rb == 0 || dst_rb * out_f != t->byte_size) {
    return fail_msg(err, "Packed byte_size mismatch on HF tensor: " + tensor_name);
  }

  std::vector<uint8_t> w_raw(static_cast<size_t>(t->hf_raw_bytes));
  if (!pread_exact(t->shard_index, t->file_data_offset, t->hf_raw_bytes, w_raw.data(), err)) return false;
  std::vector<uint8_t> s_raw(static_cast<size_t>(t->scale_byte_size));
  if (t->scale_byte_size > 0) {
    if (!pread_exact(t->scale_shard_index, t->scale_file_offset, t->scale_byte_size, s_raw.data(), err)) return false;
  }

  out_bytes->resize(static_cast<size_t>(t->byte_size));
  if (t->hf_encoding == HfTensorEncoding::HfFp8Block32x32 || t->hf_encoding == HfTensorEncoding::HfFp8Row32) {
    const uint64_t col_blocks = in_f / 32ULL;
    const bool block2d = (t->hf_encoding == HfTensorEncoding::HfFp8Block32x32);
    const uint64_t sc_rows = block2d ? ((out_f + 31ULL) / 32ULL) : out_f;
    if ((in_f % 32ULL) != 0 || w_raw.size() < out_f * in_f || s_raw.size() < sc_rows * col_blocks) {
      return fail_msg(err, "HF FP8 raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      const uint64_t sr = block2d ? (r / 32ULL) : r;
      if (!pack_hf_fp8_row_to_ggml(w_raw.data() + r * in_f,
                                   s_raw.data() + sr * col_blocks,
                                   static_cast<int64_t>(in_f),
                                   out_bytes->data() + r * dst_rb)) {
        return fail_msg(err, "pack_hf_fp8_row_to_ggml failed on " + tensor_name);
      }
    }
    return true;
  }
  if (t->hf_encoding == HfTensorEncoding::HfMxfp4) {
    const uint64_t raw_rb = in_f / 2ULL;
    const uint64_t sc_rb = in_f / 32ULL;
    if ((in_f % 32ULL) != 0 || w_raw.size() < out_f * raw_rb || s_raw.size() < out_f * sc_rb) {
      return fail_msg(err, "HF MXFP4 raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      if (!pack_hf_mxfp4_row_to_ggml(w_raw.data() + r * raw_rb,
                                     s_raw.data() + r * sc_rb,
                                     static_cast<int64_t>(in_f),
                                     out_bytes->data() + r * dst_rb)) {
        return fail_msg(err, "pack_hf_mxfp4_row_to_ggml failed on " + tensor_name);
      }
    }
    return true;
  }
  if (t->hf_encoding == HfTensorEncoding::HfNvfp4G16) {
    float s2 = 1.0f;
    if (t->has_scale2) {
      if (!pread_exact(t->scale2_shard_index, t->scale2_file_offset, 4ULL, &s2, err)) return false;
    }
    const uint64_t raw_rb = in_f / 2ULL;
    const uint64_t sc_rb = in_f / 16ULL;
    if ((in_f % 16ULL) != 0 || w_raw.size() < out_f * raw_rb || s_raw.size() < out_f * sc_rb) {
      return fail_msg(err, "HF NVFP4 raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      if (!pack_hf_nvfp4_g16_row_to_ggml(w_raw.data() + r * raw_rb,
                                         s_raw.data() + r * sc_rb,
                                         s2,
                                         static_cast<int64_t>(in_f),
                                         out_bytes->data() + r * dst_rb)) {
        return fail_msg(err, "pack_hf_nvfp4_g16_row_to_ggml failed on " + tensor_name);
      }
    }
    return true;
  }
  return fail_msg(err, "Unsupported HF tensor encoding on " + tensor_name);
}

bool DeepSeekTieredHostStore::pread_routed_expert_matrix(const std::string& tensor_name,
                                                         int32_t expert_id,
                                                         uint64_t expected_expert_bytes,
                                                         void* dst,
                                                         std::string* err) const {
  const GgufTensorInfo* t = pack_.find_tensor(tensor_name);
  if (!t) return fail_msg(err, "Missing routed expert tensor: " + tensor_name);
  if (expert_id < 0 || t->dims.size() != 3 || static_cast<uint64_t>(expert_id) >= t->dims[2]) {
    return fail_msg(err, "Routed expert_id out of bounds on " + tensor_name);
  }
  if (!t->hf_virtual_routed_stack) {
    const uint64_t slice_off = t->file_data_offset + static_cast<uint64_t>(expert_id) * expected_expert_bytes;
    return pread_exact(t->shard_index, slice_off, expected_expert_bytes, dst, err);
  }

  auto it = pack_.hf_routed_experts.find(tensor_name);
  if (it == pack_.hf_routed_experts.end() || static_cast<size_t>(expert_id) >= it->second.size()) {
    return fail_msg(err, "Missing HF routed expert slice metadata for " + tensor_name);
  }
  const HfExpertSliceRef& ref = it->second[static_cast<size_t>(expert_id)];
  const uint64_t in_f = t->dims[0];
  const uint64_t out_f = t->dims[1];
  const uint64_t dst_rb = compute_tensor_bytes(t->type, {in_f});
  if (dst_rb == 0 || dst_rb * out_f != expected_expert_bytes) {
    return fail_msg(err, "HF routed expert packed byte count mismatch on " + tensor_name);
  }

  if (ref.encoding == HfTensorEncoding::RawNative) {
    if (ref.weight_byte_size != expected_expert_bytes) {
      return fail_msg(err, "HF native expert byte count mismatch on " + tensor_name);
    }
    return pread_exact(ref.weight_shard_index, ref.weight_file_offset, expected_expert_bytes, dst, err);
  }

  std::vector<uint8_t> w_raw(static_cast<size_t>(ref.weight_byte_size));
  if (!pread_exact(ref.weight_shard_index, ref.weight_file_offset, ref.weight_byte_size, w_raw.data(), err)) {
    return false;
  }
  std::vector<uint8_t> s_raw(static_cast<size_t>(ref.scale_byte_size));
  if (ref.scale_byte_size > 0) {
    if (!pread_exact(ref.scale_shard_index, ref.scale_file_offset, ref.scale_byte_size, s_raw.data(), err)) {
      return false;
    }
  }
  auto* dst_u8 = static_cast<uint8_t*>(dst);
  if (ref.encoding == HfTensorEncoding::HfMxfp4) {
    const uint64_t raw_rb = in_f / 2ULL;
    const uint64_t sc_rb = in_f / 32ULL;
    if ((in_f % 32ULL) != 0 || w_raw.size() < out_f * raw_rb || s_raw.size() < out_f * sc_rb) {
      return fail_msg(err, "HF MXFP4 routed expert raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      if (!pack_hf_mxfp4_row_to_ggml(w_raw.data() + r * raw_rb,
                                     s_raw.data() + r * sc_rb,
                                     static_cast<int64_t>(in_f),
                                     dst_u8 + r * dst_rb)) {
        return fail_msg(err, "pack_hf_mxfp4_row_to_ggml failed on routed expert " + tensor_name);
      }
    }
    return true;
  }
  if (ref.encoding == HfTensorEncoding::HfNvfp4G16) {
    float s2 = 1.0f;
    if (ref.has_scale2) {
      if (!pread_exact(ref.scale2_shard_index, ref.scale2_file_offset, 4ULL, &s2, err)) return false;
    }
    const uint64_t raw_rb = in_f / 2ULL;
    const uint64_t sc_rb = in_f / 16ULL;
    if ((in_f % 16ULL) != 0 || w_raw.size() < out_f * raw_rb || s_raw.size() < out_f * sc_rb) {
      return fail_msg(err, "HF NVFP4 routed expert raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      if (!pack_hf_nvfp4_g16_row_to_ggml(w_raw.data() + r * raw_rb,
                                         s_raw.data() + r * sc_rb,
                                         s2,
                                         static_cast<int64_t>(in_f),
                                         dst_u8 + r * dst_rb)) {
        return fail_msg(err, "pack_hf_nvfp4_g16_row_to_ggml failed on routed expert " + tensor_name);
      }
    }
    return true;
  }
  if (ref.encoding == HfTensorEncoding::HfFp8Block32x32 || ref.encoding == HfTensorEncoding::HfFp8Row32) {
    const uint64_t col_blocks = in_f / 32ULL;
    const bool block2d = (ref.encoding == HfTensorEncoding::HfFp8Block32x32);
    const uint64_t sc_rows = block2d ? ((out_f + 31ULL) / 32ULL) : out_f;
    if ((in_f % 32ULL) != 0 || w_raw.size() < out_f * in_f || s_raw.size() < sc_rows * col_blocks) {
      return fail_msg(err, "HF FP8 routed expert raw/scale buffer too small on " + tensor_name);
    }
    for (uint64_t r = 0; r < out_f; ++r) {
      const uint64_t sr = block2d ? (r / 32ULL) : r;
      if (!pack_hf_fp8_row_to_ggml(w_raw.data() + r * in_f,
                                   s_raw.data() + sr * col_blocks,
                                   static_cast<int64_t>(in_f),
                                   dst_u8 + r * dst_rb)) {
        return fail_msg(err, "pack_hf_fp8_row_to_ggml failed on routed expert " + tensor_name);
      }
    }
    return true;
  }
  return fail_msg(err, "Unsupported HF routed expert encoding on " + tensor_name);
}

bool DeepSeekTieredHostStore::populate_routed_host_buffer(void* dst_host_buf,
                                                          size_t dst_bytes,
                                                          std::string* err) {
  if (!initialized_) return fail_msg(err, "populate_routed_host_buffer: store not initialized");
  if (plan_.host_routed_bytes == 0) return true;
  if (!dst_host_buf || dst_bytes < plan_.host_routed_bytes) {
    return fail_msg(err, "populate_routed_host_buffer: destination buffer too small");
  }
  auto* base = static_cast<uint8_t*>(dst_host_buf);

  std::vector<const DeepSeekLayerExpertLayout*> host_layers;
  host_layers.reserve(plan_.layer_experts.size());
  for (const auto& lay : plan_.layer_experts) {
    if (lay.placed_in_host_ram) host_layers.push_back(&lay);
  }
  if (host_layers.empty()) return true;

  const size_t n_tasks = host_layers.size();
  std::vector<std::string> task_errs(n_tasks);
  std::vector<uint8_t> task_ok(n_tasks, 1U);
  std::atomic<size_t> next_task{0};
  std::atomic<size_t> completed_layers{0};
  std::atomic<uint64_t> loaded_bytes{0};

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t n_workers = std::min<size_t>({n_tasks, size_t(8), static_cast<size_t>(hw)});
  const bool log_host_progress = (plan_.host_routed_bytes >= (64ULL << 20));
  const auto t_host0 = std::chrono::steady_clock::now();
  std::mutex log_mu;
  auto t_host_last = t_host0;
  if (log_host_progress) {
    ingine::engine::server_log().info(
        "deepseek-v41-cuda: loading routed experts into host RAM ({} layer(s), {:.2f} GiB across {} thread(s))...",
        n_tasks, double(plan_.host_routed_bytes) / double(1ULL << 30), n_workers);
  }

  auto worker = [&]() {
    while (true) {
      const size_t idx = next_task.fetch_add(1, std::memory_order_relaxed);
      if (idx >= n_tasks) break;
      const DeepSeekLayerExpertLayout& lay = *host_layers[idx];
      const std::string gate_name = blk_name(lay.layer_idx, "ffn_gate_exps.weight");
      const std::string up_name = blk_name(lay.layer_idx, "ffn_up_exps.weight");
      const std::string down_name = blk_name(lay.layer_idx, "ffn_down_exps.weight");
      const GgufTensorInfo* tg = pack_.find_tensor(gate_name);
      const GgufTensorInfo* tu = pack_.find_tensor(up_name);
      const GgufTensorInfo* td = pack_.find_tensor(down_name);
      if (!tg || !tu || !td) {
        task_errs[idx] = "Missing routed expert tensors in populate";
        task_ok[idx] = 0U;
        continue;
      }

      std::string local_err;
      for (int32_t e = 0; e < lay.n_experts; ++e) {
        uint8_t* slot_ptr =
            base + lay.host_region_base_offset + static_cast<uint64_t>(e) * lay.slot_bytes;
        zero_expert_slot_padding(lay, slot_ptr);
        if (!pread_routed_expert_matrix(gate_name, e, lay.gate_bytes, slot_ptr + lay.gate_off, &local_err) ||
            !pread_routed_expert_matrix(up_name, e, lay.up_bytes, slot_ptr + lay.up_off, &local_err) ||
            !pread_routed_expert_matrix(down_name, e, lay.down_bytes, slot_ptr + lay.down_off, &local_err)) {
          task_errs[idx] = std::move(local_err);
          task_ok[idx] = 0U;
          break;
        }
      }
      // Release clean kernel page cache from the multi-hundred-GB shard read so HostRegion doesn't double RAM.
      auto advise_tensor = [&](const std::string& tname, const GgufTensorInfo* tinfo) {
        if (!tinfo->hf_virtual_routed_stack) {
          (void)::posix_fadvise(shard_fds_[tinfo->shard_index], static_cast<off_t>(tinfo->file_data_offset),
                                static_cast<off_t>(tinfo->byte_size), POSIX_FADV_DONTNEED);
          return;
        }
        auto it = pack_.hf_routed_experts.find(tname);
        if (it == pack_.hf_routed_experts.end()) return;
        for (const auto& ref : it->second) {
          if (ref.weight_shard_index < shard_fds_.size() && ref.weight_byte_size > 0) {
            (void)::posix_fadvise(shard_fds_[ref.weight_shard_index], static_cast<off_t>(ref.weight_file_offset),
                                  static_cast<off_t>(ref.weight_byte_size), POSIX_FADV_DONTNEED);
          }
          if (ref.scale_shard_index < shard_fds_.size() && ref.scale_byte_size > 0) {
            (void)::posix_fadvise(shard_fds_[ref.scale_shard_index], static_cast<off_t>(ref.scale_file_offset),
                                  static_cast<off_t>(ref.scale_byte_size), POSIX_FADV_DONTNEED);
          }
        }
      };
      advise_tensor(gate_name, tg);
      advise_tensor(up_name, tu);
      advise_tensor(down_name, td);
      if (task_ok[idx] != 0U) {
        const size_t done_l = completed_layers.fetch_add(1, std::memory_order_relaxed) + 1;
        const uint64_t layer_bytes = static_cast<uint64_t>(lay.n_experts) * lay.slot_bytes;
        const uint64_t done_b = loaded_bytes.fetch_add(layer_bytes, std::memory_order_relaxed) + layer_bytes;
        if (log_host_progress) {
          std::lock_guard<std::mutex> lk(log_mu);
          const auto now = std::chrono::steady_clock::now();
          if (done_l == n_tasks || std::chrono::duration<double>(now - t_host_last).count() >= 10.0) {
            t_host_last = now;
            const double elapsed_s = std::chrono::duration<double>(now - t_host0).count();
            const double pct =
                plan_.host_routed_bytes > 0 ? (100.0 * double(done_b) / double(plan_.host_routed_bytes)) : 100.0;
            ingine::engine::server_log().info(
                "deepseek-v41-cuda: loaded host routed experts {}/{} layers ({:.2f}/{:.2f} GiB, {:.0f}%, {:.1f}s)",
                done_l, n_tasks, double(done_b) / double(1ULL << 30),
                double(plan_.host_routed_bytes) / double(1ULL << 30), pct, elapsed_s);
          }
        }
      }
    }
  };

  if (n_workers <= 1) {
    worker();
  } else {
    std::vector<std::thread> threads;
    threads.reserve(n_workers);
    for (size_t w = 0; w < n_workers; ++w) threads.emplace_back(worker);
    for (auto& th : threads) th.join();
  }

  for (size_t i = 0; i < n_tasks; ++i) {
    if (task_ok[i] == 0U) return fail_msg(err, task_errs[i]);
  }
  return true;
}

bool DeepSeekTieredHostStore::read_routed_expert_packed_from_disk(int32_t layer_idx,
                                                                   int32_t expert_id,
                                                                   void* dst_buf,
                                                                   size_t dst_capacity,
                                                                   std::string* err) const {
  if (!initialized_) return fail_msg(err, "read_routed_expert_packed_from_disk: not initialized");
  if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= plan_.layer_experts.size()) {
    return fail_msg(err, "read_routed_expert_packed_from_disk: layer_idx out of range");
  }
  const auto& lay = plan_.layer_experts[static_cast<size_t>(layer_idx)];
  if (expert_id < 0 || expert_id >= lay.n_experts) {
    return fail_msg(err, "read_routed_expert_packed_from_disk: expert_id out of range");
  }
  if (!dst_buf || dst_capacity < lay.slot_bytes) {
    return fail_msg(err, "read_routed_expert_packed_from_disk: destination capacity too small");
  }

  auto* out = static_cast<uint8_t*>(dst_buf);
  zero_expert_slot_padding(lay, out);
  return pread_routed_expert_matrix(blk_name(layer_idx, "ffn_gate_exps.weight"), expert_id,
                                    lay.gate_bytes, out + lay.gate_off, err) &&
         pread_routed_expert_matrix(blk_name(layer_idx, "ffn_up_exps.weight"), expert_id,
                                    lay.up_bytes, out + lay.up_off, err) &&
         pread_routed_expert_matrix(blk_name(layer_idx, "ffn_down_exps.weight"), expert_id,
                                    lay.down_bytes, out + lay.down_off, err);
}

bool DeepSeekTieredHostStore::fetch_routed_expert_packed(int32_t layer_idx,
                                                         int32_t expert_id,
                                                         const void* opt_host_buf,
                                                         size_t opt_host_bytes,
                                                         void* dst_buf,
                                                         size_t dst_capacity,
                                                         bool* out_from_host_ram,
                                                         std::string* err) const {
  if (!initialized_) return fail_msg(err, "fetch_routed_expert_packed: not initialized");
  if (layer_idx < 0 || static_cast<size_t>(layer_idx) >= plan_.layer_experts.size()) {
    return fail_msg(err, "fetch_routed_expert_packed: layer_idx out of range");
  }
  const auto& lay = plan_.layer_experts[static_cast<size_t>(layer_idx)];
  if (expert_id < 0 || expert_id >= lay.n_experts) {
    return fail_msg(err, "fetch_routed_expert_packed: expert_id out of range");
  }
  if (!dst_buf || dst_capacity < lay.slot_bytes) {
    return fail_msg(err, "fetch_routed_expert_packed: destination capacity too small");
  }

  if (lay.placed_in_host_ram && opt_host_buf != nullptr &&
      opt_host_bytes >= lay.host_region_base_offset + static_cast<uint64_t>(lay.n_experts) * lay.slot_bytes) {
    const uint8_t* src = static_cast<const uint8_t*>(opt_host_buf) +
                         lay.host_region_base_offset + static_cast<uint64_t>(expert_id) * lay.slot_bytes;
    std::memcpy(dst_buf, src, static_cast<size_t>(lay.slot_bytes));
    if (out_from_host_ram) *out_from_host_ram = true;
    return true;
  }

  if (!read_routed_expert_packed_from_disk(layer_idx, expert_id, dst_buf, dst_capacity, err)) {
    return false;
  }
  if (out_from_host_ram) *out_from_host_ram = false;
  return true;
}

const DeepSeekTieredHostStore::EngramMappedSlice* DeepSeekTieredHostStore::find_engram_slice(
    int32_t engram_slot) const noexcept {
  for (const auto& s : engram_mmaps_) {
    if (s.slot_index == -1 || s.slot_index == engram_slot) {
      return &s;
    }
  }
  return nullptr;
}

bool DeepSeekTieredHostStore::read_engram_base_row_f32_readonly(const EngramMappedSlice& slice,
                                                                uint64_t local_row_idx,
                                                                float* out_f32,
                                                                std::string* err) const {
  if (!out_f32 || local_row_idx >= static_cast<uint64_t>(slice.num_rows)) {
    return fail_msg(err, "read_engram_base_row_f32_readonly: row index out of range");
  }
  const auto* base = static_cast<const uint8_t*>(slice.map_addr) + slice.tensor_offset_in_map;
  const auto* sbase = slice.scale_map_addr
                          ? (static_cast<const uint8_t*>(slice.scale_map_addr) + slice.scale_offset_in_map)
                          : nullptr;
  const uint64_t avail_w = (slice.map_len > slice.tensor_offset_in_map)
                               ? (slice.map_len - slice.tensor_offset_in_map)
                               : 0ULL;
  const uint64_t avail_s = (slice.scale_map_addr && slice.scale_map_len > slice.scale_offset_in_map)
                               ? (slice.scale_map_len - slice.scale_offset_in_map)
                               : 0ULL;
  if (slice.hf_encoding == HfTensorEncoding::RawNative) {
    if ((local_row_idx + 1ULL) * slice.row_bytes > avail_w) {
      return fail_msg(err, "read_engram_base_row_f32_readonly: Engram mmap row out of bounds");
    }
    const uint8_t* raw = base + local_row_idx * slice.row_bytes;
    if (!dequant_ggml_row(static_cast<uint32_t>(slice.ggml_type), raw, slice.row_dim, out_f32)) {
      return fail_msg(err, "read_engram_base_row_f32_readonly: dequant_ggml_row failed");
    }
    return true;
  }

  std::vector<uint8_t> packed(static_cast<size_t>(slice.row_bytes), 0U);
  if (slice.hf_encoding == HfTensorEncoding::HfFp8Row32) {
    if (!sbase || (local_row_idx + 1ULL) * slice.hf_raw_row_bytes > avail_w ||
        (local_row_idx + 1ULL) * slice.scale_row_bytes > avail_s ||
        !pack_hf_fp8_row_to_ggml(base + local_row_idx * slice.hf_raw_row_bytes,
                                 sbase + local_row_idx * slice.scale_row_bytes,
                                 slice.row_dim, packed.data())) {
      return fail_msg(err, "read_engram_base_row_f32_readonly: HF FP8 row pack failed");
    }
  } else if (slice.hf_encoding == HfTensorEncoding::HfMxfp4) {
    if (!sbase || (local_row_idx + 1ULL) * slice.hf_raw_row_bytes > avail_w ||
        (local_row_idx + 1ULL) * slice.scale_row_bytes > avail_s ||
        !pack_hf_mxfp4_row_to_ggml(base + local_row_idx * slice.hf_raw_row_bytes,
                                   sbase + local_row_idx * slice.scale_row_bytes,
                                   slice.row_dim, packed.data())) {
      return fail_msg(err, "read_engram_base_row_f32_readonly: HF MXFP4 row pack failed");
    }
  } else {
    return fail_msg(err, "read_engram_base_row_f32_readonly: unsupported HF Engram encoding");
  }
  if (!dequant_ggml_row(static_cast<uint32_t>(slice.ggml_type), packed.data(), slice.row_dim, out_f32)) {
    return fail_msg(err, "read_engram_base_row_f32_readonly: HF dequant_ggml_row failed");
  }
  return true;
}

void DeepSeekTieredHostStore::prefetch_engram_rows_disk(
    const EngramMappedSlice& slice,
    std::span<const uint64_t> sorted_local_rows) const noexcept {
#if defined(POSIX_FADV_WILLNEED)
  if (sorted_local_rows.empty() || slice.shard_index >= shard_fds_.size()) return;
  const int fd = shard_fds_[slice.shard_index];
  if (fd < 0) return;
  const uint64_t disk_rb =
      (slice.hf_encoding == HfTensorEncoding::RawNative) ? slice.row_bytes : slice.hf_raw_row_bytes;
  if (disk_rb == 0) return;
  const uint64_t pg = (page_size_bytes_ > 0) ? page_size_bytes_ : 4096ULL;

  auto issue_coalesced = [&](int target_fd, uint64_t base_off, uint64_t stride) {
    uint64_t range_begin = 0;
    uint64_t range_end = 0;
    bool have_range = false;
    for (uint64_t rid : sorted_local_rows) {
      const uint64_t b = ((base_off + rid * stride) / pg) * pg;
      const uint64_t e = align_up_u64(base_off + (rid + 1ULL) * stride, pg);
      if (!have_range) {
        range_begin = b;
        range_end = e;
        have_range = true;
      } else if (b <= range_end + pg) {
        if (e > range_end) range_end = e;
      } else {
        (void)::posix_fadvise(target_fd, static_cast<off_t>(range_begin),
                              static_cast<off_t>(range_end - range_begin), POSIX_FADV_WILLNEED);
        range_begin = b;
        range_end = e;
      }
    }
    if (have_range && range_end > range_begin) {
      (void)::posix_fadvise(target_fd, static_cast<off_t>(range_begin),
                            static_cast<off_t>(range_end - range_begin), POSIX_FADV_WILLNEED);
    }
  };

  issue_coalesced(fd, slice.file_data_offset, disk_rb);
  if (slice.scale_map_addr != nullptr && slice.scale_shard_index < shard_fds_.size() &&
      shard_fds_[slice.scale_shard_index] >= 0 && slice.scale_row_bytes > 0) {
    issue_coalesced(shard_fds_[slice.scale_shard_index], slice.scale_file_offset, slice.scale_row_bytes);
  }
#else
  (void)slice;
  (void)sorted_local_rows;
#endif
}

void DeepSeekTieredHostStore::maybe_trim_engram_rss_after_touch(uint64_t touched_rows,
                                                                uint64_t row_bytes,
                                                                uint64_t maj_d,
                                                                uint64_t min_d) const noexcept {
  // Reading /proc/self/smaps walks all process PTEs (O(total resident pages)), which stalls
  // decode when multi-hundred-GiB host weight regions are pinned. Bound RSS growth conservatively
  // and only scan /proc/self/smaps when the upper bound crosses engram_rss_soft_cap_bytes.
  if (plan_.options.engram_rss_soft_cap_bytes > 0 && touched_rows > 0) {
    const uint64_t pg = (page_size_bytes_ > 0) ? page_size_bytes_ : 4096ULL;
    const uint64_t pages_per_row = (row_bytes + pg - 1ULL) / pg + 1ULL;
    const uint64_t row_bound = touched_rows * pages_per_row * pg;
    const uint64_t fault_bound = (maj_d + min_d) * pg;
    const uint64_t delta = std::max(row_bound, fault_bound);
    const uint64_t approx_rss = engram_rss_upper_bound_bytes_.fetch_add(delta, std::memory_order_relaxed) + delta;
    if (approx_rss > plan_.options.engram_rss_soft_cap_bytes) {
      const uint64_t exact_rss = engram_mmap_rss_bytes();
      if (exact_rss > plan_.options.engram_rss_soft_cap_bytes) {
        advise_engram_dontneed();
      } else {
        engram_rss_upper_bound_bytes_.store(exact_rss, std::memory_order_relaxed);
      }
    }
  }
}

bool DeepSeekTieredHostStore::gather_engram_rows_raw(int32_t engram_slot,
                                                     std::span<const int64_t> global_row_ids,
                                                     std::vector<uint8_t>* out_raw,
                                                     uint64_t* out_row_bytes,
                                                     GgmlType* out_type,
                                                     uint64_t* out_major_faults_delta,
                                                     uint64_t* out_minor_faults_delta,
                                                     std::string* err) const {
  if (!initialized_) return fail_msg(err, "gather_engram_rows_raw: not initialized");
  if (!out_raw) return fail_msg(err, "gather_engram_rows_raw: null output");

  const EngramMappedSlice* slice = find_engram_slice(engram_slot);
  if (!slice) {
    return fail_msg(err, "gather_engram_rows_raw: no mapped slice for slot " + std::to_string(engram_slot));
  }

  struct rusage ru0 {}, ru1 {};
  (void)::getrusage(RUSAGE_SELF, &ru0);

  out_raw->assign(global_row_ids.size() * static_cast<size_t>(slice->row_bytes), 0U);
  const auto* base = static_cast<const uint8_t*>(slice->map_addr) + slice->tensor_offset_in_map;
  const auto* sbase = slice->scale_map_addr
                          ? (static_cast<const uint8_t*>(slice->scale_map_addr) + slice->scale_offset_in_map)
                          : nullptr;
  uint64_t touched_rows = 0ULL;
  for (size_t i = 0; i < global_row_ids.size(); ++i) {
    const int64_t rid = global_row_ids[i];
    if (rid < 0) continue;
    if (rid >= slice->num_rows) {
      return fail_msg(err, "gather_engram_rows_raw: row id " + std::to_string(rid) +
                               " >= num_rows " + std::to_string(slice->num_rows));
    }
    uint8_t* dst = out_raw->data() + i * static_cast<size_t>(slice->row_bytes);
    const uint64_t avail_w = (slice->map_len > slice->tensor_offset_in_map)
                                 ? (slice->map_len - slice->tensor_offset_in_map)
                                 : 0ULL;
    const uint64_t avail_s = (slice->scale_map_addr && slice->scale_map_len > slice->scale_offset_in_map)
                                 ? (slice->scale_map_len - slice->scale_offset_in_map)
                                 : 0ULL;
    if (slice->hf_encoding == HfTensorEncoding::RawNative) {
      if ((static_cast<uint64_t>(rid) + 1ULL) * slice->row_bytes > avail_w) {
        return fail_msg(err, "gather_engram_rows_raw: Engram mmap row out of bounds");
      }
      std::memcpy(dst, base + static_cast<uint64_t>(rid) * slice->row_bytes, static_cast<size_t>(slice->row_bytes));
    } else if (slice->hf_encoding == HfTensorEncoding::HfFp8Row32) {
      if (!sbase || (static_cast<uint64_t>(rid) + 1ULL) * slice->hf_raw_row_bytes > avail_w ||
          (static_cast<uint64_t>(rid) + 1ULL) * slice->scale_row_bytes > avail_s ||
          !pack_hf_fp8_row_to_ggml(base + static_cast<uint64_t>(rid) * slice->hf_raw_row_bytes,
                                   sbase + static_cast<uint64_t>(rid) * slice->scale_row_bytes,
                                   slice->row_dim, dst)) {
        return fail_msg(err, "gather_engram_rows_raw: HF FP8 Engram row pack failed");
      }
    } else if (slice->hf_encoding == HfTensorEncoding::HfMxfp4) {
      if (!sbase || (static_cast<uint64_t>(rid) + 1ULL) * slice->hf_raw_row_bytes > avail_w ||
          (static_cast<uint64_t>(rid) + 1ULL) * slice->scale_row_bytes > avail_s ||
          !pack_hf_mxfp4_row_to_ggml(base + static_cast<uint64_t>(rid) * slice->hf_raw_row_bytes,
                                     sbase + static_cast<uint64_t>(rid) * slice->scale_row_bytes,
                                     slice->row_dim, dst)) {
        return fail_msg(err, "gather_engram_rows_raw: HF MXFP4 Engram row pack failed");
      }
    } else {
      return fail_msg(err, "gather_engram_rows_raw: unsupported HF Engram encoding");
    }
    ++touched_rows;
  }

  (void)::getrusage(RUSAGE_SELF, &ru1);
  if (out_row_bytes) *out_row_bytes = slice->row_bytes;
  if (out_type) *out_type = slice->ggml_type;
  const uint64_t maj_d =
      (ru1.ru_majflt >= ru0.ru_majflt) ? static_cast<uint64_t>(ru1.ru_majflt - ru0.ru_majflt) : 0ULL;
  const uint64_t min_d =
      (ru1.ru_minflt >= ru0.ru_minflt) ? static_cast<uint64_t>(ru1.ru_minflt - ru0.ru_minflt) : 0ULL;
  if (out_major_faults_delta) *out_major_faults_delta = maj_d;
  if (out_minor_faults_delta) *out_minor_faults_delta = min_d;

  maybe_trim_engram_rss_after_touch(touched_rows, slice->row_bytes, maj_d, min_d);
  return true;
}

bool DeepSeekTieredHostStore::gather_engram_rows_f32(int32_t engram_slot,
                                                     std::span<const int64_t> global_row_ids,
                                                     std::vector<float>* out_f32,
                                                     uint64_t* out_major_faults_delta,
                                                     uint64_t* out_minor_faults_delta,
                                                     std::string* err,
                                                     bool bypass_overlay) const {
  if (!initialized_ || !engram_rt_) return fail_msg(err, "gather_engram_rows_f32: not initialized");
  if (!out_f32) return fail_msg(err, "gather_engram_rows_f32: null output");

  const EngramMappedSlice* slice = find_engram_slice(engram_slot);
  if (!slice) {
    return fail_msg(err, "gather_engram_rows_f32: no mapped slice for slot " + std::to_string(engram_slot));
  }

  const auto t0 = std::chrono::steady_clock::now();
  struct rusage ru0 {}, ru1 {};
  (void)::getrusage(RUSAGE_SELF, &ru0);

  const size_t row_d = static_cast<size_t>(slice->row_dim);
  out_f32->assign(global_row_ids.size() * row_d, 0.0f);

  std::shared_ptr<const ingine::core::PlovlSnapshot> active_overlay;
  if (!bypass_overlay) {
    std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
    active_overlay = engram_rt_->overlay;
  }

  struct MissRef {
    uint64_t local_row = 0;
    uint64_t flat_row = 0;
    size_t dst_float_off = 0;
  };
  std::vector<MissRef> misses;
  misses.reserve(global_row_ids.size());

  uint64_t batch_lookups = 0;
  uint64_t batch_overlay_hits = 0;
  uint64_t batch_cache_hits = 0;
  uint64_t batch_cache_misses = 0;
  uint64_t batch_cache_evictions = 0;

  {
    std::lock_guard<std::mutex> cache_lk(engram_rt_->cache_mu);
    engram_rt_->ensure_cache_allocated_locked();
    const bool have_cache = (!engram_rt_->cache_tags.empty() && engram_rt_->cache_sets > 0);
    for (size_t i = 0; i < global_row_ids.size(); ++i) {
      const int64_t rid = global_row_ids[i];
      if (rid < 0) continue;
      if (rid >= slice->num_rows) {
        return fail_msg(err, "gather_engram_rows_f32: row id " + std::to_string(rid) +
                                 " >= num_rows " + std::to_string(slice->num_rows));
      }
      ++batch_lookups;
      const uint64_t local_row = static_cast<uint64_t>(rid);
      const uint64_t flat_row = slice->flat_row_base + local_row;
      const size_t dst_off = i * row_d;

      // 1. Live PLOVL01 overlay always wins without touching or contaminating base LRU.
      if (active_overlay) {
        const auto ov_it = active_overlay->rows.find(flat_row);
        if (ov_it != active_overlay->rows.end()) {
          std::memcpy(out_f32->data() + dst_off, ov_it->second.data(), row_d * sizeof(float));
          ++batch_overlay_hits;
          continue;
        }
      }

      // 2. 4-way set-associative decoded-F32 host LRU lookup.
      if (have_cache) {
        const size_t set_idx = ingine::core::plovl_cache_set_index(flat_row, engram_rt_->cache_sets);
        const size_t base_slot = set_idx * EngramRuntimeState::kCacheWays;
        size_t hit_slot = engram_rt_->cache_slots;
        for (size_t w = 0; w < EngramRuntimeState::kCacheWays; ++w) {
          if (engram_rt_->cache_tags[base_slot + w] == flat_row) {
            hit_slot = base_slot + w;
            break;
          }
        }
        if (hit_slot < engram_rt_->cache_slots) {
          std::memcpy(out_f32->data() + dst_off,
                      engram_rt_->cache_data.data() + hit_slot * row_d,
                      row_d * sizeof(float));
          ++batch_cache_hits;
          continue;
        }
      }

      ++batch_cache_misses;
      misses.push_back(MissRef{local_row, flat_row, dst_off});
    }
  }

  uint64_t touched_base_rows = 0;
  if (!misses.empty()) {
    std::sort(misses.begin(), misses.end(), [](const MissRef& a, const MissRef& b) {
      if (a.local_row != b.local_row) return a.local_row < b.local_row;
      return a.dst_float_off < b.dst_float_off;
    });

    struct UniqueMiss {
      uint64_t local_row = 0;
      uint64_t flat_row = 0;
      size_t first_idx = 0;
      size_t count = 0;
    };
    std::vector<UniqueMiss> uniq;
    uniq.reserve(misses.size());
    for (size_t i = 0; i < misses.size();) {
      size_t j = i + 1;
      while (j < misses.size() && misses[j].local_row == misses[i].local_row) ++j;
      uniq.push_back(UniqueMiss{misses[i].local_row, misses[i].flat_row, i, j - i});
      i = j;
    }
    touched_base_rows = static_cast<uint64_t>(uniq.size());

    if (uniq.size() >= 2u) {
      std::vector<uint64_t> sorted_local;
      sorted_local.reserve(uniq.size());
      for (const auto& u : uniq) sorted_local.push_back(u.local_row);
      prefetch_engram_rows_disk(*slice, sorted_local);
    }

    auto decode_range = [&](size_t u_begin, size_t u_end, std::string* local_err) -> bool {
      for (size_t ui = u_begin; ui < u_end; ++ui) {
        const auto& u = uniq[ui];
        float* dst0 = out_f32->data() + misses[u.first_idx].dst_float_off;
        if (!read_engram_base_row_f32_readonly(*slice, u.local_row, dst0, local_err)) {
          return false;
        }
        for (size_t k = 1; k < u.count; ++k) {
          std::memcpy(out_f32->data() + misses[u.first_idx + k].dst_float_off, dst0, row_d * sizeof(float));
        }
      }
      return true;
    };

    if (uniq.size() >= 16u) {
      const size_t n_threads = std::min<size_t>(8u, uniq.size());
      std::vector<std::thread> workers;
      workers.reserve(n_threads);
      std::vector<std::string> errs(n_threads);
      std::vector<uint8_t> oks(n_threads, 1U);
      for (size_t ti = 0; ti < n_threads; ++ti) {
        const size_t ub = (uniq.size() * ti) / n_threads;
        const size_t ue = (uniq.size() * (ti + 1u)) / n_threads;
        workers.emplace_back([&, ti, ub, ue]() {
          if (!decode_range(ub, ue, &errs[ti])) {
            oks[ti] = 0U;
          }
        });
      }
      for (auto& w : workers) w.join();
      for (size_t ti = 0; ti < n_threads; ++ti) {
        if (oks[ti] == 0U) {
          return fail_msg(err, errs[ti].empty() ? "gather_engram_rows_f32: parallel decode failed" : errs[ti]);
        }
      }
    } else {
      if (!decode_range(0, uniq.size(), err)) return false;
    }

    // Insert unique base-decoded rows into the 4-way LRU cache (never caches overlay rows).
    {
      std::lock_guard<std::mutex> cache_lk(engram_rt_->cache_mu);
      if (!engram_rt_->cache_tags.empty() && engram_rt_->cache_sets > 0) {
        for (const auto& u : uniq) {
          const size_t set_idx = ingine::core::plovl_cache_set_index(u.flat_row, engram_rt_->cache_sets);
          const size_t base_slot = set_idx * EngramRuntimeState::kCacheWays;
          size_t dst_slot = engram_rt_->cache_slots;
          for (size_t w = 0; w < EngramRuntimeState::kCacheWays; ++w) {
            const uint64_t tag = engram_rt_->cache_tags[base_slot + w];
            if (tag == u.flat_row || tag == ~0ULL) {
              dst_slot = base_slot + w;
              break;
            }
          }
          if (dst_slot == engram_rt_->cache_slots) {
            const size_t way = static_cast<size_t>(engram_rt_->cache_rr[set_idx] & 3u);
            engram_rt_->cache_rr[set_idx] = static_cast<uint8_t>((way + 1u) & 3u);
            dst_slot = base_slot + way;
            if (engram_rt_->cache_tags[dst_slot] != ~0ULL) {
              ++batch_cache_evictions;
            }
          }
          engram_rt_->cache_tags[dst_slot] = u.flat_row;
          std::memcpy(engram_rt_->cache_data.data() + dst_slot * row_d,
                      out_f32->data() + misses[u.first_idx].dst_float_off,
                      row_d * sizeof(float));
        }
      }
    }
  }

  const auto elapsed_ns =
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
  if (batch_lookups > 0) engram_rt_->lookups.fetch_add(batch_lookups, std::memory_order_relaxed);
  if (batch_overlay_hits > 0) engram_rt_->overlay_hits.fetch_add(batch_overlay_hits, std::memory_order_relaxed);
  if (batch_cache_hits > 0) engram_rt_->cache_hits.fetch_add(batch_cache_hits, std::memory_order_relaxed);
  if (batch_cache_misses > 0) engram_rt_->cache_misses.fetch_add(batch_cache_misses, std::memory_order_relaxed);
  if (batch_cache_evictions > 0) {
    engram_rt_->cache_evictions.fetch_add(batch_cache_evictions, std::memory_order_relaxed);
  }
  if (elapsed_ns > 0) {
    engram_rt_->lookup_ns_total.fetch_add(static_cast<uint64_t>(elapsed_ns), std::memory_order_relaxed);
  }

  (void)::getrusage(RUSAGE_SELF, &ru1);
  const uint64_t maj_d =
      (ru1.ru_majflt >= ru0.ru_majflt) ? static_cast<uint64_t>(ru1.ru_majflt - ru0.ru_majflt) : 0ULL;
  const uint64_t min_d =
      (ru1.ru_minflt >= ru0.ru_minflt) ? static_cast<uint64_t>(ru1.ru_minflt - ru0.ru_minflt) : 0ULL;
  if (out_major_faults_delta) *out_major_faults_delta = maj_d;
  if (out_minor_faults_delta) *out_minor_faults_delta = min_d;

  maybe_trim_engram_rss_after_touch(touched_base_rows, slice->row_bytes, maj_d, min_d);
  return true;
}

bool DeepSeekTieredHostStore::has_engram_table() const noexcept {
  return initialized_ && engram_rt_ != nullptr && !engram_mmaps_.empty() && engram_rt_->row_dim > 0 &&
         engram_rt_->total_rows > 0;
}

uint64_t DeepSeekTieredHostStore::engram_total_rows() const noexcept {
  return (initialized_ && engram_rt_) ? engram_rt_->total_rows : 0ULL;
}

int DeepSeekTieredHostStore::engram_head_dim() const noexcept {
  return (initialized_ && engram_rt_) ? engram_rt_->row_dim : 0;
}

int DeepSeekTieredHostStore::engram_table_layers() const noexcept {
  return initialized_ ? static_cast<int>(engram_mmaps_.size()) : 0;
}

uint64_t DeepSeekTieredHostStore::engram_slot_row_base(int32_t engram_slot) const noexcept {
  const EngramMappedSlice* sl = find_engram_slice(engram_slot);
  return sl ? sl->flat_row_base : 0ULL;
}

ingine::model::PleOverlayStatus DeepSeekTieredHostStore::engram_overlay_status(
    uint64_t prefix_cache_invalidations) const {
  ingine::model::PleOverlayStatus st{};
  if (!has_engram_table()) return st;
  st.supported = true;
  st.base_ple_edits = 0;
  st.overlay_hits = engram_rt_->overlay_hits.load(std::memory_order_relaxed);
  st.ple_cache_hits = engram_rt_->cache_hits.load(std::memory_order_relaxed);
  st.ple_cache_misses = engram_rt_->cache_misses.load(std::memory_order_relaxed);
  st.ple_cache_evictions = engram_rt_->cache_evictions.load(std::memory_order_relaxed);
  st.ple_cache_bytes = engram_rt_->cache_alloc_bytes;
  st.ple_cache_slots = static_cast<std::uint64_t>(engram_rt_->cache_slots);
  st.ple_mmap_bytes = engram_rt_->total_mmap_bytes;
  st.ple_table_rows = engram_rt_->total_rows;
  st.ple_head_dim = engram_rt_->row_dim;
  st.ple_n_heads =
      std::max(0, pack_.config.engram_max_ngram_size - 1) * std::max(0, pack_.config.engram_n_heads);
  st.prefix_cache_invalidations = prefix_cache_invalidations;

  std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
  if (engram_rt_->overlay && !engram_rt_->overlay->rows.empty()) {
    st.active = true;
    st.entry_count = static_cast<std::uint64_t>(engram_rt_->overlay->rows.size());
    st.overlay_bytes = engram_rt_->overlay->overlay_bytes;
    st.serialized_bytes = engram_rt_->overlay->serialized_bytes;
  }
  return st;
}

ingine::ngram::NGramCapabilities DeepSeekTieredHostStore::engram_ngram_capabilities() const {
  ingine::ngram::NGramCapabilities caps{};
  const bool have_tbl = has_engram_table();
  caps.has_native_engram_table = have_tbl;
  caps.supports_plovl01_overlay = have_tbl;
  caps.supports_external_ngram_draft = false;
  caps.supports_verified_ledger = true;
  caps.supports_token_logprobs = true;
  if (have_tbl) {
    caps.native_max_ngram_size = pack_.config.engram_max_ngram_size;
    caps.native_head_dim = engram_rt_->row_dim;
    caps.native_table_layers = static_cast<int>(engram_mmaps_.size());
    caps.native_table_rows = engram_rt_->total_rows;
  }
  return caps;
}

ingine::ngram::NGramTelemetry DeepSeekTieredHostStore::engram_ngram_telemetry(
    ingine::ngram::PolicyMode effective_policy,
    bool human_override) const {
  ingine::ngram::NGramTelemetry tel{};
  tel.effective_policy = effective_policy;
  tel.human_override = human_override;
  tel.base_table_edits = 0;
  if (!has_engram_table()) {
    tel.active_kind = ingine::ngram::NGramBackendKind::Off;
    return tel;
  }
  tel.active_kind = (effective_policy == ingine::ngram::PolicyMode::ForceOff)
                        ? ingine::ngram::NGramBackendKind::Off
                        : ingine::ngram::NGramBackendKind::NativeEngram;
  tel.native_lookups = engram_rt_->lookups.load(std::memory_order_relaxed);
  tel.native_cache_hits = engram_rt_->cache_hits.load(std::memory_order_relaxed);
  tel.native_cache_misses = engram_rt_->cache_misses.load(std::memory_order_relaxed);
  tel.native_cache_evictions = engram_rt_->cache_evictions.load(std::memory_order_relaxed);
  tel.overlay_hits = engram_rt_->overlay_hits.load(std::memory_order_relaxed);
  tel.native_lookup_ms_total =
      static_cast<double>(engram_rt_->lookup_ns_total.load(std::memory_order_relaxed)) / 1e6;
  std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
  if (engram_rt_->overlay) {
    tel.overlay_entries = static_cast<std::uint64_t>(engram_rt_->overlay->rows.size());
  }
  return tel;
}

ingine::model::PleOverlayStatus DeepSeekTieredHostStore::install_engram_overlay_binary(
    std::span<const std::uint8_t> bytes) {
  if (!has_engram_table()) {
    throw std::invalid_argument("ple_overlay: DeepSeek store has no mapped Engram table");
  }
  auto snap = ingine::core::plovl_parse_binary(bytes, static_cast<std::size_t>(engram_rt_->row_dim),
                                               engram_rt_->total_rows);
  {
    std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
    engram_rt_->overlay = std::move(snap);
  }
  return engram_overlay_status();
}

ingine::model::PleOverlayStatus DeepSeekTieredHostStore::install_engram_overlay_json(std::string_view json_body) {
  if (!has_engram_table()) {
    throw std::invalid_argument("ple_overlay: DeepSeek store has no mapped Engram table");
  }
  if (json_body.empty() || json_body.size() > ingine::core::kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: JSON body must be non-empty and <= 64 MiB");
  }
  const std::size_t head_d = static_cast<std::size_t>(engram_rt_->row_dim);
  const std::uint64_t total_rows = engram_rt_->total_rows;
  const auto& cfg = pack_.config;

  const nlohmann::json j = nlohmann::json::parse(json_body);
  if (!j.is_object()) {
    throw std::invalid_argument("ple_overlay: request body must be a JSON object");
  }
  if (j.contains("path")) {
    throw std::invalid_argument(
        "ple_overlay: 'path' is forbidden; use startup --ple-overlay or POST application/octet-stream");
  }
  if (j.contains("save_path")) {
    throw std::invalid_argument("ple_overlay: 'save_path' is forbidden; use GET /v1/ple-overlay/export");
  }
  const bool has_rows = j.contains("rows") && !j["rows"].is_null();
  const bool has_edits = j.contains("edits") && !j["edits"].is_null();
  if (!has_rows && !has_edits) {
    throw std::invalid_argument("ple_overlay: specify at least one of 'rows' or 'edits'");
  }

  auto snap = std::make_shared<ingine::core::PlovlSnapshot>();
  if (has_rows) {
    ingine::core::plovl_parse_json_rows(j["rows"], head_d, total_rows, snap->rows);
  }

  if (has_edits) {
    if (!j["edits"].is_array()) {
      throw std::invalid_argument("ple_overlay: 'edits' must be a JSON array");
    }
    EngramHashSession hash_proto;
    std::string herr;
    if (!hash_proto.init_from_config(cfg, &herr)) {
      throw std::invalid_argument("ple_overlay: EngramHashSession init failed: " + herr);
    }
    const int n_slots = hash_proto.num_layers();
    const int cols_per_layer = hash_proto.cols_per_layer();
    const int per_gram = cfg.engram_n_heads;
    const int max_n = cfg.engram_max_ngram_size;

    auto parse_tok_vec = [&](const nlohmann::json& obj, const char* key) -> std::vector<std::int32_t> {
      if (!obj.contains(key) || !obj[key].is_array()) {
        throw std::invalid_argument(std::string("ple_overlay: edit missing integer array '") + key + "'");
      }
      const auto& arr = obj[key];
      if (arr.size() < 2u || arr.size() > 256u) {
        throw std::invalid_argument(std::string("ple_overlay: '") + key + "' length must be in [2, 256]");
      }
      std::vector<std::int32_t> toks;
      toks.reserve(arr.size());
      for (const auto& el : arr) {
        if (!el.is_number_integer()) {
          throw std::invalid_argument(std::string("ple_overlay: '") + key + "' elements must be integers");
        }
        const std::int64_t tid = el.get<std::int64_t>();
        if (tid < 0 || tid >= static_cast<std::int64_t>(cfg.vocab_size)) {
          throw std::out_of_range(std::string("ple_overlay: token id out of vocab range in '") + key + "'");
        }
        toks.push_back(static_cast<std::int32_t>(tid));
      }
      return toks;
    };

    auto hash_final_token = [&](const std::vector<std::int32_t>& toks) -> std::vector<int64_t> {
      EngramHashSession sess = hash_proto;
      sess.reset();
      std::vector<int64_t> all_hashes;
      std::string step_err;
      if (!sess.step(toks.data(), nullptr, toks.size(), &all_hashes, &step_err)) {
        throw std::invalid_argument("ple_overlay: Engram hash step failed: " + step_err);
      }
      const size_t stride = static_cast<size_t>(n_slots) * static_cast<size_t>(cols_per_layer);
      const size_t last_off = (toks.size() - 1u) * stride;
      return std::vector<int64_t>(all_hashes.begin() + static_cast<std::ptrdiff_t>(last_off),
                                  all_hashes.begin() + static_cast<std::ptrdiff_t>(last_off + stride));
    };

    for (const auto& ed : j["edits"]) {
      if (!ed.is_object()) {
        throw std::invalid_argument("ple_overlay: each entry in 'edits' must be a JSON object");
      }
      const std::vector<std::int32_t> tgt_toks = parse_tok_vec(ed, "target_tokens");
      const std::vector<std::int32_t> dnr_toks = parse_tok_vec(ed, "donor_tokens");
      double scale = 1.0;
      if (ed.contains("scale") && !ed["scale"].is_null()) {
        if (!ed["scale"].is_number()) {
          throw std::invalid_argument("ple_overlay: edit 'scale' must be a finite number");
        }
        scale = ed["scale"].get<double>();
        if (!std::isfinite(scale) || std::abs(scale) > 100.0) {
          throw std::invalid_argument("ple_overlay: edit 'scale' must be finite with |scale| <= 100");
        }
      }

      const std::size_t min_len = std::min(tgt_toks.size(), dnr_toks.size());
      int h_begin = 0;
      int h_end = cols_per_layer;
      if (ed.contains("heads") && !ed["heads"].is_null()) {
        if (!ed["heads"].is_string()) {
          throw std::invalid_argument("ple_overlay: edit 'heads' must be 'all', 'bigram', 'trigram', or '4gram'");
        }
        const std::string heads_mode = ed["heads"].get<std::string>();
        if (heads_mode == "bigram") {
          h_begin = 0;
          h_end = std::min(per_gram, cols_per_layer);
        } else if (heads_mode == "trigram") {
          if (max_n < 3 || min_len < 3u) {
            throw std::invalid_argument(
                "ple_overlay: heads='trigram' requires engram_max_ngram_size >= 3 and >= 3 tokens");
          }
          h_begin = per_gram;
          h_end = std::min(2 * per_gram, cols_per_layer);
        } else if (heads_mode == "4gram") {
          if (max_n < 4 || min_len < 4u) {
            throw std::invalid_argument(
                "ple_overlay: heads='4gram' requires engram_max_ngram_size >= 4 and >= 4 tokens");
          }
          h_begin = 2 * per_gram;
          h_end = std::min(3 * per_gram, cols_per_layer);
        } else if (heads_mode == "all") {
          if (static_cast<int>(min_len) < max_n) {
            throw std::invalid_argument("ple_overlay: heads='all' requires at least engram_max_ngram_size (" +
                                        std::to_string(max_n) + ") tokens in target/donor");
          }
          h_begin = 0;
          h_end = cols_per_layer;
        } else {
          throw std::invalid_argument("ple_overlay: unknown heads mode '" + heads_mode +
                                      "' (expected 'all', 'bigram', 'trigram', or '4gram')");
        }
      } else {
        const int active_orders = std::min(max_n - 1, static_cast<int>(min_len) - 1);
        h_begin = 0;
        h_end = std::min(active_orders * per_gram, cols_per_layer);
      }

      std::vector<int> target_slots;
      if (ed.contains("layer_slot") && !ed["layer_slot"].is_null()) {
        if (!ed["layer_slot"].is_number_integer()) {
          throw std::invalid_argument("ple_overlay: edit 'layer_slot' must be an integer");
        }
        const int s = ed["layer_slot"].get<int>();
        if (s < 0 || s >= n_slots) {
          throw std::out_of_range("ple_overlay: edit 'layer_slot' out of range");
        }
        target_slots.push_back(s);
      } else if (ed.contains("layer_slots") && !ed["layer_slots"].is_null()) {
        if (!ed["layer_slots"].is_array() || ed["layer_slots"].empty()) {
          throw std::invalid_argument("ple_overlay: edit 'layer_slots' must be a non-empty integer array");
        }
        std::unordered_set<int> seen_slots;
        for (const auto& el : ed["layer_slots"]) {
          if (!el.is_number_integer()) {
            throw std::invalid_argument("ple_overlay: edit 'layer_slots' entries must be integers");
          }
          const int s = el.get<int>();
          if (s < 0 || s >= n_slots) {
            throw std::out_of_range("ple_overlay: edit 'layer_slots' entry out of range");
          }
          if (!seen_slots.insert(s).second) {
            throw std::invalid_argument("ple_overlay: duplicate entry " + std::to_string(s) +
                                        " in edit 'layer_slots'");
          }
          target_slots.push_back(s);
        }
      } else {
        target_slots.reserve(static_cast<size_t>(n_slots));
        for (int s = 0; s < n_slots; ++s) target_slots.push_back(s);
      }

      const std::vector<int64_t> tgt_hashes = hash_final_token(tgt_toks);
      const std::vector<int64_t> dnr_hashes = hash_final_token(dnr_toks);
      const float sf = static_cast<float>(scale);

      for (int slot : target_slots) {
        const EngramMappedSlice* sl = find_engram_slice(slot);
        if (!sl) {
          throw std::invalid_argument("ple_overlay: missing Engram slice for slot " + std::to_string(slot));
        }
        for (int c = h_begin; c < h_end; ++c) {
          const size_t idx = static_cast<size_t>(slot) * static_cast<size_t>(cols_per_layer) + static_cast<size_t>(c);
          const int64_t tr = tgt_hashes[idx];
          const int64_t dr = dnr_hashes[idx];
          if (tr < 0 || tr >= sl->num_rows || dr < 0 || dr >= sl->num_rows) {
            throw std::out_of_range("ple_overlay: hashed Engram row index out of base table range");
          }
          std::vector<float> vec(head_d, 0.0f);
          std::string rerr;
          if (!read_engram_base_row_f32_readonly(*sl, static_cast<uint64_t>(dr), vec.data(), &rerr)) {
            throw std::runtime_error("ple_overlay: failed to read base donor Engram row: " + rerr);
          }
          for (float& v : vec) {
            v *= sf;
            if (!std::isfinite(v)) {
              throw std::invalid_argument("ple_overlay: scaled donor row produced non-finite float");
            }
          }
          const uint64_t target_flat_row = sl->flat_row_base + static_cast<uint64_t>(tr);
          if (!snap->rows.emplace(target_flat_row, std::move(vec)).second) {
            throw std::invalid_argument("ple_overlay: duplicate target flat row " + std::to_string(target_flat_row) +
                                        " in 'edits'");
          }
          if (snap->rows.size() * head_d * sizeof(float) > ingine::core::kMaxPlovlBytes) {
            throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
          }
        }
      }
    }
  }

  if (snap->rows.empty()) {
    throw std::invalid_argument("ple_overlay: overlay produced 0 rows (use DELETE /v1/ple-overlay to clear)");
  }
  snap->overlay_bytes =
      static_cast<std::uint64_t>(snap->rows.size()) * static_cast<std::uint64_t>(head_d) * sizeof(float);
  if (snap->overlay_bytes > ingine::core::kMaxPlovlBytes) {
    throw std::invalid_argument("ple_overlay: overlay exceeds 64 MiB memory cap");
  }
  snap->serialized_bytes = ingine::core::plovl_canonical_binary_bytes(snap->rows.size(), head_d);

  {
    std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
    engram_rt_->overlay = std::move(snap);
  }
  return engram_overlay_status();
}

ingine::model::PleOverlayStatus DeepSeekTieredHostStore::load_engram_overlay_file(
    const std::filesystem::path& path) {
  const std::vector<std::uint8_t> bytes = ingine::core::plovl_read_file_readonly(path);
  if (ingine::core::plovl_has_binary_magic(bytes)) {
    return install_engram_overlay_binary(bytes);
  }
  const std::string_view sv(reinterpret_cast<const char*>(bytes.data()), bytes.size());
  return install_engram_overlay_json(sv);
}

std::optional<std::vector<std::uint8_t>> DeepSeekTieredHostStore::export_engram_overlay_binary() const {
  if (!has_engram_table()) {
    throw std::invalid_argument("ple_overlay: DeepSeek store has no mapped Engram table");
  }
  std::shared_ptr<const ingine::core::PlovlSnapshot> snap;
  {
    std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
    snap = engram_rt_->overlay;
  }
  if (!snap || snap->rows.empty()) {
    return std::nullopt;
  }
  return ingine::core::plovl_serialize_binary(snap->rows, static_cast<std::size_t>(engram_rt_->row_dim));
}

ingine::model::PleOverlayStatus DeepSeekTieredHostStore::clear_engram_overlay() {
  if (!has_engram_table()) {
    throw std::invalid_argument("ple_overlay: DeepSeek store has no mapped Engram table");
  }
  {
    std::lock_guard<std::mutex> ov_lk(engram_rt_->overlay_mu);
    engram_rt_->overlay.reset();
  }
  return engram_overlay_status();
}

void DeepSeekTieredHostStore::advise_engram_dontneed() const noexcept {
  for (const auto& s : engram_mmaps_) {
    if (s.map_addr && s.map_addr != MAP_FAILED && s.map_len > 0) {
      (void)::posix_madvise(s.map_addr, s.map_len, POSIX_MADV_DONTNEED);
    }
    if (s.scale_map_addr && s.scale_map_addr != MAP_FAILED && s.scale_map_len > 0) {
      (void)::posix_madvise(s.scale_map_addr, s.scale_map_len, POSIX_MADV_DONTNEED);
    }
  }
  engram_rss_upper_bound_bytes_.store(0ULL, std::memory_order_relaxed);
}

uint64_t DeepSeekTieredHostStore::engram_mmap_rss_bytes() const noexcept {
  if (engram_mmaps_.empty()) return 0ULL;
  engram_smaps_scan_count_.fetch_add(1ULL, std::memory_order_relaxed);
  std::ifstream ifs("/proc/self/smaps");
  if (!ifs.is_open()) return 0ULL;

  uint64_t total_rss_bytes = 0ULL;
  bool in_engram_vma = false;
  std::string line;
  while (std::getline(ifs, line)) {
    const size_t dash = line.find('-');
    const size_t space = (dash != std::string::npos) ? line.find(' ', dash + 1) : std::string::npos;
    if (dash != std::string::npos && space != std::string::npos && dash > 0 &&
        ((line[0] >= '0' && line[0] <= '9') || (line[0] >= 'a' && line[0] <= 'f'))) {
      const uintptr_t vma_start = static_cast<uintptr_t>(std::strtoull(line.substr(0, dash).c_str(), nullptr, 16));
      const uintptr_t vma_end =
          static_cast<uintptr_t>(std::strtoull(line.substr(dash + 1, space - dash - 1).c_str(), nullptr, 16));
      in_engram_vma = false;
      for (const auto& s : engram_mmaps_) {
        const uintptr_t m_start = reinterpret_cast<uintptr_t>(s.map_addr);
        const uintptr_t m_end = m_start + static_cast<uintptr_t>(s.map_len);
        if (vma_end > m_start && vma_start < m_end) {
          in_engram_vma = true;
          break;
        }
        if (s.scale_map_addr && s.scale_map_addr != MAP_FAILED && s.scale_map_len > 0) {
          const uintptr_t sc_start = reinterpret_cast<uintptr_t>(s.scale_map_addr);
          const uintptr_t sc_end = sc_start + static_cast<uintptr_t>(s.scale_map_len);
          if (vma_end > sc_start && vma_start < sc_end) {
            in_engram_vma = true;
            break;
          }
        }
      }
      continue;
    }
    if (in_engram_vma && line.rfind("Rss:", 0) == 0) {
      const char* p = line.c_str() + 4;
      while (*p == ' ' || *p == '\t') ++p;
      const uint64_t kb = std::strtoull(p, nullptr, 10);
      total_rss_bytes += kb * 1024ULL;
    }
  }
  return total_rss_bytes;
}

bool write_synthetic_deepseek_gguf_pack(const std::filesystem::path& output_dir,
                                        const DeepSeekV41Config& in_cfg,
                                        DeepSeekSyntheticQuantProfile profile,
                                        int num_shards,
                                        uint32_t seed,
                                        GgufPack* out_verified_pack,
                                        ExpectedGgufPackPin* out_pin,
                                        std::string* err) {
  if (num_shards < 1 || num_shards > 32) {
    return fail_msg(err, "write_synthetic_deepseek_gguf_pack: num_shards out of [1, 32]");
  }
  DeepSeekV41Config cfg = in_cfg;
  if (profile == DeepSeekSyntheticQuantProfile::Mix256gSchemaB) {
    cfg.schema_kind = GgufSchemaKind::SchemaB_Ple;
  } else {
    cfg.schema_kind = GgufSchemaKind::SchemaA_Engram;
  }
  cfg.architecture = "deepseek41";

  // Ensure compress_ratios & Engram hash tables are populated consistently.
  if (static_cast<int32_t>(cfg.compress_ratios.size()) < cfg.num_hidden_layers) {
    cfg.compress_ratios.assign(static_cast<size_t>(cfg.num_hidden_layers), 0);
    for (int32_t l : cfg.kv_source_layer_ids) {
      if (l >= 0 && l < cfg.num_hidden_layers) {
        cfg.compress_ratios[l] = (l == cfg.candidate_source_layer_id) ? 1 : 2;
      }
    }
  }

  const int32_t n_eg_layers = std::max(1, static_cast<int32_t>(cfg.engram_layer_ids.size()));
  const int32_t cols_per_layer = (cfg.engram_max_ngram_size - 1) * cfg.engram_n_heads;
  if (cfg.gguf_engram_token_map.size() != static_cast<size_t>(cfg.vocab_size)) {
    cfg.gguf_engram_token_map.resize(static_cast<size_t>(cfg.vocab_size));
    for (int32_t v = 0; v < cfg.vocab_size; ++v) cfg.gguf_engram_token_map[v] = v;
  }
  if (cfg.gguf_engram_multipliers.size() != static_cast<size_t>(n_eg_layers * cfg.engram_max_ngram_size)) {
    cfg.gguf_engram_multipliers.resize(static_cast<size_t>(n_eg_layers * cfg.engram_max_ngram_size));
    for (size_t i = 0; i < cfg.gguf_engram_multipliers.size(); ++i) {
      cfg.gguf_engram_multipliers[i] = static_cast<int64_t>(131ULL + 37ULL * i);
    }
  }
  if (cfg.gguf_engram_primes.size() != static_cast<size_t>(n_eg_layers * cols_per_layer) ||
      cfg.gguf_engram_offsets.size() != static_cast<size_t>(n_eg_layers * cols_per_layer)) {
    const uint64_t per_head_rows =
        std::max<uint64_t>(17ULL, (cfg.engram_num_embeddings.empty() ? 256ULL : cfg.engram_num_embeddings[0]) /
                                      static_cast<uint64_t>(cols_per_layer));
    cfg.gguf_engram_primes.resize(static_cast<size_t>(n_eg_layers * cols_per_layer), static_cast<int64_t>(per_head_rows));
    cfg.gguf_engram_offsets.resize(static_cast<size_t>(n_eg_layers * cols_per_layer), 0LL);
    uint64_t running = 0;
    for (int32_t s = 0; s < n_eg_layers; ++s) {
      if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) running = 0;
      for (int32_t c = 0; c < cols_per_layer; ++c) {
        const size_t idx = static_cast<size_t>(s) * cols_per_layer + static_cast<size_t>(c);
        cfg.gguf_engram_primes[idx] = static_cast<int64_t>(per_head_rows);
        cfg.gguf_engram_offsets[idx] = static_cast<int64_t>(running);
        running += per_head_rows;
      }
      if (s < static_cast<int32_t>(cfg.engram_num_embeddings.size())) {
        cfg.engram_num_embeddings[s] = static_cast<uint64_t>(cols_per_layer) * per_head_rows;
      }
    }
  }

  std::string cfg_err;
  if (!cfg.validate(&cfg_err)) return fail_msg(err, "Synthetic cfg invalid: " + cfg_err);

  GgmlType t_emb = GgmlType::BF16;
  GgmlType t_out = GgmlType::BF16;
  GgmlType t_dense = GgmlType::Q8_0;
  GgmlType t_routed = GgmlType::MXFP4;
  GgmlType t_engram_tbl = GgmlType::Q8_0;
  if (profile == DeepSeekSyntheticQuantProfile::Mix256gSchemaB) {
    t_emb = GgmlType::Q6_K;
    t_out = GgmlType::Q8_0;
    t_dense = GgmlType::Q5_K;
    t_routed = GgmlType::IQ3_S;
    t_engram_tbl = GgmlType::IQ4_NL;
  } else if (profile == DeepSeekSyntheticQuantProfile::AcrogenesisIq2xxs) {
    t_emb = GgmlType::Q6_K;
    t_out = GgmlType::Q6_K;
    t_dense = GgmlType::Q8_0;
    t_routed = GgmlType::IQ2_XXS;
    t_engram_tbl = GgmlType::Q8_0;
  }

  uint64_t rng = (static_cast<uint64_t>(seed) << 32) ^ 0x44533431ULL;
  std::vector<SyntheticTensorBlob> blobs;

  auto add_blob = [&](const std::string& name, GgmlType tp, std::vector<uint64_t> dims,
                      float scale, bool unit_ones_1d = false, bool zero_init = false) -> bool {
    SyntheticTensorBlob b;
    b.name = name;
    b.type = tp;
    b.dims = std::move(dims);
    if (!encode_synthetic_tensor_bytes(b.type, b.dims, rng, scale, unit_ones_1d, zero_init, &b.raw, err)) {
      return false;
    }
    blobs.push_back(std::move(b));
    return true;
  };

  const uint64_t H = static_cast<uint64_t>(cfg.hidden_size);
  const uint64_t V = static_cast<uint64_t>(cfg.vocab_size);
  const uint64_t Q_LORA = static_cast<uint64_t>(cfg.q_lora_rank);
  const uint64_t NH = static_cast<uint64_t>(cfg.num_attention_heads);
  const uint64_t HD = static_cast<uint64_t>(cfg.head_dim);
  const uint64_t OG = static_cast<uint64_t>(cfg.o_groups);
  const uint64_t OL = static_cast<uint64_t>(cfg.o_lora_rank);
  const uint64_t HC = static_cast<uint64_t>(cfg.hc_mult);
  const uint64_t MIX_HC = (2ULL + HC) * HC;
  const uint64_t IDX_H = static_cast<uint64_t>(cfg.index_n_heads);
  const uint64_t IDX_D = static_cast<uint64_t>(cfg.index_head_dim);
  const uint64_t INTER = static_cast<uint64_t>(cfg.moe_intermediate_size);
  const uint64_t NE = static_cast<uint64_t>(cfg.n_routed_experts);
  const uint64_t EG_D = static_cast<uint64_t>(cfg.engram_head_dim);
  const uint64_t EG_COLS = static_cast<uint64_t>(cols_per_layer);

  if (!add_blob("token_embd.weight", t_emb, {H, V}, 0.04f) ||
      !add_blob("output_norm.weight", GgmlType::F32, {H}, 1.0f, true) ||
      !add_blob("output.weight", t_out, {H, V}, 0.04f)) {
    return false;
  }

  if (cfg.schema_kind == GgufSchemaKind::SchemaB_Ple) {
    uint64_t total_ple = 0;
    for (int32_t s = 0; s < n_eg_layers; ++s) {
      total_ple += (s < static_cast<int32_t>(cfg.engram_num_embeddings.size()))
                       ? cfg.engram_num_embeddings[s]
                       : 128ULL;
    }
    if (!add_blob("per_layer_token_embd.weight", t_engram_tbl, {EG_D, total_ple}, 0.03f)) return false;
  }

  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    const float sc = 0.03f;
    if (!add_blob(blk_name(l, "attn_norm.weight"), GgmlType::F32, {H}, 1.0f, true) ||
        !add_blob(blk_name(l, "attn_q_a.weight"), t_dense, {H, Q_LORA}, sc) ||
        !add_blob(blk_name(l, "attn_q_a_norm.weight"), GgmlType::F32, {Q_LORA}, 1.0f, true) ||
        !add_blob(blk_name(l, "attn_q_b.weight"), t_dense, {Q_LORA, NH * HD}, sc) ||
        !add_blob(blk_name(l, "attn_kv.weight"), t_dense, {H, HD}, sc) ||
        !add_blob(blk_name(l, "attn_kv_a_norm.weight"), GgmlType::F32, {HD}, 1.0f, true) ||
        !add_blob(blk_name(l, "attn_sinks.weight"), GgmlType::F32, {NH}, 0.0f, false, true) ||
        !add_blob(blk_name(l, "attn_output_a.weight"), t_dense, {(NH * HD) / OG, OG * OL}, sc) ||
        !add_blob(blk_name(l, "attn_output_b.weight"), t_dense, {OG * OL, H}, sc) ||
        !add_blob(blk_name(l, "hc_attn_fn.weight"), GgmlType::F32, {HC * H, MIX_HC}, sc) ||
        !add_blob(blk_name(l, "hc_attn_base.weight"), GgmlType::F32, {MIX_HC}, 0.01f) ||
        !add_blob(blk_name(l, "hc_attn_scale.weight"), GgmlType::F32, {3}, 0.02f) ||
        !add_blob(blk_name(l, "hc_ffn_fn.weight"), GgmlType::F32, {HC * H, MIX_HC}, sc) ||
        !add_blob(blk_name(l, "hc_ffn_base.weight"), GgmlType::F32, {MIX_HC}, 0.01f) ||
        !add_blob(blk_name(l, "hc_ffn_scale.weight"), GgmlType::F32, {3}, 0.02f) ||
        !add_blob(blk_name(l, "ffn_norm.weight"), GgmlType::F32, {H}, 1.0f, true) ||
        !add_blob(blk_name(l, "ffn_gate_inp.weight"), GgmlType::F32, {H, NE}, sc) ||
        !add_blob(blk_name(l, "exp_probs_b.bias"), GgmlType::F32, {NE}, 0.005f) ||
        !add_blob(blk_name(l, "ffn_gate_shexp.weight"), t_dense, {H, INTER}, sc) ||
        !add_blob(blk_name(l, "ffn_up_shexp.weight"), t_dense, {H, INTER}, sc) ||
        !add_blob(blk_name(l, "ffn_down_shexp.weight"), t_dense, {INTER, H}, sc) ||
        !add_blob(blk_name(l, "ffn_gate_exps.weight"), t_routed, {H, INTER, NE}, sc) ||
        !add_blob(blk_name(l, "ffn_up_exps.weight"), t_routed, {H, INTER, NE}, sc) ||
        !add_blob(blk_name(l, "ffn_down_exps.weight"), t_routed, {INTER, H, NE}, sc)) {
      return false;
    }

    if (cfg.is_kv_source_layer(l)) {
      if (!add_blob(blk_name(l, "attn_compressor_norm.weight"), GgmlType::F32, {HD}, 1.0f, true) ||
          !add_blob(blk_name(l, "attn_compressor_kv.weight"), t_dense, {H, HD}, sc) ||
          !add_blob(blk_name(l, "indexer.k_norm.weight"), GgmlType::F32, {IDX_D}, 1.0f, true) ||
          !add_blob(blk_name(l, "indexer.attn_k.weight"), GgmlType::BF16, {HD, IDX_D}, sc)) {
        return false;
      }
      if (cfg.compress_ratios[l] > 1) {
        if (!add_blob(blk_name(l, "attn_compressor_gate.weight"), t_dense, {H, HD}, sc)) return false;
      }
    }
    if (cfg.is_index_source_layer(l)) {
      if (!add_blob(blk_name(l, "indexer.attn_q_b.weight"), t_dense, {Q_LORA, IDX_H * IDX_D}, sc) ||
          !add_blob(blk_name(l, "indexer.proj.weight"), GgmlType::BF16, {H, IDX_H}, sc)) {
        return false;
      }
    }
    if (cfg.is_engram_layer(l)) {
      const int32_t s = cfg.engram_slot_index(l);
      const uint64_t wkv_out = (1ULL + HC) * H;
      if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) {
        const uint64_t n_rows = (s >= 0 && static_cast<size_t>(s) < cfg.engram_num_embeddings.size())
                                    ? cfg.engram_num_embeddings[s]
                                    : 128ULL;
        if (!add_blob(blk_name(l, "engram_embd.weight"), t_engram_tbl, {EG_D, n_rows}, sc) ||
            !add_blob(blk_name(l, "engram_wkv.weight"), t_dense, {EG_COLS * EG_D, wkv_out}, sc) ||
            !add_blob(blk_name(l, "engram_q.weight"), GgmlType::BF16, {H, HC}, sc) ||
            !add_blob(blk_name(l, "engram_k.weight"), GgmlType::BF16, {H, HC}, sc)) {
          return false;
        }
      } else {
        if (!add_blob(blk_name(l, "engram_kv.weight"), t_dense, {EG_COLS * EG_D, wkv_out}, sc) ||
            !add_blob(blk_name(l, "engram_gate.weight"), GgmlType::F32, {H, HC}, sc)) {
          return false;
        }
      }
    }
  }

  // Distribute blobs evenly across shards [0 .. num_shards - 1].
  const size_t total_t = blobs.size();
  for (size_t i = 0; i < total_t; ++i) {
    blobs[i].shard_index = static_cast<uint32_t>((i * static_cast<size_t>(num_shards)) / total_t);
  }

  std::error_code ec;
  std::filesystem::create_directories(output_dir, ec);
  if (ec) return fail_msg(err, "Cannot create synthetic GGUF dir: " + ec.message());

  ExpectedGgufPackPin pin;
  pin.pack_id = "synthetic_dsv41";
  pin.expected_schema = cfg.schema_kind;
  pin.expected_variant = DeepSeekVariant::BaseV41Flash;
  pin.expected_tensor_count = total_t;

  const std::string prefix = (cfg.schema_kind == GgufSchemaKind::SchemaB_Ple) ? "ds41-synth-b" : "ds41-synth-a";
  std::vector<std::string> shard_paths;

  for (int sh = 0; sh < num_shards; ++sh) {
    std::vector<SyntheticTensorBlob*> sh_blobs;
    uint64_t rel = 0;
    for (auto& b : blobs) {
      if (static_cast<int>(b.shard_index) == sh) {
        b.rel_offset = rel;
        rel = align_up_u64(rel + b.raw.size(), 32ULL);
        sh_blobs.push_back(&b);
      }
    }

    char fname[128];
    if (num_shards == 1) {
      std::snprintf(fname, sizeof(fname), "%s.gguf", prefix.c_str());
    } else {
      std::snprintf(fname, sizeof(fname), "%s-%05d-of-%05d.gguf", prefix.c_str(), sh + 1, num_shards);
    }
    const std::filesystem::path sh_path = output_dir / fname;
    shard_paths.push_back(sh_path.string());

    std::vector<GgufKvWriterItem> kvs;
    if (sh == 0) {
      auto push_u32 = [&](const char* k, uint32_t v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::U32;
        it.u32 = v;
        kvs.push_back(std::move(it));
      };
      auto push_i32 = [&](const char* k, int32_t v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::I32;
        it.i32 = v;
        kvs.push_back(std::move(it));
      };
      auto push_f32 = [&](const char* k, float v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::F32;
        it.f32 = v;
        kvs.push_back(std::move(it));
      };
      auto push_bool = [&](const char* k, bool v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::BOOL;
        it.b = v;
        kvs.push_back(std::move(it));
      };
      auto push_str = [&](const char* k, const std::string& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::STR;
        it.s = v;
        kvs.push_back(std::move(it));
      };
      auto push_i32_arr = [&](const char* k, const std::vector<int32_t>& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::I32_ARR;
        it.i32_arr = v;
        kvs.push_back(std::move(it));
      };
      auto push_u64_arr = [&](const char* k, const std::vector<uint64_t>& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::U64_ARR;
        it.u64_arr = v;
        kvs.push_back(std::move(it));
      };
      auto push_i64_arr = [&](const char* k, const std::vector<int64_t>& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::I64_ARR;
        it.i64_arr = v;
        kvs.push_back(std::move(it));
      };
      auto push_f32_arr = [&](const char* k, const std::vector<float>& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::F32_ARR;
        it.f32_arr = v;
        kvs.push_back(std::move(it));
      };
      auto push_str_arr = [&](const char* k, const std::vector<std::string>& v) {
        GgufKvWriterItem it;
        it.key = k;
        it.kind = GgufKvWriterItem::STR_ARR;
        it.str_arr = v;
        kvs.push_back(std::move(it));
      };

      push_str("general.architecture", "deepseek41");
      push_str("general.name", "Synthetic DeepSeek V4.1 Phase2");
      push_u32("general.alignment", 32U);
      push_u32("deepseek41.block_count", static_cast<uint32_t>(cfg.num_hidden_layers));
      push_u32("deepseek41.context_length", cfg.max_position_embeddings);
      push_u32("deepseek41.embedding_length", static_cast<uint32_t>(cfg.hidden_size));
      push_u32("deepseek41.attention.head_count", static_cast<uint32_t>(cfg.num_attention_heads));
      push_u32("deepseek41.attention.head_count_kv", static_cast<uint32_t>(cfg.num_key_value_heads));
      push_str("deepseek41.rope.scaling.type", cfg.yarn.type);
      push_f32("deepseek41.rope.scaling.factor", cfg.yarn.factor);
      push_u32("deepseek41.rope.scaling.original_context_length", cfg.yarn.original_max_position_embeddings);
      push_f32("deepseek41.rope.scaling.yarn_beta_fast", cfg.yarn.beta_fast);
      push_f32("deepseek41.rope.scaling.yarn_beta_slow", cfg.yarn.beta_slow);
      push_f32("deepseek41.rope.freq_base", cfg.yarn.theta);
      push_f32("deepseek41.attention.layer_norm_rms_epsilon", static_cast<float>(cfg.rms_norm_eps));
      push_u32("deepseek41.expert_count", static_cast<uint32_t>(cfg.n_routed_experts));
      push_u32("deepseek41.expert_used_count", static_cast<uint32_t>(cfg.num_experts_per_tok));
      push_u32("deepseek41.expert_gating_func", static_cast<uint32_t>(cfg.expert_gating_func));
      push_u32("deepseek41.attention.key_length", static_cast<uint32_t>(cfg.head_dim));
      push_u32("deepseek41.attention.value_length", static_cast<uint32_t>(cfg.head_dim));
      push_u32("deepseek41.rope.dimension_count", static_cast<uint32_t>(cfg.qk_rope_head_dim));
      push_u32("deepseek41.attention.q_lora_rank", static_cast<uint32_t>(cfg.q_lora_rank));
      push_u32("deepseek41.attention.sliding_window", static_cast<uint32_t>(cfg.sliding_window));
      push_u32("deepseek41.expert_feed_forward_length", static_cast<uint32_t>(cfg.moe_intermediate_size));
      push_u32("deepseek41.expert_shared_count", static_cast<uint32_t>(cfg.n_shared_experts));
      push_f32("deepseek41.expert_weights_scale", cfg.routed_scaling_factor);
      push_bool("deepseek41.expert_weights_norm", cfg.norm_topk_prob);
      push_f32_arr("deepseek41.swiglu_clamp_exp",
                   std::vector<float>(static_cast<size_t>(cfg.num_hidden_layers), cfg.swiglu_limit));
      push_u32("deepseek41.attention.indexer.head_count", static_cast<uint32_t>(cfg.index_n_heads));
      push_u32("deepseek41.attention.indexer.key_length", static_cast<uint32_t>(cfg.index_head_dim));
      push_u32("deepseek41.attention.indexer.top_k", static_cast<uint32_t>(cfg.index_topk));
      push_u32("deepseek41.attention.output_group_count", static_cast<uint32_t>(cfg.o_groups));
      push_u32("deepseek41.attention.output_lora_rank", static_cast<uint32_t>(cfg.o_lora_rank));
      push_i32_arr("deepseek41.attention.compress_ratios", cfg.compress_ratios);
      push_f32("deepseek41.attention.compress_rope_freq_base", cfg.compress_rope_theta);
      push_u32("deepseek41.hyper_connection.count", static_cast<uint32_t>(cfg.hc_mult));
      push_u32("deepseek41.hyper_connection.sinkhorn_iterations", static_cast<uint32_t>(cfg.hc_sinkhorn_iters));
      push_f32("deepseek41.hyper_connection.epsilon", cfg.hc_eps);
      push_i32_arr("deepseek41.attention.kv_source_layers", cfg.kv_source_layer_ids);
      push_i32_arr("deepseek41.attention.indexer.source_layers", cfg.index_source_layer_ids);
      push_i32("deepseek41.attention.indexer.candidate_source_layer", cfg.candidate_source_layer_id);
      push_u32("deepseek41.attention.indexer.candidate_top_k_blocks", static_cast<uint32_t>(cfg.candidate_topk_blocks));
      push_u32("deepseek41.attention.indexer.candidate_block_size", static_cast<uint32_t>(cfg.candidate_block_size));

      const bool is_ple = (cfg.schema_kind == GgufSchemaKind::SchemaB_Ple);
      if (is_ple) {
        push_i32_arr("deepseek41.ple.layers", cfg.engram_layer_ids);
        push_u32("deepseek41.ple.ngram_size", static_cast<uint32_t>(cfg.engram_max_ngram_size));
        push_u32("deepseek41.ple.heads_per_ngram", static_cast<uint32_t>(cfg.engram_n_heads));
        push_u32("deepseek41.embedding_length_per_layer_input", static_cast<uint32_t>(cfg.engram_head_dim));
        push_i64_arr("deepseek41.ple.layer_multipliers", cfg.gguf_engram_multipliers);
        std::vector<uint64_t> off_u64(cfg.gguf_engram_offsets.begin(), cfg.gguf_engram_offsets.end());
        std::vector<uint64_t> prm_u64(cfg.gguf_engram_primes.begin(), cfg.gguf_engram_primes.end());
        push_u64_arr("deepseek41.ple.head_offsets", off_u64);
        push_u64_arr("deepseek41.ple.head_vocab_sizes", prm_u64);
      } else {
        push_i32_arr("deepseek41.engram.layer_ids", cfg.engram_layer_ids);
        push_u32("deepseek41.engram.max_ngram_size", static_cast<uint32_t>(cfg.engram_max_ngram_size));
        push_u32("deepseek41.engram.head_count", static_cast<uint32_t>(cfg.engram_n_heads));
        push_u32("deepseek41.engram.key_length", static_cast<uint32_t>(cfg.engram_head_dim));
        push_u64_arr("deepseek41.engram.num_embeddings", cfg.engram_num_embeddings);
        push_i64_arr("deepseek41.engram.multipliers", cfg.gguf_engram_multipliers);
        push_i64_arr("deepseek41.engram.offsets", cfg.gguf_engram_offsets);
        push_i64_arr("deepseek41.engram.primes", cfg.gguf_engram_primes);
      }
      push_u32("deepseek41.engram.pad_token_id", static_cast<uint32_t>(cfg.engram_pad_token_id));
      push_i32_arr("deepseek41.engram.token_map", cfg.gguf_engram_token_map);

      std::vector<std::string> tokens(static_cast<size_t>(cfg.vocab_size));
      for (int32_t v = 0; v < cfg.vocab_size; ++v) tokens[v] = "tok_" + std::to_string(v);
      push_str_arr("tokenizer.ggml.tokens", tokens);
      push_u32("tokenizer.ggml.bos_token_id", static_cast<uint32_t>(cfg.bos_token_id));
      push_u32("tokenizer.ggml.eos_token_id", static_cast<uint32_t>(cfg.eos_token_id));
      push_u32("tokenizer.ggml.padding_token_id", static_cast<uint32_t>(cfg.pad_token_id));
    } else {
      GgufKvWriterItem it;
      it.key = "general.alignment";
      it.kind = GgufKvWriterItem::U32;
      it.u32 = 32U;
      kvs.push_back(std::move(it));
    }
    if (num_shards > 1) {
      GgufKvWriterItem sno{"split.no", GgufKvWriterItem::U16};
      sno.u16 = static_cast<uint16_t>(sh);
      GgufKvWriterItem scnt{"split.count", GgufKvWriterItem::U16};
      scnt.u16 = static_cast<uint16_t>(num_shards);
      GgufKvWriterItem stot{"split.tensors.count", GgufKvWriterItem::I32};
      stot.i32 = static_cast<int32_t>(total_t);
      kvs.push_back(sno);
      kvs.push_back(scnt);
      kvs.push_back(stot);
    }

    const int fd = ::open(sh_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) return fail_msg(err, "Cannot create synthetic shard: " + sh_path.string());

    RawFileWriter w(fd);
    static constexpr std::array<char, 4> kGgufMagic = {'G', 'G', 'U', 'F'};
    const uint32_t gver = 3U;
    const uint64_t sh_nt = sh_blobs.size();
    const uint64_t sh_nkv = kvs.size();
    bool ok = w.write_bytes(kGgufMagic.data(), 4, err) &&
              w.write_val(gver, err) &&
              w.write_val(sh_nt, err) &&
              w.write_val(sh_nkv, err);
    for (size_t i = 0; ok && i < kvs.size(); ++i) ok = kvs[i].write(w, err);
    for (size_t i = 0; ok && i < sh_blobs.size(); ++i) {
      const auto* b = sh_blobs[i];
      const uint32_t nd = static_cast<uint32_t>(b->dims.size());
      const uint32_t tt = static_cast<uint32_t>(b->type);
      ok = w.write_gguf_str(b->name, err) && w.write_val(nd, err) &&
           w.write_bytes(b->dims.data(), nd * sizeof(uint64_t), err) &&
           w.write_val(tt, err) && w.write_val(b->rel_offset, err);
    }
    if (ok) ok = w.pad_to(32ULL, err);
    for (size_t i = 0; ok && i < sh_blobs.size(); ++i) {
      const auto* b = sh_blobs[i];
      ok = w.write_bytes(b->raw.data(), b->raw.size(), err) && w.pad_to(32ULL, err);
    }
    if (ok && ::fsync(fd) != 0) ok = fail_msg(err, "fsync failed");
    ::close(fd);
    if (!ok) return false;

    std::string hex;
    if (!sha256_file(sh_path.string(), &hex, err)) return false;
    ExpectedShardPin sp;
    sp.filename = fname;
    sp.bytes = static_cast<uint64_t>(std::filesystem::file_size(sh_path));
    sp.sha256 = hex;
    pin.shards.push_back(std::move(sp));
  }

  GgufPack loaded;
  if (!load_verified_gguf_pack(shard_paths[0], pin, &loaded, err)) return false;
  if (out_pin) *out_pin = std::move(pin);
  if (out_verified_pack) *out_verified_pack = std::move(loaded);
  return true;
}

bool run_synthetic_full_model_cpu_oracle(const GgufPack& pack,
                                         std::span<const int32_t> token_ids,
                                         std::span<const uint8_t> token_mask,
                                         std::span<const int32_t> capture_positions,
                                         bool fp32_warp_sim,
                                         int num_threads,
                                         std::vector<float>* out_logits_per_capture,
                                         std::vector<float>* out_final_collapsed,
                                         std::string* err) {
  if (!out_logits_per_capture) return fail_msg(err, "run_synthetic_full_model_cpu_oracle: null logits output");
  if (token_ids.empty()) return fail_msg(err, "empty token_ids");

  const auto& cfg = pack.config;
  if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram && cfg.engram_layer_ids.size() > 1) {
    return fail_msg(err,
                    "run_synthetic_full_model_cpu_oracle supports <= 1 Schema A Engram layer "
                    "(DeepSeekBlockBundleHost holds one sparse engram_embd table)");
  }
  DeepSeekBlockBundleHost bundle;
  bundle.pack_id = "oracle";
  bundle.source_weight_manifest_sha256 = pack.weight_manifest_sha256;
  bundle.header_and_size_pins_verified = pack.verified_pack;
  bundle.shard_digests_verified = pack.shard_digests_verified;
  bundle.cfg = cfg;
  bundle.token_ids.assign(token_ids.begin(), token_ids.end());
  bundle.engram_mask.assign(token_ids.size(), 1U);
  for (size_t i = 0; i < std::min(token_mask.size(), token_ids.size()); ++i) {
    bundle.engram_mask[i] = token_mask[i];
  }

  EngramHashSession ehs;
  if (!ehs.init_from_config(cfg, err)) return false;
  if (!ehs.step(bundle.token_ids.data(), bundle.engram_mask.data(), bundle.token_ids.size(),
                &bundle.engram_hashes_flat, err)) {
    return false;
  }

  // Build sparse token_embd slice for active token IDs.
  {
    const GgufTensorInfo* te = pack.find_tensor("token_embd.weight");
    if (!te || te->dims.size() != 2) return fail_msg(err, "oracle missing token_embd.weight");
    std::vector<int64_t> uniq(bundle.token_ids.begin(), bundle.token_ids.end());
    std::sort(uniq.begin(), uniq.end());
    uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
    bundle.token_embd.name = "token_embd.weight";
    bundle.token_embd.ggml_type = te->type;
    bundle.token_embd.row_dim = static_cast<int64_t>(te->dims[0]);
    bundle.token_embd.row_ids = uniq;
    const uint64_t rb = bundle.token_embd.row_bytes();
    bundle.token_embd.raw_rows.resize(uniq.size() * static_cast<size_t>(rb));
    std::vector<uint8_t> tmp;
    for (size_t i = 0; i < uniq.size(); ++i) {
      if (!read_gguf_tensor_slice_open_fd(pack, "token_embd.weight",
                                          static_cast<uint64_t>(uniq[i]) * rb, rb, &tmp, err)) {
        return false;
      }
      std::memcpy(bundle.token_embd.raw_rows.data() + i * static_cast<size_t>(rb), tmp.data(), static_cast<size_t>(rb));
    }
  }

  DeepSeekTieredHostStore store;
  {
    DeepSeekPlacementOptions opts;
    if (!store.init(pack, opts, /*require_verified_pack=*/false, err)) return false;
  }

  // Build sparse engram_embd slice using DeepSeekTieredHostStore mmap.
  {

    std::vector<int64_t> uniq_eg;
    const int cols = ehs.cols_per_layer();
    const int num_eg = ehs.num_layers();
    for (size_t t = 0; t < bundle.token_ids.size(); ++t) {
      if (bundle.engram_mask[t] == 0) continue;
      for (int s = 0; s < num_eg; ++s) {
        for (int c = 0; c < cols; ++c) {
          const int64_t rid = bundle.engram_hashes_flat[(t * num_eg + s) * cols + c];
          if (rid >= 0) uniq_eg.push_back(rid);
        }
      }
    }
    std::sort(uniq_eg.begin(), uniq_eg.end());
    uniq_eg.erase(std::unique(uniq_eg.begin(), uniq_eg.end()), uniq_eg.end());
    bundle.engram_embd.name = "engram_embd";
    bundle.engram_embd.row_dim = cfg.engram_head_dim;
    bundle.engram_embd.row_ids = uniq_eg;
    if (!uniq_eg.empty()) {
      uint64_t rb = 0, maj = 0, minf = 0;
      GgmlType eg_t = GgmlType::Q8_0;
      if (!store.gather_engram_rows_raw(0, uniq_eg, &bundle.engram_embd.raw_rows, &rb, &eg_t, &maj, &minf, err)) {
        return false;
      }
      bundle.engram_embd.ggml_type = eg_t;
    }
  }

  bundle.layers.resize(static_cast<size_t>(cfg.num_hidden_layers));
  for (int32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    auto& lw = bundle.layers[static_cast<size_t>(l)];
    lw.layer_idx = l;
    lw.compress_ratio = (static_cast<size_t>(l) < cfg.compress_ratios.size()) ? cfg.compress_ratios[l] : 0;
    lw.is_kv_source = cfg.is_kv_source_layer(l);
    lw.is_index_source = cfg.is_index_source_layer(l);
    lw.has_engram = cfg.is_engram_layer(l);
    lw.schema_kind = cfg.schema_kind;

    if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_norm.weight"), &lw.attn_norm, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_q_a.weight"), &lw.attn_q_a, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_q_a_norm.weight"), &lw.attn_q_a_norm, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_q_b.weight"), &lw.attn_q_b, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_kv.weight"), &lw.attn_kv, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_kv_a_norm.weight"), &lw.attn_kv_a_norm, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_sinks.weight"), &lw.attn_sinks, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_output_a.weight"), &lw.attn_output_a, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_output_b.weight"), &lw.attn_output_b, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_attn_fn.weight"), &lw.hc_attn_fn, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_attn_base.weight"), &lw.hc_attn_base, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_attn_scale.weight"), &lw.hc_attn_scale, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_ffn_fn.weight"), &lw.hc_ffn_fn, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_ffn_base.weight"), &lw.hc_ffn_base, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "hc_ffn_scale.weight"), &lw.hc_ffn_scale, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_norm.weight"), &lw.ffn_norm, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_gate_inp.weight"), &lw.ffn_gate_inp, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "exp_probs_b.bias"), &lw.ffn_exp_probs_b, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_gate_shexp.weight"), &lw.ffn_gate_shexp, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_up_shexp.weight"), &lw.ffn_up_shexp, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_down_shexp.weight"), &lw.ffn_down_shexp, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_gate_exps.weight"), &lw.ffn_gate_exps, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_up_exps.weight"), &lw.ffn_up_exps, err) ||
        !read_tensor_slice_from_pack(store, pack, blk_name(l, "ffn_down_exps.weight"), &lw.ffn_down_exps, err)) {
      return false;
    }
    if (lw.is_kv_source) {
      if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_compressor_norm.weight"), &lw.attn_compressor_norm, err) ||
          !read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_compressor_kv.weight"), &lw.attn_compressor_kv, err) ||
          !read_tensor_slice_from_pack(store, pack, blk_name(l, "indexer.k_norm.weight"), &lw.indexer_k_norm, err) ||
          !read_tensor_slice_from_pack(store, pack, blk_name(l, "indexer.attn_k.weight"), &lw.indexer_attn_k, err)) {
        return false;
      }
      if (lw.compress_ratio > 1) {
        if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "attn_compressor_gate.weight"), &lw.attn_compressor_gate, err)) {
          return false;
        }
      }
    }
    if (lw.is_index_source) {
      if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "indexer.attn_q_b.weight"), &lw.indexer_attn_q_b, err) ||
          !read_tensor_slice_from_pack(store, pack, blk_name(l, "indexer.proj.weight"), &lw.indexer_proj, err)) {
        return false;
      }
    }
    if (lw.has_engram) {
      if (cfg.schema_kind == GgufSchemaKind::SchemaA_Engram) {
        if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "engram_wkv.weight"), &lw.engram_wkv, err) ||
            !read_tensor_slice_from_pack(store, pack, blk_name(l, "engram_q.weight"), &lw.engram_q, err) ||
            !read_tensor_slice_from_pack(store, pack, blk_name(l, "engram_k.weight"), &lw.engram_k, err)) {
          return false;
        }
      } else {
        if (!read_tensor_slice_from_pack(store, pack, blk_name(l, "engram_kv.weight"), &lw.engram_wkv, err) ||
            !read_tensor_slice_from_pack(store, pack, blk_name(l, "engram_gate.weight"), &lw.engram_gate, err)) {
          return false;
        }
      }
    }
  }

  DeepSeekBlockRunOutput block_out;
  if (!run_deepseek_blocks_cpu(bundle, /*use_stepwise=*/false, fp32_warp_sim, num_threads, &block_out, err)) {
    return false;
  }
  if (out_final_collapsed) *out_final_collapsed = block_out.final_collapsed;

  DeepSeekTensorSlice out_norm_slice, out_w_slice;
  if (!read_tensor_slice_from_pack(store, pack, "output_norm.weight", &out_norm_slice, err) ||
      !read_tensor_slice_from_pack(store, pack, "output.weight", &out_w_slice, err)) {
    return false;
  }
  std::vector<float> out_norm_f32;
  if (!out_norm_slice.dequantize_all(&out_norm_f32, err)) return false;

  const int32_t H = cfg.hidden_size;
  const int32_t V = cfg.vocab_size;
  const int32_t T = static_cast<int32_t>(token_ids.size());
  out_logits_per_capture->assign(capture_positions.size() * static_cast<size_t>(V), 0.0f);

  std::vector<float> normed(static_cast<size_t>(H));
  std::vector<float> row_f32(static_cast<size_t>(H));
  for (size_t c = 0; c < capture_positions.size(); ++c) {
    const int32_t pos = capture_positions[c];
    if (pos < 0 || pos >= T) return fail_msg(err, "capture_position out of range");
    rmsnorm_ref(block_out.final_collapsed.data() + static_cast<size_t>(pos) * H,
                out_norm_f32.data(), H, cfg.rms_norm_eps, normed.data());
    float* dst = out_logits_per_capture->data() + c * static_cast<size_t>(V);
    if (fp32_warp_sim) {
      if (!simulate_warp_f32_ggml_linear(normed.data(), out_w_slice, 1, dst, err)) return false;
    } else {
      for (int32_t v = 0; v < V; ++v) {
        if (!out_w_slice.dequantize_row(v, row_f32.data(), err)) return false;
        double acc = 0.0;
        for (int32_t i = 0; i < H; ++i) {
          acc += static_cast<double>(normed[i]) * static_cast<double>(row_f32[i]);
        }
        dst[v] = static_cast<float>(acc);
      }
    }
  }
  return true;
}

}  // namespace ingine::model::deepseek

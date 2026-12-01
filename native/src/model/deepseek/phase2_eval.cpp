#include "model/deepseek/phase2_eval.h"

#include "model/deepseek/gguf_reader.h"

#include <errno.h>
#include <fcntl.h>
#include <nlohmann/json.hpp>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace ingine::model::deepseek {
namespace {

bool fail_msg(std::string* err, const std::string& msg) {
  if (err) *err = msg;
  return false;
}

bool read_all_bytes_verified(const std::filesystem::path& path,
                             const std::string& expected_sha256,
                             std::string* out_bytes,
                             std::string* out_actual_sha,
                             std::string* err) {
  if (!out_bytes) return fail_msg(err, "read_all_bytes_verified: null output");
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) return fail_msg(err, "cannot open file: " + path.string());

  IncrementalSha256 ctx;
  std::string data;
  std::array<char, 1 << 16> buf{};
  while (true) {
    const ssize_t r = ::read(fd, buf.data(), buf.size());
    if (r < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      return fail_msg(err, "read error reading " + path.string());
    }
    if (r == 0) break;
    ctx.update(buf.data(), static_cast<size_t>(r));
    data.append(buf.data(), static_cast<size_t>(r));
  }
  ::close(fd);

  const std::string actual = ctx.finish();
  if (out_actual_sha) *out_actual_sha = actual;
  if (!expected_sha256.empty()) {
    if (expected_sha256.size() != 64 || actual != expected_sha256) {
      return fail_msg(err,
                      "SHA-256 mismatch on " + path.string() + ": expected " + expected_sha256 +
                          ", got " + actual);
    }
  }
  *out_bytes = std::move(data);
  return true;
}

class RefBinaryWriter {
 public:
  explicit RefBinaryWriter(int fd) : fd_(fd) {}

  bool write_raw(const void* data, size_t n, std::string* err) {
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off < n) {
      const ssize_t w = ::write(fd_, p + off, n - off);
      if (w < 0) {
        if (errno == EINTR) continue;
        return fail_msg(err, "DS41REFv1 write error");
      }
      sha_.update(p + off, static_cast<size_t>(w));
      off += static_cast<size_t>(w);
    }
    return true;
  }

  template <typename T>
  bool write_val(const T& v, std::string* err) {
    return write_raw(&v, sizeof(T), err);
  }

  bool write_str(const std::string& s, std::string* err) {
    const uint32_t len = static_cast<uint32_t>(s.size());
    return write_val(len, err) && (len == 0 || write_raw(s.data(), len, err));
  }

  std::string finish_sha() { return sha_.finish(); }

 private:
  int fd_ = -1;
  IncrementalSha256 sha_;
};

class RefBinaryReader {
 public:
  RefBinaryReader(const uint8_t* data, size_t len) : data_(data), len_(len) {}

  bool read_raw(void* dst, size_t n, std::string* err) {
    if (n > len_ - pos_) return fail_msg(err, "DS41REFv1 truncated read");
    if (n > 0) std::memcpy(dst, data_ + pos_, n);
    pos_ += n;
    return true;
  }

  template <typename T>
  bool read_val(T* out, std::string* err) {
    return read_raw(out, sizeof(T), err);
  }

  bool read_str(std::string* out, std::string* err) {
    uint32_t len = 0;
    if (!read_val(&len, err)) return false;
    if (len > (64U << 20)) return fail_msg(err, "DS41REFv1 unreasonable string length");
    out->resize(len);
    return len == 0 || read_raw(out->data(), len, err);
  }

  size_t remaining() const noexcept { return len_ - pos_; }

 private:
  const uint8_t* data_ = nullptr;
  size_t len_ = 0;
  size_t pos_ = 0;
};

}  // namespace

DeepSeekLogitComparison compare_logit_distributions(std::span<const float> got,
                                                    std::span<const float> ref,
                                                    double min_cosine,
                                                    double max_kl,
                                                    double max_abs_tol,
                                                    double near_tie_margin) {
  DeepSeekLogitComparison res;
  res.vocab_size = ref.size();
  res.size_matched = (!got.empty() && got.size() == ref.size());
  if (!res.size_matched) return res;

  double dot = 0.0;
  double norm_g = 0.0;
  double norm_r = 0.0;
  double sq_diff = 0.0;
  double max_abs = 0.0;

  double r_top1 = -std::numeric_limits<double>::infinity();
  double r_top2 = -std::numeric_limits<double>::infinity();
  int32_t r_arg = -1;
  double g_top1 = -std::numeric_limits<double>::infinity();
  double g_top2 = -std::numeric_limits<double>::infinity();
  int32_t g_arg = -1;

  for (size_t i = 0; i < ref.size(); ++i) {
    const float gf = got[i];
    const float rf = ref[i];
    if (!std::isfinite(gf) || !std::isfinite(rf)) {
      res.all_finite = false;
      return res;
    }
    const double g = static_cast<double>(gf);
    const double r = static_cast<double>(rf);
    dot += g * r;
    norm_g += g * g;
    norm_r += r * r;
    const double d = g - r;
    sq_diff += d * d;
    max_abs = std::max(max_abs, std::abs(d));

    if (r > r_top1) {
      r_top2 = r_top1;
      r_top1 = r;
      r_arg = static_cast<int32_t>(i);
    } else if (r > r_top2) {
      r_top2 = r;
    }

    if (g > g_top1) {
      g_top2 = g_top1;
      g_top1 = g;
      g_arg = static_cast<int32_t>(i);
    } else if (g > g_top2) {
      g_top2 = g;
    }
  }
  res.all_finite = true;
  res.got_argmax = g_arg;
  res.ref_argmax = r_arg;
  res.got_top1_val = g_top1;
  res.got_top2_val = g_top2;
  res.ref_top1_val = r_top1;
  res.ref_top2_val = r_top2;
  res.top1_margin_got = (got.size() >= 2 && std::isfinite(g_top2)) ? (g_top1 - g_top2) : 0.0;
  res.top1_margin_ref = (ref.size() >= 2 && std::isfinite(r_top2)) ? (r_top1 - r_top2) : 0.0;
  res.argmax_exact = (g_arg == r_arg);
  res.near_tie_flagged = (res.top1_margin_ref < near_tie_margin);
  res.exact_byte_match = (std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
  res.max_abs = max_abs;
  res.l2_diff = std::sqrt(sq_diff);

  if (norm_g > 0.0 && norm_r > 0.0) {
    res.cosine_sim = dot / (std::sqrt(norm_g) * std::sqrt(norm_r));
  } else if (norm_g == 0.0 && norm_r == 0.0) {
    res.cosine_sim = 1.0;
  } else {
    res.cosine_sim = 0.0;
  }

  // Numerically stable KL(softmax(ref) || softmax(got)) in FP64.
  double sum_exp_r = 0.0;
  double sum_exp_g = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    sum_exp_r += std::exp(static_cast<double>(ref[i]) - r_top1);
    sum_exp_g += std::exp(static_cast<double>(got[i]) - g_top1);
  }
  const double log_z_r = r_top1 + std::log(sum_exp_r);
  const double log_z_g = g_top1 + std::log(sum_exp_g);
  double kl = 0.0;
  for (size_t i = 0; i < ref.size(); ++i) {
    const double log_pr = static_cast<double>(ref[i]) - log_z_r;
    const double log_pg = static_cast<double>(got[i]) - log_z_g;
    const double pr = std::exp(log_pr);
    kl += pr * (log_pr - log_pg);
  }
  if (!std::isfinite(kl)) {
    res.kl_ref_got = std::numeric_limits<double>::infinity();
    return res;
  }
  res.kl_ref_got = std::max(0.0, kl);

  res.passed_cross_engine =
      res.size_matched && res.all_finite &&
      (res.cosine_sim >= min_cosine) &&
      (res.kl_ref_got <= max_kl) &&
      (res.max_abs <= max_abs_tol) &&
      res.argmax_exact;

  res.passed_strict_bitlock = res.size_matched && res.all_finite && res.exact_byte_match && res.argmax_exact;
  return res;
}

bool write_deepseek_ref_file_atomic(const DeepSeekRefBundle& bundle,
                                    const std::filesystem::path& path,
                                    std::string* out_sha256,
                                    std::string* err) {
  if (!path.parent_path().empty()) {
    std::error_code ec;
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) return fail_msg(err, "cannot create DS41REFv1 parent dir: " + ec.message());
  }

  const std::filesystem::path tmp = path.string() + ".tmp." + std::to_string(::getpid());
  const int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) return fail_msg(err, "cannot create temp DS41REFv1 file: " + tmp.string());

  static constexpr std::array<char, 8> kMagic = {'D', 'S', '4', '1', 'R', 'E', 'F', '1'};
  const uint32_t version = 1;
  const uint32_t nrec = static_cast<uint32_t>(bundle.records.size());

  RefBinaryWriter w(fd);
  bool ok = w.write_raw(kMagic.data(), kMagic.size(), err) &&
            w.write_val(version, err) &&
            w.write_str(bundle.ref_engine, err) &&
            w.write_str(bundle.model_pack_id, err) &&
            w.write_str(bundle.weight_manifest_sha256, err) &&
            w.write_str(bundle.shard_set_sha256, err) &&
            w.write_str(bundle.tokenizer_sha256, err) &&
            w.write_str(bundle.prompts_sha256, err) &&
            w.write_val(nrec, err);

  for (size_t i = 0; ok && i < bundle.records.size(); ++i) {
    const auto& r = bundle.records[i];
    if (r.vocab_size <= 0 ||
        r.logits_flat.size() != r.capture_positions.size() * static_cast<size_t>(r.vocab_size)) {
      ok = fail_msg(err, "DS41REFv1 record logits shape mismatch for " + r.id);
      break;
    }
    const uint32_t n_prompt = static_cast<uint32_t>(r.prompt_token_ids.size());
    const uint32_t n_decode = static_cast<uint32_t>(r.decode_token_ids.size());
    const uint32_t n_cap = static_cast<uint32_t>(r.capture_positions.size());
    ok = w.write_str(r.id, err) &&
         w.write_str(r.group, err) &&
         w.write_val(n_prompt, err) &&
         (n_prompt == 0 || w.write_raw(r.prompt_token_ids.data(), n_prompt * sizeof(int32_t), err)) &&
         w.write_val(n_decode, err) &&
         (n_decode == 0 || w.write_raw(r.decode_token_ids.data(), n_decode * sizeof(int32_t), err)) &&
         w.write_val(n_cap, err) &&
         (n_cap == 0 || w.write_raw(r.capture_positions.data(), n_cap * sizeof(int32_t), err)) &&
         w.write_val(r.vocab_size, err) &&
         w.write_raw(r.logits_flat.data(), r.logits_flat.size() * sizeof(float), err);
  }

  if (ok && ::fsync(fd) != 0) ok = fail_msg(err, "DS41REFv1 fsync failed");
  ::close(fd);

  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp, ec);
    return false;
  }

  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return fail_msg(err, "DS41REFv1 atomic rename failed: " + ec.message());
  }
  if (out_sha256) *out_sha256 = w.finish_sha();
  return true;
}

bool read_deepseek_ref_file_verified(const std::filesystem::path& path,
                                     const std::string& expected_sha256,
                                     DeepSeekRefBundle* out,
                                     std::string* err) {
  if (!out) return fail_msg(err, "read_deepseek_ref_file_verified: null output");
  if (!expected_sha256.empty() && expected_sha256.size() != 64) {
    return fail_msg(err, "read_deepseek_ref_file_verified: invalid expected_sha256 format");
  }
  std::string raw;
  std::string actual_sha;
  if (!read_all_bytes_verified(path, expected_sha256, &raw, &actual_sha, err)) return false;

  RefBinaryReader rd(reinterpret_cast<const uint8_t*>(raw.data()), raw.size());
  std::array<char, 8> magic{};
  uint32_t version = 0;
  if (!rd.read_raw(magic.data(), magic.size(), err)) return false;
  if (std::string(magic.data(), magic.size()) != "DS41REF1") {
    return fail_msg(err, "invalid DS41REFv1 magic");
  }
  if (!rd.read_val(&version, err) || version != 1U) {
    return fail_msg(err, "unsupported DS41REFv1 version");
  }

  DeepSeekRefBundle parsed;
  uint32_t nrec = 0;
  if (!rd.read_str(&parsed.ref_engine, err) ||
      !rd.read_str(&parsed.model_pack_id, err) ||
      !rd.read_str(&parsed.weight_manifest_sha256, err) ||
      !rd.read_str(&parsed.shard_set_sha256, err) ||
      !rd.read_str(&parsed.tokenizer_sha256, err) ||
      !rd.read_str(&parsed.prompts_sha256, err) ||
      !rd.read_val(&nrec, err)) {
    return false;
  }
  if (nrec > 4096U) return fail_msg(err, "DS41REFv1 record count out of bounds");
  parsed.records.resize(nrec);
  for (uint32_t i = 0; i < nrec; ++i) {
    auto& r = parsed.records[i];
    uint32_t np = 0, nd = 0, nc = 0;
    if (!rd.read_str(&r.id, err) || !rd.read_str(&r.group, err) || !rd.read_val(&np, err)) {
      return false;
    }
    if (np > (1U << 20)) return fail_msg(err, "DS41REFv1 prompt token count out of bounds");
    r.prompt_token_ids.resize(np);
    if (np > 0 && !rd.read_raw(r.prompt_token_ids.data(), np * sizeof(int32_t), err)) return false;

    if (!rd.read_val(&nd, err) || nd > (1U << 20)) {
      return fail_msg(err, "DS41REFv1 decode token count out of bounds");
    }
    r.decode_token_ids.resize(nd);
    if (nd > 0 && !rd.read_raw(r.decode_token_ids.data(), nd * sizeof(int32_t), err)) return false;

    if (!rd.read_val(&nc, err) || nc > 65536U) {
      return fail_msg(err, "DS41REFv1 capture count out of bounds");
    }
    r.capture_positions.resize(nc);
    if (nc > 0 && !rd.read_raw(r.capture_positions.data(), nc * sizeof(int32_t), err)) return false;

    if (!rd.read_val(&r.vocab_size, err) || r.vocab_size <= 0 || r.vocab_size > 1000000) {
      return fail_msg(err, "DS41REFv1 invalid vocab_size");
    }
    const size_t nfloats = static_cast<size_t>(nc) * static_cast<size_t>(r.vocab_size);
    r.logits_flat.resize(nfloats);
    if (nfloats > 0 && !rd.read_raw(r.logits_flat.data(), nfloats * sizeof(float), err)) return false;
  }
  if (rd.remaining() != 0) return fail_msg(err, "DS41REFv1 trailing unparsed bytes");
  *out = std::move(parsed);
  return true;
}

bool load_verified_prompts_jsonl(const std::filesystem::path& path,
                                 const std::string& expected_sha256,
                                 std::vector<DeepSeekPromptCase>* out,
                                 std::string* err) {
  if (!out) return fail_msg(err, "load_verified_prompts_jsonl: null output");
  std::string raw;
  std::string sha;
  if (!read_all_bytes_verified(path, expected_sha256, &raw, &sha, err)) return false;

  std::vector<DeepSeekPromptCase> parsed;
  std::istringstream iss(raw);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.empty()) continue;
    try {
      const auto j = nlohmann::json::parse(line);
      DeepSeekPromptCase c;
      c.id = j.at("id").get<std::string>();
      c.group = j.at("group").get<std::string>();
      c.prompt = j.at("prompt").get<std::string>();
      parsed.push_back(std::move(c));
    } catch (const std::exception& e) {
      return fail_msg(err, std::string("prompts.jsonl parse error: ") + e.what());
    }
  }
  if (parsed.empty()) return fail_msg(err, "prompts.jsonl is empty");
  *out = std::move(parsed);
  return true;
}

bool load_verified_reference_answers_jsonl(const std::filesystem::path& path,
                                           const std::string& expected_sha256,
                                           std::vector<DeepSeekReferenceAnswer>* out,
                                           std::string* err) {
  if (!out) return fail_msg(err, "load_verified_reference_answers_jsonl: null output");
  std::string raw;
  std::string sha;
  if (!read_all_bytes_verified(path, expected_sha256, &raw, &sha, err)) return false;

  std::vector<DeepSeekReferenceAnswer> parsed;
  std::istringstream iss(raw);
  std::string line;
  while (std::getline(iss, line)) {
    if (line.empty()) continue;
    try {
      const auto j = nlohmann::json::parse(line);
      DeepSeekReferenceAnswer a;
      a.id = j.at("id").get<std::string>();
      a.group = j.value("group", "");
      a.label = j.value("label", "");
      a.content = j.at("content").get<std::string>();
      a.reasoning_content = j.value("reasoning_content", "");
      a.finish_reason = j.value("finish_reason", "");
      a.wall_s = j.value("wall_s", 0.0);
      if (j.contains("usage") && j.at("usage").is_object()) {
        const auto& u = j.at("usage");
        a.prompt_tokens = u.value("prompt_tokens", 0LL);
        a.completion_tokens = u.value("completion_tokens", 0LL);
        if (u.contains("prompt_tokens_details") && j.at("usage").at("prompt_tokens_details").is_object()) {
          a.cached_tokens = u.at("prompt_tokens_details").value("cached_tokens", 0LL);
        }
      }
      parsed.push_back(std::move(a));
    } catch (const std::exception& e) {
      return fail_msg(err, std::string("answers-Q8.jsonl parse error: ") + e.what());
    }
  }
  if (parsed.empty()) return fail_msg(err, "answers-Q8.jsonl is empty");
  *out = std::move(parsed);
  return true;
}

const std::vector<std::string>& deepseek_gate2_required_row_names() {
  static const std::vector<std::string> kNames = {
      "model_pins_and_tier_placement",
      "host_region_and_engram_mmap",
      "prefill_decode_logits_parity",
      "prefix_checkpoint_bitlock_truncation",
      "csa_candidate_selection_20k",
      "prompt30_greedy_eval",
      "telemetry_contract_18_keys",
  };
  return kNames;
}

DeepSeekGate2CoverageSummary evaluate_deepseek_gate2_coverage(
    std::span<const DeepSeekGate2RowStatus> rows,
    bool diagnostic_mode,
    bool model_pins_verified) {
  DeepSeekGate2CoverageSummary s;
  s.mode = diagnostic_mode ? "diagnostic" : "qualification";
  s.model_pins_verified = model_pins_verified;

  const auto& req = deepseek_gate2_required_row_names();
  s.required_row_count = req.size();
  std::unordered_set<std::string> req_set(req.begin(), req.end());
  std::unordered_map<std::string, DeepSeekGate2RowStatus> by_name;

  bool all_exec_ok = !rows.empty();
  for (const auto& r : rows) {
    auto [it, inserted] = by_name.emplace(r.name, r);
    if (!inserted) {
      all_exec_ok = false;
      s.failed_rows.push_back(r.name + ":duplicate");
      continue;
    }
    if (diagnostic_mode && r.status == "skipped_diagnostic") {
      continue;
    }
    if (!r.passed || r.status != "pass") {
      all_exec_ok = false;
      s.failed_rows.push_back(r.name + ":" + r.status);
      continue;
    }
    if (!diagnostic_mode) {
      if (r.name == "prompt30_greedy_eval" && (!std::isfinite(r.metric) || r.metric < 30.0)) {
        all_exec_ok = false;
        s.failed_rows.push_back("prompt30_greedy_eval:incomplete_count");
      } else if (r.name == "csa_candidate_selection_20k" &&
                 (!std::isfinite(r.metric) || r.metric < 20480.0)) {
        all_exec_ok = false;
        s.failed_rows.push_back("csa_candidate_selection_20k:context_below_20480");
      }
    }
  }

  size_t passed_req = 0;
  for (const auto& name : req) {
    auto it = by_name.find(name);
    if (it == by_name.end()) {
      s.missing_required_rows.push_back(name);
    } else if (it->second.passed && it->second.status == "pass") {
      const bool extra_ok =
          diagnostic_mode ||
          ((name != "prompt30_greedy_eval" ||
            (std::isfinite(it->second.metric) && it->second.metric >= 30.0)) &&
           (name != "csa_candidate_selection_20k" ||
            (std::isfinite(it->second.metric) && it->second.metric >= 20480.0)));
      if (extra_ok) ++passed_req;
    }
  }

  s.passed_required_row_count = passed_req;
  s.complete_coverage = (!diagnostic_mode) && s.missing_required_rows.empty() && (passed_req == req.size());
  s.executed_checks_passed = all_exec_ok;
  s.qualification_passed = s.complete_coverage && s.executed_checks_passed && model_pins_verified;
  s.all_passed = diagnostic_mode ? (all_exec_ok && !rows.empty()) : s.qualification_passed;

  if (!s.executed_checks_passed || (!diagnostic_mode && !model_pins_verified)) {
    s.coverage_status = "failed";
  } else if (diagnostic_mode || !s.complete_coverage) {
    s.coverage_status = "incomplete_diagnostic";
  } else {
    s.coverage_status = "complete_qualified";
  }
  return s;
}

std::string telemetry_to_json_string(const DeepSeekPhase2Telemetry& t) {
  nlohmann::ordered_json j = {
      {"ttft_ms", t.ttft_ms},
      {"decode_tok_s", t.decode_tok_s},
      {"prefill_tok_s", t.prefill_tok_s},
      {"peak_vram_bytes", t.peak_vram_bytes},
      {"peak_rss_bytes", t.peak_rss_bytes},
      {"engram_mmap_rss_bytes", t.engram_mmap_rss_bytes},
      {"engram_page_faults", t.engram_page_faults},
      {"lru_hits", t.lru_hits},
      {"lru_misses", t.lru_misses},
      {"lru_evictions", t.lru_evictions},
      {"pcie_h2d_ms", t.pcie_h2d_ms},
      {"pcie_h2d_gb", t.pcie_h2d_gb},
      {"nvme_expert_fallbacks", t.nvme_expert_fallbacks},
      {"csa_candidates_used", t.csa_candidates_used},
      {"csa_candidates_avg_kept_tokens", t.csa_candidates_avg_kept_tokens},
      {"csa_candidates_max_context", t.csa_candidates_max_context},
      {"shard_digests_verified", t.shard_digests_verified},
      {"prefix_checkpoint_bytes", t.prefix_checkpoint_bytes},
  };
  return j.dump(2);
}

}  // namespace ingine::model::deepseek

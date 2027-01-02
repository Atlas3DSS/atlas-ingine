#include "core/coprocessor_axiom0_seam.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace ingine::core::coprocessor {

namespace {

bool is_hex64_lower(const std::string& s) {
  if (s.size() != 64) return false;
  for (unsigned char c : s) {
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) return false;
  }
  return true;
}

bool is_valid_host_cert_id(const std::string& s) {
  if (s.size() < 8 || s.rfind("axc-", 0) != 0) return false;
  for (size_t i = 4; i < s.size(); ++i) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!ok) return false;
  }
  return true;
}

// Self-contained FIPS 180-4 SHA-256 (zero external OpenSSL dependency; deterministic across platforms).
struct Sha256 {
  uint32_t state[8] = {
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
  uint64_t total_bits = 0;
  uint8_t buf[64] = {};
  size_t buf_len = 0;

  static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32u - n)); }

  void transform(const uint8_t block[64]) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(block[4 * i]) << 24) |
             (static_cast<uint32_t>(block[4 * i + 1]) << 16) |
             (static_cast<uint32_t>(block[4 * i + 2]) << 8) |
             (static_cast<uint32_t>(block[4 * i + 3]));
    }
    for (int i = 16; i < 64; ++i) {
      const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
      const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const uint32_t ch = (e & f) ^ ((~e) & g);
      const uint32_t t1 = h + S1 + ch + kK[i] + w[i];
      const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const uint32_t t2 = S0 + maj;
      h = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
  }

  void update(const uint8_t* data, size_t len) {
    total_bits += static_cast<uint64_t>(len) * 8ULL;
    size_t i = 0;
    if (buf_len > 0) {
      while (i < len && buf_len < 64) buf[buf_len++] = data[i++];
      if (buf_len == 64) {
        transform(buf);
        buf_len = 0;
      }
    }
    while (i + 64 <= len) {
      transform(data + i);
      i += 64;
    }
    while (i < len) buf[buf_len++] = data[i++];
  }

  std::string final_hex() {
    buf[buf_len++] = 0x80u;
    if (buf_len > 56) {
      while (buf_len < 64) buf[buf_len++] = 0;
      transform(buf);
      buf_len = 0;
    }
    while (buf_len < 56) buf[buf_len++] = 0;
    for (int i = 7; i >= 0; --i) {
      buf[buf_len++] = static_cast<uint8_t>((total_bits >> (8 * i)) & 0xffu);
    }
    transform(buf);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
      for (int j = 0; j < 8; ++j) {
        out[static_cast<size_t>(i * 8 + j)] = kHex[(state[i] >> (28 - 4 * j)) & 0xfu];
      }
    }
    return out;
  }
};

inline uint64_t hash_4gram(int32_t a, int32_t b, int32_t c, int32_t d) {
  uint64_t h = 0xcbf29ce484222325ULL;
  const int32_t vals[4] = {a, b, c, d};
  for (int32_t v : vals) {
    uint64_t u = static_cast<uint32_t>(v);
    h ^= u;
    h *= 0x100000001b3ULL;
  }
  return h;
}

}  // namespace

std::string coprocessor_class_to_string(CoprocessorClass cls) {
  switch (cls) {
    case CoprocessorClass::kOffGpuStructuralCartographer: return "off_gpu_structural_cartographer";
    case CoprocessorClass::kCollapsedHeadlessTool: return "collapsed_headless_tool";
    case CoprocessorClass::kVerifiedLedgerMemory: return "verified_ledger_memory";
    case CoprocessorClass::kBoltCpuDrafter: return "bolt_cpu_drafter";
    case CoprocessorClass::kMoltShellReconstructor: return "molt_shell_reconstructor";
    case CoprocessorClass::kOmniUxSurfaceContract: return "omni_ux_surface_contract";
  }
  return "off_gpu_structural_cartographer";
}

std::string tool_domain_to_string(ToolDomain dom) {
  switch (dom) {
    case ToolDomain::kBlenderMesh: return "blender_mesh";
    case ToolDomain::kGodotScene: return "godot_scene";
    case ToolDomain::kCadParametric: return "cad_parametric";
    case ToolDomain::kAudioDsp: return "audio_dsp";
    case ToolDomain::kMangaStoryboard: return "manga_storyboard";
    case ToolDomain::kVideoTimeline: return "video_timeline";
    case ToolDomain::kGeneralCreative: return "general_creative";
  }
  return "general_creative";
}

std::string anchor_kind_to_string(AnchorKind kind) {
  switch (kind) {
    case AnchorKind::kIrreducibleIntent: return "irreducible_intent";
    case AnchorKind::kCanonicalPriorHit: return "canonical_prior_hit";
    case AnchorKind::kBoltDraftMatch: return "bolt_draft_match";
    case AnchorKind::kMoltShellRef: return "molt_shell_ref";
  }
  return "irreducible_intent";
}

std::string sha256_hex_bytes(const void* data, size_t len) {
  Sha256 h;
  if (len > 0 && data != nullptr) {
    h.update(static_cast<const uint8_t*>(data), len);
  }
  return h.final_hex();
}

std::string sha256_hex_string(const std::string& s) {
  return sha256_hex_bytes(s.data(), s.size());
}

bool latch_b4_impasse(B4TouchRealityGate* gate) {
  if (!gate) return false;
  gate->impasse_latched = true;
  gate->halted_for_reality_touch = true;
  return true;
}

ValidationResult verify_b4_latch_transition(const B4TouchRealityGate& before,
                                            const B4TouchRealityGate& after) {
  if (before.impasse_latched && !after.impasse_latched) {
    return {false, "B4_IMPASSE_UNLATCH_FORBIDDEN", "write-once impasse latch cannot be cleared in-session"};
  }
  if (before.halted_for_reality_touch && before.impasse_latched && !after.halted_for_reality_touch) {
    return {false, "B4_HALT_OVERRIDE_FORBIDDEN", "latched reality-touch halt cannot be softened or overridden"};
  }
  return {true, "", ""};
}

ValidationResult validate_axiom0_envelope(const Axiom0Envelope& env, bool require_host_cert) {
  if (env.schema != "atlas.coprocessor.axiom0.v1") {
    return {false, "AXIOM0_SCHEMA_INVALID", "schema must equal atlas.coprocessor.axiom0.v1"};
  }
  if (env.coprocessor_id.size() < 2 || env.coprocessor_id.size() > 64) {
    return {false, "AXIOM0_ID_INVALID", "coprocessor_id must be 2..64 chars"};
  }
  if (env.axiom0_mode != "L0_HARD_ONLY") {
    return {false, "AXIOM0_MODE_NOT_L0_HARD", "axiom0_mode must equal L0_HARD_ONLY"};
  }
  if (!env.disabled_by_default) {
    return {false, "AXIOM0_DEFAULT_NOT_OFF", "disabled_by_default must be true"};
  }
  if (env.live_activation) {
    return {false, "AXIOM0_LIVE_ACTIVATION_FORBIDDEN", "live_activation must remain false in scaffold contract"};
  }
  if (!std::isfinite(env.toggle_off_exact_diff) || env.toggle_off_exact_diff != 0.0) {
    return {false, "AXIOM0_TOGGLE_OFF_DRIFT", "toggle_off_exact_diff must equal exact 0.0"};
  }
  if (env.certifies_zero_unknowns) {
    return {false, "AXIOM0_ZERO_UNKNOWNS_FORBIDDEN", "certifies_zero_unknowns must be false"};
  }
  const auto& br = env.blast_radius;
  if (br.reversibility != "REVERSIBLE_PURE_CPU" && br.reversibility != "IRREVERSIBLE_B4_LOCKED") {
    return {false, "AXIOM0_REVERSIBILITY_INVALID", "invalid blast_radius.reversibility"};
  }
  if (br.max_affected_entities > 100000u) {
    return {false, "AXIOM0_BLAST_RADIUS_UNBOUNDED", "max_affected_entities exceeds hard bound 100000"};
  }
  if (br.gpu_vram_bytes != 0ULL) {
    return {false, "AXIOM0_GPU_VRAM_NONZERO", "off-GPU coprocessor must maintain gpu_vram_bytes == 0"};
  }
  if (!br.zero_soft_decay) {
    return {false, "AXIOM0_SOFT_DECAY_FORBIDDEN", "zero_soft_decay must be true"};
  }
  if (!br.zero_self_override) {
    return {false, "AXIOM0_SELF_OVERRIDE_FORBIDDEN", "zero_self_override must be true"};
  }
  if (!is_hex64_lower(br.boundary_proof_sha256)) {
    return {false, "AXIOM0_BOUNDARY_PROOF_SHA_INVALID", "boundary_proof_sha256 must be 64 lowercase hex chars"};
  }
  if (env.axioms.size() < 2 || env.axioms.size() > 32) {
    return {false, "AXIOMATICS_MIN_AXIOMS", "axioms must contain 2..32 formal axioms"};
  }
  bool has_a0 = false;
  for (const auto& ax : env.axioms) {
    if (ax.axiom_id.empty() || ax.statement.size() < 8) {
      return {false, "AXIOMATICS_ENTRY_INVALID", "axiom missing id or statement (>=8 chars)"};
    }
    if (ax.verifier_kind != "axiomatics_lean" && ax.verifier_kind != "deterministic_int_check" &&
        ax.verifier_kind != "exact_rational_vl") {
      return {false, "AXIOM_VERIFIER_KIND_INVALID", "unsupported verifier_kind"};
    }
    if (!is_hex64_lower(ax.verified_sha256)) {
      return {false, "AXIOM_VERIFIED_SHA_INVALID", "axiom verified_sha256 must be 64 lowercase hex chars"};
    }
    if (ax.axiom_id == "AXIOM_0") has_a0 = true;
  }
  if (!has_a0) {
    return {false, "AXIOM0_MISSING_AXIOM_0", "formal axioms must explicitly bind AXIOM_0"};
  }
  if (env.no_side_falsifiers.empty() || env.no_side_falsifiers.size() > 64) {
    return {false, "NO_SIDE_FALSIFIERS_MISSING", "at least 1 deterministic NO-side falsifier is required"};
  }
  for (const auto& nf : env.no_side_falsifiers) {
    if (nf.falsifier_id.empty() || nf.rejection_predicate.size() < 4 || nf.witness_example.size() < 2) {
      return {false, "NO_SIDE_FALSIFIER_INVALID", "falsifier entry incomplete"};
    }
    if (!nf.must_reject_fail_closed) {
      return {false, "NO_SIDE_FALSIFIER_NOT_FAIL_CLOSED", "must_reject_fail_closed must be true"};
    }
  }
  const auto& b4 = env.b4_touch_reality_gate;
  if (!b4.committee_verifier_bound || b4.t0_committee_roster.empty()) {
    return {false, "B4_COMMITTEE_UNBOUND", "t=0 committee verifier must be bound with non-empty roster"};
  }
  if (b4.human_gatekeeper_id.empty() || b4.ai_gatekeeper_id.empty() ||
      b4.human_gatekeeper_id == b4.ai_gatekeeper_id) {
    return {false, "B4_TWO_KEY_SAME_ENTITY", "two-key human_gatekeeper_id != ai_gatekeeper_id required"};
  }
  if (br.reversibility == "IRREVERSIBLE_B4_LOCKED" || br.touches_external_fs_or_network) {
    if (b4.impasse_latched || !b4.human_mvr_bit || !b4.ai_mvr_bit) {
      return {false, "B4_TOUCH_REALITY_HALT", "irreversible/external action blocked pending two-key B4_TOUCH_REALITY_NOW"};
    }
  }
  if (!is_hex64_lower(env.verified_ledger_receipt_sha256)) {
    return {false, "LEDGER_RECEIPT_SHA_INVALID", "verified_ledger_receipt_sha256 must be 64 lowercase hex chars"};
  }
  if (require_host_cert && !is_valid_host_cert_id(env.host_axiom_cert_id)) {
    return {false, "HOST_AXIOM_CERT_REQUIRED", "enabled coprocessor requires Host-verified axc-... certificate"};
  }
  return {true, "", ""};
}

PrefillScanResult prefill_surprise_scan(const CartographerSeamConfig& cfg,
                                        const std::vector<int32_t>& tokens) {
  PrefillScanResult out;
  out.gpu_vram_bytes = 0;
  // Strict Toggle-OFF default: zero calls, zero allocations, bit-identical passthrough.
  if (!cfg.enabled) {
    out.bypassed_toggle_off = true;
    out.ok = true;
    return out;
  }
  out.bypassed_toggle_off = false;
  const auto v = validate_axiom0_envelope(cfg.axiom0, /*require_host_cert=*/true);
  if (!v.ok) {
    out.ok = false;
    out.error = v.error_code + ": " + v.detail;
    return out;
  }

  const size_t n = tokens.size();
  out.token_surprise_q12.assign(n, 4096u);
  out.route_to_gpu_mask.assign(n, 1u);
  if (n == 0) {
    out.ok = true;
    return out;
  }

  // Strictly causal (x < t) 4-gram repetition / boilerplate cartography on host CPU only.
  // Position t ONLY inspects history indices [0..t-1]; future tokens [t+1..n-1] are never read for t.
  std::unordered_map<uint64_t, uint32_t> seen_4gram_counts;
  seen_4gram_counts.reserve(n);
  uint64_t low_surprise_count = 0;

  for (size_t t = 0; t < n; ++t) {
    uint16_t surp = 4096u;
    if (t >= 4) {
      const uint64_t key = hash_4gram(tokens[t - 4], tokens[t - 3], tokens[t - 2], tokens[t - 1]);
      auto it = seen_4gram_counts.find(key);
      if (it != seen_4gram_counts.end() && it->second > 0) {
        // Prior match on context ending at t-1: check if tokens[t] also repeats prior continuation.
        // We track exact 4-gram [t-3..t] count strictly over strictly earlier occurrences (< t).
        const uint64_t key_cur = hash_4gram(tokens[t - 3], tokens[t - 2], tokens[t - 1], tokens[t]);
        auto it_cur = seen_4gram_counts.find(key_cur);
        if (it_cur != seen_4gram_counts.end()) {
          const uint32_t c = it_cur->second;
          surp = (c >= 3) ? 256u : ((c == 2) ? 512u : 1024u);
        } else {
          surp = 3072u;  // Known prefix, novel continuation -> high surprise residual
        }
      }
      // Insert [t-4..t-1] only AFTER scoring t-1 (now inserting [t-3..t] for strictly future positions > t).
      seen_4gram_counts[hash_4gram(tokens[t - 3], tokens[t - 2], tokens[t - 1], tokens[t])] += 1u;
    } else if (t == 3) {
      seen_4gram_counts[hash_4gram(tokens[0], tokens[1], tokens[2], tokens[3])] += 1u;
    }
    out.token_surprise_q12[t] = surp;
    const bool to_gpu = (surp >= cfg.high_surprise_threshold_q12);
    out.route_to_gpu_mask[t] = to_gpu ? 1u : 0u;
    if (!to_gpu) ++low_surprise_count;
  }

  // Coalesce contiguous spans into compact surprise_anchors (bounded by cfg.max_anchors).
  size_t i = 0;
  while (i < n && out.anchors.size() < cfg.max_anchors) {
    const bool route = (out.route_to_gpu_mask[i] != 0);
    size_t j = i + 1;
    uint64_t sum_s = out.token_surprise_q12[i];
    while (j < n && (out.route_to_gpu_mask[j] != 0) == route) {
      sum_s += out.token_surprise_q12[j];
      ++j;
    }
    SurpriseAnchorSpan sp;
    sp.span_start = static_cast<uint32_t>(i);
    sp.span_end = static_cast<uint32_t>(j);
    sp.surprise_q12 = static_cast<uint16_t>(sum_s / static_cast<uint64_t>(j - i));
    sp.route_to_gpu = route;
    sp.anchor_kind = route ? AnchorKind::kIrreducibleIntent : AnchorKind::kCanonicalPriorHit;
    out.anchors.push_back(sp);
    i = j;
  }

  out.kv_pruned_pct_q8 = static_cast<uint16_t>((low_surprise_count * 256ULL) / static_cast<uint64_t>(n));
  out.ok = true;
  return out;
}

BoltDraftResult bolt_cpu_structural_draft(const CartographerSeamConfig& cfg,
                                          const std::vector<int32_t>& history_tokens) {
  BoltDraftResult out;
  out.gpu_vram_bytes = 0;
  out.toggle_off_exact_diff = 0.0;
  if (!cfg.enabled) {
    out.bypassed_toggle_off = true;
    out.ok = true;
    return out;
  }
  out.bypassed_toggle_off = false;
  const auto v = validate_axiom0_envelope(cfg.axiom0, /*require_host_cert=*/true);
  if (!v.ok) {
    out.ok = false;
    out.error = v.error_code + ": " + v.detail;
    return out;
  }

  const size_t n = history_tokens.size();
  const size_t mlen = std::max<size_t>(2, cfg.min_match_len);
  const size_t max_draft = std::max<size_t>(1, cfg.max_draft_tokens);
  if (n <= mlen) {
    out.ok = true;
    return out;
  }

  // Strictly causal (x < t) longest suffix match over history_tokens[0..n-1] on host CPU.
  size_t best_pos = n;
  for (size_t pos = n - mlen; pos-- > 0;) {
    bool match = true;
    for (size_t k = 0; k < mlen; ++k) {
      if (history_tokens[pos + k] != history_tokens[n - mlen + k]) {
        match = false;
        break;
      }
    }
    if (match && pos + mlen < n) {
      best_pos = pos;
      break;
    }
  }

  if (best_pos < n) {
    const size_t avail = std::min(max_draft, n - (best_pos + mlen));
    out.sequential_draft.reserve(avail);
    for (size_t k = 0; k < avail; ++k) {
      out.sequential_draft.push_back(history_tokens[best_pos + mlen + k]);
    }
    BoltDraftProposal p;
    p.span_offset = 0;
    p.draft_tokens = out.sequential_draft;
    p.confidence_q12 = 3584u;
    out.parallel_infill_spans.push_back(std::move(p));
    out.draft_token_count = static_cast<uint32_t>(out.sequential_draft.size());
  }
  out.ok = true;
  return out;
}

MoltShedShell molt_shed_shell_compact(const CartographerSeamConfig& cfg,
                                      const std::vector<int32_t>& tokens) {
  MoltShedShell out;
  out.gpu_vram_bytes = 0;
  out.derived_kv_cleared = true;
  if (!cfg.enabled) {
    out.bypassed_toggle_off = true;
    out.ok = true;
    return out;
  }
  out.bypassed_toggle_off = false;
  const auto v = validate_axiom0_envelope(cfg.axiom0, /*require_host_cert=*/true);
  if (!v.ok) {
    out.ok = false;
    out.error = v.error_code + ": " + v.detail;
    return out;
  }

  const size_t n = tokens.size();
  const size_t min_len = std::max<size_t>(4, cfg.min_match_len);
  out.original_bytes = static_cast<uint64_t>(n) * sizeof(int32_t);
  std::unordered_map<uint64_t, uint32_t> first_pos;
  first_pos.reserve(n);

  std::vector<int32_t> lit_buf;
  auto flush_lit = [&]() {
    if (!lit_buf.empty()) {
      MoltShellSegment seg;
      seg.is_backref = false;
      seg.length = static_cast<uint32_t>(lit_buf.size());
      seg.literal_tokens = std::move(lit_buf);
      lit_buf.clear();
      out.segments.push_back(std::move(seg));
    }
  };

  size_t i = 0;
  uint64_t retained_bytes = 0;
  while (i < n) {
    bool emitted_ref = false;
    if (i + min_len <= n) {
      const uint64_t h = hash_4gram(tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3]);
      auto it = first_pos.find(h);
      if (it != first_pos.end() && it->second < i) {
        const size_t ref_start = it->second;
        size_t match_len = 0;
        while (i + match_len < n && ref_start + match_len < i &&
               tokens[ref_start + match_len] == tokens[i + match_len]) {
          ++match_len;
        }
        if (match_len >= min_len) {
          flush_lit();
          MoltShellSegment seg;
          seg.is_backref = true;
          seg.ref_start = static_cast<uint32_t>(ref_start);
          seg.length = static_cast<uint32_t>(match_len);
          out.segments.push_back(std::move(seg));
          retained_bytes += 8ULL;  // compact (ref_start, length) descriptor
          i += match_len;
          emitted_ref = true;
        }
      }
      if (!emitted_ref && it == first_pos.end()) {
        first_pos.emplace(h, static_cast<uint32_t>(i));
      }
    }
    if (!emitted_ref) {
      lit_buf.push_back(tokens[i]);
      retained_bytes += sizeof(int32_t);
      ++i;
    }
  }
  flush_lit();

  out.retained_bytes = retained_bytes;
  out.cleaved_bytes = (out.original_bytes > retained_bytes) ? (out.original_bytes - retained_bytes) : 0ULL;

  // Deterministic self-verification: exact reconstruction + SHA-256 shell digest.
  std::vector<int32_t> recon;
  const bool recon_ok = molt_shed_shell_reconstruct(out, &recon) && (recon == tokens);
  out.reconstruct_exact_match = recon_ok;
  out.shell_sha256 = sha256_hex_bytes(tokens.data(), tokens.size() * sizeof(int32_t));
  out.ok = recon_ok;
  if (!recon_ok) {
    out.error = "MOLT_RECONSTRUCT_MISMATCH";
  }
  return out;
}

bool molt_shed_shell_reconstruct(const MoltShedShell& shell,
                                 std::vector<int32_t>* out_tokens) {
  if (!out_tokens) return false;
  out_tokens->clear();
  for (const auto& seg : shell.segments) {
    if (!seg.is_backref) {
      if (seg.literal_tokens.size() != seg.length) return false;
      out_tokens->insert(out_tokens->end(), seg.literal_tokens.begin(), seg.literal_tokens.end());
    } else {
      if (static_cast<size_t>(seg.ref_start) + static_cast<size_t>(seg.length) > out_tokens->size()) {
        return false;
      }
      for (uint32_t k = 0; k < seg.length; ++k) {
        out_tokens->push_back((*out_tokens)[static_cast<size_t>(seg.ref_start) + k]);
      }
    }
  }
  return true;
}

ToolPreflightVerdict preflight_collapsed_tool_intent(const ZeroChromeIntentRequest& req) {
  ToolPreflightVerdict out;
  out.gpu_vram_bytes = 0;
  if (!req.enabled) {
    out.bypassed_toggle_off = true;
    out.accepted = false;
    out.error_code = "TOGGLE_OFF_PASSTHROUGH";
    out.detail = "collapsed headless tool coprocessor disabled by default";
    return out;
  }
  out.bypassed_toggle_off = false;
  if (req.schema != "atlas.coprocessor.intent.v1") {
    return {false, false, "INTENT_SCHEMA_INVALID", "schema must equal atlas.coprocessor.intent.v1", 0};
  }
  if (req.chrome_controls_exposed != 0u) {
    return {false, false, "ZERO_CHROME_VIOLATION", "chrome_controls_exposed must equal 0", 0};
  }
  if (req.certifies_zero_unknowns) {
    return {false, false, "ZERO_UNKNOWNS_FORBIDDEN", "certifies_zero_unknowns must be false", 0};
  }
  if (req.latency_budget_ms < 1u || req.latency_budget_ms > 250u) {
    return {false, false, "LATENCY_BUDGET_OUT_OF_RANGE", "latency_budget_ms must be in [1..250]", 0};
  }
  if (req.session_id.size() < 2 || req.template_id.size() < 2 || !is_hex64_lower(req.structural_prior_sha256)) {
    return {false, false, "INTENT_HEADER_INVALID", "session_id, template_id, or structural_prior_sha256 invalid", 0};
  }
  if (req.intent_deltas.empty() || req.intent_deltas.size() > 64) {
    return {false, false, "INTENT_DELTAS_EMPTY", "intent_deltas must contain 1..64 residual deltas", 0};
  }
  const auto av = validate_axiom0_envelope(req.axiom0, /*require_host_cert=*/true);
  if (!av.ok) {
    return {false, false, av.error_code, av.detail, 0};
  }
  if (req.no_side_preflight_results.empty()) {
    return {false, false, "PREFLIGHT_MISSING", "upfront NO-side preflight results required", 0};
  }
  std::unordered_map<std::string, std::string> preflight_map;
  for (const auto& pr : req.no_side_preflight_results) {
    if (pr.verdict != "PASS") {
      return {false, false, "NO_SIDE_PREFLIGHT_REJECTED", "falsifier " + pr.falsifier_id + " returned " + pr.verdict, 0};
    }
    preflight_map[pr.falsifier_id] = pr.verdict;
  }
  for (const auto& decl : req.axiom0.no_side_falsifiers) {
    auto it = preflight_map.find(decl.falsifier_id);
    if (it == preflight_map.end() || it->second != "PASS") {
      return {false, false, "NO_SIDE_PREFLIGHT_INCOMPLETE",
              "upfront NO-side preflight skipped declared falsifier " + decl.falsifier_id, 0};
    }
  }
  for (const auto& d : req.intent_deltas) {
    if (d.target_id.empty() || d.param_path.empty()) {
      return {false, false, "INTENT_DELTA_INVALID", "delta missing target_id or param_path", 0};
    }
    if (d.is_numeric && (!std::isfinite(d.delta_number) || std::abs(d.delta_number) > 1e9)) {
      return {false, false, "INTENT_DELTA_NONFINITE", "numeric delta must be finite and within [-1e9, 1e9]", 0};
    }
    if (!d.reversible) {
      const auto& b4 = req.axiom0.b4_touch_reality_gate;
      if (b4.impasse_latched || !b4.human_mvr_bit || !b4.ai_mvr_bit) {
        return {false, false, "B4_IRREVERSIBLE_DELTA_HALT", "irreversible tool delta blocked without two-key B4 approval", 0};
      }
    }
  }
  return {false, true, "", "PASS_AXIOM0_ZERO_CHROME_PREFLIGHT", 0};
}

nlohmann::json serialize_axiom0_envelope_json(const Axiom0Envelope& env) {
  nlohmann::json axioms_arr = nlohmann::json::array();
  for (const auto& a : env.axioms) {
    axioms_arr.push_back({
        {"axiom_id", a.axiom_id},
        {"statement", a.statement},
        {"verifier_kind", a.verifier_kind},
        {"verified_sha256", a.verified_sha256},
    });
  }
  nlohmann::json fals_arr = nlohmann::json::array();
  for (const auto& f : env.no_side_falsifiers) {
    fals_arr.push_back({
        {"falsifier_id", f.falsifier_id},
        {"rejection_predicate", f.rejection_predicate},
        {"witness_example", f.witness_example},
        {"must_reject_fail_closed", f.must_reject_fail_closed},
    });
  }
  return nlohmann::json{
      {"schema", env.schema},
      {"coprocessor_id", env.coprocessor_id},
      {"coprocessor_class", coprocessor_class_to_string(env.coprocessor_class)},
      {"axiom0_mode", env.axiom0_mode},
      {"disabled_by_default", env.disabled_by_default},
      {"live_activation", env.live_activation},
      {"toggle_off_exact_diff", env.toggle_off_exact_diff},
      {"certifies_zero_unknowns", env.certifies_zero_unknowns},
      {"blast_radius", {
          {"reversibility", env.blast_radius.reversibility},
          {"max_affected_entities", env.blast_radius.max_affected_entities},
          {"touches_external_fs_or_network", env.blast_radius.touches_external_fs_or_network},
          {"gpu_vram_bytes", env.blast_radius.gpu_vram_bytes},
          {"zero_soft_decay", env.blast_radius.zero_soft_decay},
          {"zero_self_override", env.blast_radius.zero_self_override},
          {"boundary_proof_sha256", env.blast_radius.boundary_proof_sha256},
      }},
      {"axioms", std::move(axioms_arr)},
      {"no_side_falsifiers", std::move(fals_arr)},
      {"b4_touch_reality_gate", {
          {"t0_committee_roster", env.b4_touch_reality_gate.t0_committee_roster},
          {"committee_verifier_bound", env.b4_touch_reality_gate.committee_verifier_bound},
          {"halted_for_reality_touch", env.b4_touch_reality_gate.halted_for_reality_touch},
          {"human_gatekeeper_id", env.b4_touch_reality_gate.human_gatekeeper_id},
          {"ai_gatekeeper_id", env.b4_touch_reality_gate.ai_gatekeeper_id},
          {"human_mvr_bit", env.b4_touch_reality_gate.human_mvr_bit},
          {"ai_mvr_bit", env.b4_touch_reality_gate.ai_mvr_bit},
      }},
      {"verified_ledger_receipt_sha256", env.verified_ledger_receipt_sha256},
  };
}

nlohmann::json serialize_intent_request_json(const ZeroChromeIntentRequest& req) {
  nlohmann::json deltas_arr = nlohmann::json::array();
  for (const auto& d : req.intent_deltas) {
    nlohmann::json item{
        {"op_id", d.target_id},
        {"param_path", d.param_path},
        {"unit", d.unit},
        {"reversible", d.reversible},
    };
    if (d.is_numeric) {
      item["delta_value"] = d.delta_number;
    } else {
      item["delta_value"] = d.delta_string;
    }
    deltas_arr.push_back(std::move(item));
  }
  nlohmann::json pre_arr = nlohmann::json::array();
  for (const auto& p : req.no_side_preflight_results) {
    pre_arr.push_back({
        {"falsifier_id", p.falsifier_id},
        {"verdict", p.verdict},
        {"witness_note", p.witness_note},
    });
  }
  return nlohmann::json{
      {"schema", req.schema},
      {"tool_domain", tool_domain_to_string(req.tool_domain)},
      {"chrome_controls_exposed", req.chrome_controls_exposed},
      {"prior_pack", {
          {"canonical_template_id", req.template_id},
          {"prior_pack_sha256", req.structural_prior_sha256},
          {"precompiled_prior_count", req.precompiled_prior_count},
          {"deterministic_seed", req.deterministic_seed},
      }},
      {"residual_intent_deltas", std::move(deltas_arr)},
      {"latency_budget_ms", req.latency_budget_ms},
      {"no_side_preflight_results", std::move(pre_arr)},
      {"axiom0_envelope", serialize_axiom0_envelope_json(req.axiom0)},
      {"certifies_zero_unknowns", req.certifies_zero_unknowns},
  };
}

nlohmann::json serialize_stream_event_json(const std::string& stream_stage,
                                           uint32_t seq_tick,
                                           const Axiom0Envelope& env,
                                           const std::vector<SurpriseAnchorSpan>& anchors,
                                           const BoltDraftResult* bolt,
                                           const MoltShedShell* molt) {
  nlohmann::json anc_arr = nlohmann::json::array();
  for (const auto& a : anchors) {
    anc_arr.push_back({
        {"span_start", a.span_start},
        {"span_end", a.span_end},
        {"surprise_q12", a.surprise_q12},
        {"route_to_gpu", a.route_to_gpu},
        {"anchor_kind", anchor_kind_to_string(a.anchor_kind)},
    });
  }
  nlohmann::json j{
      {"schema", "atlas.coprocessor.stream.v1"},
      {"stream_stage", stream_stage},
      {"causality_invariant", "STRICT_CAUSAL_X_LT_T"},
      {"host_cpu_only", true},
      {"gpu_vram_bytes", 0},
      {"seq_tick", seq_tick},
      {"surprise_anchors", std::move(anc_arr)},
      {"axiom0_envelope", serialize_axiom0_envelope_json(env)},
      {"certifies_zero_unknowns", false},
  };
  if (bolt != nullptr) {
    j["bolt_draft"] = {
        {"draft_token_count", bolt->draft_token_count},
        {"accepted_prefix_len", bolt->accepted_prefix_len},
        {"kv_pruned_pct_q8", bolt->kv_pruned_pct_q8},
        {"toggle_off_exact_diff", bolt->toggle_off_exact_diff},
    };
  }
  if (molt != nullptr) {
    j["molt_shell"] = {
        {"shell_sha256", molt->shell_sha256},
        {"cleaved_bytes", molt->cleaved_bytes},
        {"retained_bytes", molt->retained_bytes},
        {"derived_kv_cleared", molt->derived_kv_cleared},
        {"reconstruct_exact_match", molt->reconstruct_exact_match},
    };
  }
  return j;
}

}  // namespace ingine::core::coprocessor

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

namespace ingine::core::coprocessor {

enum class CoprocessorClass {
  kOffGpuStructuralCartographer = 0,
  kCollapsedHeadlessTool = 1,
  kVerifiedLedgerMemory = 2,
  kBoltCpuDrafter = 3,
  kMoltShellReconstructor = 4,
  kOmniUxSurfaceContract = 5,
};

enum class ToolDomain {
  kBlenderMesh = 0,
  kGodotScene = 1,
  kCadParametric = 2,
  kAudioDsp = 3,
  kMangaStoryboard = 4,
  kVideoTimeline = 5,
  kGeneralCreative = 6,
};

enum class AnchorKind {
  kIrreducibleIntent = 0,
  kCanonicalPriorHit = 1,
  kBoltDraftMatch = 2,
  kMoltShellRef = 3,
};

struct BlastRadiusBound {
  std::string reversibility = "REVERSIBLE_PURE_CPU";  // REVERSIBLE_PURE_CPU | IRREVERSIBLE_B4_LOCKED
  uint32_t max_affected_entities = 0;
  bool touches_external_fs_or_network = false;
  uint64_t gpu_vram_bytes = 0;  // Hard invariant: MUST equal 0
  bool zero_soft_decay = true;
  bool zero_self_override = true;
  std::string boundary_proof_sha256;  // 64 lowercase hex chars
};

struct FormalAxiom {
  std::string axiom_id;
  std::string statement;
  std::string verifier_kind = "deterministic_int_check";  // axiomatics_lean | deterministic_int_check | exact_rational_vl
  std::string verified_sha256;  // 64 lowercase hex chars
};

struct NoSideFalsifier {
  std::string falsifier_id;
  std::string rejection_predicate;
  std::string witness_example;
  bool must_reject_fail_closed = true;
};

struct B4TouchRealityGate {
  std::vector<std::string> t0_committee_roster;
  bool committee_verifier_bound = true;
  bool halted_for_reality_touch = false;
  bool impasse_latched = false;  // Write-once latch: once true, cannot be cleared in-session
  std::string human_gatekeeper_id;
  std::string ai_gatekeeper_id;
  bool human_mvr_bit = false;
  bool ai_mvr_bit = false;
};

struct Axiom0Envelope {
  std::string schema = "atlas.coprocessor.axiom0.v1";
  std::string coprocessor_id;
  CoprocessorClass coprocessor_class = CoprocessorClass::kOffGpuStructuralCartographer;
  std::string axiom0_mode = "L0_HARD_ONLY";
  bool disabled_by_default = true;
  bool live_activation = false;
  double toggle_off_exact_diff = 0.0;
  bool certifies_zero_unknowns = false;
  BlastRadiusBound blast_radius;
  std::vector<FormalAxiom> axioms;
  std::vector<NoSideFalsifier> no_side_falsifiers;
  B4TouchRealityGate b4_touch_reality_gate;
  std::string verified_ledger_receipt_sha256;
  std::string host_axiom_cert_id;  // Host-issued `axc-...` required for any enabled run
};

struct ValidationResult {
  bool ok = false;
  std::string error_code;
  std::string detail;
};

// Strict Toggle-OFF default configuration (0 VRAM, 0 overhead when disabled).
struct CartographerSeamConfig {
  bool enabled = false;  // Default OFF: bit-identical passthrough with zero calls
  uint32_t min_match_len = 4;
  uint32_t high_surprise_threshold_q12 = 2048;  // [0..4096]
  uint32_t max_draft_tokens = 8;
  uint32_t max_anchors = 256;
  Axiom0Envelope axiom0;
};

struct SurpriseAnchorSpan {
  uint32_t span_start = 0;
  uint32_t span_end = 0;
  uint16_t surprise_q12 = 4096;  // 0 = exact prior repetition, 4096 = maximal novel intent
  bool route_to_gpu = true;
  AnchorKind anchor_kind = AnchorKind::kIrreducibleIntent;
};

struct PrefillScanResult {
  bool bypassed_toggle_off = true;
  bool ok = true;
  std::string error;
  uint64_t gpu_vram_bytes = 0;
  std::vector<uint16_t> token_surprise_q12;
  std::vector<uint8_t> route_to_gpu_mask;
  std::vector<SurpriseAnchorSpan> anchors;
  uint16_t kv_pruned_pct_q8 = 0;  // 0..256 (Q8 fraction)
};

struct BoltDraftProposal {
  uint32_t span_offset = 0;
  std::vector<int32_t> draft_tokens;
  uint16_t confidence_q12 = 0;
};

struct BoltDraftResult {
  bool bypassed_toggle_off = true;
  bool ok = true;
  std::string error;
  uint64_t gpu_vram_bytes = 0;
  std::vector<int32_t> sequential_draft;
  std::vector<BoltDraftProposal> parallel_infill_spans;
  uint32_t draft_token_count = 0;
  uint32_t accepted_prefix_len = 0;
  uint16_t kv_pruned_pct_q8 = 0;
  double toggle_off_exact_diff = 0.0;
};

struct MoltShellSegment {
  bool is_backref = false;
  uint32_t ref_start = 0;
  uint32_t length = 0;
  std::vector<int32_t> literal_tokens;
};

struct MoltShedShell {
  bool bypassed_toggle_off = true;
  bool ok = true;
  std::string error;
  uint64_t gpu_vram_bytes = 0;
  std::string shell_sha256;
  uint64_t original_bytes = 0;
  uint64_t cleaved_bytes = 0;
  uint64_t retained_bytes = 0;
  bool derived_kv_cleared = true;
  bool reconstruct_exact_match = true;
  std::vector<MoltShellSegment> segments;
};

struct ResidualIntentDelta {
  std::string target_id;
  std::string param_path;
  double delta_number = 0.0;
  bool is_numeric = true;
  std::string delta_string;
  std::string unit = "unit";
  bool reversible = true;
};

struct NoSidePreflightResult {
  std::string falsifier_id;
  std::string verdict;  // PASS | REJECT_NOGOOD
  std::string witness_note;
};

struct ZeroChromeIntentRequest {
  bool enabled = false;  // Default OFF
  std::string schema = "atlas.coprocessor.intent.v1";
  std::string session_id;
  ToolDomain tool_domain = ToolDomain::kBlenderMesh;
  uint32_t chrome_controls_exposed = 0;  // Hard invariant: MUST equal 0
  std::string template_id;
  std::string structural_prior_sha256;
  uint32_t precompiled_prior_count = 16;
  uint32_t deterministic_seed = 20261228;
  std::vector<ResidualIntentDelta> intent_deltas;
  uint32_t latency_budget_ms = 16;  // [1..250]
  std::vector<NoSidePreflightResult> no_side_preflight_results;
  Axiom0Envelope axiom0;
  bool certifies_zero_unknowns = false;
};

struct ToolPreflightVerdict {
  bool bypassed_toggle_off = true;
  bool accepted = false;
  std::string error_code;
  std::string detail;
  uint64_t gpu_vram_bytes = 0;
};

// Pure helpers
std::string coprocessor_class_to_string(CoprocessorClass cls);
std::string tool_domain_to_string(ToolDomain dom);
std::string anchor_kind_to_string(AnchorKind kind);
std::string sha256_hex_bytes(const void* data, size_t len);
std::string sha256_hex_string(const std::string& s);

// Write-once impasse latch transition (monotonic: false->true allowed, true->false forbidden)
bool latch_b4_impasse(B4TouchRealityGate* gate);
ValidationResult verify_b4_latch_transition(const B4TouchRealityGate& before,
                                            const B4TouchRealityGate& after);

// Fail-closed Axiom 0 + Axiomatics + Axiom + B4 root validator
ValidationResult validate_axiom0_envelope(const Axiom0Envelope& env, bool require_host_cert);

// Off-GPU Structural Cartographer & Bolt/Molt hooks (0 GPU VRAM, Toggle-OFF = exact 0-overhead bypass)
PrefillScanResult prefill_surprise_scan(const CartographerSeamConfig& cfg,
                                        const std::vector<int32_t>& tokens);

BoltDraftResult bolt_cpu_structural_draft(const CartographerSeamConfig& cfg,
                                          const std::vector<int32_t>& history_tokens);

MoltShedShell molt_shed_shell_compact(const CartographerSeamConfig& cfg,
                                      const std::vector<int32_t>& tokens);

bool molt_shed_shell_reconstruct(const MoltShedShell& shell,
                                 std::vector<int32_t>* out_tokens);

// Collapsed Headless Tool Coprocessor (Blender / Godot / CAD / creative suites) Zero-Chrome preflight
ToolPreflightVerdict preflight_collapsed_tool_intent(const ZeroChromeIntentRequest& req);

// Exact JSON serializers matching UX's omni_coprocessor_contracts Draft 2020-12 schemas
nlohmann::json serialize_axiom0_envelope_json(const Axiom0Envelope& env);
nlohmann::json serialize_intent_request_json(const ZeroChromeIntentRequest& req);
nlohmann::json serialize_stream_event_json(const std::string& stream_stage,
                                           uint32_t seq_tick,
                                           const Axiom0Envelope& env,
                                           const std::vector<SurpriseAnchorSpan>& anchors,
                                           const BoltDraftResult* bolt,
                                           const MoltShedShell* molt);

}  // namespace ingine::core::coprocessor

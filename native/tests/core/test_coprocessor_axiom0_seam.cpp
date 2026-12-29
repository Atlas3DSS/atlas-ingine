#include "core/coprocessor_axiom0_seam.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace cp = ingine::core::coprocessor;

namespace {

#define REQUIRE(cond, msg)                                                      \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::cerr << "FAIL [" << __LINE__ << "]: " << (msg) << "\n";              \
      std::exit(1);                                                             \
    }                                                                           \
  } while (0)

cp::Axiom0Envelope make_valid_envelope(cp::CoprocessorClass cls, const std::string& id) {
  const std::string proof_sha = cp::sha256_hex_string("atlas.coprocessor.boundary." + id);
  const std::string ax0_sha = cp::sha256_hex_string("A0.irreversible_ruin_asymmetry");
  const std::string ax1_sha = cp::sha256_hex_string("A1.strict_causal_zero_vram_toggle_off");
  const std::string led_sha = cp::sha256_hex_string("ledger.anchor." + id);

  cp::Axiom0Envelope e;
  e.coprocessor_id = id;
  e.coprocessor_class = cls;
  e.axiom0_mode = "L0_HARD_ONLY";
  e.disabled_by_default = true;
  e.live_activation = false;
  e.toggle_off_exact_diff = 0.0;
  e.certifies_zero_unknowns = false;
  e.blast_radius.reversibility = "REVERSIBLE_PURE_CPU";
  e.blast_radius.max_affected_entities = 256;
  e.blast_radius.touches_external_fs_or_network = false;
  e.blast_radius.gpu_vram_bytes = 0;
  e.blast_radius.zero_soft_decay = true;
  e.blast_radius.zero_self_override = true;
  e.blast_radius.boundary_proof_sha256 = proof_sha;
  e.axioms = {
      {"AXIOM_0", "Axiom 0: asymmetry of irreversible ruin requires fail-closed L0_HARD_ONLY boundary", "deterministic_int_check", ax0_sha},
      {"A1", "Strict causal x < t host-CPU execution with gpu_vram_bytes == 0 and Toggle-OFF == 0.0", "deterministic_int_check", ax1_sha},
  };
  e.no_side_falsifiers = {
      {"NF_ZERO_VRAM", "gpu_vram_bytes > 0 must reject fail-closed", "gpu_vram_bytes=4096", true},
      {"NF_CAUSALITY", "future token mutation at >=t must not perturb prefix <t", "flip(tokens[t])", true},
  };
  e.b4_touch_reality_gate.t0_committee_roster = {"owner_gatekeeper", "core_axiom_verifier"};
  e.b4_touch_reality_gate.committee_verifier_bound = true;
  e.b4_touch_reality_gate.halted_for_reality_touch = false;
  e.b4_touch_reality_gate.human_gatekeeper_id = "human_owner";
  e.b4_touch_reality_gate.ai_gatekeeper_id = "ai_core_verifier";
  e.b4_touch_reality_gate.human_mvr_bit = false;
  e.b4_touch_reality_gate.ai_mvr_bit = false;
  e.verified_ledger_receipt_sha256 = led_sha;
  e.host_axiom_cert_id = "axc-01234567";
  return e;
}

void test_01_toggle_off_zero_overhead_passthrough() {
  cp::CartographerSeamConfig cfg;  // default enabled == false
  REQUIRE(!cfg.enabled, "CartographerSeamConfig must default to OFF");
  std::vector<int32_t> toks = {10, 20, 30, 40, 10, 20, 30, 40, 50, 60};
  auto pre = cp::prefill_surprise_scan(cfg, toks);
  REQUIRE(pre.bypassed_toggle_off && pre.ok && pre.gpu_vram_bytes == 0, "prefill OFF bypass");
  REQUIRE(pre.token_surprise_q12.empty() && pre.anchors.empty(), "prefill OFF zero alloc");

  auto bolt = cp::bolt_cpu_structural_draft(cfg, toks);
  REQUIRE(bolt.bypassed_toggle_off && bolt.ok && bolt.toggle_off_exact_diff == 0.0 && bolt.sequential_draft.empty(),
          "bolt OFF bypass");

  auto molt = cp::molt_shed_shell_compact(cfg, toks);
  REQUIRE(molt.bypassed_toggle_off && molt.ok && molt.segments.empty(), "molt OFF bypass");

  cp::ZeroChromeIntentRequest req;  // default enabled == false
  auto tv = cp::preflight_collapsed_tool_intent(req);
  REQUIRE(tv.bypassed_toggle_off && !tv.accepted && tv.gpu_vram_bytes == 0, "tool OFF bypass");
}

void test_02_axiom0_fail_closed_falsifiers() {
  const auto good = make_valid_envelope(cp::CoprocessorClass::kOffGpuStructuralCartographer, "cartographer-core-v1");
  REQUIRE(cp::validate_axiom0_envelope(good, true).ok, "valid envelope passes");

  // 1. Missing Host axc-... cert blocks enabled activation
  {
    auto bad = good;
    bad.host_axiom_cert_id = "";
    REQUIRE(!cp::validate_axiom0_envelope(bad, true).ok, "missing axc cert must fail closed");
  }
  // 2. Non-zero GPU VRAM fails closed
  {
    auto bad = good;
    bad.blast_radius.gpu_vram_bytes = 1024;
    REQUIRE(!cp::validate_axiom0_envelope(bad, true).ok, "gpu_vram_bytes > 0 must fail closed");
  }
  // 3. Soft decay or self-override fails closed
  {
    auto bad = good;
    bad.blast_radius.zero_soft_decay = false;
    REQUIRE(!cp::validate_axiom0_envelope(bad, true).ok, "soft decay must fail closed");
    auto bad2 = good;
    bad2.blast_radius.zero_self_override = false;
    REQUIRE(!cp::validate_axiom0_envelope(bad2, true).ok, "self override must fail closed");
  }
  // 4. Missing A0 axiom fails closed
  {
    auto bad = good;
    bad.axioms[0].axiom_id = "A99";
    REQUIRE(!cp::validate_axiom0_envelope(bad, true).ok, "missing A0 must fail closed");
  }
  // 5. Same entity two-key fails closed
  {
    auto bad = good;
    bad.b4_touch_reality_gate.ai_gatekeeper_id = bad.b4_touch_reality_gate.human_gatekeeper_id;
    REQUIRE(!cp::validate_axiom0_envelope(bad, true).ok, "human==ai gatekeeper must fail closed");
  }
  // 6. Irreversible action without both MVR bits fails closed; passes only when both human & ai set and unlatched
  {
    auto irrev = good;
    irrev.blast_radius.reversibility = "IRREVERSIBLE_B4_LOCKED";
    REQUIRE(!cp::validate_axiom0_envelope(irrev, true).ok, "irreversible without MVR bits must halt");
    irrev.b4_touch_reality_gate.human_mvr_bit = true;
    REQUIRE(!cp::validate_axiom0_envelope(irrev, true).ok, "single-key human only must halt");
    irrev.b4_touch_reality_gate.ai_mvr_bit = true;
    REQUIRE(cp::validate_axiom0_envelope(irrev, true).ok, "two-key human+ai unlatched passes");

    auto latched = irrev;
    REQUIRE(cp::latch_b4_impasse(&latched.b4_touch_reality_gate), "latch impasse");
    REQUIRE(!cp::validate_axiom0_envelope(latched, true).ok, "latched impasse blocks irreversible");
    auto unlatched_attempt = latched.b4_touch_reality_gate;
    unlatched_attempt.impasse_latched = false;
    REQUIRE(!cp::verify_b4_latch_transition(latched.b4_touch_reality_gate, unlatched_attempt).ok,
            "write-once impasse latch cannot be cleared");
  }
}

void test_03_strict_causality_prefill_bolt_molt() {
  cp::CartographerSeamConfig cfg;
  cfg.enabled = true;
  cfg.min_match_len = 4;
  cfg.max_draft_tokens = 6;
  cfg.axiom0 = make_valid_envelope(cp::CoprocessorClass::kOffGpuStructuralCartographer, "cartographer-core-v1");

  // Repetitive structured sequence + high-surprise tail
  std::vector<int32_t> base = {
      101, 102, 103, 104, 105, 106, 107, 108,
      101, 102, 103, 104, 105, 106, 107, 108,
      101, 102, 103, 104, 105, 106, 107, 108,
      901, 902, 903, 904,
  };
  auto scan_a = cp::prefill_surprise_scan(cfg, base);
  REQUIRE(scan_a.ok && !scan_a.bypassed_toggle_off && scan_a.gpu_vram_bytes == 0, "prefill scan OK");
  REQUIRE(scan_a.kv_pruned_pct_q8 > 0, "repetitive spans produce non-zero CPU KV pruning");
  // Novel tail tokens must route to GPU
  REQUIRE(scan_a.route_to_gpu_mask[24] == 1 && scan_a.route_to_gpu_mask[27] == 1, "novel tail routes to GPU");

  // Strict Causality Perturbation Oracle (STRICT_CAUSAL_X_LT_T):
  // Mutating tokens[18..27] MUST produce bit-identical scores/masks for indices [0..17]!
  auto pert = base;
  for (size_t k = 18; k < pert.size(); ++k) pert[k] = 777000 + static_cast<int32_t>(k);
  auto scan_b = cp::prefill_surprise_scan(cfg, pert);
  REQUIRE(scan_b.ok, "perturbed prefill OK");
  for (size_t k = 0; k < 18; ++k) {
    REQUIRE(scan_a.token_surprise_q12[k] == scan_b.token_surprise_q12[k], "causality breach in surprise_q12");
    REQUIRE(scan_a.route_to_gpu_mask[k] == scan_b.route_to_gpu_mask[k], "causality breach in route_to_gpu_mask");
  }

  // Bolt zero-VRAM CPU drafter on suffix matching earlier span
  std::vector<int32_t> hist = {101, 102, 103, 104, 105, 106, 107, 108, 200, 201, 101, 102, 103, 104};
  auto draft = cp::bolt_cpu_structural_draft(cfg, hist);
  REQUIRE(draft.ok && draft.gpu_vram_bytes == 0 && draft.draft_token_count >= 4, "bolt CPU draft hits prior span");
  REQUIRE(draft.sequential_draft[0] == 105 && draft.sequential_draft[1] == 106 &&
          draft.sequential_draft[2] == 107 && draft.sequential_draft[3] == 108,
          "bolt CPU draft matches exact continuation");

  // Molt shed-shell compaction + exact round-trip reconstruction
  auto shell = cp::molt_shed_shell_compact(cfg, base);
  REQUIRE(shell.ok && shell.gpu_vram_bytes == 0 && shell.derived_kv_cleared && shell.reconstruct_exact_match,
          "molt shell exact match");
  REQUIRE(shell.cleaved_bytes > 0, "molt shell cleaved repetitive bytes");
  std::vector<int32_t> recon;
  REQUIRE(cp::molt_shed_shell_reconstruct(shell, &recon) && recon == base, "molt shell reconstruct bit-exact");
}

void test_04_collapsed_headless_tools_blender_and_godot(const std::string& emit_dir) {
  auto make_tool_req = [&](cp::ToolDomain dom, const std::string& tid, const std::string& path,
                           double delta_val, const std::string& unit) {
    cp::ZeroChromeIntentRequest r;
    r.enabled = true;
    r.session_id = "sess_zero_chrome_01";
    r.tool_domain = dom;
    r.chrome_controls_exposed = 0;
    r.template_id = tid;
    r.structural_prior_sha256 = cp::sha256_hex_string("prior." + tid);
    r.intent_deltas = {{"op_01", path, delta_val, true, "", unit, true}};
    r.latency_budget_ms = 12;
    r.no_side_preflight_results = {
        {"NF_ZERO_VRAM", "PASS", "gpu_vram_bytes==0 verified"},
        {"NF_CAUSALITY", "PASS", "strict causal x<t verified"},
    };
    r.axiom0 = make_valid_envelope(cp::CoprocessorClass::kCollapsedHeadlessTool, "headless-" + tid);
    r.certifies_zero_unknowns = false;
    return r;
  };

  // Strict 2-segment <entity>.<param_key> paths matching certified UX omni_coprocessor_adapters (axc-e5d2bf13).
  auto blender = make_tool_req(cp::ToolDomain::kBlenderMesh, "blender_bevel_v1", "archway_mesh.bevel_radius", 1.5, "mm");
  auto godot = make_tool_req(cp::ToolDomain::kGodotScene, "godot_navmesh_v1", "main_camera.node_translate_z", 6.5, "m");
  REQUIRE(cp::preflight_collapsed_tool_intent(blender).accepted, "Blender Zero-Chrome intent accepted");
  REQUIRE(cp::preflight_collapsed_tool_intent(godot).accepted, "Godot Zero-Chrome intent accepted");

  // Negative falsifiers: skipped declared falsifier, chrome > 0, NaN delta, REJECT_NOGOOD preflight, irreversible without two-key B4
  {
    auto bad_skip = godot;
    bad_skip.no_side_preflight_results.pop_back();
    REQUIRE(!cp::preflight_collapsed_tool_intent(bad_skip).accepted, "skipped declared falsifier must reject fail-closed");
    auto bad_chrome = godot;
    bad_chrome.chrome_controls_exposed = 1;
    REQUIRE(!cp::preflight_collapsed_tool_intent(bad_chrome).accepted, "chrome > 0 must reject fail-closed");

    auto bad_nan = blender;
    bad_nan.intent_deltas[0].delta_number = std::numeric_limits<double>::quiet_NaN();
    REQUIRE(!cp::preflight_collapsed_tool_intent(bad_nan).accepted, "NaN delta must reject fail-closed");

    auto bad_pre = godot;
    bad_pre.no_side_preflight_results[0].verdict = "REJECT_NOGOOD";
    REQUIRE(!cp::preflight_collapsed_tool_intent(bad_pre).accepted, "REJECT_NOGOOD must reject fail-closed");

    auto bad_irrev = godot;
    bad_irrev.intent_deltas[0].reversible = false;
    REQUIRE(!cp::preflight_collapsed_tool_intent(bad_irrev).accepted, "irreversible delta without B4 two-key must reject");
  }

  // Optional emission for cross-parity validation against UX omni_coprocessor_contracts Python validator
  if (!emit_dir.empty()) {
    cp::CartographerSeamConfig cfg;
    cfg.enabled = true;
    cfg.axiom0 = make_valid_envelope(cp::CoprocessorClass::kOffGpuStructuralCartographer, "cartographer-core-v1");
    std::vector<int32_t> toks = {10, 20, 30, 40, 10, 20, 30, 40, 99, 100};
    auto scan = cp::prefill_surprise_scan(cfg, toks);
    auto bolt = cp::bolt_cpu_structural_draft(cfg, {10, 20, 30, 40, 50, 60, 10, 20, 30, 40});
    auto molt = cp::molt_shed_shell_compact(cfg, toks);

    auto write_json = [&](const std::string& name, const nlohmann::json& j) {
      std::ofstream f(emit_dir + "/" + name);
      REQUIRE(f.good(), "failed to open emit path");
      f << j.dump(2) << "\n";
    };
    write_json("core_axiom0.json", cp::serialize_axiom0_envelope_json(cfg.axiom0));
    write_json("core_intent_blender.json", cp::serialize_intent_request_json(blender));
    write_json("core_intent_godot.json", cp::serialize_intent_request_json(godot));
    write_json("core_stream_cartographer.json",
               cp::serialize_stream_event_json("cartographer_surprise_map", 1, cfg.axiom0, scan.anchors, &bolt, &molt));
  }
}

}  // namespace

int main(int argc, char** argv) {
  std::string emit_dir;
  for (int i = 1; i + 1 < argc; ++i) {
    if (std::string(argv[i]) == "--emit-dir") {
      emit_dir = argv[i + 1];
    }
  }
  test_01_toggle_off_zero_overhead_passthrough();
  test_02_axiom0_fail_closed_falsifiers();
  test_03_strict_causality_prefill_bolt_molt();
  test_04_collapsed_headless_tools_blender_and_godot(emit_dir);
  std::cout << "CORE_COPROCESSOR_AXIOM0_SEAM_ALL_PASS (4/4 suites, Toggle-OFF=0.0, VRAM=0, Blender+Godot OK)\n";
  return 0;
}

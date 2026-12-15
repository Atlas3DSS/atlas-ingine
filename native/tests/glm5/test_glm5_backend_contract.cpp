#include "common/home_path.h"
#include "glm5/glm5_backend.h"
#include "glm5/glm5_config.h"
#include "glm5/glm5_gguf.h"
#include "ingine/model_backend.h"

#include <nlohmann/json.hpp>

#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ingine::glm5;
using namespace ingine::model;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
  ++g_checks;
  if (!ok) {
    ++g_failures;
    std::cerr << "FAIL: " << msg << "\n";
  }
}

template <typename Fn>
void expect_throw(Fn&& fn, const std::string& msg) {
  ++g_checks;
  try {
    fn();
    ++g_failures;
    std::cerr << "FAIL (expected throw): " << msg << "\n";
  } catch (const std::exception&) {
  }
}

void flip_byte_at(const std::filesystem::path& path, std::uint64_t abs_offset) {
  std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
  f.seekg(static_cast<std::streamoff>(abs_offset), std::ios::beg);
  char b = 0;
  f.read(&b, 1);
  b ^= 0x01;
  f.seekp(static_cast<std::streamoff>(abs_offset), std::ios::beg);
  f.write(&b, 1);
  f.flush();
}

struct TempDirGuard {
  std::filesystem::path dir;
  explicit TempDirGuard(std::string_view suffix)
      : dir(std::filesystem::temp_directory_path() /
            ("ingine_" + std::string(suffix) + "_" + std::to_string(static_cast<long>(::getpid())))) {
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
  }
  ~TempDirGuard() { std::filesystem::remove_all(dir); }
};

class DummyGlmBackend final : public ModelBackend {
 public:
  explicit DummyGlmBackend(const RuntimeOptions&) {}
  std::string model_id() const override { return "glm5-dummy"; }
  int max_model_len() const override { return 4096; }
  GenerateStats generate(std::span<const int32_t>, int, const Sampling&, std::span<const int32_t>,
                         const std::function<bool(std::span<const int32_t>)>&) override {
    return {};
  }
  const BackendCapabilities& capabilities() const override { return caps_; }
  const WorkerProfile& worker_profile() const override { return profile_; }
  const BackendStateIdentity& state_identity() const override { return profile_.state_identity; }
  void reset_session() override {}

 private:
  BackendCapabilities caps_;
  WorkerProfile profile_;
};

}  // namespace

int main() {
  std::filesystem::path maya_dir = ingine::test::home_path("dev_genius/engines/atlas-v6-refs/project-maya");
  if (const char* env = std::getenv("GLM5_MAYA_DIR"); env != nullptr && *env) maya_dir = env;
  const std::filesystem::path synth = maya_dir / "data" / "glm5-synth.gguf";
  if (!std::filesystem::is_regular_file(synth)) {
    std::printf("glm5_backend_contract: skip (missing %s)\n", synth.string().c_str());
    return 77;
  }

  // 1. #821 family/format detection on GGUF + HF config.json directory.
  check(detect_model_family(synth) == ModelFamily::GlmFlash, "detect_model_family(glm5-synth.gguf) == GlmFlash");
  check(detect_checkpoint_format(synth) == CheckpointFormat::Gguf, "detect_checkpoint_format(glm5-synth.gguf) == Gguf");

  {
    TempDirGuard tg("glm5_contract_hf_dir");
    const nlohmann::json hf = {
        {"architectures", nlohmann::json::array({"Glm5NextForConditionalGeneration"})},
        {"model_type", "glm5_next"},
        {"text_config", {{"model_type", "glm5_next_text"}}},
    };
    {
      std::ofstream out(tg.dir / "config.json");
      out << hf.dump(2);
    }
    {
      std::ofstream out(tg.dir / "model.safetensors");
      out << "dummy";
    }
    check(detect_model_family(tg.dir) == ModelFamily::GlmFlash, "detect_model_family(HF dir) == GlmFlash");
    check(detect_checkpoint_format(tg.dir) == CheckpointFormat::Safetensors,
          "detect_checkpoint_format(HF dir) == Safetensors");
  }

  // 2. #821 BackendStateIdentity & WorkerProfile binding, profile rejection, and config-drift fail-closed checks.
  const auto synth_sha = sha256_file(synth);
  const std::map<std::string, std::array<std::uint8_t, 32>> expected{{"glm5-synth.gguf", synth_sha}};
  const Glm5GgufSet verified_set = Glm5GgufSet::open_verified(synth, expected);
  const Glm5Config cfg = Glm5Config::from_gguf_metadata(verified_set.metadata());
  const Glm5VerifiedCheckpoint cp_disk = Glm5VerifiedCheckpoint::from_gguf_set(verified_set, expected);
  const Glm5VerifiedCheckpoint cp_res =
      Glm5VerifiedCheckpoint::from_verified_digest(cp_disk.manifest_sha256, 1, "gguf", Glm5WeightBacking::ImmutableResident);

  Glm5CacheProfile prof;
  prof.max_ctx = 4096;
  prof.prefill_chunk = 8;
  prof.act_dtype = Glm5ActDtype::BF16;
  prof.kv_format = Glm5KvFormat::BF16;
  prof.indexer_format = Glm5IndexerFormat::BF16;
  prof.kda_state_dtype = Glm5KdaStateDtype::FP32;
  prof.runtime_profile = "sm120-cpu-contract-v1";

  const WorkerProfile wp = make_glm5_worker_profile(cfg, cp_disk, prof, "kda_f32_dsa_bf16", "dense", 1);
  const BackendStateIdentity id_disk = make_glm5_backend_state_identity(cfg, cp_disk, prof);
  const BackendStateIdentity id_disk_same = make_glm5_backend_state_identity(cfg, cp_disk, prof);
  const BackendStateIdentity id_res = make_glm5_backend_state_identity(cfg, cp_res, prof);

  check(wp.family == ModelFamily::GlmFlash && wp.state_identity == id_disk,
        "WorkerProfile carries matching GlmFlash BackendStateIdentity");
  check(id_disk.is_reusable_with(id_disk_same), "matching BackendStateIdentity is reusable");
  check(!id_disk.is_reusable_with(id_res), "DiskBackedOpenSet and ImmutableResident are not cross-reusable");

  {
    Glm5Config cfg_2e5 = cfg;
    cfg_2e5.norm_rms_eps = 2e-5f;
    const BackendStateIdentity id_2e5 = make_glm5_backend_state_identity(cfg_2e5, cp_disk, prof);
    check(!id_disk.is_reusable_with(id_2e5), "norm_rms_eps 1e-5 vs 2e-5 fails BackendStateIdentity::is_reusable_with");
    check(id_disk.checkpoint.config_sha256 != id_2e5.checkpoint.config_sha256 &&
              id_disk.family_state_fingerprint != id_2e5.family_state_fingerprint,
          "norm_rms_eps delta changes checkpoint.config_sha256 and family_state_fingerprint");
  }
  {
    auto prof_fp16 = prof;
    prof_fp16.act_dtype = Glm5ActDtype::FP16;
    const BackendStateIdentity id_fp16 = make_glm5_backend_state_identity(cfg, cp_disk, prof_fp16);
    check(!id_disk.is_reusable_with(id_fp16), "BF16 vs FP16 act_dtype fails BackendStateIdentity::is_reusable_with");
  }

  expect_throw([&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof, "kda_f32_dsa_bf16", "unknown_gear"); },
               "reject unadvertised gear");
  expect_throw([&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof, "unknown_kv_mode", "dense"); },
               "reject unadvertised kv_cache_mode");
  expect_throw([&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof, "kda_f32_dsa_fp16", "dense"); },
               "reject kv_cache_mode disagreeing with kv_format");

  // 3. #821 fail-closed capability/profile reconciliation & RuntimeOptions validation.
  {
    const BackendCapabilities caps = glm5_flash_capabilities(cfg);
    check(!caps.supports_continuous_batching && caps.max_supported_batch == 1,
          "glm5_flash_capabilities advertises single-lane Phase 1 only");
    check(!caps.supports_mtp, "glm5_flash_capabilities advertises supports_mtp=false in Phase 1");
    const auto has_mode = [&](std::string_view m) {
      return std::find(caps.supported_kv_cache_modes.begin(), caps.supported_kv_cache_modes.end(), m) !=
             caps.supported_kv_cache_modes.end();
    };
    check(has_mode("kda_f32_dsa_bf16") && has_mode("kda_f32_dsa_fp16") && has_mode("kda_f32_dsa_fp8_e4m3") &&
              !has_mode("kda_f32_dsa_q4_0"),
          "glm5_flash_capabilities advertises only bf16/fp16/fp8_e4m3 KV modes (no q4_0)");
    expect_throw([&] { (void)glm5_flash_capabilities(cfg, 2); },
                 "glm5_flash_capabilities rejects max_supported_batch == 2");
    expect_throw([&] { (void)make_glm5_worker_profile(cfg, cp_disk, prof, "kda_f32_dsa_bf16", "dense", 2); },
                 "make_glm5_worker_profile rejects two-lane max_batch == 2");

    auto prof_q4 = prof;
    prof_q4.kv_format = Glm5KvFormat::Q4_0;
    expect_throw([&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof_q4, "kda_f32_dsa_q4_0", "dense"); },
                 "make_glm5_backend_state_identity rejects kda_f32_dsa_q4_0");
    expect_throw([&] { (void)make_glm5_worker_profile(cfg, cp_disk, prof_q4, "kda_f32_dsa_q4_0", "dense", 1); },
                 "make_glm5_worker_profile rejects kda_f32_dsa_q4_0");

    auto prof_mtp = prof;
    prof_mtp.mtp_enabled = true;
    expect_throw([&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof_mtp, "kda_f32_dsa_bf16", "dense"); },
                 "make_glm5_backend_state_identity rejects mtp_enabled=true in Phase 1");
    expect_throw([&] { (void)make_glm5_worker_profile(cfg, cp_disk, prof_mtp, "kda_f32_dsa_bf16", "dense", 1); },
                 "make_glm5_worker_profile rejects mtp_enabled=true in Phase 1");

    auto prof_persona = prof;
    prof_persona.persona_key = 42;
    prof_persona.persona_fingerprint = std::string(64, 'a');
    expect_throw(
        [&] { (void)make_glm5_backend_state_identity(cfg, cp_disk, prof_persona, "kda_f32_dsa_bf16", "dense"); },
        "make_glm5_backend_state_identity rejects non-zero persona hooks in Phase 1");
    expect_throw([&] { (void)make_glm5_worker_profile(cfg, cp_disk, prof_persona, "kda_f32_dsa_bf16", "dense", 1); },
                 "make_glm5_worker_profile rejects non-zero persona hooks in Phase 1");
  }

  RuntimeOptions ok_opts;
  ok_opts.max_ctx = 4096;
  ok_opts.prefill_chunk = 8;
  validate_glm5_runtime_options(cfg, ok_opts);

  {
    struct AdvertisedModeCase {
      Glm5KvFormat fmt;
      const char* mode;
      bool kv_fp8;
    };
    const std::array<AdvertisedModeCase, 3> cases = {{
        {Glm5KvFormat::BF16, "kda_f32_dsa_bf16", false},
        {Glm5KvFormat::FP16, "kda_f32_dsa_fp16", false},
        {Glm5KvFormat::FP8_E4M3, "kda_f32_dsa_fp8_e4m3", true},
    }};
    for (const auto& c : cases) {
      auto p_mode = prof;
      p_mode.kv_format = c.fmt;
      const WorkerProfile wp_mode = make_glm5_worker_profile(cfg, cp_disk, p_mode, c.mode, "dense", 1);
      auto o_mode = ok_opts;
      o_mode.kv_fp8 = c.kv_fp8;
      validate_glm5_runtime_options(cfg, o_mode);
      validate_glm5_runtime_options(cfg, wp_mode, o_mode);
      check(wp_mode.max_batch == 1 && !wp_mode.capabilities.supports_continuous_batching &&
                wp_mode.kv_cache_mode == c.mode,
            std::string("advertised profile ") + c.mode + " matches RuntimeOptions validation");
    }

    const WorkerProfile wp_bf16 = make_glm5_worker_profile(cfg, cp_disk, prof, "kda_f32_dsa_bf16", "dense", 1);
    auto prof_fp8 = prof;
    prof_fp8.kv_format = Glm5KvFormat::FP8_E4M3;
    const WorkerProfile wp_fp8 = make_glm5_worker_profile(cfg, cp_disk, prof_fp8, "kda_f32_dsa_fp8_e4m3", "dense", 1);

    validate_glm5_runtime_options(cfg, wp_bf16, ok_opts);

    expect_throw([&] {
      auto o = ok_opts;
      o.kv_fp8 = true;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject kv_fp8=true against kda_f32_dsa_bf16 WorkerProfile");
    expect_throw([&] {
      auto o = ok_opts;
      o.kv_fp8 = false;
      validate_glm5_runtime_options(cfg, wp_fp8, o);
    }, "reject kv_fp8=false against kda_f32_dsa_fp8_e4m3 WorkerProfile");
    expect_throw([&] {
      auto o = ok_opts;
      o.max_ctx = 8192;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject max_ctx exceeding WorkerProfile max_ctx");
    expect_throw([&] {
      auto o = ok_opts;
      o.kv_q4 = true;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject kv_q4 against WorkerProfile");

    // Accepted-mismatch regressions (att-a4bd2868): frozen max_ctx, prefill_chunk, and effective config
    // must match wp_bf16.state_identity exactly rather than only checking upper bounds or ignoring cfg.
    auto prof_chunk16 = prof;
    prof_chunk16.prefill_chunk = 16;
    const BackendStateIdentity id_chunk16 = make_glm5_backend_state_identity(cfg, cp_disk, prof_chunk16);
    check(!id_chunk16.is_reusable_with(wp_bf16.state_identity),
          "effective prefill_chunk=16 identity is not reusable with published 4096/8 profile");
    expect_throw([&] {
      auto o = ok_opts;
      o.prefill_chunk = 16;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject 4096/16 RuntimeOptions against published 4096/8 WorkerProfile");
    expect_throw([&] {
      auto o = ok_opts;
      o.prefill_chunk = 4;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject 4096/4 RuntimeOptions against published 4096/8 WorkerProfile");

    auto prof_ctx2048 = prof;
    prof_ctx2048.max_ctx = 2048;
    const BackendStateIdentity id_ctx2048 = make_glm5_backend_state_identity(cfg, cp_disk, prof_ctx2048);
    check(!id_ctx2048.is_reusable_with(wp_bf16.state_identity),
          "effective max_ctx=2048 identity is not reusable with published 4096/8 profile");
    expect_throw([&] {
      auto o = ok_opts;
      o.max_ctx = 2048;
      validate_glm5_runtime_options(cfg, wp_bf16, o);
    }, "reject 2048/8 RuntimeOptions against published 4096/8 WorkerProfile");

    {
      Glm5Config cfg_2e5 = cfg;
      cfg_2e5.norm_rms_eps = 2e-5f;
      check(cfg_2e5.effective_config_sha256() != wp_bf16.state_identity.checkpoint.config_sha256,
            "cfg norm_rms_eps 2e-5 diverges from published WorkerProfile config_sha256");
      expect_throw([&] { validate_glm5_runtime_options(cfg_2e5, wp_bf16, ok_opts); },
                   "reject norm_rms_eps 2e-5 effective Glm5Config against 1e-5 WorkerProfile");
    }
    {
      Glm5Config cfg_alias = cfg;
      cfg_alias.model_name = "renamed-glm5";
      expect_throw([&] { validate_glm5_runtime_options(cfg_alias, wp_bf16, ok_opts); },
                   "reject renamed effective Glm5Config model_name against WorkerProfile");
    }
    expect_throw([&] {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.state_identity.checkpoint.weight_manifest_sha256[0] ^= 0xffu;
      validate_glm5_runtime_options(cfg, wp_bad, ok_opts);
    }, "reject WorkerProfile with mutated state_identity weight_manifest_sha256");
    expect_throw([&] {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.state_identity.kv_format = "fp16";
      validate_glm5_runtime_options(cfg, wp_bad, ok_opts);
    }, "reject WorkerProfile with state_identity kv_format mismatch");
    expect_throw([&] {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.state_identity.checkpoint.verification_level = VerificationLevel::SelfHashed;
      validate_glm5_runtime_options(cfg, wp_bad, ok_opts);
    }, "reject WorkerProfile with downgraded SelfHashed state_identity");
    expect_throw([&] {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.tokenizer_format = "qwen2_bpe";
      validate_glm5_runtime_options(cfg, wp_bad, ok_opts);
    }, "reject WorkerProfile with tampered tokenizer_format alone");
    expect_throw([&] {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.chat_template_family = "chatml";
      validate_glm5_runtime_options(cfg, wp_bad, ok_opts);
    }, "reject WorkerProfile with tampered chat_template_family alone");
    {
      WorkerProfile wp_bad = wp_bf16;
      wp_bad.capabilities.media_token_ids = {7};
      const std::array<std::int32_t, 1> tok7 = {7};
      const Prompt p_tok7{tok7, {}};
      const Sampling samp{};
      validate_request_against_capabilities(wp_bf16.capabilities, wp_bf16.max_ctx, p_tok7, 4, samp);
      expect_throw(
          [&] { validate_request_against_capabilities(wp_bad.capabilities, wp_bad.max_ctx, p_tok7, 4, samp); },
          "tampered media_token_ids={7} rejects ordinary token 7 on request admission");
      expect_throw([&] { validate_glm5_runtime_options(cfg, wp_bad, ok_opts); },
                   "reject WorkerProfile with tampered capabilities.media_token_ids alone");
    }

    // Derive and publish WorkerProfile directly from effective RuntimeOptions.
    {
      RuntimeOptions opts_2048 = ok_opts;
      opts_2048.max_ctx = 2048;
      const WorkerProfile wp_2048 = make_glm5_worker_profile_for_runtime(
          cfg, cp_disk, opts_2048, Glm5ActDtype::BF16, Glm5IndexerFormat::BF16, "sm120-cpu-contract-v1");
      check(wp_2048.state_identity.is_reusable_with(id_ctx2048) &&
                !wp_2048.state_identity.is_reusable_with(wp_bf16.state_identity),
            "make_glm5_worker_profile_for_runtime matches exact 2048/8 effective identity");
      validate_glm5_runtime_options(cfg, wp_2048, opts_2048);
      expect_throw([&] { validate_glm5_runtime_options(cfg, wp_2048, ok_opts); },
                   "reject 4096/8 RuntimeOptions against runtime-derived 2048/8 WorkerProfile");

      RuntimeOptions opts_4096_16_fp8 = ok_opts;
      opts_4096_16_fp8.prefill_chunk = 16;
      opts_4096_16_fp8.kv_fp8 = true;
      const WorkerProfile wp_fp8_16 = make_glm5_worker_profile_for_runtime(
          cfg, cp_disk, opts_4096_16_fp8, Glm5ActDtype::BF16, Glm5IndexerFormat::BF16, "sm120-cpu-contract-v1",
          "kda_f32_dsa_fp8_e4m3", "dense", "ns-fp8");
      validate_glm5_runtime_options(cfg, wp_fp8_16, opts_4096_16_fp8);
      check(wp_fp8_16.state_identity.max_ctx == 4096 && wp_fp8_16.state_identity.prefill_chunk == 16 &&
                wp_fp8_16.state_identity.cache_namespace == "ns-fp8",
            "make_glm5_worker_profile_for_runtime publishes exact 4096/16 FP8 identity");
      expect_throw([&] {
        auto o = opts_4096_16_fp8;
        o.kv_fp8 = false;
        validate_glm5_runtime_options(cfg, wp_fp8_16, o);
      }, "reject kv_fp8=false against runtime-derived FP8 WorkerProfile");
      expect_throw([&] {
        auto o = opts_4096_16_fp8;
        o.prefill_chunk = 8;
        validate_glm5_runtime_options(cfg, wp_fp8_16, o);
      }, "reject prefill_chunk=8 against runtime-derived 4096/16 WorkerProfile");

      expect_throw([&] {
        auto o = ok_opts;
        o.kv_fp8 = true;
        (void)make_glm5_worker_profile_for_runtime(cfg, cp_disk, o, Glm5ActDtype::BF16, Glm5IndexerFormat::BF16,
                                                   "sm120-cpu-contract-v1", "kda_f32_dsa_bf16");
      }, "make_glm5_worker_profile_for_runtime rejects kv_fp8=true with kda_f32_dsa_bf16");
      expect_throw([&] {
        auto o = ok_opts;
        o.kv_q4 = true;
        (void)make_glm5_worker_profile_for_runtime(cfg, cp_disk, o, Glm5ActDtype::BF16, Glm5IndexerFormat::BF16,
                                                   "sm120-cpu-contract-v1");
      }, "make_glm5_worker_profile_for_runtime rejects kv_q4=true");
      expect_throw([&] {
        auto o = ok_opts;
        o.max_batch = 2;
        (void)make_glm5_worker_profile_for_runtime(cfg, cp_disk, o, Glm5ActDtype::BF16, Glm5IndexerFormat::BF16,
                                                   "sm120-cpu-contract-v1");
      }, "make_glm5_worker_profile_for_runtime rejects max_batch=2");
    }
  }

  expect_throw([&] { auto o = ok_opts; o.vision = true; validate_glm5_runtime_options(cfg, o); }, "reject vision");
  expect_throw([&] { auto o = ok_opts; o.spec = true; validate_glm5_runtime_options(cfg, o); }, "reject spec");
  expect_throw([&] { auto o = ok_opts; o.enable_persona_hooks = true; validate_glm5_runtime_options(cfg, o); },
               "reject persona hooks");
  expect_throw([&] { auto o = ok_opts; o.ablation = "/tmp/abl.bin"; validate_glm5_runtime_options(cfg, o); },
               "reject ablation");
  expect_throw([&] { auto o = ok_opts; o.kv_q4 = true; validate_glm5_runtime_options(cfg, o); }, "reject kv_q4");
  expect_throw([&] { auto o = ok_opts; o.kv_paged = true; validate_glm5_runtime_options(cfg, o); }, "reject kv_paged");
  expect_throw([&] { auto o = ok_opts; o.max_batch = 2; validate_glm5_runtime_options(cfg, o); },
               "reject max_batch > 1");

  // 4. Tip-only session fork-checkpoint safety (b4b7b76) + single-source identity/backing binding.
  const auto est = estimate_glm5_admission(cfg, 4096, 1, 1024ull * 1024ull * 1024ull);
  check(est.required_device_bytes > 0 && est.fits_current_budget, "estimate_glm5_admission computes valid footprint");

  {
    const std::vector<std::int32_t> tip_toks = {1, 2, 3, 4};
    const std::vector<std::int32_t> ext_toks = {1, 2, 3, 4, 5, 6};
    const std::vector<std::int32_t> fork_toks = {1, 2, 3, 99};

    Glm5TipOnlySession res_sess(cfg, cp_res, prof, est.required_device_bytes);
    check(res_sess.identity() == id_res && res_sess.weight_backing() == Glm5WeightBacking::ImmutableResident,
          "resident session derives matching identity and ImmutableResident backing");
    res_sess.commit_tokens(tip_toks);

    SessionLookupQuery q_ext{id_res, ext_toks, {}, {}, true};
    const auto r_ext = restore_session_prefix(res_sess, q_ext);
    check(r_ext.hit && r_ext.reused_tokens == 4 && r_ext.reuse == Reuse::Extend,
          "tip-only resident session permits exact Reuse::Extend");

    const auto r_res_with_disk_id =
        restore_session_prefix(res_sess, SessionLookupQuery{id_disk, ext_toks, {}, {}, true});
    const auto l_res_with_disk_id =
        lookup_session_prefix(res_sess, SessionLookupQuery{id_disk, ext_toks, {}, {}, true});
    check(!l_res_with_disk_id.hit && l_res_with_disk_id.reused_tokens == 0 &&
              l_res_with_disk_id.reuse == Reuse::None &&
              l_res_with_disk_id.reason == "identity_not_reusable",
          "resident session rejects DiskBackedOpenSet lookup identity");
    check(!r_res_with_disk_id.hit && r_res_with_disk_id.reused_tokens == 0 &&
              r_res_with_disk_id.reuse == Reuse::None &&
              r_res_with_disk_id.reason == "identity_not_reusable",
          "resident session rejects DiskBackedOpenSet restore identity");

    SessionLookupQuery q_fork{id_res, fork_toks, {}, {}, true};
    const auto l_fork = lookup_session_prefix(res_sess, q_fork);
    const auto r_fork = restore_session_prefix(res_sess, q_fork);
    check(!l_fork.hit && l_fork.reuse == Reuse::None && l_fork.reason == "no_restorable_checkpoint",
          "tip-only session fails closed on shorter fork (lookup)");
    check(!r_fork.hit && r_fork.reuse == Reuse::None, "tip-only session fails closed on shorter fork (restore)");

    expect_throw([&] { (void)Glm5TipOnlySession(cfg, cp_disk, prof, est.required_device_bytes, nullptr); },
                 "reject DiskBackedOpenSet session construction without live Glm5GgufSet*");

    TempDirGuard tg_mut("glm5_contract_live_gguf");
    const std::filesystem::path tmp_gguf = tg_mut.dir / "glm5-synth.gguf";
    std::filesystem::copy_file(synth, tmp_gguf, std::filesystem::copy_options::overwrite_existing);
    Glm5GgufSet live_set = Glm5GgufSet::open_verified(tmp_gguf, expected);

    expect_throw([&] { (void)Glm5TipOnlySession(cfg, cp_res, prof, est.required_device_bytes, &live_set); },
                 "reject ImmutableResident session construction with non-null Glm5GgufSet*");

    const std::filesystem::path other_dir = tg_mut.dir / "other";
    std::filesystem::create_directories(other_dir);
    const std::filesystem::path other_gguf = other_dir / "glm5-synth.gguf";
    std::filesystem::copy_file(synth, other_gguf, std::filesystem::copy_options::overwrite_existing);
    const std::uint64_t other_tok_off = live_set.shards()[0].data_start() + live_set.at_tensor("token_embd.weight").offset;
    flip_byte_at(other_gguf, other_tok_off);
    const std::map<std::string, std::array<std::uint8_t, 32>> other_expected{
        {"glm5-synth.gguf", sha256_file(other_gguf)},
    };
    const Glm5GgufSet other_set = Glm5GgufSet::open_verified(other_gguf, other_expected);
    expect_throw([&] { (void)Glm5TipOnlySession(cfg, cp_disk, prof, est.required_device_bytes, &other_set); },
                 "reject DiskBackedOpenSet session construction with mismatched verified Glm5GgufSet*");

    const Glm5GgufSet unverified_set(tmp_gguf);
    expect_throw([&] { (void)Glm5TipOnlySession(cfg, cp_disk, prof, est.required_device_bytes, &unverified_set); },
                 "reject DiskBackedOpenSet session construction with unverified Glm5GgufSet*");

    {
      Glm5Config hf_cfg = cfg;
      hf_cfg.source_format = "hf";
      const Glm5VerifiedCheckpoint cp_hf_disk = Glm5VerifiedCheckpoint::from_verified_digest(
          cp_disk.manifest_sha256, 1, "safetensors", Glm5WeightBacking::DiskBackedOpenSet);
      expect_throw([&] { (void)Glm5TipOnlySession(hf_cfg, cp_hf_disk, prof, est.required_device_bytes, &live_set); },
                   "reject DiskBackedOpenSet session construction with non-GGUF checkpoint");
    }

    Glm5TipOnlySession live_sess(cfg, cp_disk, prof, est.required_device_bytes, &live_set);
    check(live_sess.identity() == id_disk && live_sess.weight_backing() == Glm5WeightBacking::DiskBackedOpenSet,
          "live disk-backed session derives matching identity and DiskBackedOpenSet backing");
    live_sess.commit_tokens(tip_toks);

    const auto r_disk_with_res_id =
        restore_session_prefix(live_sess, SessionLookupQuery{id_res, ext_toks, {}, {}, true});
    check(!r_disk_with_res_id.hit && r_disk_with_res_id.reused_tokens == 0 &&
              r_disk_with_res_id.reuse == Reuse::None &&
              r_disk_with_res_id.reason == "identity_not_reusable",
          "disk-backed session rejects ImmutableResident lookup identity");

    const SessionLookupQuery q_live{id_disk, ext_toks, {}, {}, true};
    const auto r_clean = restore_session_prefix(live_sess, q_live);
    check(r_clean.hit && r_clean.reused_tokens == 4 && r_clean.reuse == Reuse::Extend,
          "live disk-backed session hits before GGUF mutation");

    const std::uint64_t tok_off = live_set.shards()[0].data_start() + live_set.at_tensor("token_embd.weight").offset;
    flip_byte_at(tmp_gguf, tok_off);

    const auto l_mut = lookup_session_prefix(live_sess, q_live);
    const auto r_mut = restore_session_prefix(live_sess, q_live);
    check(!l_mut.hit && l_mut.reuse == Reuse::None,
          "live disk-backed session fails closed on lookup after in-place GGUF mutation");
    check(!r_mut.hit && r_mut.reuse == Reuse::None,
          "live disk-backed session fails closed on restore after in-place GGUF mutation");
    expect_throw([&] { (void)Glm5TipOnlySession(cfg, cp_disk, prof, est.required_device_bytes, &live_set); },
                 "reject DiskBackedOpenSet session construction after in-place GGUF mutation");
  }

  // 5. #821 BackendRegistry registration & duplicate rejection for ModelFamily::GlmFlash.
  {
    auto& reg = BackendRegistry::instance();
    reg.register_backend(BackendRegistration{
        ModelFamily::GlmFlash,
        "glm5-flash",
        [](const RuntimeOptions& opts) { return std::make_unique<DummyGlmBackend>(opts); },
    });
    const auto found = reg.find(ModelFamily::GlmFlash);
    check(found.has_value() && found->name == "glm5-flash", "BackendRegistry finds GlmFlash registration");
    const auto created = reg.create(ModelFamily::GlmFlash, ok_opts);
    check(created != nullptr && created->model_id() == "glm5-dummy", "BackendRegistry creates DummyGlmBackend");
    expect_throw([&] {
      reg.register_backend(BackendRegistration{
          ModelFamily::GlmFlash,
          "glm5-flash-dup",
          [](const RuntimeOptions& opts) { return std::make_unique<DummyGlmBackend>(opts); },
      });
    }, "BackendRegistry rejects duplicate GlmFlash registration");
  }

  std::printf("glm5_backend_contract: %d checks, %d failures\n", g_checks, g_failures);
  return g_failures == 0 ? 0 : 1;
}

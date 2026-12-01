// Pure-CPU unit test for ingine-validate golden case filtering & gated orig_* skip logic.
#include "case_filter.h"

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

int g_fail = 0;

#define CHECK(cond)                                                                              \
  do {                                                                                           \
    if (!(cond)) {                                                                               \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                       \
      ++g_fail;                                                                                  \
    }                                                                                            \
  } while (0)

std::vector<std::string> names_of(const std::vector<nlohmann::json>& entries) {
  std::vector<std::string> out;
  out.reserve(entries.size());
  for (const auto& e : entries) out.push_back(e.at("name").get<std::string>());
  return out;
}

}  // namespace

int main() {
  const fs::path manifest_path = fs::path(INGINE_GOLDEN_DIR) / "model" / "manifest.json";
  std::ifstream in(manifest_path);
  CHECK(static_cast<bool>(in));
  if (!in) return 1;
  nlohmann::json manifest = nlohmann::json::parse(in);

  // Use a guaranteed non-existent manifest model_dir to simulate an external tester without the gated pack.
  nlohmann::json missing_pack_manifest = manifest;
  missing_pack_manifest["model_dir"] = "/nonexistent/atlas_ingine_gated_orig_pack_absent";

  // 1. Greedy cases with --skip-missing-orig skip orig_kv16_chat cleanly and keep abl_kv16_chat + abl_kv16_t300.
  {
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "kv16_chat,kv16_t300";
    opt.skip_missing_orig = true;
    const auto res = ingine::validate::select_manifest_cases(missing_pack_manifest, opt);
    CHECK(!res.orig_pack_available);
    CHECK(res.skipped_orig == std::vector<std::string>({"orig_kv16_chat"}));
    CHECK(names_of(res.selected) == std::vector<std::string>({"abl_kv16_chat", "abl_kv16_t300"}));
  }

  // 2. Without --skip-missing-orig, legacy behavior keeps orig_kv16_chat.
  {
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "kv16_chat,kv16_t300";
    opt.skip_missing_orig = false;
    const auto res = ingine::validate::select_manifest_cases(missing_pack_manifest, opt);
    CHECK(res.skipped_orig.empty());
    CHECK(names_of(res.selected) == std::vector<std::string>({"abl_kv16_chat", "abl_kv16_t300", "orig_kv16_chat"}));
  }

  // 3. Explicit --include-orig runs orig_* even when manifest model_dir is absent.
  {
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "kv16_chat,kv16_t300";
    opt.skip_missing_orig = true;
    opt.include_orig = true;
    const auto res = ingine::validate::select_manifest_cases(missing_pack_manifest, opt);
    CHECK(res.orig_pack_available);
    CHECK(res.skipped_orig.empty());
    CHECK(names_of(res.selected) == std::vector<std::string>({"abl_kv16_chat", "abl_kv16_t300", "orig_kv16_chat"}));
  }

  // 4. Existing --orig-model-dir enables orig_* and resolves resolved_orig_model_dir.
  {
    const fs::path existing_dir = fs::path(INGINE_GOLDEN_DIR) / "model";
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "kv16_chat,kv16_t300";
    opt.skip_missing_orig = true;
    opt.orig_model_dir = existing_dir;
    const auto res = ingine::validate::select_manifest_cases(missing_pack_manifest, opt);
    CHECK(res.orig_pack_available);
    CHECK(res.skipped_orig.empty());
    CHECK(res.resolved_orig_model_dir == existing_dir);
    CHECK(names_of(res.selected) == std::vector<std::string>({"abl_kv16_chat", "abl_kv16_t300", "orig_kv16_chat"}));
  }

  // 5. Selecting ONLY orig_* when gated pack is absent leaves selected empty and records skipped_orig (exit 77 path).
  {
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "orig_";
    opt.skip_missing_orig = true;
    const auto res = ingine::validate::select_manifest_cases(missing_pack_manifest, opt);
    CHECK(!res.orig_pack_available);
    CHECK(res.selected.empty());
    CHECK(res.skipped_orig == std::vector<std::string>({"orig_kv16_chat", "orig_kv16_t2100"}));
  }

  // 6. Existing manifest model_dir (maintainer host) keeps orig_* automatically.
  {
    nlohmann::json present_pack_manifest = manifest;
    present_pack_manifest["model_dir"] = (fs::path(INGINE_GOLDEN_DIR) / "model").string();
    ingine::validate::CaseSelectionOptions opt;
    opt.filter = "kv16_chat,kv16_t300";
    opt.skip_missing_orig = true;
    const auto res = ingine::validate::select_manifest_cases(present_pack_manifest, opt);
    CHECK(res.orig_pack_available);
    CHECK(res.skipped_orig.empty());
    CHECK(names_of(res.selected) == std::vector<std::string>({"abl_kv16_chat", "abl_kv16_t300", "orig_kv16_chat"}));
  }

  if (g_fail != 0) {
    std::fprintf(stderr, "model_validate_case_filter: %d failure(s)\n", g_fail);
    return 1;
  }
  std::printf("model_validate_case_filter: all 6 checks passed\n");
  return 0;
}

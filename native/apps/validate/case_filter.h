// Golden case filtering and gated-original-pack skip logic for ingine-validate.
#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <filesystem>
#include <string>
#include <vector>

namespace ingine::validate {

struct CaseSelectionOptions {
  std::string filter;
  bool skip_missing_orig = false;
  bool include_orig = false;
  std::filesystem::path orig_model_dir;
};

struct CaseSelectionResult {
  std::vector<nlohmann::json> selected;
  std::vector<std::string> skipped_orig;
  bool orig_pack_available = false;
  std::string orig_pack_hint;
  std::filesystem::path resolved_orig_model_dir;
};

inline bool matches_case_filter(const std::string& name, const std::string& filter) {
  if (filter.empty()) return true;
  bool hit = false;
  for (std::size_t b = 0; b <= filter.size();) {
    const std::size_t e = std::min(filter.find(',', b), filter.size());
    hit |= e > b && name.find(filter.substr(b, e - b)) != std::string::npos;
    b = e + 1;
  }
  return hit;
}

inline bool is_original_pack_case(const nlohmann::json& entry) {
  const std::string name = entry.at("name").get<std::string>();
  const bool ablated = entry.value("ablated", true);
  return !ablated || name.rfind("orig_", 0) == 0;
}

inline CaseSelectionResult select_manifest_cases(const nlohmann::json& manifest, const CaseSelectionOptions& opt) {
  namespace fs = std::filesystem;
  CaseSelectionResult out;
  const std::string manifest_model_dir = manifest.value("model_dir", std::string{});
  std::error_code ec;

  if (opt.include_orig) {
    out.orig_pack_available = true;
    out.resolved_orig_model_dir = opt.orig_model_dir;
    out.orig_pack_hint = "forced via --include-orig / INGINE_VALIDATE_INCLUDE_ORIG";
  } else if (!opt.orig_model_dir.empty()) {
    out.orig_pack_available = fs::exists(opt.orig_model_dir, ec) && !ec;
    out.resolved_orig_model_dir = opt.orig_model_dir;
    out.orig_pack_hint = opt.orig_model_dir.string();
  } else if (!manifest_model_dir.empty()) {
    out.orig_pack_available = fs::exists(manifest_model_dir, ec) && !ec;
    out.orig_pack_hint = manifest_model_dir;
  } else {
    out.orig_pack_available = false;
    out.orig_pack_hint = "<unspecified manifest model_dir>";
  }

  for (const auto& entry : manifest.at("cases")) {
    const std::string name = entry.at("name").get<std::string>();
    if (!matches_case_filter(name, opt.filter)) continue;
    if (opt.skip_missing_orig && is_original_pack_case(entry) && !out.orig_pack_available) {
      out.skipped_orig.push_back(name);
      continue;
    }
    out.selected.push_back(entry);
  }
  return out;
}

}  // namespace ingine::validate

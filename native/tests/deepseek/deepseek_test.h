#pragma once

// Pure-CPU test helpers for DeepSeek Phase 0 tests (zero CUDA headers).
#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace ingine::model::deepseek::test {

struct Checker {
  int checks = 0;
  int failures = 0;

  bool expect(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
      ++failures;
      if (failures <= 40) {
        std::cerr << "FAIL: " << what << "\n";
      }
    }
    return ok;
  }

  int finish(const char* name) const {
    std::printf("%s: %d checks, %d failures\n", name, checks, failures);
    return failures == 0 ? 0 : 1;
  }
};

inline std::string read_file_bytes(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "Missing required test file: %s\n", path.c_str());
    std::exit(1);
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ss.str();
}

inline nlohmann::ordered_json load_ordered_json(const std::string& path) {
  return nlohmann::ordered_json::parse(read_file_bytes(path));
}

inline std::string source_deepseek_test_dir() {
  return std::string(INGINE_SOURCE_DIR) + "/tests/deepseek";
}

}  // namespace ingine::model::deepseek::test

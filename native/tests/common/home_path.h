#pragma once

// Developer-local default locations, given relative to $HOME. A test that uses one checks that the
// path exists and skips that part when it does not.
#include <cstdlib>
#include <string>

namespace ingine::test {

inline std::string home_path(const std::string& rel) {
  const char* home = std::getenv("HOME");
  return std::string(home ? home : "") + "/" + rel;
}

// "~/x" -> "$HOME/x"; any other path is returned unchanged.
inline std::string expand_home(const std::string& path) {
  return path.rfind("~/", 0) == 0 ? home_path(path.substr(2)) : path;
}

}  // namespace ingine::test

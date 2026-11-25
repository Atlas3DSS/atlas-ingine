#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ingine::model::deepseek {

// Pure-CPU HuggingFace BPE tokenizer for DeepSeek-V4.1-Flash (tokenizer.json):
// leftmost-longest added_tokens scan -> 3-stage Split(Isolated) -> ByteLevel -> BPE.
class DeepSeekTokenizer {
 public:
  bool load_file(const std::string& path, std::string* err = nullptr);
  bool load_json(const std::string& json_text, std::string* err = nullptr);

  bool is_loaded() const { return loaded_; }
  size_t vocab_size() const { return vocab_size_; }

  bool encode(std::string_view text,
              std::vector<int32_t>* out_ids,
              std::string* err = nullptr,
              bool add_special_tokens = false) const;

  std::string decode(const int32_t* ids, size_t n, bool skip_special_tokens = true) const;
  std::string decode(const std::vector<int32_t>& ids, bool skip_special_tokens = true) const {
    return decode(ids.data(), ids.size(), skip_special_tokens);
  }

  bool is_special_id(int32_t id) const;

  // Exposed for unit diagnostics on the 3-stage Isolated pre-tokenizer.
  static std::vector<std::string> pretokenize_segment(std::string_view segment);

 private:
  struct AddedToken {
    int32_t id = -1;
    std::string content;
    bool special = false;
  };

  struct MergeResult {
    int32_t rank = -1;
    int32_t merged_id = -1;
  };

  bool loaded_ = false;
  size_t vocab_size_ = 0;

  std::vector<std::string> id_to_piece_;
  std::unordered_map<std::string, int32_t> vocab_;
  std::unordered_map<uint64_t, MergeResult> merges_;
  std::unordered_map<int32_t, AddedToken> added_by_id_;
  std::unordered_map<uint8_t, std::vector<AddedToken>> added_by_first_byte_;

  // GPT-2 ByteLevel lookup tables.
  int32_t byte_token_id_[256]{};
  std::string byte_to_utf8_[256];
  std::unordered_map<uint32_t, uint8_t> unicode_to_byte_;

  void init_byte_level_tables();
  void encode_segment(std::string_view segment, std::vector<int32_t>* out_ids) const;
  void bpe_encode_piece(std::string_view raw_piece, std::vector<int32_t>* out_ids) const;
};

}  // namespace ingine::model::deepseek

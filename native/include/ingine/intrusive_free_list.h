// O(1) fixed-capacity array-backed intrusive doubly-linked free list (zero per-operation heap allocation).
//
// Clean-room implementation of an O(1) intrusive free-list allocator informed conceptually by
// tobi/dgx-station-autoresearch (docs/knowledge/; unlicensed — zero source code copied).
//
// Invariants enforced fail-closed:
//   * Element IDs lie strictly in [0, capacity).
//   * Duplicate insertion (double-free) or removing an absent element throws std::logic_error.
//   * Every push_front / push_back / pop_front / pop_back / remove / contains / size / empty runs in O(1)
//     with zero dynamic allocations after init().
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace ingine {

class IntrusiveFreeList {
 public:
  static constexpr std::int32_t kInvalid = -1;

  void init(int capacity, bool fill_ascending = false) {
    if (capacity < 0) throw std::invalid_argument("IntrusiveFreeList: negative capacity");
    capacity_ = capacity;
    nodes_.assign(static_cast<std::size_t>(capacity), Node{});
    head_ = kInvalid;
    tail_ = kInvalid;
    size_ = 0;
    if (fill_ascending && capacity > 0) {
      for (int i = 0; i < capacity; ++i) {
        Node& n = nodes_[static_cast<std::size_t>(i)];
        n.prev = (i > 0) ? (i - 1) : kInvalid;
        n.next = (i + 1 < capacity) ? (i + 1) : kInvalid;
        n.present = 1;
      }
      head_ = 0;
      tail_ = capacity - 1;
      size_ = capacity;
    }
  }

  void clear() noexcept {
    std::int32_t cur = head_;
    while (cur != kInvalid) {
      Node& n = nodes_[static_cast<std::size_t>(cur)];
      const std::int32_t nxt = n.next;
      n.prev = kInvalid;
      n.next = kInvalid;
      n.present = 0;
      cur = nxt;
    }
    head_ = kInvalid;
    tail_ = kInvalid;
    size_ = 0;
  }

  [[nodiscard]] int capacity() const noexcept { return capacity_; }
  [[nodiscard]] int size() const noexcept { return size_; }
  [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
  [[nodiscard]] int front() const noexcept { return head_; }
  [[nodiscard]] int back() const noexcept { return tail_; }

  [[nodiscard]] bool contains(int id) const noexcept {
    if (id < 0 || id >= capacity_) return false;
    return nodes_[static_cast<std::size_t>(id)].present != 0;
  }

  void push_front(int id) {
    check_id(id);
    Node& n = nodes_[static_cast<std::size_t>(id)];
    if (n.present != 0) throw std::logic_error("IntrusiveFreeList: duplicate push_front");
    n.prev = kInvalid;
    n.next = head_;
    n.present = 1;
    if (head_ != kInvalid) {
      nodes_[static_cast<std::size_t>(head_)].prev = id;
    } else {
      tail_ = id;
    }
    head_ = id;
    ++size_;
  }

  void push_back(int id) {
    check_id(id);
    Node& n = nodes_[static_cast<std::size_t>(id)];
    if (n.present != 0) throw std::logic_error("IntrusiveFreeList: duplicate push_back");
    n.prev = tail_;
    n.next = kInvalid;
    n.present = 1;
    if (tail_ != kInvalid) {
      nodes_[static_cast<std::size_t>(tail_)].next = id;
    } else {
      head_ = id;
    }
    tail_ = id;
    ++size_;
  }

  void remove(int id) {
    check_id(id);
    Node& n = nodes_[static_cast<std::size_t>(id)];
    if (n.present == 0) throw std::logic_error("IntrusiveFreeList: removing absent id");
    if (n.prev != kInvalid) {
      nodes_[static_cast<std::size_t>(n.prev)].next = n.next;
    } else {
      head_ = n.next;
    }
    if (n.next != kInvalid) {
      nodes_[static_cast<std::size_t>(n.next)].prev = n.prev;
    } else {
      tail_ = n.prev;
    }
    n.prev = kInvalid;
    n.next = kInvalid;
    n.present = 0;
    --size_;
  }

  int pop_front() {
    if (head_ == kInvalid) return kInvalid;
    const int id = head_;
    remove(id);
    return id;
  }

  int pop_back() {
    if (tail_ == kInvalid) return kInvalid;
    const int id = tail_;
    remove(id);
    return id;
  }

  // Invokes `fn(int id)` for each present ID from front to back; stops early if `fn` returns false.
  template <typename Fn>
  void for_each(Fn&& fn) const {
    std::int32_t cur = head_;
    while (cur != kInvalid) {
      const std::int32_t nxt = nodes_[static_cast<std::size_t>(cur)].next;
      if (!fn(cur)) break;
      cur = nxt;
    }
  }

  // Exhaustive structural consistency check (O(capacity); intended for unit tests / assertions).
  [[nodiscard]] bool verify_invariants() const noexcept {
    if (capacity_ < 0 || static_cast<int>(nodes_.size()) != capacity_) return false;
    if (size_ < 0 || size_ > capacity_) return false;
    if (size_ == 0) {
      if (head_ != kInvalid || tail_ != kInvalid) return false;
      for (const Node& n : nodes_) {
        if (n.present != 0 || n.prev != kInvalid || n.next != kInvalid) return false;
      }
      return true;
    }
    if (head_ < 0 || head_ >= capacity_ || tail_ < 0 || tail_ >= capacity_) return false;
    if (nodes_[static_cast<std::size_t>(head_)].prev != kInvalid) return false;
    if (nodes_[static_cast<std::size_t>(tail_)].next != kInvalid) return false;

    int walked = 0;
    std::int32_t prev = kInvalid;
    std::int32_t cur = head_;
    while (cur != kInvalid) {
      if (cur < 0 || cur >= capacity_ || walked >= capacity_) return false;
      const Node& n = nodes_[static_cast<std::size_t>(cur)];
      if (n.present == 0 || n.prev != prev) return false;
      prev = cur;
      cur = n.next;
      ++walked;
    }
    if (prev != tail_ || walked != size_) return false;

    int present_count = 0;
    for (const Node& n : nodes_) {
      if (n.present != 0) {
        ++present_count;
      } else if (n.prev != kInvalid || n.next != kInvalid) {
        return false;
      }
    }
    return present_count == size_;
  }

 private:
  struct Node {
    std::int32_t prev = kInvalid;
    std::int32_t next = kInvalid;
    std::uint8_t present = 0;
  };

  void check_id(int id) const {
    if (id < 0 || id >= capacity_) throw std::out_of_range("IntrusiveFreeList: id out of range");
  }

  int capacity_ = 0;
  std::int32_t head_ = kInvalid;
  std::int32_t tail_ = kInvalid;
  int size_ = 0;
  std::vector<Node> nodes_;
};

}  // namespace ingine

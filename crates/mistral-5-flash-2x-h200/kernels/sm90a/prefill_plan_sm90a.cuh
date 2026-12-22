#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace flash422b {

constexpr uint32_t kBatchRows = 256;
constexpr uint32_t kPrefillRows = 3072;
constexpr uint32_t kDefaultPrefillRows = 2048;
static_assert(kDefaultPrefillRows <= kPrefillRows && kPrefillRows % kBatchRows == 0);

inline uint32_t prefill_limit(const char *arg, bool tp2) {
    if (!arg || std::strcmp(arg, "2048") == 0) return tp2 ? kDefaultPrefillRows : kBatchRows;
    if (std::strcmp(arg, "256") == 0) return kBatchRows;
    if (std::strcmp(arg, "512") == 0) return tp2 ? 512u : kBatchRows;
    if (std::strcmp(arg, "1024") == 0) return tp2 ? 1024u : kBatchRows;
    if (std::strcmp(arg, "1536") == 0) return tp2 ? 1536u : kBatchRows;
    if (std::strcmp(arg, "3072") == 0) return tp2 ? kPrefillRows : kBatchRows;
    return 0u;
}

constexpr size_t prefill_chunk(size_t remaining, size_t limit, bool has_images = false) {
    if (has_images) limit = std::min<size_t>(limit, kDefaultPrefillRows);
    const size_t chunk = std::min(remaining, limit);
    return chunk < kBatchRows ? chunk : chunk - chunk % kBatchRows;
}

constexpr bool split_gate_rows(int rows, bool core, bool bf16, uint64_t inputs, uint64_t outputs) {
    return rows > static_cast<int>(kBatchRows) && core && bf16 && inputs == 5632 && outputs <= 1024;
}

template <class Item>
inline bool valid_batch_position(const Item *items, int row) {
    const auto &item = items[row];
    if (row && item.slot == items[row - 1].slot) {
        return item.hot == items[row - 1].hot &&
            item.row.position == items[row - 1].row.position + 1u;
    }
    if (item.row.position != item.slot->position) return false;
    for (int i = 0; i < row; ++i) {
        if (items[i].slot == item.slot || items[i].hot == item.hot) return false;
    }
    return true;
}

}

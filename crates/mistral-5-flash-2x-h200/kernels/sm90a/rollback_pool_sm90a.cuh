#pragma once

#include <cstddef>
#include <cstdint>

namespace flash422b {

inline uint8_t *rollback_window(void *base, size_t bytes, size_t stride, size_t index) {
    if (!base || !stride || index >= bytes / stride) return nullptr;
    return static_cast<uint8_t *>(base) + index * stride;
}

}

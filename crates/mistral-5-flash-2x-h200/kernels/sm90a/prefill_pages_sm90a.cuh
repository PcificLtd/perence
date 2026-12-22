#pragma once

inline Flash422bStatus complete_prefill_pages(State &state, const BatchItem *items, int rows) {
    for (int begin = 0; begin < rows;) {
        Slot &slot = *items[begin].slot;
        HotSlot &hot = *items[begin].hot;
        uint64_t first = UINT64_MAX;
        uint64_t last = 0;
        int end = begin;
        do {
            const auto &row = items[end++].row;
            if (!row.owner) {
                continue;
            }
            const uint64_t ordinal = flash422b_logical_ordinal(state, row.position);
            if (ordinal >= slot.page_count) {
                return FLASH422B_ERR_INVALID;
            }
            PageRef &ref = slot.pages[ordinal];
            if (ref.physical != row.physical || ref.logical != row.logical_page ||
                ref.generation != slot.generation) {
                return FLASH422B_ERR_CUDA;
            }
            ref.tokens = std::max(ref.tokens, row.within + 1u);
            first = std::min(first, ordinal);
            last = ordinal;
        } while (end < rows && items[end].slot == &slot);
        if (first <= last) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                static_cast<PageRef *>(hot.device_pages.ptr) + first, slot.pages + first,
                (last - first + 1u) * sizeof(PageRef), cudaMemcpyHostToDevice, state.stream)));
        }
        slot.position = items[end - 1].row.position + 1u;
        slot.input_token = items[end - 1].row.token;
        begin = end;
    }
    return FLASH422B_OK;
}

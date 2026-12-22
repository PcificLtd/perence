#pragma once

namespace flash422b {

template <size_t Capacity = kBatchRows>
struct PrefillItems {
    BatchItem rows[Capacity];
    size_t used;
    explicit PrefillItems(size_t count = Capacity) : used(std::min(count, Capacity)) {}
    ~PrefillItems() { secure_zero(rows, used * sizeof(BatchItem)); }
};

inline Flash422bStatus fill_prefill_rows(State &state, uint32_t index, Slot &slot, HotSlot &hot,
        const uint64_t *pages, size_t page_count, const uint32_t *tokens,
        size_t base, size_t rows, BatchItem *items) {
    uint64_t previous = UINT64_MAX;
    uint32_t pending = 0;
    for (size_t row = 0; row < rows; ++row) {
        const uint64_t position = slot.position + row;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        if (position >= state.config.max_context || ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        if (state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank)) {
            pending = previous == ordinal ? pending + 1u : 0u;
            previous = ordinal;
        }
        items[row] = BatchItem{&slot, &hot, {}};
        auto &meta = items[row].row;
        meta.position = position;
        meta.logical_page = pages[ordinal];
        meta.token = tokens[base + row];
        meta.sequence = index;
        meta.time = static_cast<uint32_t>(base + row);
        bool owner = false;
        FLASH422B_CHECK(page_at(state, slot, hot, position, pages[ordinal],
            &meta.physical, &owner, &meta.within, pending));
        meta.owner = owner ? 1u : 0u;
    }
    return FLASH422B_OK;
}

inline Flash422bStatus finish_prefill_logits(State &state, const BatchItem &last) {
    Slot &slot = *last.slot;
    HotSlot &hot = *last.hot;
    const bool draft_ready = state.config.mtp_depth > 0u && state.mtp.count > 0;
    if (draft_ready) {
        slot.draft_position = last.row.position;
        FLASH422B_CHECK(draft_sidecar(state, slot, hot, last.row.token, last.row.logical_page,
            static_cast<const uint16_t *>(hot.target_hidden.ptr)));
    }
    slot.logits_fresh = draft_ready;
    float logprob = 0.0f;
    FLASH422B_CHECK(sample_current(state, static_cast<const float *>(hot.current_logits.ptr),
        &slot.predicted, &logprob, true, false));
    slot.predicted_emitted = 0u;
    return FLASH422B_OK;
}

}

extern "C" Flash422bStatus flash422b_prefill_batch(Flash422bEngine *engine,
        const Flash422bPrompt *prompts, size_t count) {
    using namespace flash422b;
    if (!engine || !prompts || count < 2 || count > kBatchRows ||
        count > engine->state.config.hot_slots || engine->state.config.mode != FLASH422B_TP2) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    const size_t threshold = static_cast<size_t>(state.moe_wgmma_min_rows);
    const bool grouped_experts = prompts[0].token_count >= threshold;
    size_t rows = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &p = prompts[i];
        if (!p.tokens || !p.pages || !p.generation || p.slot >= state.config.max_virtual_slots ||
            state.slots[p.slot].active || p.token_count < 16 || p.token_count > kBatchRows - rows ||
            p.token_count > state.config.max_context || p.page_count > state.max_pages_per_slot ||
            p.page_count != (p.token_count - 1u) / state.config.page_tokens + 1u ||
            (p.token_count >= threshold) != grouped_experts) {
            return FLASH422B_ERR_INVALID;
        }
        for (size_t j = 0; j < i; ++j) {
            if (prompts[j].slot == p.slot) {
                return FLASH422B_ERR_INVALID;
            }
        }
        for (size_t j = 0; j < p.token_count; ++j) {
            if (p.tokens[j] >= kVocab) {
                return FLASH422B_ERR_INVALID;
            }
        }
        rows += p.token_count;
    }
    if (rows > state.config.max_batch_tokens) {
        return FLASH422B_ERR_INVALID;
    }
    PrefillItems<kBatchRows> items(rows);
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto &p = prompts[i];
        Slot *slot = nullptr;
        HotSlot *hot = nullptr;
        FLASH422B_CHECK(prepare_slot(state, p.slot, p.generation, &slot, &hot));
        slot->predicted_emitted = 0;
        slot->has_pending_bonus = false;
        slot->pending_bonus = 0u;
        FLASH422B_CHECK(fill_prefill_rows(state, p.slot, *slot, *hot, p.pages,
            p.page_count, p.tokens, 0, p.token_count, items.rows + offset));
        offset += p.token_count;
    }
    const bool enabled = state.moe_wgmma_enabled;
    state.moe_wgmma_enabled = enabled && grouped_experts;
    state.packed_prompts = prompts;
    state.packed_rows = static_cast<int>(rows);
    state.packed_count = count;
    const auto status = forward_rows(state, items.rows, static_cast<int>(rows), true,
        nullptr, nullptr, 0, 0, nullptr, 0u, false, nullptr, nullptr, nullptr, 0);
    state.packed_prompts = nullptr;
    state.packed_rows = 0;
    state.packed_count = 0;
    state.moe_wgmma_enabled = enabled;
    FLASH422B_CHECK(status);
    offset = 0;
    if (const auto *head = packed_head(state)) {
        for (size_t i = 0; i < count; ++i) {
            offset += prompts[i].token_count;
            items.rows[i] = items.rows[offset - 1u];
        }
        return packed_head_logits(state, *head, items.rows, static_cast<int>(count));
    }
    float *local = batch<float>(state, BatchLocalLogits);
    for (size_t i = 0; i < count; ++i) {
        offset += prompts[i].token_count;
        const auto &last = items.rows[offset - 1u];
        FLASH422B_CHECK(linear(state, state.core,
            static_cast<const uint16_t *>(last.hot->target_hidden.ptr), 1, local, "output.weight"));
        FLASH422B_CHECK(allgather_float(state, local, kLocalVocab,
            static_cast<float *>(last.hot->current_logits.ptr)));
        FLASH422B_CHECK(finish_prefill_logits(state, last));
    }
    return FLASH422B_OK;
}

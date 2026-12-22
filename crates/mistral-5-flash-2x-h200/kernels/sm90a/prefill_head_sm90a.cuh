#pragma once

namespace flash422b {

inline const Flash422bTensorDesc *packed_head(State &state) {
    if (state.config.mtp_depth && state.mtp_prenorm_hidden) return nullptr;
    const auto *head = table_find(state.core, "output.weight");
    if (!head || !head->data || head->shape_count != 2 ||
        head->shape[0] != kLocalVocab || head->shape[1] != kHidden ||
        (reinterpret_cast<uintptr_t>(head->data) & 15u)) return nullptr;
    if (head->dtype == FLASH422B_BF16) return head;
    if (!state.use_h200_fp8 || !head->scales || head->dtype != FLASH422B_FP8_E4M3 ||
        head->scale_mode != FLASH422B_FP8_SCALE_BLK32K) return nullptr;
    return head;
}

inline Flash422bStatus packed_head_logits(State &state, const Flash422bTensorDesc &head,
        BatchItem *items, int count) {
    const bool draft = state.config.mtp_depth && state.mtp.count;
    const int rows = draft ? 2 * count : count;
    if (draft) {
        for (int i = 0; i < count; ++i) {
            const auto &last = items[i];
            last.slot->draft_position = last.row.position;
            FLASH422B_CHECK(draft_sidecar(state, *last.slot, *last.hot, last.row.token,
                last.row.logical_page, static_cast<const uint16_t *>(last.hot->target_hidden.ptr),
                nullptr, true));
        }
    }
    uint16_t *hidden = batch<uint16_t>(state, BatchTargetHidden);
    float *local = batch<float>(state, BatchLocalLogits);
    float *logits = batch<float>(state, BatchLogits);
    for (int i = 0; i < rows; ++i) {
        const auto &hot = *items[i < count ? i : i - count].hot;
        const auto &source = i < count ? hot.target_hidden : hot.draft_hidden;
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hidden + i * kHidden, source.ptr,
            kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream)));
    }
    state.fp8_cache_src = nullptr;
    if (head.dtype == FLASH422B_BF16) {
        const auto *weights = static_cast<const uint16_t *>(head.data);
        for (int i = 0; i < rows; i += 4) {
            FLASH422B_CHECK(from_h200(h200_bf16_lm_head(weights, hidden + i * kHidden,
                local + i * kLocalVocab, std::min(4, rows - i), kLocalVocab, kHidden, state.stream)));
        }
    } else {
        const auto &scratch = state.fp8_split_partials;
        FLASH422B_CHECK(from_h200(h200_fp8_prefill_head(static_cast<const uint8_t *>(head.data),
            static_cast<const float *>(head.scales), hidden, local, rows, state.stream,
            scratch.ptr, std::min(scratch.bytes, kMainPartialsCap * sizeof(float)))));
    }
    FLASH422B_CHECK(allgather_float_rows(state, local, kLocalVocab, rows, logits));
    for (int i = 0; i < rows; ++i) {
        const auto &item = items[i < count ? i : i - count];
        const auto &dest = i < count ? item.hot->current_logits : item.hot->draft_logits;
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(dest.ptr, logits + i * kVocab,
            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
        item.slot->logits_fresh = draft;
    }
    return sample_rows(state, items, count, false, false, nullptr, nullptr);
}

}

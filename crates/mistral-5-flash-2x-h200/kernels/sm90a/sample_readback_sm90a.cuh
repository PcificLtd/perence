#pragma once

template <size_t Capacity>
struct SampleOutput {
    uint32_t *tokens;
    int rows;

    float *scores() const {
        return reinterpret_cast<float *>(tokens + rows);
    }

    float *lse() const {
        static_assert(Capacity == 1u);
        return scores() + 1;
    }

    Flash422bStatus publish(State &state, uint32_t *next_tokens, float *logprobs,
            BatchItem *items = nullptr, bool emitted = true, float *sequence_lse = nullptr) const {
        static_assert(sizeof(float) == sizeof(uint32_t));
        if (!tokens || rows <= 0 || static_cast<size_t>(rows) > Capacity ||
            (next_tokens == nullptr) != (logprobs == nullptr) || (!next_tokens && !items) ||
            (sequence_lse && Capacity != 1u)) {
            return FLASH422B_ERR_INVALID;
        }
        uint32_t data[2u * Capacity + (Capacity == 1u)];
        const size_t width = static_cast<size_t>(rows) * sizeof(uint32_t);
        const size_t bytes = 2u * width + (sequence_lse ? sizeof(float) : 0u);
        auto status = cuda_status(cudaMemcpyAsync(data, tokens, bytes, cudaMemcpyDeviceToHost, state.stream));
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
        if (status == FLASH422B_OK) {
            for (int row = 0; row < rows; ++row) {
                float score;
                std::memcpy(&score, data + rows + row, sizeof(score));
                if (data[row] >= kVocab || !std::isfinite(score)) {
                    status = FLASH422B_ERR_CUDA;
                    break;
                }
            }
        }
        if constexpr (Capacity == 1u) {
            if (status == FLASH422B_OK && sequence_lse) {
                float score;
                std::memcpy(&score, data + 2u, sizeof(score));
                if (std::isfinite(score)) *sequence_lse = score;
                else status = FLASH422B_ERR_CUDA;
            }
        }
        if (status == FLASH422B_OK) {
            if (items) {
                for (int row = 0; row < rows; ++row) {
                    items[row].slot->predicted = data[row];
                    items[row].slot->predicted_emitted = emitted ? 1u : 0u;
                }
            }
            if (next_tokens) {
                std::memcpy(next_tokens, data, width);
                std::memcpy(logprobs, data + rows, width);
            }
        }
        secure_zero(data, bytes);
        return status;
    }
};

#pragma once

struct DecodeTargets {
    struct Row {
        uint4 *streams;
        uint4 *target;
        uint4 *logits;
        PageRef *pages;
    };
    Row rows[kBatchRows];
};

constexpr int kScatterStream = kHidden / 4;
constexpr int kScatterTarget = kHidden / 8;
constexpr int kScatterLogits = kVocab / 4;
constexpr int kScatterBlocks = (kScatterLogits + 3 * kScatterStream + kScatterTarget + 1023) / 1024;
static_assert(kHidden % 8 == 0 && kScatterLogits % 1024 == 0 && kVocab % 4 == 0);

__global__ void __launch_bounds__(256) flash422b_scatter_decode_kernel(
        const uint4 *streams, const uint4 *target, const uint4 *logits,
        const __grid_constant__ DecodeTargets destinations, const StepState *steps, int rows) {
    const int row = blockIdx.y;
    const auto &out = destinations.rows[row];
    const int start = blockIdx.x * 1024 + threadIdx.x;
    if (start < kScatterLogits) {
        for (int i = 0; i < 4; ++i) {
            const int col = start + i * 256;
            out.logits[col] = logits[row * kScatterLogits + col];
        }
        return;
    }
    if (start == (kScatterBlocks - 1) * 1024 && steps[row].owner != 0u) {
        auto &page = out.pages[steps[row].page_ordinal];
        const uint32_t next = steps[row].within + 1u;
        if (next > page.tokens) page.tokens = next;
    }
    for (int i = 0; i < 4; ++i) {
        const int col = start + i * 256 - kScatterLogits;
        if (col < 3 * kScatterStream) {
            const int stream = col / kScatterStream;
            out.streams[col] = streams[(stream * rows + row) * kScatterStream + col % kScatterStream];
        } else if (col < 3 * kScatterStream + kScatterTarget) {
            const int index = col - 3 * kScatterStream;
            out.target[index] = target[row * kScatterTarget + index];
        }
    }
}

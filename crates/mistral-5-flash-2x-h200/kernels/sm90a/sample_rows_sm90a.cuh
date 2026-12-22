#pragma once

#include "h200_engine_api.h"

struct H200DraftSampleDesc {
    const float *logits;
    const uint64_t *grammar_mask;
    size_t mask_words;
    float temperature;
    float top_p;
    float min_p;
    int greedy;
    uint64_t seed;
    uint64_t step;
    uint32_t *out_token;
    float *out_probs;
};

struct H200MtpVerifyDesc {
    const uint32_t *drafts;
    const float *row0_logits;
    const float *row1_logits;
    const float *draft_probs;
    const uint64_t *grammar_mask;
    size_t mask_words;
    int depth;
    float temperature;
    float top_p;
    float min_p;
    int greedy;
    uint64_t seed;
    uint64_t step;
    int *accepted;
    uint32_t *output;
    float *out_logprobs;
};

extern "C" H200Status h200_mtp_verify_leviathan(
    const uint32_t *drafts, const float *target_logits, const float *draft_probs,
    const uint64_t *grammar_mask, size_t mask_words, int depth, int vocab,
    float temperature, float top_p, float min_p, int greedy,
    uint64_t seed, uint64_t step, int *accepted, uint32_t *output,
    float *out_logprobs, void *stream);
extern "C" H200Status h200_draft_sample_batch(
    const H200DraftSampleDesc *descs_dev, int num_seqs, int vocab, int mode, void *stream);
extern "C" H200Status h200_mtp_verify_leviathan_batch(
    const H200MtpVerifyDesc *descs_dev, int num_seqs, int max_depth, int vocab,
    int mode, void *stream);

namespace h200_sampling {

constexpr int kMaxima = 64;
constexpr int kPartials = 128;
constexpr int kDrawParts = 64;

struct Row {
    float inverse_temperature;
    float min_log;
    uint64_t seed;
    uint64_t step;
    uint64_t domain;
};

struct Workspace {
    float maximum[kMaxima];
    float sums[kPartials];
    double totals[kDrawParts];
    uint32_t last[kDrawParts];
};

H200Status sample_rows(const float *logits, float *probabilities, int vocab, const Row *options,
                       int rows, Workspace *workspace, uint32_t *tokens, float *scores, void *stream);

H200Status draw(const float *probabilities, int vocab, uint64_t seed, uint64_t step, uint64_t domain,
                double *totals, uint32_t *last, uint32_t *token, float *score, void *stream);

}

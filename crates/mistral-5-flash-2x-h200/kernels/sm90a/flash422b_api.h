#ifndef FLASH422B_API_H
#define FLASH422B_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900 || !defined(__CUDA_ARCH_FEAT_SM90_ALL))
#error "Flash422b requires sm_90a"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum Flash422bStatus {
    FLASH422B_OK = 0,
    FLASH422B_ERR_INVALID = 1,
    FLASH422B_ERR_CUDA = 2,
    FLASH422B_ERR_UNSUPPORTED = 3,
    FLASH422B_ERR_INCOMPLETE = 4
} Flash422bStatus;

typedef enum Flash422bDtype {
    FLASH422B_BF16 = 0,
    FLASH422B_F32 = 1,
    FLASH422B_FP8_E4M3 = 2,
    FLASH422B_MXFP4_E2M1 = 3,
    FLASH422B_E8M0 = 4,
    FLASH422B_U8 = 5
} Flash422bDtype;

typedef enum Flash422bParallelMode {
    FLASH422B_TP2 = 0,
    FLASH422B_DCP2 = 1
} Flash422bParallelMode;

typedef enum Flash422bSharding {
    FLASH422B_REPLICATED = 0,
    FLASH422B_ROWS = 1,
    FLASH422B_COLS = 2
} Flash422bSharding;

typedef enum Flash422bFp8ScaleMode {
    FLASH422B_FP8_SCALE_ROW = 0,
    FLASH422B_FP8_SCALE_BLK128X128 = 1,
    FLASH422B_FP8_SCALE_BLK32K = 2
} Flash422bFp8ScaleMode;

typedef struct Flash422bTensorDesc {
    const char *name;
    const void *data;
    const void *scales;
    uint64_t byte_len;
    uint64_t scale_byte_len;
    uint64_t shape[4];
    uint32_t shape_count;
    uint32_t dtype;
    uint32_t sharding;
    uint32_t scale_mode;
} Flash422bTensorDesc;

typedef struct Flash422bRankWeights {
    const Flash422bTensorDesc *entries;
    size_t count;
    uint32_t rank;
    uint32_t mode;
    uint32_t world_size;
    uint32_t reserved;
} Flash422bRankWeights;

typedef struct Flash422bPeerView {
    const void *input;
    void *output;
    uint32_t *doorbell;
} Flash422bPeerView;

typedef struct Flash422bConfig {
    int device;
    int rank;
    int peer;
    uint32_t mode;
    uint32_t kv_dtype;
    uint32_t draft_kv_dtype;
    uint32_t max_virtual_slots;
    uint32_t hot_slots;
    uint32_t max_pages;
    uint32_t max_context;
    uint32_t page_tokens;
    uint32_t max_batch_tokens;
    uint32_t mtp_depth;
    uint32_t mtp_max_batch_seqs;
    uint32_t bootstrap_group;
    uint64_t workspace_bytes;
    uint64_t max_host_swap_bytes;
    void *stream;
    void *collective;
    Flash422bPeerView peer_view;
    uint32_t *local_doorbell;
    uint32_t *token_doorbell;
    uint64_t physical_l2_bytes;
    uint64_t persisting_l2_max_bytes;
    uint64_t access_policy_max_window_bytes;
} Flash422bConfig;

typedef struct Flash422bL2Readback {
    uint64_t physical_l2_bytes;
    uint64_t persisting_l2_limit_bytes;
    uint64_t access_policy_window_bytes;
} Flash422bL2Readback;

typedef struct Flash422bPartialView {
    uint32_t *indices;
    float *scores;
    float *output;
    float *max_logits;
    float *log_sum_exps;
    uint32_t count;
    uint32_t capacity;
    uint32_t heads;
    uint32_t dim;
    float sequence_lse;
    uint32_t token;
    float logprob;
    uint32_t has_token;
    uint32_t reserved;
} Flash422bPartialView;

typedef struct Flash422bSampling {
    float temperature;
    float top_p;
    float min_p;
    uint64_t seed;
    uint64_t step;
    const uint64_t *mask;
    size_t mask_words;
    uint32_t greedy;
    uint32_t domain;
    uint32_t retire_draft;
} Flash422bSampling;

typedef struct Flash422bIpcExport {
    uint8_t data_handle[64];
    uint8_t doorbell_handle[64];
} Flash422bIpcExport;

typedef struct Flash422bEngine Flash422bEngine;

Flash422bStatus flash422b_create(const Flash422bConfig *config, Flash422bEngine **out);
Flash422bStatus flash422b_destroy(Flash422bEngine *engine);
Flash422bStatus flash422b_l2_readback(Flash422bEngine *engine,
                                      Flash422bL2Readback *out);
Flash422bStatus flash422b_set_l2_cap(Flash422bEngine *engine, uint64_t persisting_cap_bytes);
Flash422bStatus flash422b_bind_peer_ipc(Flash422bEngine *engine,
                                        const Flash422bPeerView *peer_view,
                                        uint32_t *local_doorbell);
Flash422bStatus flash422b_export_peer_ipc(Flash422bEngine *engine,
                                          Flash422bIpcExport *out);
Flash422bStatus flash422b_open_peer_ipc(Flash422bEngine *engine,
                                        const Flash422bIpcExport *peer_export);
Flash422bStatus flash422b_set_green_ctx_split(Flash422bEngine *engine,
                                              uint32_t decode_sm_count,
                                              uint32_t prefill_sm_count);
Flash422bStatus flash422b_decode_graph_capture(Flash422bEngine *engine, uint32_t slot,
                                               uint64_t page, uint64_t generation,
                                               uint32_t token);
Flash422bStatus flash422b_decode_graph_launch(Flash422bEngine *engine, uint32_t slot,
                                              uint64_t page, uint64_t generation,
                                              uint32_t token, uint32_t *next_token,
                                              float *logprob);
Flash422bStatus flash422b_bind_rank(Flash422bEngine *engine, const Flash422bRankWeights *weights);
Flash422bStatus flash422b_bind_mtp(Flash422bEngine *engine, const Flash422bRankWeights *weights);
Flash422bStatus flash422b_bind_vision(Flash422bEngine *engine, const Flash422bRankWeights *weights);
typedef struct Flash422bPrompt {
    const uint64_t *pages;
    size_t page_count;
    const uint32_t *tokens;
    size_t token_count;
    uint64_t generation;
    uint32_t slot;
} Flash422bPrompt;

Flash422bStatus flash422b_prefill_batch(Flash422bEngine *engine,
                                        const Flash422bPrompt *prompts, size_t count);
Flash422bStatus flash422b_prefill(Flash422bEngine *engine, uint32_t slot, uint64_t generation,
                                  const uint64_t *pages, size_t page_count,
                                  const uint32_t *tokens, size_t token_count,
                                  const uint32_t *embedding_positions,
                                  const uint16_t *embedding_values, size_t embedding_count);
Flash422bStatus flash422b_prefill_ex(Flash422bEngine *engine, uint32_t slot, uint64_t generation,
                                     const uint64_t *pages, size_t page_count,
                                     const uint32_t *tokens, size_t token_count,
                                     const uint32_t *embedding_positions,
                                     const uint16_t *embedding_values, size_t embedding_count,
                                     uint32_t emit_logits);
Flash422bStatus flash422b_decode(Flash422bEngine *engine, uint32_t slot, uint64_t page,
                                 uint64_t generation, uint32_t token,
                                 uint32_t *next_token, float *logprob);
Flash422bStatus flash422b_advance_token(Flash422bEngine *engine, uint32_t slot, uint64_t page,
                                        uint64_t generation, uint32_t token);
Flash422bStatus flash422b_advance_with_draft(Flash422bEngine *engine, uint32_t slot, uint64_t page,
                                        uint64_t generation, uint32_t token);
Flash422bStatus flash422b_sample_current(Flash422bEngine *engine, uint32_t slot,
                                         uint64_t generation, uint32_t *next_token,
                                         float *logprob);
Flash422bStatus flash422b_sample_current_with(Flash422bEngine *engine, uint32_t slot,
                                             uint64_t generation,
                                             const Flash422bSampling *sampling,
                                             uint32_t *next_token, float *logprob);
Flash422bStatus flash422b_sample_host_current_with(Flash422bEngine *engine, uint32_t slot,
                                                  uint64_t generation, const float *logits,
                                                  size_t logit_count,
                                                  const Flash422bSampling *sampling,
                                                  uint32_t *next_token, float *logprob);
Flash422bStatus flash422b_sample_current_partial(Flash422bEngine *engine, uint32_t slot,
                                                 uint64_t generation,
                                                 Flash422bPartialView *partial);
Flash422bStatus flash422b_sample_current_partial_with(Flash422bEngine *engine, uint32_t slot,
                                                     uint64_t generation,
                                                     const Flash422bSampling *sampling,
                                                     Flash422bPartialView *partial);
Flash422bStatus flash422b_commit_current(Flash422bEngine *engine, uint32_t slot,
                                         uint64_t generation, uint32_t token, float logprob);
Flash422bStatus flash422b_decode_batch(Flash422bEngine *engine, const uint32_t *slots,
                                       const uint64_t *pages, const uint64_t *generations,
                                       const uint32_t *tokens, size_t count,
                                       uint32_t *next_tokens, float *logprobs);
Flash422bStatus flash422b_decode_batch_sampled(Flash422bEngine *engine, const uint32_t *slots,
                                               const uint64_t *pages, const uint64_t *generations,
                                               const uint32_t *tokens,
                                               const Flash422bSampling *samplings, size_t count,
                                               uint32_t *next_tokens, float *logprobs);
Flash422bStatus flash422b_mtp_batch(Flash422bEngine *engine, const uint32_t *slots,
                                    const uint64_t *generations, const uint64_t *const *pages,
                                    const size_t *page_counts, const uint8_t *depths,
                                    const Flash422bSampling *samplings, size_t count,
                                    uint32_t *out_tokens, float *out_logprobs,
                                    size_t out_stride, size_t *out_counts);
Flash422bStatus flash422b_verify_drafts_with(Flash422bEngine *engine, uint32_t slot,
                                             uint64_t generation, const uint64_t *pages,
                                             size_t page_count, const uint32_t *drafts,
                                             size_t draft_count,
                                             const Flash422bSampling *sampling,
                                             uint32_t *out_tokens, float *out_logprobs,
                                             size_t *out_count);
Flash422bStatus flash422b_verify_drafts_batch(Flash422bEngine *engine, const uint32_t *slots,
                                              const uint64_t *generations,
                                              const uint64_t *const *pages,
                                              const size_t *page_counts,
                                              const uint32_t *const *drafts,
                                              const size_t *draft_counts,
                                              const Flash422bSampling *samplings, size_t count,
                                              uint32_t *out_tokens, float *out_logprobs,
                                              size_t out_stride, size_t *out_counts);
Flash422bStatus flash422b_decode_partial(Flash422bEngine *engine, uint32_t slot, uint64_t page,
                                         uint64_t generation, uint32_t token,
                                         Flash422bPartialView *partial);
Flash422bStatus flash422b_dcp2_logits_combine(Flash422bEngine *engine,
                                              uint32_t slot, uint64_t generation,
                                              const float *left_scores, float left_lse,
                                              const float *right_scores, float right_lse,
                                              const Flash422bSampling *sampling,
                                              uint32_t *token_out, float *logprob_out,
                                              float *sequence_lse_out);
Flash422bStatus flash422b_mtp(Flash422bEngine *engine, uint32_t slot, uint64_t generation,
                              const uint64_t *pages, size_t page_count, uint8_t depth,
                              uint32_t *tokens, size_t *token_count);
Flash422bStatus flash422b_mtp_with(Flash422bEngine *engine, uint32_t slot, uint64_t generation,
                                   const uint64_t *pages, size_t page_count, uint8_t depth,
                                   const Flash422bSampling *sampling,
                                   uint32_t *tokens, float *logprobs, size_t *token_count);
Flash422bStatus flash422b_snapshot_state(Flash422bEngine *engine, uint32_t slot,
                                         uint64_t generation, uint8_t *out, size_t capacity,
                                         size_t *out_bytes);
Flash422bStatus flash422b_restore_state(Flash422bEngine *engine, uint32_t slot,
                                        uint64_t generation, const uint64_t *pages,
                                        size_t page_count, const uint8_t *data, size_t bytes);
Flash422bStatus flash422b_restore_state_resident(Flash422bEngine *engine, uint32_t slot,
                                                 uint64_t generation, const uint64_t *pages,
                                                 size_t page_count, const uint8_t *data,
                                                 size_t bytes);
Flash422bStatus flash422b_verify_state(Flash422bEngine *engine, uint32_t slot,
                                       uint64_t generation, const uint64_t *pages,
                                       size_t page_count, const uint8_t *data, size_t bytes);
Flash422bStatus flash422b_swap_slot_out(Flash422bEngine *engine, uint32_t slot);
Flash422bStatus flash422b_swap_slot_in(Flash422bEngine *engine, uint32_t slot, uint32_t hot_slot);
Flash422bStatus flash422b_scrub_slot(Flash422bEngine *engine, uint32_t slot, uint64_t generation);
Flash422bStatus flash422b_scrub_slots(Flash422bEngine *engine, const uint32_t *slot_indices,
        const uint64_t *generations, size_t count);
Flash422bStatus flash422b_bind_token_doorbell(Flash422bEngine *engine, uint32_t *mapped_ptr);
Flash422bStatus flash422b_vision_encode(Flash422bEngine *engine, const uint16_t *patches,
                                        const uint32_t *positions, size_t patch_count,
                                        uint16_t *output);
Flash422bStatus flash422b_scrub_vision(Flash422bEngine *engine);
Flash422bStatus flash422b_synchronize(Flash422bEngine *engine);

#ifdef __cplusplus
}
#endif
#endif

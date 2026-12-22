#ifndef H200_ENGINE_API_H
#define H200_ENGINE_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ != 900 || !defined(__CUDA_ARCH_FEAT_SM90_ALL))
#error "H200 kernels require sm_90a"
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum H200Status {
    H200_OK = 0,
    H200_ERR_INVALID = 1,
    H200_ERR_CUDA = 2,
    H200_ERR_UNSUPPORTED = 3
} H200Status;

typedef struct H200DeviceInfo {
    char name[64];
    uint32_t compute_major;
    uint32_t compute_minor;
    uint32_t sm_count;
    uint64_t total_memory_bytes;
    uint64_t free_memory_bytes;
    uint64_t persisting_l2_max;
    uint32_t green_ctx_sm_granularity;
    int nvlink_peer_access;
    int nvlink_multicast_capable;
    uint32_t nvml_power_mw;
    int nvml_power_valid;
    uint32_t jpeg_engine_count;
    uint64_t physical_l2_bytes;
    uint64_t access_policy_max_window_bytes;
    uint64_t persisting_l2_limit_bytes;
    uint64_t access_policy_window_bytes;
} H200DeviceInfo;

typedef struct H200BufferView {
    void *ptr;
    size_t bytes;
} H200BufferView;

typedef struct H200PeerView {
    const float *input;
    float *output;
    uint32_t *doorbell;
} H200PeerView;

typedef struct H200JpegView {
    const uint8_t *data;
    size_t bytes;
    uint32_t width;
    uint32_t height;
} H200JpegView;

typedef struct H200ImageView {
    uint8_t *rgb;
    uint32_t width;
    uint32_t height;
    uint32_t stride;
    int used_hardware;
} H200ImageView;

typedef struct H200IpcHandle {
    uint8_t bytes[64];
} H200IpcHandle;

H200Status h200_query_device_info(int device, H200DeviceInfo *out);
H200Status h200_query_nvlink_peer(int device, int peer, int *can_access);
H200Status h200_ipc_export(const void *ptr, H200IpcHandle *out);
H200Status h200_ipc_open(const H200IpcHandle *handle, void **ptr);
H200Status h200_shortcut_router(const float *logits, const float *bias,
                                uint32_t *ids, float *weights, int rows, int experts,
                                int topk, float routed_scale, void *stream);
H200Status h200_clamped_relu2(const float *input, float *output, size_t count,
                              float clamp_scale, void *stream);

H200Status h200_bf16_lm_head(const uint16_t *weights, const uint16_t *input,
                             float *logits, int m, int vocab, int hidden, void *stream);

H200Status h200_gdp_decode(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                           const uint16_t *gate, const float *decay,
                           const float *beta_logits, const float *a_log,
                           const float *dt_bias, const float *output_norm_weight,
                           const float *conv_weight, float *recurrent, uint16_t *conv, float *output,
                           int heads, int key_dim, int value_dim, int conv_channels,
                           int conv_len, void *stream);
H200Status h200_gdp_prefill(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                            const uint16_t *gate, const float *decay,
                            const float *beta_logits, const float *a_log,
                            const float *dt_bias, const float *output_norm_weight,
                            const float *conv_weight, float *recurrent, uint16_t *conv, float *output,
                            int tokens, int heads, int key_dim, int value_dim,
                            int conv_channels, int conv_len, void *stream);
H200Status h200_gdp_rollback(float *recurrent, uint16_t *conv,
                             const float *recurrent_snapshot,
                             const uint16_t *conv_snapshot, size_t recurrent_count,
                             size_t conv_count, int accepted, void *stream);
enum { H200_GDP_MAX_PROMPTS = 16 };

typedef struct H200GdpPrompt {
    float *recurrent;
    uint16_t *conv;
    int tokens;
} H200GdpPrompt;

enum { H200_SAMPLING_VIEWS = 7 };
H200Status h200_sampling_prewarm(int vocab, void *stream);
H200Status h200_sampling_views(void *stream, H200BufferView *views, size_t capacity, size_t *count);
H200Status h200_sampling_release(void *stream);
H200Status h200_min_p(const float *logits, float *probabilities, int vocab,
                      float temperature, float top_p, float min_p, void *stream);
H200Status h200_argmax(const float *logits, int vocab, uint32_t *index, void *stream);
H200Status h200_sum_exp(const float *values, int count, float *sum, void *stream);
H200Status h200_zdr_scrub(const H200BufferView *views, size_t count, void *stream);
H200Status h200_token_doorbell(uint32_t *mapped_ptr, uint32_t token, void *stream);
H200Status h200_tp2_all_reduce(const float *input, float *output, size_t count,
                               int rank, int peer, void *stream, void *collective);
H200Status h200_dcp2_lse_combine(const float *out0, const float *out1,
                                 const float *max0, const float *max1,
                                 const float *lse0, const float *lse1,
                                 float *output, float *max_out, float *lse_out,
                                 int heads, int dim, void *stream);
H200Status h200_dcp2_topk_merge(const uint32_t *indices0, const float *scores0,
                                int count0, const uint32_t *indices1,
                                const float *scores1, int count1,
                                uint32_t *indices, float *scores, int capacity,
                                int *merged_count, void *stream);

H200Status h200_nvjpeg_decode_batch(const H200JpegView *images, size_t count,
                                    H200ImageView *outputs, void *stream);
H200Status h200_bilinear_patchify(const uint8_t *input, int width, int height,
                                  size_t input_stride, uint16_t *output, int output_width,
                                  int output_height, int patch, void *stream);

#ifdef __cplusplus
}
#endif
#endif

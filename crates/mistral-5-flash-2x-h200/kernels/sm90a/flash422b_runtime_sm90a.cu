#include "peer_layout_sm90a.cuh"
#include "rollback_pool_sm90a.cuh"
#include "prefill_plan_sm90a.cuh"
#include "sample_rows_sm90a.cuh"
#include "flash422b_layers_sm90a.cuh"
#include "cublaslt_sm90a.cuh"

#include <cuda.h>

#if !defined(CUDA_VERSION) || CUDA_VERSION < 12040
#error Hopper runtime requires CUDA 12.4 or newer
#endif

#include <cublasLt.h>
#include <nccl.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdarg>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <strings.h>
#include <new>
#include <mutex>
#include <map>
#include <type_traits>
#include <unordered_set>
#include <vector>
#include "page_arena_sm90a.cuh"

#define FLASH422B_CHECK(expression) do { \
    const Flash422bStatus flash422b_status_value = (expression); \
    if (flash422b_status_value != FLASH422B_OK) { \
        return flash422b_status_value; \
    } \
} while (0)

extern "C" H200Status h200_bf16_strided(const uint16_t *weights, const uint16_t *input,
    float *logits, int m, int vocab, int hidden, int stride, cudaStream_t stream);

namespace flash422b {

constexpr char kPattern[] = "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-";
static_assert(kPattern[0] == 'M' && kPattern[1] == '-');
constexpr uint32_t kCoreEntries = 38220;
constexpr uint32_t kMtpEntries = 1048;
constexpr uint32_t kVisionEntries = 276;
constexpr uint32_t kInvalidIndex = 0xffffffffu;
constexpr uint64_t kDefaultH200PersistingL2CapBytes = 39321600ull;
constexpr size_t kReadbackWindowBytes = 8ull * 1024ull * 1024ull;

struct SwapSlab {
    void *ptr;
    size_t bytes;
};

struct BootstrapChannel {
    ncclUniqueId id;
    uint64_t generation;
    bool ready;
    bool failed;
    uint32_t arrived;
    size_t live;
    uint64_t graph_round;
    uint32_t graph_pending;
    int graph_rows;
    bool graph_agreed;
    bool graphs_disabled;
};

std::mutex tp2_bootstrap_mutex;
std::condition_variable tp2_bootstrap_cv;
std::map<uint32_t, BootstrapChannel> tp2_bootstrap_channels;
uint64_t tp2_bootstrap_next_generation = 0;

struct DeviceBuffer {
    void *ptr;
    size_t bytes;
};

struct Table {
    Flash422bTensorDesc *entries;
    size_t capacity;
    size_t count;
};

struct BlockSpec {
    uint32_t mixer_sublayer;
    uint32_t ffn_sublayer;
    uint32_t gdp_index;
    uint32_t sparse_index;
    uint32_t moe_index;
    bool sparse;
    bool moe;
};

struct HotSlot {
    DeviceBuffer l2_arena;
    DeviceBuffer recurrent;
    DeviceBuffer conv;
    DeviceBuffer streams;
    DeviceBuffer target_hidden;
    DeviceBuffer current_logits;
    DeviceBuffer draft_hidden;
    DeviceBuffer draft_logits;
    DeviceBuffer device_pages;
};

struct Slot {
    uint64_t generation;
    uint64_t position;
    uint64_t draft_position;
    uint64_t last_used;
    uint32_t predicted;
    uint32_t draft_predicted;
    uint32_t pending_bonus;
    uint32_t input_token;
    uint32_t predicted_emitted;
    uint32_t page_count;
    uint32_t hot;
    uint32_t active;
    bool logits_fresh;
    bool has_pending_bonus;
    PageRef *pages;
    void *host_ptr;
    size_t host_bytes;
};

enum ScratchKind {
    ScratchEmbeddingFloat,
    ScratchHiddenBf16,
    ScratchNormedBf16,
    ScratchIndexerInputBf16,
    ScratchShortcutBf16,
    ScratchUpdateFloat,
    ScratchExtraFloat,
    ScratchProjFloat,
    ScratchProj2Float,
    ScratchProjBf16,
    ScratchQBf16,
    ScratchKBf16,
    ScratchVBf16,
    ScratchGateBf16,
    ScratchFullQueryFloat,
    ScratchFullQueryBf16,
    ScratchKeyFloat,
    ScratchValueFloat,
    ScratchDecayFloat,
    ScratchBetaFloat,
    ScratchGdpOutFloat,
    ScratchSparseOutFloat,
    ScratchCombinedOutFloat,
    ScratchExchangeOutFloat,
    ScratchMaxLogits,
    ScratchLse,
    ScratchCombinedMax,
    ScratchCombinedLse,
    ScratchExchangeMax,
    ScratchExchangeLse,
    ScratchIndexerQFloat,
    ScratchIndexerKFloat,
    ScratchHeadWeightsFloat,
    ScratchIndexerQFp8,
    ScratchIndexerQScales,
    ScratchTopkIndicesA,
    ScratchTopkGatherIndices,
    ScratchTopkGatherScores,
    ScratchTopkScoresA,
    ScratchTopkPositions,
    ScratchTopkCount,
    ScratchTopkOwnedCount,
    ScratchRouterLogits,
    ScratchRouterIds,
    ScratchRouterWeights,
    ScratchLatentBf16,
    ScratchExpertBf16,
    ScratchLocalLogits,
    ScratchOutputTokens,
    ScratchSequenceLse,
    ScratchCurrent,
    ScratchLogprobs,
    ScratchVerifyLogits,
    ScratchSampleLogits,
    ScratchSampleProbs,
    ScratchGrammarMask,
    ScratchValidateFlag,
    ScratchLtUnitScale,
    ScratchAccepted,
    ScratchMtpEmbeddingBf16,
    ScratchMtpHiddenBf16,
    ScratchDraftTokens,
    ScratchStepState,
    ScratchSparsityCounters,
    ScratchLsePartMax,
    ScratchLsePartSum,
    ScratchLseMaxVal,
    ScratchSamplePartSum,
    ScratchSamplePartLast,
    ScratchDraftLogitsMasked,
    ScratchCount
};

struct ScratchLayout {
    DeviceBuffer storage;
    size_t offsets[ScratchCount];
};

enum VisionKind {
    VisionInput,
    VisionPositions,
    VisionHidden,
    VisionNormed,
    VisionQuery,
    VisionKey,
    VisionValue,
    VisionAttention,
    VisionProj,
    VisionProj2,
    VisionProjBf16,
    VisionMerged,
    VisionOutput,
    VisionCount
};

struct VisionLayout {
    DeviceBuffer storage;
    size_t offsets[VisionCount];
};

constexpr uint32_t kBatchGraphSlots = 8u;

struct BatchGraphEntry {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    bool ready;
    uint32_t kind;
    int rows;
    uint32_t bucket;
    uint64_t last_used;
    bool gdp_ready;
    uint32_t gdp_num_seqs;
    uint32_t gdp_max_steps;
    uint32_t slots[kBatchRows];
    uint32_t hots[kBatchRows];
    uint64_t generations[kBatchRows];
    int32_t step_snaps[kBatchRows];
};

struct MtpDraftGraphEntry {
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    bool ready;
    uint32_t slot;
    uint32_t hot;
    uint64_t generation;
    uint32_t bucket;
};

enum BatchKind {
    BatchStreams,
    BatchHidden,
    BatchNormed,
    BatchShortcut,
    BatchTargetHidden,
    BatchProjFloat,
    BatchProj2Float,
    BatchProjBf16,
    BatchUpdate,
    BatchStepStates,
    BatchLocalLogits,
    BatchSamples,
    BatchMetadata,
    BatchGdpQuery,
    BatchGdpKey,
    BatchGdpValue,
    BatchGdpGate,
    BatchGdpDecay,
    BatchGdpBeta,
    BatchGdpOutput,
    BatchSparseQuery,
    BatchSparseKey,
    BatchSparseValue,
    BatchIndexerQuery,
    BatchIndexerKey,
    BatchHeadWeights,
    BatchIndexerQueryFp8,
    BatchIndexerScales,
    BatchSparseOutput,
    BatchSparseMax,
    BatchSparseLse,
    BatchFullQuery,
    BatchSparseFullQueryBf16,
    BatchSparsePacked,
    BatchExchange,
    BatchExchangeMax,
    BatchExchangeLse,
    BatchRouterLogits,
    BatchRouterIds,
    BatchRouterWeights,
    BatchLatent,
    BatchExpertBf16,
    BatchRouteOutput,
    BatchGroupIndices,
    BatchExpertOffsets,
    BatchActiveExperts,
    BatchActiveExpertCount,
    BatchGroupOffsets,
    BatchGroupCounts,
    BatchLogits,
    BatchCount
};

enum class BatchPhase : uint8_t { Persistent, Recurrent, Sparse, Experts, Vocabulary };

constexpr BatchPhase batch_phase(BatchKind kind) {
    if (kind < BatchGdpQuery) return BatchPhase::Persistent;
    if (kind < BatchSparseQuery) return BatchPhase::Recurrent;
    if (kind < BatchRouterLogits) return BatchPhase::Sparse;
    if (kind < BatchLogits) return BatchPhase::Experts;
    return BatchPhase::Vocabulary;
}

struct BatchLayout {
    DeviceBuffer storage;
    size_t offsets[BatchCount];
    BatchPhase phase;
};

struct BatchItem {
    Slot *slot;
    HotSlot *hot;
    BatchRow row;
};

struct DecodeGraphWindow {
    struct Identity {
        uint32_t sequence;
        uint32_t hot;
        uint64_t generation;
    };
    Identity ids[kBatchRows];
    int rows;
    unsigned repeats;
    bool forced;
    bool automatic;

    void clear();

    void configure(const char *option, bool tp2) {
        clear();
        forced = option && std::strcmp(option, "1") == 0;
        automatic = !option && tp2;
    }

    bool allow(const BatchItem *items, int count, uint32_t kind, bool paired) {
        if (forced) return true;
        if (!automatic || !paired || kind || !items || count < 12 || count > static_cast<int>(kBatchRows)) {
            if (repeats) clear();
            return false;
        }
        bool same = repeats && count == rows;
        for (int i = 0; i < count; ++i) {
            const Slot *slot = items[i].slot;
            if (!slot) {
                clear();
                return false;
            }
            auto &id = ids[i];
            same = same && id.sequence == items[i].row.sequence && id.hot == slot->hot &&
                id.generation == slot->generation;
            id = {items[i].row.sequence, slot->hot, slot->generation};
        }
        rows = count;
        repeats = same ? std::min(8u, repeats + 1u) : 1u;
        return repeats == 8u;
    }
};

struct LtPlan {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a;
    cublasLtMatrixLayout_t b;
    cublasLtMatrixLayout_t d;
    cublasLtMatmulAlgo_t algo;
    size_t workspace_bytes;
    int m;
    int n;
    int k;
    int ld_a;
    uint64_t last_used;
    bool valid;
};

constexpr uint32_t kLtPlanCount = 2048;
constexpr size_t kLtWorkspaceBytes = 32u * 1024u * 1024u;

struct State {
    Flash422bConfig config;
    uint32_t prefill_rows;
    cudaStream_t stream;
    bool own_stream;
    bool own_collective;
    bool peer_ipc_ready;
    bool peer_exchange_ready;
    h200_peer::Contract peer_contract;
    bool vision_touched;
    bool profile_sparsity;
    uint64_t sparsity_steps;
    bool shortcut_overlap_enabled;
    uint32_t prefetch_bytes_per_expert;
    bool prefetch_w2;
    bool use_h200_fp8;
    bool use_sparse_mqa_paged;
    bool mtp_prenorm_hidden;
    bool mtp_verify_seq;
    bool mtp_single_pass;
    bool mtp_draft_graph_enabled;
    bool pdl_enabled;
    bool fused_w1;
    bool fused_row_w2;
    bool moe_wgmma_enabled;
    int moe_wgmma_min_rows;
    const Flash422bPrompt *packed_prompts;
    size_t packed_count;
    int packed_rows;
    bool mtp_batch_single_pass;
    uint32_t mtp_max_batch_seqs;
    DecodeGraphWindow batch_graphs_policy;
    bool gdp_fp32_ready;
    DeviceBuffer fp8_split_partials;
    int sm_count;
    uint64_t persisting_l2_cap_bytes;
    uint64_t bootstrap_generation;
    bool bootstrap_registered;
    bool l2_changed;
    size_t previous_l2_limit;
    Table core;
    Table mtp;
    Table vision;
    uint32_t vision_world_size;
    DeviceBuffer core_experts[kMoeLayers];
    DeviceBuffer mtp_experts;
    DeviceBuffer gdp_fp32_buf;
    DeviceBuffer restore_staging;
    const uint16_t *fp8_cache_src;
    const void *fp8_cache_workspace;
    int fp8_cache_m;
    int fp8_cache_k;
    uint32_t fp8_cache_mode;
    DeviceBuffer mtp_draft_probs;
    uint32_t mtp_draft_probs_cap;
    DeviceBuffer mtp_batch_drafts;
    DeviceBuffer mtp_batch_flat_drafts;
    DeviceBuffer mtp_batch_accepted;
    DeviceBuffer mtp_batch_output;
    DeviceBuffer mtp_batch_logprobs;
    DeviceBuffer mtp_batch_gather_offsets;
    DeviceBuffer mtp_draft_descs;
    DeviceBuffer mtp_verify_descs;
    int *pinned_mtp_accepted;
    uint32_t *pinned_mtp_output;
    float *pinned_mtp_logprobs;
    uint32_t *pinned_mtp_drafts;
    uint32_t *pinned_mtp_gather_offsets;
    H200DraftSampleDesc *pinned_mtp_draft_descs;
    H200MtpVerifyDesc *pinned_mtp_verify_descs;
    DeviceBuffer gdp_batch;
    GdpUploads gdp_uploads;
    bool gdp_batch_ready;
    uint32_t gdp_batch_num_seqs;
    uint32_t gdp_batch_max_steps;
    PageArena rollback_snapshots;
    PageArena mtp_step_recurrent;
    DeviceBuffer mtp_step_conv;
    DeviceBuffer mtp_step_streams;
    DeviceBuffer mtp_step_target_hidden;
    uint32_t mtp_step_snap_cap;
    PageArena page_pool;
    DeviceBuffer workspace;
    DeviceBuffer local_ipc_buf;
    DeviceBuffer local_ipc_doorbell;
    void *opened_peer_input;
    uint32_t *opened_peer_doorbell;
    void *p2p_barriers;
    int p2p_max_blocks;
    cublasLtHandle_t lt_handle;
    DeviceBuffer lt_workspace;
    DeviceBuffer lt_fp8_input;
    DeviceBuffer lt_fp8_scales;
    DeviceBuffer shortcut_proj;
    DeviceBuffer shortcut_fp8_input;
    DeviceBuffer shortcut_fp8_scales;
    DeviceBuffer topk_batch_indices;
    DeviceBuffer topk_batch_scores;
    DeviceBuffer topk_batch_counts;
    DeviceBuffer topk_batch_contexts;
    cudaStream_t shortcut_stream;
    cudaEvent_t shortcut_start_event;
    cudaEvent_t shortcut_done_event;
    LtPlan lt_plans[kLtPlanCount];
    uint64_t lt_plan_clock;
    ScratchLayout scratch;
    BatchLayout batch;
    VisionLayout vision_scratch;
    HotSlot *hot;
    Slot *slots;
    uint32_t *free_pages;
    uint32_t free_count;
    int32_t *hot_owner;
    BatchRow *pinned_batch_rows;
    uint32_t batch_rows_slot;
    SwapSlab free_swap_slab = {};
    SwapSlab pinned_restore_buf;
    std::vector<PageRef> rollback_pages;
    std::vector<uint32_t> rollback_free;
    BlockSpec blocks[kBlocks];
    uint64_t clock;
    uint32_t page_bytes;
    uint32_t token_bytes;
    uint32_t recurrent_bytes;
    uint32_t conv_bytes;
    uint32_t max_pages_per_slot;
    uint32_t local_page_tokens;
    size_t host_swap_bytes;
    cudaGraph_t decode_graph;
    cudaGraphExec_t decode_graph_exec;
    bool decode_graph_ready;
    uint32_t decode_graph_slot;
    uint32_t decode_graph_hot;
    uint64_t decode_graph_generation;
    uint32_t decode_graph_bucket;
    cudaGraph_t mtp_verify_graph;
    cudaGraphExec_t mtp_verify_graph_exec;
    bool mtp_verify_graph_ready;
    uint32_t mtp_verify_graph_slot;
    uint32_t mtp_verify_graph_hot;
    uint64_t mtp_verify_graph_generation;
    uint32_t mtp_verify_graph_depth;
    uint32_t mtp_verify_graph_rows;
    uint32_t mtp_verify_graph_bucket;
    uint64_t mtp_verify_graph_hits;
    uint64_t mtp_verify_graph_misses;
    uint64_t mtp_draft_graph_hits;
    uint64_t mtp_draft_graph_misses;
    bool mtp_graph_err_logged;
    MtpDraftGraphEntry mtp_draft_graphs[2];
    BatchGraphEntry batch_graphs[kBatchGraphSlots];
    cudaEvent_t green_sync_event;
    CUgreenCtx decode_green_ctx;
    CUgreenCtx prefill_green_ctx;
    CUstream decode_green_stream;
    CUstream prefill_green_stream;
    bool green_ctx_active;
};

Flash422bStatus cuda_status(cudaError_t status) {
    return status == cudaSuccess ? FLASH422B_OK : FLASH422B_ERR_CUDA;
}

Flash422bStatus driver_status(CUresult status) {
    return status == CUDA_SUCCESS ? FLASH422B_OK : FLASH422B_ERR_CUDA;
}

Flash422bStatus nccl_status(ncclResult_t status) {
    return status == ncclSuccess ? FLASH422B_OK : FLASH422B_ERR_CUDA;
}

Flash422bStatus cublas_status(cublasStatus_t status) {
    return status == CUBLAS_STATUS_SUCCESS ? FLASH422B_OK : FLASH422B_ERR_CUDA;
}

Flash422bStatus launch_status() {
    return cuda_status(cudaGetLastError());
}

Flash422bStatus from_h200(H200Status status) {
    switch (status) {
        case H200_OK: return FLASH422B_OK;
        case H200_ERR_INVALID: return FLASH422B_ERR_INVALID;
        case H200_ERR_UNSUPPORTED: return FLASH422B_ERR_UNSUPPORTED;
        default: return FLASH422B_ERR_CUDA;
    }
}

uint64_t hash_name(const char *name) {
    uint64_t hash = 1469598103934665603ull;
    while (*name) {
        hash ^= static_cast<uint8_t>(*name++);
        hash *= 1099511628211ull;
    }
    return hash;
}

void table_destroy(Table &table) {
    if (table.entries) {
        for (size_t index = 0; index < table.capacity; ++index) {
            std::free(const_cast<char *>(table.entries[index].name));
        }
        std::free(table.entries);
    }
    table.entries = nullptr;
    table.capacity = 0;
    table.count = 0;
}

char *duplicate_name(const char *name) {
    const size_t bytes = std::strlen(name) + 1;
    char *copy = static_cast<char *>(std::malloc(bytes));
    if (copy) {
        std::memcpy(copy, name, bytes);
    }
    return copy;
}

bool checked_tensor_elements(const Flash422bTensorDesc &tensor, uint64_t &elements) {
    elements = 1;
    if (tensor.shape_count == 0 || tensor.shape_count > 4) {
        return false;
    }
    for (uint32_t index = 0; index < tensor.shape_count; ++index) {
        const uint64_t dimension = tensor.shape[index];
        if (dimension == 0 || elements > UINT64_MAX / dimension) {
            return false;
        }
        elements *= dimension;
    }
    return true;
}

bool has_tensor_elements(const Flash422bTensorDesc *tensor, uint64_t expected) {
    uint64_t count = 0;
    return tensor && checked_tensor_elements(*tensor, count) && count == expected;
}

bool valid_tensor_layout(const Flash422bTensorDesc &tensor) {
    uint64_t elements = 0;
    if (!checked_tensor_elements(tensor, elements)) {
        return false;
    }
    uint64_t bytes = 0;
    uint64_t scale_bytes = 0;
    switch (tensor.dtype) {
        case FLASH422B_BF16:
            if (tensor.scale_mode != 0u || elements > UINT64_MAX / 2u) return false;
            bytes = elements * 2u;
            break;
        case FLASH422B_F32:
            if (tensor.scale_mode != 0u || elements > UINT64_MAX / 4u) return false;
            bytes = elements * 4u;
            break;
        case FLASH422B_FP8_E4M3: {
            bytes = elements;
            const uint64_t columns = tensor.shape[tensor.shape_count - 1u];
            const uint64_t rows = elements / columns;
            uint64_t scale_count = 0;
            if (tensor.scale_mode == FLASH422B_FP8_SCALE_ROW) {
                scale_count = rows;
            } else if (tensor.scale_mode == FLASH422B_FP8_SCALE_BLK128X128) {
                const uint64_t row_blocks = (rows - 1u) / 128u + 1u;
                const uint64_t col_blocks = (columns - 1u) / 128u + 1u;
                if (row_blocks > UINT64_MAX / col_blocks) return false;
                scale_count = row_blocks * col_blocks;
            } else if (tensor.scale_mode == FLASH422B_FP8_SCALE_BLK32K) {
                const uint64_t col_blocks = (columns - 1u) / 32u + 1u;
                if (rows > UINT64_MAX / col_blocks) return false;
                scale_count = rows * col_blocks;
            } else {
                return false;
            }
            if (scale_count > UINT64_MAX / 4u) return false;
            scale_bytes = scale_count * 4u;
            break;
        }
        case FLASH422B_MXFP4_E2M1:
            if (tensor.scale_mode != 0u || elements % 32u != 0) return false;
            bytes = elements / 2u;
            scale_bytes = elements / 32u;
            break;
        case FLASH422B_E8M0:
        case FLASH422B_U8:
            if (tensor.scale_mode != 0u) return false;
            bytes = elements;
            break;
        default:
            return false;
    }
    if (tensor.byte_len != bytes || tensor.scale_byte_len != scale_bytes ||
        (scale_bytes == 0) != (tensor.scales == nullptr) ||
        reinterpret_cast<uintptr_t>(tensor.data) % 256u != 0 ||
        (tensor.scales && reinterpret_cast<uintptr_t>(tensor.scales) % 256u != 0)) {
        return false;
    }
    return true;
}

Flash422bTensorDesc *table_find(Table &table, const char *name);

Flash422bStatus flash422b_require_name(Table &table, const char *name) {
    return table_find(table, name) ? FLASH422B_OK : FLASH422B_ERR_INCOMPLETE;
}

Flash422bStatus flash422b_requiref(Table &table, const char *format, ...) {
    char name[256];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(name, sizeof(name), format, arguments);
    va_end(arguments);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(name)) {
        return FLASH422B_ERR_INVALID;
    }
    return flash422b_require_name(table, name);
}

Flash422bStatus flash422b_require_connection(Table &table, const char *prefix) {
    FLASH422B_CHECK(flash422b_requiref(table, "%s_connection.reader.read_logit", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s_connection.writer.write_logit", prefix));
    return flash422b_requiref(table, "%s_connection.writer.discount.retention_logit", prefix);
}

Flash422bStatus flash422b_require_attention_norm(Table &table, const char *prefix) {
    FLASH422B_CHECK(flash422b_requiref(table, "%s.attention_norm.weight", prefix));
    char attention[256];
    std::snprintf(attention, sizeof(attention), "%s.attention", prefix);
    return flash422b_require_connection(table, attention);
}

Flash422bStatus flash422b_require_ffn_norm(Table &table, const char *prefix) {
    FLASH422B_CHECK(flash422b_requiref(table, "%s.ffn_norm.weight", prefix));
    char ffn[256];
    std::snprintf(ffn, sizeof(ffn), "%s.ffn", prefix);
    return flash422b_require_connection(table, ffn);
}

Flash422bStatus flash422b_require_indexer(Table &table, const char *prefix) {
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.q_input_norm.weight", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.q_input_norm.bias", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.k_norm.weight", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.k_norm.bias", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.wq_b.weight", prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.indexer.wk.weight", prefix));
    return flash422b_requiref(table, "%s.indexer.weights_proj.weight", prefix);
}

Flash422bStatus flash422b_require_experts(Table &table, const char *prefix) {
    for (uint32_t expert = 0; expert < 512; ++expert) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.experts.%u.w1.weight", prefix, expert));
        FLASH422B_CHECK(flash422b_requiref(table, "%s.experts.%u.w2.weight", prefix, expert));
    }
    return FLASH422B_OK;
}

struct GdpWeights {
    alignas(256) float a_log[kGdpHeads];
    alignas(256) float dt_bias[kGdpHeads];
    alignas(256) float output_norm[kGdpOutputWidth];
    alignas(256) float conv[kGdpConvChannels * 4u];
};

static_assert(kGdpOutputWidth == kGdpHeads * kGdpValueDim);
static_assert(kGdpConvChannels == kGdpQueryWidth + kGdpKeyWidth + kGdpValueWidth);

struct GdpField {
    const char *name;
    uint32_t rows;
    uint32_t columns;
    size_t offset;
};

constexpr GdpField kGdpFields[] = {
    {"decay.A_log", kGdpHeads, 1u, offsetof(GdpWeights, a_log)},
    {"decay.dt_bias", kGdpHeads, 1u, offsetof(GdpWeights, dt_bias)},
    {"o_norm.weight", kGdpOutputWidth, 1u, offsetof(GdpWeights, output_norm)},
    {"q_conv1d.weight", kGdpQueryWidth, 4u, offsetof(GdpWeights, conv)},
    {"k_conv1d.weight", kGdpKeyWidth, 4u,
        offsetof(GdpWeights, conv) + kGdpQueryWidth * 4u * sizeof(float)},
    {"v_conv1d.weight", kGdpValueWidth, 4u,
        offsetof(GdpWeights, conv) + (kGdpQueryWidth + kGdpKeyWidth) * 4u * sizeof(float)}
};

Flash422bStatus flash422b_require_gdp(Table &table, uint32_t sublayer) {
    char layer[128];
    char prefix[160];
    std::snprintf(layer, sizeof(layer), "layers.%u", sublayer);
    std::snprintf(prefix, sizeof(prefix), "%s.attention", layer);
    FLASH422B_CHECK(flash422b_require_attention_norm(table, layer));
    const char *names[] = {
        "wq.weight", "wk.weight", "wv.weight", "wo_gate.weight", "wo.weight",
        "w_decay.weight", "w_beta.weight"
    };
    for (const char *name : names) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.%s", prefix, name));
    }
    for (const GdpField &field : kGdpFields) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.%s", prefix, field.name));
    }
    return FLASH422B_OK;
}

Flash422bStatus flash422b_require_sparse(Table &table, uint32_t sublayer) {
    char layer[128];
    char prefix[160];
    std::snprintf(layer, sizeof(layer), "layers.%u", sublayer);
    std::snprintf(prefix, sizeof(prefix), "%s.attention", layer);
    FLASH422B_CHECK(flash422b_require_attention_norm(table, layer));
    const char *names[] = {"wq.weight", "wk.weight", "wv.weight", "wo.weight"};
    for (const char *name : names) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.%s", prefix, name));
    }
    return flash422b_require_indexer(table, prefix);
}

Flash422bStatus flash422b_require_moe(Table &table, uint32_t sublayer) {
    char prefix[128];
    std::snprintf(prefix, sizeof(prefix), "layers.%u", sublayer);
    FLASH422B_CHECK(flash422b_require_ffn_norm(table, prefix));
    const char *names[] = {
        "gate.weight", "router_biases", "routed_expert_down_proj.weight",
        "routed_expert_up_proj.weight", "routed_expert_norm.weight",
        "shortcut_moe_pre_norm.weight", "shortcut_moe_reader.read_logit",
        "shared_experts.w1.weight", "shared_experts.w2.weight"
    };
    for (const char *name : names) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.%s", prefix, name));
    }
    return flash422b_require_experts(table, prefix);
}

Flash422bStatus flash422b_require_dense(Table &table, uint32_t sublayer) {
    char prefix[128];
    std::snprintf(prefix, sizeof(prefix), "layers.%u", sublayer);
    FLASH422B_CHECK(flash422b_require_ffn_norm(table, prefix));
    FLASH422B_CHECK(flash422b_requiref(table, "%s.ffn.ffn.w1.weight", prefix));
    return flash422b_requiref(table, "%s.ffn.ffn.w2.weight", prefix);
}

Flash422bStatus flash422b_core_census(Table &table) {
    FLASH422B_CHECK(flash422b_require_name(table, "tok_embeddings.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "output.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "norm.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "wide_residual_readout.read_logit"));
    for (uint32_t sublayer = 0; sublayer < sizeof(kPattern) - 1u; ++sublayer) {
        switch (kPattern[sublayer]) {
            case 'M': FLASH422B_CHECK(flash422b_require_gdp(table, sublayer)); break;
            case '*': FLASH422B_CHECK(flash422b_require_sparse(table, sublayer)); break;
            case 'E':
                if (sublayer == 0u) {
                    return FLASH422B_ERR_INVALID;
                }
                FLASH422B_CHECK(flash422b_require_moe(table, sublayer - 1u));
                break;
            case '-': FLASH422B_CHECK(flash422b_require_dense(table, sublayer)); break;
            default: return FLASH422B_ERR_INVALID;
        }
    }
    return FLASH422B_OK;
}

Flash422bStatus flash422b_mtp_census(Table &table) {
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_linear.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_norm.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_norm_e.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_norm_h.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_layers.0.attention_norm.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "mtp_layers.0.ffn_norm.weight"));
    const char *prefix = "mtp_layers.0.attention";
    const char *attention[] = {"wq.weight", "wk.weight", "wv.weight", "wo.weight"};
    for (const char *name : attention) {
        FLASH422B_CHECK(flash422b_requiref(table, "%s.%s", prefix, name));
    }
    FLASH422B_CHECK(flash422b_require_indexer(table, prefix));
    const char *moe[] = {
        "gate.weight", "router_biases", "routed_expert_down_proj.weight",
        "routed_expert_up_proj.weight", "routed_expert_norm.weight",
        "shared_experts.w1.weight", "shared_experts.w2.weight"
    };
    for (const char *name : moe) {
        FLASH422B_CHECK(flash422b_requiref(table, "mtp_layers.0.%s", name));
    }
    return flash422b_require_experts(table, "mtp_layers.0");
}

Flash422bStatus flash422b_vision_census(Table &table) {
    FLASH422B_CHECK(flash422b_require_name(table, "vision_encoder.patch_conv.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "vision_encoder.ln_pre.weight"));
    for (uint32_t layer = 0; layer < 30; ++layer) {
        char prefix[160];
        std::snprintf(prefix, sizeof(prefix), "vision_encoder.transformer.layers.%u", layer);
        const char *attention[] = {"wq", "wk", "wv", "wo"};
        for (const char *name : attention) {
            FLASH422B_CHECK(flash422b_requiref(table, "%s.attention.%s.weight", prefix, name));
        }
        const char *ffn[] = {"w1", "w2", "w3"};
        for (const char *name : ffn) {
            FLASH422B_CHECK(flash422b_requiref(table, "%s.feed_forward.%s.weight", prefix, name));
        }
        FLASH422B_CHECK(flash422b_requiref(table, "%s.attention_norm.weight", prefix));
        FLASH422B_CHECK(flash422b_requiref(table, "%s.ffn_norm.weight", prefix));
    }
    FLASH422B_CHECK(flash422b_require_name(table, "pre_mm_projector_norm.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "patch_merger.merging_layer.weight"));
    FLASH422B_CHECK(flash422b_require_name(table, "vision_language_adapter.w_in.weight"));
    return flash422b_require_name(table, "vision_language_adapter.w_out.weight");
}

Flash422bStatus flash422b_validate_census(Table &table, uint32_t expected, bool vision) {
    if (vision) {
        return expected == kVisionEntries ? flash422b_vision_census(table) : FLASH422B_ERR_INVALID;
    }
    if (expected == kCoreEntries) {
        return flash422b_core_census(table);
    }
    if (expected == kMtpEntries) {
        return flash422b_mtp_census(table);
    }
    return FLASH422B_ERR_INVALID;
}

Flash422bStatus table_build(Table &table, const Flash422bRankWeights *weights,
                            uint32_t expected, const Flash422bConfig &config, bool vision) {
    std::memset(&table, 0, sizeof(table));
    if (!weights || !weights->entries || weights->count != expected ||
        weights->mode != config.mode || weights->world_size == 0 || weights->world_size > 2 ||
        weights->rank >= weights->world_size || weights->reserved != 0) {
        return FLASH422B_ERR_INVALID;
    }
    const bool shared_vision = vision && weights->world_size == 1 && weights->rank == 0;
    if ((!vision && weights->world_size != 2) ||
        (!shared_vision && (weights->world_size != 2 ||
            weights->rank != static_cast<uint32_t>(config.rank)))) {
        return FLASH422B_ERR_INVALID;
    }
    size_t capacity = 1;
    while (capacity < weights->count * 2) {
        capacity <<= 1;
    }
    table.entries = static_cast<Flash422bTensorDesc *>(std::calloc(capacity, sizeof(Flash422bTensorDesc)));
    if (!table.entries) {
        return FLASH422B_ERR_CUDA;
    }
    table.capacity = capacity;
    for (size_t index = 0; index < weights->count; ++index) {
        const Flash422bTensorDesc &source = weights->entries[index];
        if (!source.name || !source.data || source.shape_count == 0 || source.shape_count > 4 ||
            source.byte_len == 0 || source.dtype > FLASH422B_U8 || source.sharding > FLASH422B_COLS ||
            !valid_tensor_layout(source)) {
            table_destroy(table);
            return FLASH422B_ERR_INVALID;
        }
        char *name = duplicate_name(source.name);
        if (!name) {
            table_destroy(table);
            return FLASH422B_ERR_CUDA;
        }
        size_t slot = hash_name(name) & (capacity - 1);
        while (table.entries[slot].name) {
            if (std::strcmp(table.entries[slot].name, name) == 0) {
                std::free(name);
                table_destroy(table);
                return FLASH422B_ERR_INVALID;
            }
            slot = (slot + 1) & (capacity - 1);
        }
        table.entries[slot] = source;
        table.entries[slot].name = name;
        ++table.count;
    }
    const Flash422bStatus census = flash422b_validate_census(table, expected, vision);
    if (census != FLASH422B_OK) {
        table_destroy(table);
        return census;
    }
    return FLASH422B_OK;
}

Flash422bTensorDesc *table_find(Table &table, const char *name) {
    if (!table.entries || !name) {
        return nullptr;
    }
    size_t slot = hash_name(name) & (table.capacity - 1);
    while (table.entries[slot].name) {
        if (std::strcmp(table.entries[slot].name, name) == 0) {
            return &table.entries[slot];
        }
        slot = (slot + 1) & (table.capacity - 1);
    }
    return nullptr;
}

template <typename T>
T *scratch(State &state, ScratchKind kind);

Flash422bStatus allocate_buffer(DeviceBuffer &buffer, size_t bytes);
Flash422bStatus free_buffer(State &state, DeviceBuffer &buffer);

Flash422bStatus validate_e8m0_scales(State &state, Table &table) {
    std::vector<E8m0Range> ranges;
    for (size_t index = 0; index < table.capacity; ++index) {
        const Flash422bTensorDesc &entry = table.entries[index];
        if (entry.name && entry.dtype == FLASH422B_MXFP4_E2M1 && entry.scale_byte_len > 0) {
            ranges.push_back(E8m0Range{
                static_cast<const uint8_t *>(entry.scales),
                entry.scale_byte_len
            });
        }
    }
    if (ranges.empty()) {
        return FLASH422B_OK;
    }
    const size_t range_bytes = ranges.size() * sizeof(E8m0Range);
    if (!state.workspace.ptr || range_bytes > state.workspace.bytes) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t *invalid_flag = scratch<uint32_t>(state, ScratchValidateFlag);
    FLASH422B_CHECK(cuda_status(cudaMemsetAsync(invalid_flag, 0, sizeof(uint32_t), state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(state.workspace.ptr, ranges.data(),
        range_bytes, cudaMemcpyHostToDevice, state.stream)));
    const uint32_t blocks = static_cast<uint32_t>(std::min<size_t>(ranges.size(), 256u));
    validate_e8m0_ranges_kernel<<<blocks, 256, 0, state.stream>>>(
        static_cast<const E8m0Range *>(state.workspace.ptr), ranges.size(), invalid_flag);
    FLASH422B_CHECK(launch_status());
    uint32_t invalid = 0u;
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&invalid, invalid_flag, sizeof(uint32_t),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    return invalid == 0u ? FLASH422B_OK : FLASH422B_ERR_INVALID;
}

Flash422bStatus build_expert_table(State &state, Table &table, const char *prefix,
                                   DeviceBuffer &out) {
    std::vector<ExpertDevicePtrs> host(kExperts);
    for (uint32_t expert = 0; expert < kExperts; ++expert) {
        char w1_name[256];
        char w2_name[256];
        std::snprintf(w1_name, sizeof(w1_name), "%s.experts.%u.w1.weight", prefix, expert);
        std::snprintf(w2_name, sizeof(w2_name), "%s.experts.%u.w2.weight", prefix, expert);
        Flash422bTensorDesc *w1 = table_find(table, w1_name);
        Flash422bTensorDesc *w2 = table_find(table, w2_name);
        if (!w1 || !w2 || w1->dtype != FLASH422B_MXFP4_E2M1 ||
            w2->dtype != FLASH422B_MXFP4_E2M1 || w1->shape_count != 2 || w2->shape_count != 2 ||
            w1->shape[0] != 3584 || w1->shape[1] != 1536 ||
            w2->shape[0] != 1536 || w2->shape[1] != 3584) {
            return FLASH422B_ERR_INVALID;
        }
        host[expert] = ExpertDevicePtrs{
            static_cast<const uint8_t *>(w1->data),
            static_cast<const uint8_t *>(w1->scales),
            static_cast<const uint8_t *>(w2->data),
            static_cast<const uint8_t *>(w2->scales)
        };
    }
    const size_t bytes = host.size() * sizeof(ExpertDevicePtrs);
    if (!out.ptr || out.bytes < bytes) {
        if (out.ptr) {
            FLASH422B_CHECK(free_buffer(state, out));
        }
        FLASH422B_CHECK(allocate_buffer(out, bytes));
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(out.ptr, host.data(), bytes,
        cudaMemcpyHostToDevice, state.stream)));
    return cuda_status(cudaStreamSynchronize(state.stream));
}

Flash422bStatus build_core_expert_tables(State &state, Table &table) {
    for (uint32_t block = 0; block < kBlocks; ++block) {
        const BlockSpec &spec = state.blocks[block];
        if (!spec.moe) {
            continue;
        }
        char prefix[128];
        std::snprintf(prefix, sizeof(prefix), "layers.%u", spec.ffn_sublayer);
        FLASH422B_CHECK(build_expert_table(state, table, prefix,
            state.core_experts[spec.moe_index]));
    }
    return FLASH422B_OK;
}

const GdpWeights &gdp_weights(const State &state, uint32_t layer) {
    return static_cast<const GdpWeights *>(state.gdp_fp32_buf.ptr)[layer];
}

Flash422bStatus build_gdp_fp32_tables(State &state) {
    state.gdp_fp32_ready = false;
    constexpr size_t fields = sizeof(kGdpFields) / sizeof(kGdpFields[0]);
    const Flash422bTensorDesc *entries[kGdpLayers][fields];
    uint32_t layer = 0;
    for (const BlockSpec &block : state.blocks) {
        if (block.sparse) continue;
        if (layer >= kGdpLayers || block.gdp_index != layer) return FLASH422B_ERR_INVALID;
        for (size_t i = 0; i < fields; ++i) {
            const GdpField &field = kGdpFields[i];
            char name[128];
            std::snprintf(name, sizeof(name), "layers.%u.attention.%s", block.mixer_sublayer, field.name);
            const auto *tensor = table_find(state.core, name);
            if (!tensor) return FLASH422B_ERR_INCOMPLETE;
            if (tensor->shape_count != (field.columns == 1u ? 1u : 2u) ||
                tensor->shape[0] != field.rows ||
                (field.columns > 1u && tensor->shape[1] != field.columns)) {
                return FLASH422B_ERR_INVALID;
            }
            entries[layer][i] = tensor;
        }
        ++layer;
    }
    if (layer != kGdpLayers) return FLASH422B_ERR_INCOMPLETE;
    if (!state.gdp_fp32_buf.ptr) {
        FLASH422B_CHECK(allocate_buffer(state.gdp_fp32_buf, sizeof(GdpWeights) * kGdpLayers));
    }
    auto *base = static_cast<uint8_t *>(state.gdp_fp32_buf.ptr);
    for (uint32_t l = 0; l < kGdpLayers; ++l) {
        for (size_t i = 0; i < fields; ++i) {
            const GdpField &field = kGdpFields[i];
            const auto &tensor = *entries[l][i];
            const size_t count = field.rows * field.columns;
            float *dst = reinterpret_cast<float *>(base + l * sizeof(GdpWeights) + field.offset);
            convert_float_kernel<<<(count + 255u) / 256u, 256, 0, state.stream>>>(
                tensor.data, tensor.dtype, tensor.scales, dst, count);
            FLASH422B_CHECK(launch_status());
        }
    }
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    state.gdp_fp32_ready = true;
    return FLASH422B_OK;
}

Flash422bStatus prepare_row_fp8(State &state, const Flash422bRankWeights &weights) {
    if (state.lt_handle || std::none_of(weights.entries, weights.entries + weights.count,
            [](const Flash422bTensorDesc &tensor) {
                return tensor.dtype == FLASH422B_FP8_E4M3 &&
                    tensor.scale_mode == FLASH422B_FP8_SCALE_ROW;
            })) return FLASH422B_OK;
    cublasLtHandle_t handle = nullptr;
    FLASH422B_CHECK(cublas_status(cublasLtCreate(&handle)));
    DeviceBuffer workspace = {};
    const auto status = allocate_buffer(workspace, kLtWorkspaceBytes);
    if (status != FLASH422B_OK) {
        cublasLtDestroy(handle);
        return status;
    }
    state.lt_handle = handle;
    state.lt_workspace = workspace;
    return FLASH422B_OK;
}

Flash422bStatus replace_table(Table &table, const Flash422bRankWeights *weights,
                              uint32_t expected, State &state,
                              bool vision = false, bool validate_scales = false) {
    Table replacement = {};
    FLASH422B_CHECK(table_build(replacement, weights, expected, state.config, vision));
    auto status = validate_scales ? validate_e8m0_scales(state, replacement) : FLASH422B_OK;
    if (status == FLASH422B_OK) status = prepare_row_fp8(state, *weights);
    if (status != FLASH422B_OK) {
        table_destroy(replacement);
        return status;
    }
    table_destroy(table);
    table = replacement;
    return FLASH422B_OK;
}

void parse_blocks(State &state) {
    uint32_t block = 0;
    uint32_t gdp = 0;
    uint32_t sparse = 0;
    uint32_t moe = 0;
    std::memset(state.blocks, 0xff, sizeof(state.blocks));
    for (uint32_t sublayer = 0; kPattern[sublayer]; ++sublayer) {
        const char symbol = kPattern[sublayer];
        if (symbol == 'M' || symbol == '*') {
            BlockSpec &spec = state.blocks[block];
            spec.mixer_sublayer = sublayer;
            spec.ffn_sublayer = kInvalidIndex;
            spec.gdp_index = kInvalidIndex;
            spec.sparse_index = kInvalidIndex;
            spec.moe_index = kInvalidIndex;
            spec.sparse = symbol == '*';
            spec.moe = false;
            if (spec.sparse) {
                spec.sparse_index = sparse++;
            } else {
                spec.gdp_index = gdp++;
            }
            ++block;
        } else {
            BlockSpec &spec = state.blocks[block - 1];
            spec.ffn_sublayer = symbol == 'E' ? spec.mixer_sublayer : sublayer;
            spec.moe = symbol == 'E';
            if (spec.moe) {
                spec.moe_index = moe++;
            }
        }
    }
}

uint32_t host_kv_row_bytes(uint32_t dtype) {
    return dtype == FLASH422B_BF16 ? kBf16KvRowBytes : kFp8KvRowBytes;
}

uint32_t host_token_row_bytes(const Flash422bConfig &config) {
    uint32_t bytes = 12u * host_kv_row_bytes(config.kv_dtype) + 12u * kIndexerRowBytes;
    if (config.mtp_depth > 0u) {
        bytes += host_kv_row_bytes(config.draft_kv_dtype) + kIndexerRowBytes;
    }
    return bytes;
}

Flash422bStatus allocate_buffer(DeviceBuffer &buffer, size_t bytes) {
    buffer.ptr = nullptr;
    buffer.bytes = bytes;
    if (bytes == 0) {
        return FLASH422B_ERR_INVALID;
    }
    return cuda_status(cudaMalloc(&buffer.ptr, bytes));
}

Flash422bStatus free_buffer(State &state, PageArena &arena) {
    return arena.close(reinterpret_cast<CUstream>(state.stream)) ? FLASH422B_OK : FLASH422B_ERR_CUDA;
}

Flash422bStatus free_buffer(State &state, DeviceBuffer &buffer) {
    if (!buffer.ptr) {
        buffer.bytes = 0;
        return FLASH422B_OK;
    }
    Flash422bStatus status = FLASH422B_OK;
    if (buffer.bytes != 0) {
        status = cuda_status(cudaMemsetAsync(buffer.ptr, 0, buffer.bytes, state.stream));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaStreamSynchronize(state.stream));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaFree(buffer.ptr));
    }
    if (status == FLASH422B_OK) {
        buffer.ptr = nullptr;
        buffer.bytes = 0;
    }
    return status;
}

size_t scratch_bytes(ScratchKind kind) {
    switch (kind) {
        case ScratchEmbeddingFloat:
        case ScratchUpdateFloat:
        case ScratchExtraFloat: return kHidden * sizeof(float);
        case ScratchHiddenBf16:
        case ScratchNormedBf16:
        case ScratchIndexerInputBf16:
        case ScratchShortcutBf16:
        case ScratchMtpEmbeddingBf16:
        case ScratchMtpHiddenBf16: return kHidden * sizeof(uint16_t);
        case ScratchProjFloat:
        case ScratchProj2Float:
        case ScratchLocalLogits: return kLocalVocab * sizeof(float);
        case ScratchProjBf16: return 11264u * sizeof(uint16_t);
        case ScratchQBf16:
        case ScratchKBf16:
        case ScratchVBf16:
        case ScratchGateBf16: return kGdpKeyWidth * sizeof(uint16_t);
        case ScratchFullQueryFloat:
        case ScratchSparseOutFloat:
        case ScratchCombinedOutFloat: return kSparseHeads * kHeadDim * sizeof(float);
        case ScratchExchangeOutFloat: return 2u * kSparseHeads * kHeadDim * sizeof(float);
        case ScratchFullQueryBf16: return kSparseHeads * kHeadDim * sizeof(uint16_t);
        case ScratchKeyFloat:
        case ScratchValueFloat: return kHeadDim * sizeof(float);
        case ScratchDecayFloat: return kGdpHeads * sizeof(float);
        case ScratchBetaFloat: return kGdpHeads * 3u * sizeof(float);
        case ScratchGdpOutFloat: return kGdpOutputWidth * sizeof(float);
        case ScratchMaxLogits:
        case ScratchLse:
        case ScratchCombinedMax:
        case ScratchCombinedLse: return kSparseHeads * sizeof(float);
        case ScratchExchangeMax:
        case ScratchExchangeLse: return 2u * kSparseHeads * sizeof(float);
        case ScratchIndexerQFloat: return kIndexerHeads * kIndexerDim * sizeof(float);
        case ScratchIndexerKFloat: return kIndexerDim * sizeof(float);
        case ScratchHeadWeightsFloat:
        case ScratchIndexerQScales: return kIndexerHeads * sizeof(float);
        case ScratchIndexerQFp8: return kIndexerHeads * kIndexerDim;
        case ScratchTopkIndicesA:
        case ScratchTopkPositions: return kAttentionTopk * sizeof(uint32_t);
        case ScratchTopkGatherIndices: return 2u * kAttentionTopk * sizeof(uint32_t);
        case ScratchTopkScoresA: return kAttentionTopk * sizeof(float);
        case ScratchTopkGatherScores: return 2u * kAttentionTopk * sizeof(float);
        case ScratchTopkCount:
        case ScratchTopkOwnedCount:
        case ScratchAccepted: return sizeof(int);
        case ScratchRouterLogits: return kExperts * sizeof(float);
        case ScratchRouterIds: return kTopk * sizeof(uint32_t);
        case ScratchRouterWeights: return kTopk * sizeof(float);
        case ScratchLatentBf16: return 1536u * sizeof(uint16_t);
        case ScratchExpertBf16: return 3584u * sizeof(uint16_t);
        case ScratchOutputTokens: return 6u * sizeof(uint32_t);
        case ScratchCurrent: return 3u * sizeof(uint32_t);
        case ScratchSequenceLse:
        case ScratchLtUnitScale: return sizeof(float);
        case ScratchLogprobs: return 6u * sizeof(float);
        case ScratchVerifyLogits: return 6u * kVocab * sizeof(float);
        case ScratchSampleLogits:
        case ScratchSampleProbs: return kVocab * sizeof(float);
        case ScratchGrammarMask: return (kVocab / 64u) * sizeof(uint64_t);
        case ScratchValidateFlag: return sizeof(uint32_t);
        case ScratchDraftTokens: return 6u * sizeof(uint32_t);
        case ScratchStepState: return sizeof(StepState);
        case ScratchSparsityCounters: return 6u * sizeof(unsigned long long);
        case ScratchLsePartMax:
        case ScratchLsePartSum: return 64u * sizeof(float);
        case ScratchLseMaxVal: return sizeof(float);
        case ScratchSamplePartSum: return h200_sampling::kDrawParts * sizeof(double);
        case ScratchSamplePartLast: return h200_sampling::kDrawParts * sizeof(uint32_t);
        case ScratchDraftLogitsMasked: return kVocab * sizeof(float);
        default: return 0;
    }
}

template <typename T>
T *scratch(State &state, ScratchKind kind) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(state.scratch.storage.ptr) + state.scratch.offsets[kind]);
}

Flash422bStatus allocate_scratch(State &state) {
    size_t offset = 0;
    for (int kind = 0; kind < ScratchCount; ++kind) {
        state.scratch.offsets[kind] = offset;
        const size_t bytes = scratch_bytes(static_cast<ScratchKind>(kind));
        if (bytes > SIZE_MAX - offset - 255u) {
            return FLASH422B_ERR_INVALID;
        }
        offset = (offset + bytes + 255u) & ~255ull;
    }
    return allocate_buffer(state.scratch.storage, offset);
}

size_t batch_bytes(BatchKind kind, size_t rows) {
    switch (kind) {
        case BatchStreams: return rows * 3u * kHidden * sizeof(float);
        case BatchHidden:
        case BatchNormed:
        case BatchShortcut:
        case BatchTargetHidden: return rows * kHidden * sizeof(uint16_t);
        case BatchProjFloat:
        case BatchProj2Float: return rows * 11264u * sizeof(float);
        case BatchLocalLogits: return kBatchRows * kLocalVocab * sizeof(float);
        case BatchProjBf16: return rows * 11264u * sizeof(uint16_t);
        case BatchUpdate: return rows * kHidden * sizeof(float);
        case BatchGdpQuery: return rows * kGdpQueryWidth * sizeof(uint16_t);
        case BatchGdpKey: return rows * kGdpKeyWidth * sizeof(uint16_t);
        case BatchGdpValue: return rows * kGdpValueWidth * sizeof(uint16_t);
        case BatchGdpGate: return rows * kGdpOutputWidth * sizeof(uint16_t);
        case BatchGdpDecay: return rows * kGdpHeads * sizeof(float);
        case BatchGdpBeta: return rows * kGdpHeads * 3u * sizeof(float);
        case BatchGdpOutput: return rows * kGdpOutputWidth * sizeof(float);
        case BatchSparseQuery: return rows * kSparseLocalHeads * kHeadDim * sizeof(uint16_t);
        case BatchSparseKey:
        case BatchSparseValue: return rows * kHeadDim * sizeof(float);
        case BatchIndexerQuery: return rows * kIndexerHeads * kIndexerDim * sizeof(float);
        case BatchIndexerKey: return rows * kIndexerDim * sizeof(float);
        case BatchHeadWeights:
        case BatchIndexerScales: return rows * kIndexerHeads * sizeof(float);
        case BatchIndexerQueryFp8: return rows * kIndexerHeads * kIndexerDim;
        case BatchSparseOutput: return rows * kSparseLocalHeads * kHeadDim * sizeof(float);
        case BatchSparsePacked: return H200PageGroup::kPackedBytes;
        case BatchFullQuery: return kBatchRows * kSparseHeads * kHeadDim * sizeof(float);
        case BatchSparseFullQueryBf16:
            return kBatchRows * kSparseHeads * kHeadDim * sizeof(uint16_t);
        case BatchExchange:
            return kBatchRows * 2u * kSparseHeads * kHeadDim * sizeof(float);
        case BatchExchangeMax:
        case BatchExchangeLse: return kBatchRows * 2u * kSparseHeads * sizeof(float);
        case BatchSparseMax:
        case BatchSparseLse: return rows * kSparseHeads * sizeof(float);
        case BatchRouterLogits: return rows * kExperts * sizeof(float);
        case BatchRouterIds:
        case BatchGroupIndices: return rows * kTopk * sizeof(uint32_t);
        case BatchExpertOffsets: return (kExperts + 2u) * sizeof(uint32_t);
        case BatchActiveExperts: return flash422b_route_groups(kPrefillRows * kTopk, true) * sizeof(uint32_t);
        case BatchActiveExpertCount: return sizeof(uint32_t);
        case BatchGroupOffsets:
        case BatchGroupCounts: return flash422b_route_groups(kPrefillRows * kTopk, true) * sizeof(uint32_t);
        case BatchStepStates: return rows * sizeof(StepState);
        case BatchRouterWeights: return rows * kTopk * sizeof(float);
        case BatchLatent: return rows * 1536u * sizeof(uint16_t);
        case BatchRouteOutput: return rows * kTopk * 1536u * sizeof(float);
        case BatchExpertBf16: return rows * kTopk * 3584u * sizeof(uint16_t);
        case BatchLogits: return kBatchRows * kVocab * sizeof(float);
        case BatchSamples: return 2u * kBatchRows * sizeof(uint32_t);
        case BatchMetadata: return rows * sizeof(BatchRow);
        default: return 0;
    }
}

template <typename T>
T *batch(State &state, BatchKind kind) {
    const BatchPhase phase = batch_phase(kind);
    if (phase != BatchPhase::Persistent) state.batch.phase = phase;
    return reinterpret_cast<T *>(static_cast<uint8_t *>(state.batch.storage.ptr) +
        state.batch.offsets[kind]);
}

Flash422bStatus allocate_batch(State &state) {
    size_t offset = 0;
    size_t shared = 0;
    size_t end = 0;
    BatchPhase previous = BatchPhase::Persistent;
    for (int i = 0; i < BatchCount; ++i) {
        const auto kind = static_cast<BatchKind>(i);
        const BatchPhase phase = batch_phase(kind);
        if (phase != previous) {
            if (previous == BatchPhase::Persistent) shared = offset;
            offset = shared;
            previous = phase;
        }
        state.batch.offsets[i] = offset;
        const size_t bytes = batch_bytes(kind, state.prefill_rows);
        if (!bytes || offset > SIZE_MAX - 255u || bytes > SIZE_MAX - offset - 255u) {
            return FLASH422B_ERR_INVALID;
        }
        offset = (offset + bytes + 255u) & ~size_t(255u);
        end = std::max(end, offset);
    }
    return allocate_buffer(state.batch.storage, end);
}

size_t vision_bytes(VisionKind kind) {
    const size_t patches = kMaxPatches;
    const size_t merged = kMaxPatches / 4;
    switch (kind) {
        case VisionInput: return patches * 588u * sizeof(uint16_t);
        case VisionPositions: return patches * 2u * sizeof(uint32_t);
        case VisionHidden:
        case VisionNormed: return patches * kVisionHidden * sizeof(uint16_t);
        case VisionQuery:
        case VisionKey:
        case VisionValue: return patches * kVisionLocalHidden * sizeof(uint16_t);
        case VisionAttention: return patches * kVisionLocalHidden * sizeof(float);
        case VisionProj:
        case VisionProj2: return std::max(patches * kVisionInter, merged * kHidden) * sizeof(float);
        case VisionProjBf16: return patches * kVisionInter * sizeof(uint16_t);
        case VisionMerged: return merged * 8192u * sizeof(uint16_t);
        case VisionOutput: return merged * kHidden * sizeof(uint16_t);
        default: return 0;
    }
}

template <typename T>
T *vision_scratch(State &state, VisionKind kind) {
    return reinterpret_cast<T *>(static_cast<uint8_t *>(state.vision_scratch.storage.ptr) +
        state.vision_scratch.offsets[kind]);
}

Flash422bStatus allocate_vision_scratch(State &state) {
    if (state.vision_scratch.storage.ptr) {
        return FLASH422B_OK;
    }
    size_t offset = 0;
    for (int kind = 0; kind < VisionCount; ++kind) {
        state.vision_scratch.offsets[kind] = offset;
        const size_t bytes = vision_bytes(static_cast<VisionKind>(kind));
        if (bytes > SIZE_MAX - offset - 255u) {
            return FLASH422B_ERR_INVALID;
        }
        offset = (offset + bytes + 255u) & ~255ull;
    }
    return allocate_buffer(state.vision_scratch.storage, offset);
}

Flash422bStatus set_device(const State &state);

Flash422bStatus scrub_vision_state(State &state) {
    if (!state.vision_scratch.storage.ptr) {
        state.vision_touched = false;
        return FLASH422B_OK;
    }
    FLASH422B_CHECK(set_device(state));
    FLASH422B_CHECK(cuda_status(cudaMemsetAsync(state.vision_scratch.storage.ptr, 0,
        state.vision_scratch.storage.bytes, state.stream)));
    state.vision_touched = false;
    return cuda_status(cudaStreamSynchronize(state.stream));
}

struct VisionScrubGuard {
    State &state;
    ~VisionScrubGuard() {
        if (state.vision_touched) {
            (void)scrub_vision_state(state);
        }
    }
};

size_t region_capacity(const DeviceBuffer &storage, size_t offset, size_t bytes,
                       const void *pointer) {
    if (!storage.ptr || !pointer || bytes == 0) {
        return 0;
    }
    const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
    const uintptr_t base = reinterpret_cast<uintptr_t>(storage.ptr) + offset;
    if (address < base || address - base >= bytes) {
        return 0;
    }
    return bytes - static_cast<size_t>(address - base);
}

size_t batch_capacity(const BatchLayout &layout, size_t rows, const void *pointer) {
    if (!region_capacity(layout.storage, 0, layout.storage.bytes, pointer)) return 0;
    for (int i = 0; i < BatchCount; ++i) {
        const auto kind = static_cast<BatchKind>(i);
        const BatchPhase phase = batch_phase(kind);
        if (phase != BatchPhase::Persistent && phase != layout.phase) continue;
        const size_t capacity = region_capacity(layout.storage, layout.offsets[i], batch_bytes(kind, rows), pointer);
        if (capacity) return capacity;
    }
    return 0;
}

size_t scratch_capacity(const State &state, const void *pointer) {
    for (int kind = 0; kind < ScratchCount; ++kind) {
        const size_t capacity = region_capacity(state.scratch.storage,
            state.scratch.offsets[kind], scratch_bytes(static_cast<ScratchKind>(kind)), pointer);
        if (capacity != 0) {
            return capacity;
        }
    }
    const size_t in_batch = batch_capacity(state.batch, state.prefill_rows, pointer);
    if (in_batch) return in_batch;
    for (int kind = 0; kind < VisionCount; ++kind) {
        const size_t capacity = region_capacity(state.vision_scratch.storage,
            state.vision_scratch.offsets[kind], vision_bytes(static_cast<VisionKind>(kind)), pointer);
        if (capacity != 0) {
            return capacity;
        }
    }
    if (state.hot) {
        for (uint32_t index = 0; index < state.config.hot_slots; ++index) {
            const HotSlot &hot = state.hot[index];
            size_t capacity = region_capacity(hot.target_hidden, 0, hot.target_hidden.bytes, pointer);
            if (capacity != 0) {
                return capacity;
            }
            capacity = region_capacity(hot.draft_hidden, 0, hot.draft_hidden.bytes, pointer);
            if (capacity != 0) {
                return capacity;
            }
        }
    }
    if (state.mtp_step_target_hidden.ptr) {
        const size_t capacity = region_capacity(state.mtp_step_target_hidden, 0,
            state.mtp_step_target_hidden.bytes, pointer);
        if (capacity != 0) {
            return capacity;
        }
    }
    return 0;
}

Flash422bStatus validate_config(const Flash422bConfig &config) {
    const bool peer_any = config.peer_view.input || config.peer_view.output ||
        config.peer_view.doorbell || config.local_doorbell;
    const bool peer_all = config.peer_view.input && config.peer_view.output &&
        config.peer_view.doorbell && config.local_doorbell;
    const uintptr_t doorbell_alignment = reinterpret_cast<uintptr_t>(config.peer_view.doorbell) |
        reinterpret_cast<uintptr_t>(config.local_doorbell) |
        reinterpret_cast<uintptr_t>(config.token_doorbell);
    if ((doorbell_alignment & 3u) != 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (peer_any && !peer_all) {
        return FLASH422B_ERR_INVALID;
    }
    if (config.device < 0 || config.rank < 0 || config.rank > 1 || config.peer != 1 - config.rank ||
        config.mode > FLASH422B_DCP2 ||
        (config.kv_dtype != FLASH422B_BF16 && config.kv_dtype != FLASH422B_FP8_E4M3) ||
        (config.draft_kv_dtype != FLASH422B_BF16 && config.draft_kv_dtype != FLASH422B_FP8_E4M3) ||
        config.max_virtual_slots == 0 || config.max_virtual_slots > 4096 ||
        config.hot_slots == 0 || config.hot_slots > config.max_virtual_slots ||
        config.mtp_max_batch_seqs == 0 || config.mtp_max_batch_seqs > 64u ||
        config.max_pages == 0 || config.max_context == 0 || config.max_context > 1048576 ||
        config.page_tokens == 0 || config.page_tokens > 1024 || config.max_batch_tokens == 0 ||
        (config.mode == FLASH422B_DCP2 && (config.page_tokens < 2u || (config.page_tokens & 1u))) ||
        config.mtp_depth > 5 || config.workspace_bytes != kWorkspaceBytes ||
        config.max_host_swap_bytes == 0 || config.physical_l2_bytes == 0 ||
        config.persisting_l2_max_bytes == 0 || config.access_policy_max_window_bytes == 0) {
        return FLASH422B_ERR_INVALID;
    }
    return FLASH422B_OK;
}

Flash422bStatus set_device(const State &state) {
    return cuda_status(cudaSetDevice(state.config.device));
}

Flash422bStatus synchronize(State &state) {
    FLASH422B_CHECK(set_device(state));
    return cuda_status(cudaStreamSynchronize(state.stream));
}

void record_error(Flash422bStatus status, Flash422bStatus &first);

void flash422b_reset_bootstrap(BootstrapChannel &channel) {
    std::memset(&channel, 0, sizeof(channel));
}

void release_tp2_bootstrap(State &state) {
    if (!state.bootstrap_registered) {
        return;
    }
    const uint64_t generation = state.bootstrap_generation;
    state.bootstrap_registered = false;
    state.bootstrap_generation = 0;
    std::unique_lock<std::mutex> lock(tp2_bootstrap_mutex);
    auto found = tp2_bootstrap_channels.find(state.config.bootstrap_group);
    if (found == tp2_bootstrap_channels.end() || found->second.generation != generation) {
        return;
    }
    BootstrapChannel &channel = found->second;
    if (channel.live > 0) {
        --channel.live;
    }
    if (channel.live != 0) {
        channel.failed = true;
        channel.ready = true;
        tp2_bootstrap_cv.notify_all();
        return;
    }
    if (channel.failed && channel.arrived != 3u) {
        channel.ready = true;
        tp2_bootstrap_cv.notify_all();
        return;
    }
    flash422b_reset_bootstrap(channel);
    tp2_bootstrap_cv.notify_all();
}

Flash422bStatus initialize_tp2_collective(State &state) {
    if (state.config.collective || state.config.peer_view.input) {
        return FLASH422B_OK;
    }
    ncclUniqueId id = {};
    {
        std::unique_lock<std::mutex> lock(tp2_bootstrap_mutex);
        BootstrapChannel &channel = tp2_bootstrap_channels[state.config.bootstrap_group];
        if (state.config.rank == 0) {
            if (channel.live != 0) {
                return FLASH422B_ERR_INVALID;
            }
            flash422b_reset_bootstrap(channel);
            channel.generation = ++tp2_bootstrap_next_generation;
            channel.arrived = 1;
            channel.live = 1;
            state.bootstrap_generation = channel.generation;
            state.bootstrap_registered = true;
            if (ncclGetUniqueId(&channel.id) != ncclSuccess) {
                channel.failed = true;
            }
            channel.ready = true;
            tp2_bootstrap_cv.notify_all();
            if (channel.failed) {
                lock.unlock();
                release_tp2_bootstrap(state);
                return FLASH422B_ERR_CUDA;
            }
            id = channel.id;
        } else {
            const bool ready = tp2_bootstrap_cv.wait_for(lock, std::chrono::seconds(30), [&channel] {
                return channel.ready && channel.arrived == 1u && (channel.live != 0 || channel.failed);
            });
            if (!ready) {
                return FLASH422B_ERR_UNSUPPORTED;
            }
            if (channel.failed) {
                channel.arrived |= 2u;
                if (channel.live == 0) {
                    flash422b_reset_bootstrap(channel);
                }
                lock.unlock();
                tp2_bootstrap_cv.notify_all();
                return FLASH422B_ERR_CUDA;
            }
            channel.arrived |= 2u;
            ++channel.live;
            state.bootstrap_generation = channel.generation;
            state.bootstrap_registered = true;
            id = channel.id;
        }
    }
    ncclComm_t collective = nullptr;
    Flash422bStatus status = nccl_status(ncclCommInitRank(&collective, 2, id, state.config.rank));
    {
        std::unique_lock<std::mutex> lock(tp2_bootstrap_mutex);
        auto found = tp2_bootstrap_channels.find(state.config.bootstrap_group);
        if (found != tp2_bootstrap_channels.end() &&
            found->second.generation == state.bootstrap_generation) {
            BootstrapChannel &channel = found->second;
            if (status != FLASH422B_OK) {
                channel.failed = true;
            }
            if (channel.failed && status == FLASH422B_OK) {
                status = FLASH422B_ERR_CUDA;
            }
            channel.ready = true;
        } else if (status == FLASH422B_OK) {
            status = FLASH422B_ERR_CUDA;
        }
        tp2_bootstrap_cv.notify_all();
    }
    if (status != FLASH422B_OK) {
        if (collective) {
            record_error(nccl_status(ncclCommDestroy(collective)), status);
        }
        release_tp2_bootstrap(state);
        return status;
    }
    state.config.collective = collective;
    state.own_collective = true;
    return FLASH422B_OK;
}

Flash422bStatus allocate_hot(State &state, HotSlot &hot) {
    if (hot.l2_arena.ptr && hot.device_pages.ptr) return FLASH422B_OK;
    const uint32_t depth = state.config.mtp_depth;
    state.recurrent_bytes = kGdpLayers * kGdpHeads * kGdpValueDim * kGdpKeyDim * sizeof(float);
    state.conv_bytes = kGdpLayers * kGdpConvChannels * (3u + depth) * sizeof(uint16_t);
    const size_t rec_aligned = (state.recurrent_bytes + 255u) & ~255ull;
    const size_t conv_aligned = (state.conv_bytes + 255u) & ~255ull;
    const size_t streams_bytes = 3u * kHidden * sizeof(float);
    const size_t streams_aligned = (streams_bytes + 255u) & ~255ull;
    const size_t target_bytes = kHidden * sizeof(uint16_t);
    const size_t target_aligned = (target_bytes + 255u) & ~255ull;
    const size_t logits_bytes = kVocab * sizeof(float);
    const size_t logits_aligned = (logits_bytes + 255u) & ~255ull;
    const size_t l2_total = rec_aligned + conv_aligned + streams_aligned +
        2u * (target_aligned + logits_aligned);
    if (l2_total != state.recurrent_bytes + state.conv_bytes + streams_bytes +
        2u * (target_bytes + logits_bytes)) return FLASH422B_ERR_INVALID;
    if (!hot.l2_arena.ptr) FLASH422B_CHECK(allocate_buffer(hot.l2_arena, l2_total));
    const auto status = allocate_buffer(hot.device_pages,
        static_cast<size_t>(state.max_pages_per_slot) * sizeof(PageRef));
    if (status != FLASH422B_OK) {
        free_buffer(state, hot.l2_arena);
        return status;
    }
    uint8_t *base = static_cast<uint8_t *>(hot.l2_arena.ptr);
    size_t cursor = 0;
    hot.recurrent = DeviceBuffer{base + cursor, state.recurrent_bytes};
    cursor += rec_aligned;
    hot.conv = DeviceBuffer{base + cursor, state.conv_bytes};
    cursor += conv_aligned;
    hot.streams = DeviceBuffer{base + cursor, streams_bytes};
    cursor += streams_aligned;
    hot.target_hidden = DeviceBuffer{base + cursor, target_bytes};
    cursor += target_aligned;
    hot.current_logits = DeviceBuffer{base + cursor, logits_bytes};
    cursor += logits_aligned;
    hot.draft_hidden = DeviceBuffer{base + cursor, target_bytes};
    cursor += target_aligned;
    hot.draft_logits = DeviceBuffer{base + cursor, logits_bytes};
    return FLASH422B_OK;
}

void record_error(Flash422bStatus status, Flash422bStatus &first) {
    if (first == FLASH422B_OK && status != FLASH422B_OK) {
        first = status;
    }
}

void secure_zero(void *ptr, size_t bytes) {
    if (!ptr || bytes == 0) {
        return;
    }
    volatile uint8_t *cursor = static_cast<volatile uint8_t *>(ptr);
    for (size_t i = 0; i < bytes; ++i) {
        cursor[i] = 0u;
    }
}

struct ScopedWipe {
    void *data;
    size_t size;
    template <typename T>
    explicit ScopedWipe(T &value) : data(&value), size(sizeof(T)) {
        static_assert(std::is_trivially_copyable_v<T>);
    }
    ScopedWipe(const ScopedWipe &) = delete;
    ScopedWipe &operator=(const ScopedWipe &) = delete;
    ~ScopedWipe() { secure_zero(data, size); }
};

Flash422bStatus free_host_slot(State &state, Slot &slot) {
    if (!slot.host_ptr) {
        slot.host_bytes = 0;
        return FLASH422B_OK;
    }
    secure_zero(slot.host_ptr, slot.host_bytes);
    if (state.host_swap_bytes < slot.host_bytes) {
        return FLASH422B_ERR_CUDA;
    }
    SwapSlab &cached = state.free_swap_slab;
    if (cached.ptr) {
        FLASH422B_CHECK(cuda_status(cudaFreeHost(cached.ptr)));
    }
    cached = {slot.host_ptr, slot.host_bytes};
    state.host_swap_bytes -= slot.host_bytes;
    slot.host_ptr = nullptr;
    slot.host_bytes = 0;
    return FLASH422B_OK;
}

void destroy_lt_plan(LtPlan &plan) {
    if (plan.d) cublasLtMatrixLayoutDestroy(plan.d);
    if (plan.b) cublasLtMatrixLayoutDestroy(plan.b);
    if (plan.a) cublasLtMatrixLayoutDestroy(plan.a);
    if (plan.desc) cublasLtMatmulDescDestroy(plan.desc);
    std::memset(&plan, 0, sizeof(plan));
}

void destroy_decode_graph(State &state) {
    if (state.decode_graph_exec) {
        (void)cudaGraphExecDestroy(state.decode_graph_exec);
        state.decode_graph_exec = nullptr;
    }
    if (state.decode_graph) {
        (void)cudaGraphDestroy(state.decode_graph);
        state.decode_graph = nullptr;
    }
    state.decode_graph_ready = false;
    state.decode_graph_slot = kInvalidIndex;
    state.decode_graph_hot = kInvalidIndex;
    state.decode_graph_generation = 0;
    state.decode_graph_bucket = 0;
}

void destroy_mtp_verify_graph(State &state) {
    if (state.mtp_verify_graph_exec) {
        (void)cudaGraphExecDestroy(state.mtp_verify_graph_exec);
        state.mtp_verify_graph_exec = nullptr;
    }
    if (state.mtp_verify_graph) {
        (void)cudaGraphDestroy(state.mtp_verify_graph);
        state.mtp_verify_graph = nullptr;
    }
    state.mtp_verify_graph_ready = false;
    state.mtp_verify_graph_slot = kInvalidIndex;
    state.mtp_verify_graph_hot = kInvalidIndex;
    state.mtp_verify_graph_generation = 0;
    state.mtp_verify_graph_depth = 0;
    state.mtp_verify_graph_rows = 0u;
    state.mtp_verify_graph_bucket = 0;
}

void destroy_mtp_draft_graphs(State &state) {
    for (int i = 0; i < 2; ++i) {
        MtpDraftGraphEntry &g = state.mtp_draft_graphs[i];
        if (g.exec) {
            (void)cudaGraphExecDestroy(g.exec);
            g.exec = nullptr;
        }
        if (g.graph) {
            (void)cudaGraphDestroy(g.graph);
            g.graph = nullptr;
        }
        g.ready = false;
        g.slot = kInvalidIndex;
        g.hot = kInvalidIndex;
        g.generation = 0u;
        g.bucket = 0u;
    }
}

void report_graph_stats(State &state) {
    const uint64_t v_total = state.mtp_verify_graph_hits + state.mtp_verify_graph_misses;
    const uint64_t d_total = state.mtp_draft_graph_hits + state.mtp_draft_graph_misses;
    if (v_total == 0u && d_total == 0u) {
        return;
    }
    std::fprintf(stderr,
        "FLASH422B_GRAPH r=%d verify_hits=%llu verify_misses=%llu draft_hits=%llu draft_misses=%llu single_pass=%d\n",
        state.config.rank,
        static_cast<unsigned long long>(state.mtp_verify_graph_hits),
        static_cast<unsigned long long>(state.mtp_verify_graph_misses),
        static_cast<unsigned long long>(state.mtp_draft_graph_hits),
        static_cast<unsigned long long>(state.mtp_draft_graph_misses),
        state.mtp_single_pass ? 1 : 0);
}

void DecodeGraphWindow::clear() {
    rows = 0;
    repeats = 0;
    secure_zero(ids, sizeof(ids));
}

void destroy_batch_graph_entry(BatchGraphEntry &entry) {
    if (entry.exec) {
        (void)cudaGraphExecDestroy(entry.exec);
        entry.exec = nullptr;
    }
    if (entry.graph) {
        (void)cudaGraphDestroy(entry.graph);
        entry.graph = nullptr;
    }
    secure_zero(&entry, sizeof(entry));
}

void destroy_batch_graphs(State &state) {
    state.batch_graphs_policy.clear();
    for (uint32_t i = 0; i < kBatchGraphSlots; ++i) {
        destroy_batch_graph_entry(state.batch_graphs[i]);
    }
}

void invalidate_batch_graphs_for_slot(State &state, uint32_t slot_index) {
    state.batch_graphs_policy.clear();
    for (uint32_t i = 0; i < kBatchGraphSlots; ++i) {
        BatchGraphEntry &entry = state.batch_graphs[i];
        if (!entry.ready) {
            continue;
        }
        for (int r = 0; r < entry.rows; ++r) {
            if (entry.slots[r] == slot_index) {
                destroy_batch_graph_entry(entry);
                break;
            }
        }
    }
}

void report_sparsity_stats(State &state, bool sync_stream) {
    if (!state.profile_sparsity || !state.scratch.storage.ptr) {
        return;
    }
    if (sync_stream && state.stream) {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(state.stream, &capture_status) == cudaSuccess &&
            capture_status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cudaStreamSynchronize(state.stream) != cudaSuccess) {
            return;
        }
    }
    unsigned long long counters[6] = {};
    if (cudaMemcpy(counters, scratch<unsigned long long>(state, ScratchSparsityCounters),
            sizeof(counters), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    if (counters[1] == 0ull && counters[3] == 0ull && counters[5] == 0ull) {
        return;
    }
    const double routed_pct = counters[1] ? 100.0 * static_cast<double>(counters[0]) / static_cast<double>(counters[1]) : 0.0;
    const double shared_pct = counters[3] ? 100.0 * static_cast<double>(counters[2]) / static_cast<double>(counters[3]) : 0.0;
    const double dense_pct = counters[5] ? 100.0 * static_cast<double>(counters[4]) / static_cast<double>(counters[5]) : 0.0;
    std::fprintf(stderr,
        "FLASH422B_SPARSITY rank=%d routed=%.2f%% (%llu/%llu) shared=%.2f%% (%llu/%llu) dense=%.2f%% (%llu/%llu)\n",
        state.config.rank, routed_pct, counters[0], counters[1],
        shared_pct, counters[2], counters[3],
        dense_pct, counters[4], counters[5]);
    std::fflush(stderr);
}

uint32_t bucket_for_context(uint32_t context, uint32_t max_context) {
    static constexpr uint32_t kBuckets[5] = {2048u, 8192u, 32768u, 131072u, 1048576u};
    const uint32_t ceiling = max_context > 0u ? max_context : 1u;
    for (uint32_t bucket : kBuckets) {
        if (context <= bucket) {
            return std::min(bucket, ceiling);
        }
    }
    return ceiling;
}

uint32_t indexer_tile_capacity() {
    return kWorkspaceBytes / (kIndexerHeads * kIndexerRowBytes);
}

void destroy_green_ctxs(State &state) {
    if (state.decode_green_stream) {
        (void)cuStreamDestroy(state.decode_green_stream);
        state.decode_green_stream = nullptr;
    }
    if (state.prefill_green_stream) {
        (void)cuStreamDestroy(state.prefill_green_stream);
        state.prefill_green_stream = nullptr;
    }
    if (state.decode_green_ctx) {
        (void)cuGreenCtxDestroy(state.decode_green_ctx);
        state.decode_green_ctx = nullptr;
    }
    if (state.prefill_green_ctx) {
        (void)cuGreenCtxDestroy(state.prefill_green_ctx);
        state.prefill_green_ctx = nullptr;
    }
    state.green_ctx_active = false;
    state.p2p_max_blocks = 0;
}

bool peer_buffer_covers(const void *ptr, size_t required) {
    CUdeviceptr base = 0;
    size_t bytes = 0;
    const CUdeviceptr address = reinterpret_cast<CUdeviceptr>(ptr);
    return ptr && cuMemGetAddressRange(&base, &bytes, address) == CUDA_SUCCESS &&
        bytes >= required && address >= base && address - base <= bytes - required;
}

bool external_view_valid(const Flash422bPeerView &view, const uint32_t *local_doorbell) {
    return peer_buffer_covers(view.input, static_cast<size_t>(kLocalVocab) * sizeof(float)) &&
        peer_buffer_covers(view.output, static_cast<size_t>(kLocalVocab) * sizeof(float)) &&
        peer_buffer_covers(view.doorbell, sizeof(uint32_t)) &&
        peer_buffer_covers(local_doorbell, sizeof(uint32_t));
}

bool exchange_supported(int device, int peer) {
    int active = 0;
    int cooperative = 0;
    int atomics = 0;
    return h200_query_nvlink_peer(device, peer, &active) == H200_OK && active &&
        cudaDeviceGetAttribute(&cooperative, cudaDevAttrCooperativeLaunch, device) == cudaSuccess &&
        cooperative && cudaDeviceGetP2PAttribute(&atomics, cudaDevP2PAttrNativeAtomicSupported,
            device, peer) == cudaSuccess && atomics;
}

struct LocalIpcEntry {
    size_t bytes;
    h200_peer::Contract contract;
    uint8_t data[64];
    uint8_t bell[64];
    void *buf;
    uint32_t *doorbell;
    bool valid;
};

std::mutex g_local_ipc_mutex;
LocalIpcEntry g_local_ipc_entries[2] = {};

void unregister_local_ipc(const State &state) {
    if (!state.local_ipc_buf.ptr) {
        return;
    }
    const int slot = state.config.rank & 1;
    std::lock_guard<std::mutex> lock(g_local_ipc_mutex);
    if (g_local_ipc_entries[slot].buf == state.local_ipc_buf.ptr) {
        g_local_ipc_entries[slot] = LocalIpcEntry{};
    }
}

void close_opened_peer_ipc(State &state) {
    if (state.opened_peer_input) {
        (void)cudaIpcCloseMemHandle(state.opened_peer_input);
        state.opened_peer_input = nullptr;
    }
    if (state.opened_peer_doorbell) {
        (void)cudaIpcCloseMemHandle(state.opened_peer_doorbell);
        state.opened_peer_doorbell = nullptr;
    }
    state.peer_ipc_ready = false;
    state.peer_exchange_ready = false;
}

Flash422bStatus release_peer_bindings(State &state) {
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    destroy_decode_graph(state);
    destroy_mtp_verify_graph(state);
    destroy_mtp_draft_graphs(state);
    destroy_batch_graphs(state);
    close_opened_peer_ipc(state);
    state.config.peer_view = Flash422bPeerView{};
    state.config.local_doorbell = nullptr;
    return FLASH422B_OK;
}

Flash422bStatus destroy_state(State &state) {
    Flash422bStatus first = FLASH422B_OK;
    record_error(set_device(state), first);
    if (state.shortcut_stream) {
        record_error(cuda_status(cudaStreamSynchronize(state.shortcut_stream)), first);
    }
    if (state.stream) {
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), first);
    }
    report_sparsity_stats(state, false);
    report_graph_stats(state);
    destroy_decode_graph(state);
    destroy_mtp_verify_graph(state);
    destroy_mtp_draft_graphs(state);
    destroy_batch_graphs(state);
    if (state.stream) {
        record_error(from_h200(h200_sampling_release(state.stream)), first);
        record_error(from_h200(h200_gemm::scrub_stream(state.stream, true)), first);
    }
    if (state.shortcut_stream) {
        record_error(from_h200(h200_sampling_release(state.shortcut_stream)), first);
        record_error(from_h200(h200_gemm::scrub_stream(state.shortcut_stream, true)), first);
    }
    for (auto stream : {state.decode_green_stream, state.prefill_green_stream}) {
        if (stream) {
            record_error(from_h200(h200_sampling_release(stream)), first);
            record_error(from_h200(h200_gemm::scrub_stream(reinterpret_cast<cudaStream_t>(stream), true)), first);
        }
    }
    destroy_green_ctxs(state);
    if (state.shortcut_done_event) {
        record_error(cuda_status(cudaEventDestroy(state.shortcut_done_event)), first);
        state.shortcut_done_event = nullptr;
    }
    if (state.shortcut_start_event) {
        record_error(cuda_status(cudaEventDestroy(state.shortcut_start_event)), first);
        state.shortcut_start_event = nullptr;
    }
    if (state.shortcut_stream) {
        record_error(cuda_status(cudaStreamDestroy(state.shortcut_stream)), first);
        state.shortcut_stream = nullptr;
    }
    if (state.green_sync_event) {
        record_error(cuda_status(cudaEventDestroy(state.green_sync_event)), first);
        state.green_sync_event = nullptr;
    }
    close_opened_peer_ipc(state);
    unregister_local_ipc(state);
    if (state.p2p_barriers) {
        record_error(from_h200(h200_tp2_free_barriers(state.p2p_barriers)), first);
        state.p2p_barriers = nullptr;
    }
    if (state.own_collective && state.config.collective) {
        record_error(nccl_status(ncclCommDestroy(
            static_cast<ncclComm_t>(state.config.collective))), first);
        state.config.collective = nullptr;
        state.own_collective = false;
    }
    release_tp2_bootstrap(state);
    if (state.slots) {
        for (uint32_t index = 0; index < state.config.max_virtual_slots; ++index) {
            Slot &slot = state.slots[index];
            if (slot.host_ptr) {
                record_error(free_host_slot(state, slot), first);
            }
            std::free(slot.pages);
            slot.pages = nullptr;
        }
    }
    if (state.free_swap_slab.ptr) {
        record_error(cuda_status(cudaFreeHost(state.free_swap_slab.ptr)), first);
        state.free_swap_slab = {};
    }
    if (state.pinned_restore_buf.ptr) {
        secure_zero(state.pinned_restore_buf.ptr, state.pinned_restore_buf.bytes);
        record_error(cuda_status(cudaFreeHost(state.pinned_restore_buf.ptr)), first);
        state.pinned_restore_buf.ptr = nullptr;
        state.pinned_restore_buf.bytes = 0;
    }
    if (state.pinned_batch_rows) {
        secure_zero(state.pinned_batch_rows, 8u * kPrefillRows * sizeof(BatchRow));
        record_error(cuda_status(cudaFreeHost(state.pinned_batch_rows)), first);
        state.pinned_batch_rows = nullptr;
    }
    if (state.pinned_mtp_accepted) {
        secure_zero(state.pinned_mtp_accepted, kBatchRows * sizeof(int));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_accepted)), first);
        state.pinned_mtp_accepted = nullptr;
    }
    if (state.pinned_mtp_output) {
        secure_zero(state.pinned_mtp_output, kBatchRows * 6u * sizeof(uint32_t));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_output)), first);
        state.pinned_mtp_output = nullptr;
    }
    if (state.pinned_mtp_logprobs) {
        secure_zero(state.pinned_mtp_logprobs, kBatchRows * 6u * sizeof(float));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_logprobs)), first);
        state.pinned_mtp_logprobs = nullptr;
    }
    if (state.pinned_mtp_drafts) {
        secure_zero(state.pinned_mtp_drafts, kBatchRows * 6u * sizeof(uint32_t));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_drafts)), first);
        state.pinned_mtp_drafts = nullptr;
    }
    if (state.pinned_mtp_gather_offsets) {
        secure_zero(state.pinned_mtp_gather_offsets, 7u * kBatchRows * sizeof(uint32_t));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_gather_offsets)), first);
        state.pinned_mtp_gather_offsets = nullptr;
    }
    if (state.pinned_mtp_draft_descs) {
        secure_zero(state.pinned_mtp_draft_descs, 5u * kBatchRows * sizeof(H200DraftSampleDesc));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_draft_descs)), first);
        state.pinned_mtp_draft_descs = nullptr;
    }
    if (state.pinned_mtp_verify_descs) {
        secure_zero(state.pinned_mtp_verify_descs, kBatchRows * sizeof(H200MtpVerifyDesc));
        record_error(cuda_status(cudaFreeHost(state.pinned_mtp_verify_descs)), first);
        state.pinned_mtp_verify_descs = nullptr;
    }
    for (auto &event : state.gdp_uploads.copied) {
        if (event) {
            record_error(cuda_status(cudaEventDestroy(event)), first);
            event = nullptr;
        }
    }
    if (state.gdp_uploads.pinned) {
        if (!state.gdp_uploads.clear(secure_zero, false)) record_error(FLASH422B_ERR_CUDA, first);
        record_error(cuda_status(cudaFreeHost(state.gdp_uploads.pinned)), first);
        state.gdp_uploads.pinned = nullptr;
    }
    if (state.hot) {
        for (uint32_t index = 0; index < state.config.hot_slots; ++index) {
            HotSlot &hot = state.hot[index];
            record_error(free_buffer(state, hot.l2_arena), first);
            hot.recurrent = DeviceBuffer{};
            hot.conv = DeviceBuffer{};
            hot.streams = DeviceBuffer{};
            hot.target_hidden = DeviceBuffer{};
            hot.current_logits = DeviceBuffer{};
            hot.draft_hidden = DeviceBuffer{};
            hot.draft_logits = DeviceBuffer{};
            record_error(free_buffer(state, hot.device_pages), first);
        }
    }
    record_error(free_buffer(state, state.gdp_fp32_buf), first);
    record_error(free_buffer(state, state.restore_staging), first);
    record_error(free_buffer(state, state.mtp_draft_probs), first);
    record_error(free_buffer(state, state.mtp_batch_drafts), first);
    record_error(free_buffer(state, state.mtp_batch_flat_drafts), first);
    record_error(free_buffer(state, state.mtp_batch_accepted), first);
    record_error(free_buffer(state, state.mtp_batch_output), first);
    record_error(free_buffer(state, state.mtp_batch_logprobs), first);
    record_error(free_buffer(state, state.mtp_batch_gather_offsets), first);
    record_error(free_buffer(state, state.mtp_draft_descs), first);
    record_error(free_buffer(state, state.mtp_verify_descs), first);
    record_error(free_buffer(state, state.gdp_batch), first);
    record_error(free_buffer(state, state.rollback_snapshots), first);
    record_error(free_buffer(state, state.mtp_step_recurrent), first);
    record_error(free_buffer(state, state.mtp_step_conv), first);
    record_error(free_buffer(state, state.mtp_step_streams), first);
    record_error(free_buffer(state, state.mtp_step_target_hidden), first);
    for (uint32_t index = 0; index < kMoeLayers; ++index) {
        record_error(free_buffer(state, state.core_experts[index]), first);
    }
    record_error(free_buffer(state, state.mtp_experts), first);
    for (uint32_t index = 0; index < kLtPlanCount; ++index) {
        destroy_lt_plan(state.lt_plans[index]);
    }
    if (state.lt_handle) {
        record_error(cublas_status(cublasLtDestroy(state.lt_handle)), first);
        state.lt_handle = nullptr;
    }
    record_error(free_buffer(state, state.lt_workspace), first);
    record_error(free_buffer(state, state.lt_fp8_input), first);
    record_error(free_buffer(state, state.lt_fp8_scales), first);
    record_error(free_buffer(state, state.fp8_split_partials), first);
    record_error(free_buffer(state, state.shortcut_proj), first);
    record_error(free_buffer(state, state.shortcut_fp8_input), first);
    record_error(free_buffer(state, state.shortcut_fp8_scales), first);
    record_error(free_buffer(state, state.topk_batch_indices), first);
    record_error(free_buffer(state, state.topk_batch_scores), first);
    record_error(free_buffer(state, state.topk_batch_counts), first);
    record_error(free_buffer(state, state.topk_batch_contexts), first);
    record_error(free_buffer(state, state.local_ipc_buf), first);
    record_error(free_buffer(state, state.local_ipc_doorbell), first);
    record_error(free_buffer(state, state.page_pool), first);
    record_error(free_buffer(state, state.workspace), first);
    record_error(free_buffer(state, state.scratch.storage), first);
    record_error(free_buffer(state, state.batch.storage), first);
    record_error(free_buffer(state, state.vision_scratch.storage), first);
    table_destroy(state.core);
    table_destroy(state.mtp);
    table_destroy(state.vision);
    std::free(state.hot);
    secure_zero(state.slots, static_cast<size_t>(state.config.max_virtual_slots) * sizeof(Slot));
    std::free(state.slots);
    std::free(state.free_pages);
    std::free(state.hot_owner);
    state.hot = nullptr;
    state.slots = nullptr;
    state.free_pages = nullptr;
    state.hot_owner = nullptr;
    if (state.stream) {
        cudaAccessPolicyWindow window = {};
        window.num_bytes = 0;
        cudaLaunchAttributeValue attribute = {};
        attribute.accessPolicyWindow = window;
        record_error(cuda_status(cudaStreamSetAttribute(state.stream,
            cudaStreamAttributeAccessPolicyWindow, &attribute)), first);
        if (state.l2_changed) {
            record_error(cuda_status(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                state.previous_l2_limit)), first);
        }
        if (state.own_stream) {
            record_error(cuda_status(cudaStreamDestroy(state.stream)), first);
        }
        state.stream = nullptr;
    }
    return first;
}

Flash422bStatus reserve_buffer(State &state, DeviceBuffer &buffer, size_t bytes) {
    if (bytes == 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (bytes <= buffer.bytes) {
        return FLASH422B_OK;
    }
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(state.stream, &capture_status) == cudaSuccess &&
        capture_status != cudaStreamCaptureStatusNone) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    DeviceBuffer replacement = {};
    FLASH422B_CHECK(allocate_buffer(replacement, bytes));
    Flash422bStatus status = free_buffer(state, buffer);
    if (status != FLASH422B_OK) {
        record_error(free_buffer(state, replacement), status);
        return status;
    }
    buffer = replacement;
    if (&buffer == &state.lt_fp8_input || &buffer == &state.lt_fp8_scales) {
        state.fp8_cache_src = nullptr;
    }
    return FLASH422B_OK;
}

Flash422bStatus reserve_pinned_slab(State &state, SwapSlab &slab, size_t bytes) {
    if (bytes == 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (bytes <= slab.bytes) {
        return FLASH422B_OK;
    }
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    void *replacement = nullptr;
    FLASH422B_CHECK(cuda_status(cudaHostAlloc(&replacement, bytes, cudaHostAllocDefault)));
    if (slab.ptr) {
        secure_zero(slab.ptr, slab.bytes);
        const Flash422bStatus free_st = cuda_status(cudaFreeHost(slab.ptr));
        if (free_st != FLASH422B_OK) {
            secure_zero(replacement, bytes);
            (void)cudaFreeHost(replacement);
            return free_st;
        }
    }
    slab.ptr = replacement;
    slab.bytes = bytes;
    return FLASH422B_OK;
}

uint32_t lt_plan_index(int m, int n, int k, int ld_a) {
    uint64_t hash = static_cast<uint64_t>(static_cast<uint32_t>(m)) * 0x9e3779b97f4a7c15ull;
    hash ^= static_cast<uint64_t>(static_cast<uint32_t>(n)) * 0xc2b2ae3d27d4eb4full;
    hash ^= static_cast<uint64_t>(static_cast<uint32_t>(k)) * 0x165667b19e3779f9ull;
    hash ^= static_cast<uint64_t>(static_cast<uint32_t>(ld_a)) * 0x27d4eb2f165667c5ull;
    hash ^= hash >> 29u;
    return static_cast<uint32_t>(hash & (kLtPlanCount - 1u));
}

Flash422bStatus lt_plan(State &state, int m, int n, int k, int ld_a, uint32_t &index) {
    const uint32_t start = lt_plan_index(m, n, k, ld_a);
    uint32_t chosen = kLtPlanCount;
    uint32_t lru = 0u;
    uint64_t lru_clock = UINT64_MAX;
    for (uint32_t probe = 0; probe < kLtPlanCount; ++probe) {
        const uint32_t candidate = (start + probe) & (kLtPlanCount - 1u);
        LtPlan &slot = state.lt_plans[candidate];
        if (slot.valid && slot.m == m && slot.n == n && slot.k == k &&
            slot.ld_a == ld_a) {
            slot.last_used = ++state.lt_plan_clock;
            index = candidate;
            return FLASH422B_OK;
        }
        if (!slot.valid) {
            chosen = candidate;
            break;
        }
        if (slot.last_used < lru_clock) {
            lru_clock = slot.last_used;
            lru = candidate;
        }
    }
    if (chosen == kLtPlanCount) {
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(state.stream, &capture_status) == cudaSuccess &&
            capture_status != cudaStreamCaptureStatusNone) {
            return FLASH422B_ERR_UNSUPPORTED;
        }
        FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
        chosen = lru;
        destroy_lt_plan(state.lt_plans[chosen]);
    }
    index = chosen;
    LtPlan &plan = state.lt_plans[index];
    Flash422bStatus first = FLASH422B_OK;
    constexpr cudaDataType_t matrix_type = CUDA_R_8F_E4M3;
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatmulDescCreate(&plan.desc,
            CUBLAS_COMPUTE_32F, CUDA_R_32F)), first);
    }
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatrixLayoutCreate(&plan.a,
            matrix_type, k, n, ld_a)), first);
    }
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatrixLayoutCreate(&plan.b,
            matrix_type, k, m, k)), first);
    }
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatrixLayoutCreate(&plan.d,
            CUDA_R_32F, n, m, n)), first);
    }
    const cublasOperation_t transpose = CUBLAS_OP_T;
    const cublasOperation_t normal = CUBLAS_OP_N;
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatmulDescSetAttribute(plan.desc,
            CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose))), first);
    }
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatmulDescSetAttribute(plan.desc,
            CUBLASLT_MATMUL_DESC_TRANSB, &normal, sizeof(normal))), first);
    }
    cublasLtMatmulPreference_t preference = nullptr;
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatmulPreferenceCreate(&preference)), first);
    }
    const size_t capacity = state.lt_workspace.bytes;
    if (first == FLASH422B_OK) {
        record_error(cublas_status(cublasLtMatmulPreferenceSetAttribute(preference,
            CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &capacity, sizeof(capacity))), first);
    }
    cublasLtMatmulHeuristicResult_t result = {};
    int result_count = 0;
    if (first == FLASH422B_OK) {
        const cublasStatus_t h_rc = cublasLtMatmulAlgoGetHeuristic(state.lt_handle,
            plan.desc, plan.a, plan.b, plan.d, plan.d, preference, 1, &result,
            &result_count);
        if (h_rc == CUBLAS_STATUS_NOT_SUPPORTED || h_rc == CUBLAS_STATUS_INVALID_VALUE) {
            first = FLASH422B_ERR_UNSUPPORTED;
        } else {
            record_error(cublas_status(h_rc), first);
        }
    }
    if (preference) {
        record_error(cublas_status(cublasLtMatmulPreferenceDestroy(preference)), first);
    }
    if (first == FLASH422B_OK &&
        (result_count != 1 || result.state != CUBLAS_STATUS_SUCCESS ||
         result.workspaceSize > capacity)) {
        first = FLASH422B_ERR_UNSUPPORTED;
    }
    if (first != FLASH422B_OK) {
        destroy_lt_plan(plan);
        return first;
    }
    plan.algo = result.algo;
    plan.workspace_bytes = result.workspaceSize;
    plan.m = m;
    plan.n = n;
    plan.k = k;
    plan.ld_a = ld_a;
    plan.last_used = ++state.lt_plan_clock;
    plan.valid = true;
    return FLASH422B_OK;
}

Flash422bStatus lt_row_fp8(State &state, const void *weights, const void *weight_scales,
                           const uint16_t *input, float *output,
                           int m, int n, int k, int ld_a, int column_offset) {
    if (!state.lt_handle || !state.lt_workspace.ptr || !weights || !weight_scales || !input ||
        !output || m <= 0 || n <= 0 || k <= 0 || ld_a < k ||
        column_offset < 0 || column_offset > ld_a - k) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t index = 0;
    FLASH422B_CHECK(lt_plan(state, m, n, k, ld_a, index));
    LtPlan &plan = state.lt_plans[index];
    state.fp8_cache_src = nullptr;
    FLASH422B_CHECK(reserve_buffer(state, state.lt_fp8_input, static_cast<size_t>(m) * k));
    FLASH422B_CHECK(reserve_buffer(state, state.lt_fp8_scales,
        static_cast<size_t>(m) * sizeof(float)));
    auto *quantized = static_cast<uint8_t *>(state.lt_fp8_input.ptr);
    auto *scales = static_cast<float *>(state.lt_fp8_scales.ptr);
    flash422b_quantize_rows_kernel<<<m, 256, 0, state.stream>>>(input, quantized, scales, m, k);
    FLASH422B_CHECK(launch_status());
    const void *unit_scale = scratch<float>(state, ScratchLtUnitScale);
    FLASH422B_CHECK(cublas_status(cublasLtMatmulDescSetAttribute(plan.desc,
        CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &unit_scale, sizeof(unit_scale))));
    FLASH422B_CHECK(cublas_status(cublasLtMatmulDescSetAttribute(plan.desc,
        CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &unit_scale, sizeof(unit_scale))));
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const auto *a = static_cast<const uint8_t *>(weights) + column_offset;
    FLASH422B_CHECK(cublas_status(cublasLtMatmul(state.lt_handle, plan.desc, &alpha,
        a, plan.a, quantized, plan.b, &beta, output, plan.d, output, plan.d, &plan.algo,
        state.lt_workspace.ptr, plan.workspace_bytes, state.stream)));
    const dim3 grid((n + 255) / 256, m);
    flash422b_scale_fp8_output_kernel<<<grid, 256, 0, state.stream>>>(output,
        static_cast<const float *>(weight_scales), scales, m, n);
    return launch_status();
}

Flash422bStatus barrier(State &state) {
    if (state.config.collective) {
        return FLASH422B_OK;
    }
    if (!state.config.local_doorbell || !state.config.peer_view.input ||
        !state.config.peer_view.output || !state.config.peer_view.doorbell) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    const uintptr_t alignment = reinterpret_cast<uintptr_t>(state.config.local_doorbell) |
        reinterpret_cast<uintptr_t>(state.config.peer_view.doorbell);
    if ((alignment & 3u) != 0 || state.config.local_doorbell == state.config.peer_view.doorbell) {
        return FLASH422B_ERR_INVALID;
    }
    flash422b_barrier_kernel<<<1, 32, 0, state.stream>>>(state.config.local_doorbell,
        state.config.peer_view.doorbell);
    return launch_status();
}

H200PeerView peer_view(const State &state) {
    return H200PeerView{
        static_cast<const float *>(state.config.peer_view.input),
        static_cast<float *>(state.config.peer_view.output),
        state.config.peer_view.doorbell
    };
}

Flash422bStatus exchange_float(State &state, const float *input, const float *residual,
                               float *output, size_t width, int rows, bool gather) {
    const H200PeerView peer = peer_view(state);
    return from_h200(h200_tp2_exchange_p2p_ctx(input, residual, output, &peer,
        state.local_ipc_buf.bytes, width, rows, state.config.rank, state.config.peer,
        state.config.local_doorbell, state.p2p_max_blocks, gather, state.stream));
}

Flash422bStatus allreduce_float(State &state, const float *input, float *output, size_t count) {
    if (!input || !output || count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (state.peer_exchange_ready) {
        return exchange_float(state, input, nullptr, output, count, 1, false);
    }
    if (!state.peer_ipc_ready) {
        return from_h200(h200_tp2_all_reduce(input, output, count, state.config.rank,
            state.config.peer, state.stream, state.config.collective));
    }
    const H200PeerView peer = peer_view(state);
    for (size_t offset = 0; offset < count; offset += kLocalVocab) {
        const size_t n = std::min(static_cast<size_t>(kLocalVocab), count - offset);
        if (input + offset != peer.output) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(peer.output, input + offset,
                n * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
        }
        FLASH422B_CHECK(from_h200(h200_tp2_all_reduce_p2p_ctx(
            peer.output, output + offset, &peer, n, state.config.rank, state.config.peer,
            state.config.local_doorbell, state.p2p_barriers, state.p2p_max_blocks, state.stream)));
    }
    return FLASH422B_OK;
}

Flash422bStatus allreduce_residual_float(State &state, const float *input,
                                         const float *residual, float *output,
                                         float *fallback_tmp, size_t count) {
    if (!residual) {
        return allreduce_float(state, input, output, count);
    }
    if (state.peer_exchange_ready) {
        return exchange_float(state, input, residual, output, count, 1, false);
    }
    if (!output || !fallback_tmp) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(allreduce_float(state, input, fallback_tmp, count));
    add_float_kernel<<<(count + 255u) / 256u, 256, 0, state.stream>>>(
        residual, fallback_tmp, output, count, 1.0f);
    return launch_status();
}

Flash422bStatus allgather_float(State &state, const float *input, size_t count, float *output) {
    if (!input || !output || count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (state.peer_exchange_ready) {
        return exchange_float(state, input, nullptr, output, count, 1, true);
    }
    if (state.peer_ipc_ready && count <= kLocalVocab) {
        const H200PeerView peer = peer_view(state);
        if (input != peer.output) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(peer.output, input, count * sizeof(float),
                cudaMemcpyDeviceToDevice, state.stream)));
        }
        return from_h200(h200_tp2_all_gather_p2p_ctx(peer.output, output, &peer, count,
            state.config.rank, state.config.peer, state.config.local_doorbell,
            state.p2p_barriers, state.p2p_max_blocks, state.stream));
    }
    if (state.config.collective) {
        return nccl_status(ncclAllGather(input, output, count, ncclFloat,
            static_cast<ncclComm_t>(state.config.collective), state.stream));
    }
    return FLASH422B_ERR_UNSUPPORTED;
}

Flash422bStatus allgather_float_rows(State &state, const float *input, size_t row_elems,
                                     int rows, float *output) {
    if (!input || !output || row_elems == 0u || rows <= 0 ||
        row_elems > SIZE_MAX / (2u * static_cast<size_t>(rows))) {
        return FLASH422B_ERR_INVALID;
    }
    if (state.peer_exchange_ready) {
        return exchange_float(state, input, nullptr, output, row_elems, rows, true);
    }
    for (int row = 0; row < rows; ++row) {
        FLASH422B_CHECK(allgather_float(state,
            input + static_cast<size_t>(row) * row_elems, row_elems,
            output + static_cast<size_t>(row) * 2u * row_elems));
    }
    return FLASH422B_OK;
}

constexpr size_t kFp8SplitPartialsCap = 1048576u;
constexpr size_t kShortcutPartialsCap = 8u * 1536u;
constexpr size_t kMainPartialsCap = kFp8SplitPartialsCap - kShortcutPartialsCap;
static_assert(kMainPartialsCap * sizeof(float) >= kBatchRows * (11264u + 88u * sizeof(float)));

struct Fp8SplitPlan {
    int splits;
    size_t offset;
};

constexpr Fp8SplitPlan fp8_split_plan(int m, int n, int k, int sms, bool shortcut, size_t capacity) {
    if (m <= 0 || n <= 0 || k < 512 || sms <= 0 || capacity < kFp8SplitPartialsCap) {
        return {1, 0};
    }
    const size_t tasks = ((static_cast<size_t>(n) + 15u) / 16u) * m;
    const size_t target = static_cast<size_t>(sms) * 2u;
    if (tasks >= target) return {1, 0};
    const size_t count = std::min({size_t{8}, static_cast<size_t>(k) / 128u,
                                   (target + tasks - 1u) / tasks});
    const size_t available = shortcut ? kShortcutPartialsCap : kMainPartialsCap;
    if (static_cast<size_t>(m) * n > available / count) return {1, 0};
    return {static_cast<int>(count), shortcut ? kMainPartialsCap : 0u};
}

template <typename Kernel, typename... Args>
Flash422bStatus launch_pdl(cudaStream_t stream, dim3 grid, dim3 block, bool pdl,
                           Kernel kernel, Args... args) {
    if (!pdl) {
        kernel<<<grid, block, 0, stream>>>(args...);
        return launch_status();
    }
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = 0;
    config.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    config.attrs = attr;
    config.numAttrs = 1;
    return cuda_status(cudaLaunchKernelEx(&config, kernel, args...));
}

Flash422bStatus fp8_gemv_on_stream(State &state, cudaStream_t stream,
                                    uint8_t *fp8_in, float *fp8_scales,
                                    const void *weights, const float *weight_scales,
                                    uint32_t scale_mode, const uint16_t *input, float *output,
                                    int m, int n, int k, int full_k, int column_offset,
                                    bool quantize_input) {
    const int use_pdl = (state.pdl_enabled && stream == state.stream) ? 1 : 0;
    if (quantize_input) {
        FLASH422B_CHECK(launch_pdl(stream, dim3(m), dim3(256), use_pdl != 0,
            flash422b_quantize_rows_kernel, input, fp8_in, fp8_scales, m, k, use_pdl));
    }
    const int sms = state.sm_count > 0 ? state.sm_count : 132;
    const int col_tiles = (n + 15) / 16;
    const int base_tasks = col_tiles * m;
    const bool vec_ok = (k & 15) == 0 && (full_k & 15) == 0 && (column_offset & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(fp8_in) & 15u) == 0;
    const bool shortcut = state.shortcut_stream && stream == state.shortcut_stream;
    const size_t capacity = vec_ok && state.fp8_split_partials.ptr && (stream == state.stream || shortcut)
        ? state.fp8_split_partials.bytes / sizeof(float) : 0u;
    const auto plan = fp8_split_plan(m, n, k, sms, shortcut, capacity);
    const int split_k = plan.splits;
    float *partials = split_k > 1
        ? static_cast<float *>(state.fp8_split_partials.ptr) + plan.offset : nullptr;
    const int total_tasks = base_tasks * split_k;
    const int max_persistent = sms * 4;
    const int blocks = std::max(1, std::min(total_tasks, max_persistent));
    FLASH422B_CHECK(launch_pdl(stream, dim3(blocks), dim3(128), use_pdl != 0,
        flash422b_fp8_gemv_kernel, static_cast<const uint8_t *>(weights), weight_scales,
        scale_mode, fp8_in, fp8_scales, partials ? partials : output,
        m, n, k, full_k, column_offset, split_k, use_pdl));
    if (partials) {
        const int elems = m * n;
        flash422b_reduce_split_k_kernel<<<(elems + 255) / 256, 256, 0, stream>>>(
            partials, output, elems, split_k);
        return launch_status();
    }
    return FLASH422B_OK;
}

Flash422bStatus fp8_gemv(State &state, const void *weights, const float *weight_scales,
                         uint32_t scale_mode, const uint16_t *input, float *output,
                         int m, int n, int k, int full_k, int column_offset,
                         bool allow_cache = false) {
    FLASH422B_CHECK(reserve_buffer(state, state.lt_fp8_input,
        static_cast<size_t>(m) * k));
    FLASH422B_CHECK(reserve_buffer(state, state.lt_fp8_scales,
        static_cast<size_t>(m) * sizeof(float)));
    const bool hit = allow_cache && state.fp8_cache_src == input &&
        state.fp8_cache_m == m && state.fp8_cache_k == k &&
        state.fp8_cache_mode == FLASH422B_FP8_SCALE_ROW;
    const Flash422bStatus status = fp8_gemv_on_stream(state, state.stream,
        static_cast<uint8_t *>(state.lt_fp8_input.ptr),
        static_cast<float *>(state.lt_fp8_scales.ptr),
        weights, weight_scales, scale_mode, input, output, m, n, k, full_k, column_offset, !hit);
    if (status == FLASH422B_OK && allow_cache) {
        state.fp8_cache_src = input;
        state.fp8_cache_m = m;
        state.fp8_cache_k = k;
        state.fp8_cache_mode = FLASH422B_FP8_SCALE_ROW;
    } else {
        state.fp8_cache_src = nullptr;
    }
    return status;
}

constexpr bool packed_block_projection(int rows, const Flash422bPrompt *prompts,
        size_t count, uint32_t dtype, uint32_t scale_mode, uint64_t inputs, uint64_t outputs) {
    if (count < 2 || count > kBatchRows / 16u || rows < static_cast<int>(count * 16u) ||
        rows > static_cast<int>(kBatchRows) || dtype != FLASH422B_FP8_E4M3 ||
        scale_mode != FLASH422B_FP8_SCALE_BLK128X128 || (inputs & 127u) || (outputs & 127u) ||
        (inputs != kHidden && outputs != kHidden)) {
        return false;
    }
    return !(count == 2 && rows > 64 && outputs <= 2560 &&
        prompts[0].token_count <= 64 && prompts[1].token_count <= 64);
}

Flash422bStatus linear_impl(State &state, Table &table, const uint16_t *input, int rows,
                            float *output, bool allow_fp8_cache, const char *name) {
    if (!name || !input || !output || rows <= 0) {
        return FLASH422B_ERR_INVALID;
    }
    Flash422bTensorDesc *tensor = table_find(table, name);
    if (!tensor) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (tensor->shape_count != 2 || tensor->shape[0] > INT32_MAX || tensor->shape[1] > INT32_MAX) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t full_outputs = tensor->shape[0];
    const uint64_t full_inputs = tensor->shape[1];
    uint64_t outputs = full_outputs;
    uint64_t inputs = full_inputs;
    const void *weights = tensor->data;
    bool column_shard = false;
    if (&table == &state.vision && state.vision_world_size == 1 &&
        tensor->sharding != FLASH422B_REPLICATED) {
        if (tensor->dtype != FLASH422B_BF16) {
            return FLASH422B_ERR_UNSUPPORTED;
        }
        if (tensor->sharding == FLASH422B_ROWS) {
            if ((full_outputs & 1u) != 0) {
                return FLASH422B_ERR_INVALID;
            }
            outputs = full_outputs / 2u;
            const size_t row_bytes = static_cast<size_t>(full_inputs) * sizeof(uint16_t);
            weights = static_cast<const uint8_t *>(tensor->data) +
                static_cast<size_t>(state.config.rank) * static_cast<size_t>(outputs) * row_bytes;
        } else {
            if ((full_inputs & 1u) != 0) {
                return FLASH422B_ERR_INVALID;
            }
            inputs = full_inputs / 2u;
            column_shard = true;
        }
    }
    if (outputs == 0 || inputs == 0 || outputs > INT32_MAX || inputs > INT32_MAX ||
        inputs > UINT64_MAX / static_cast<uint64_t>(rows) ||
        outputs > UINT64_MAX / static_cast<uint64_t>(rows)) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t input_values = static_cast<uint64_t>(rows) * inputs;
    const uint64_t output_values = static_cast<uint64_t>(rows) * outputs;
    if (input_values > scratch_capacity(state, input) / sizeof(uint16_t) ||
        output_values > scratch_capacity(state, output) / sizeof(float)) {
        return FLASH422B_ERR_INVALID;
    }
    const bool packed = rows == state.packed_rows && state.packed_prompts && &table == &state.core;
    if (split_gate_rows(rows, &table == &state.core, tensor->dtype == FLASH422B_BF16, inputs, outputs)) {
        for (size_t at = 0; at < static_cast<size_t>(rows); at += kBatchRows) {
            const int count = static_cast<int>(std::min<size_t>(kBatchRows, rows - at));
            FLASH422B_CHECK(linear_impl(state, table, input + at * inputs, count,
                output + at * outputs, false, name));
        }
        return FLASH422B_OK;
    }
    const int output_count = static_cast<int>(outputs);
    const int input_count = static_cast<int>(inputs);
    if (tensor->dtype != FLASH422B_BF16 && tensor->dtype != FLASH422B_FP8_E4M3) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    const int ld_a = column_shard ? static_cast<int>(full_inputs) : input_count;
    const int column_offset = column_shard ? state.config.rank * input_count : 0;
    if (!allow_fp8_cache) {
        state.fp8_cache_src = nullptr;
    }
    const bool wide = rows > static_cast<int>(kBatchRows);
    const DeviceBuffer &dense = wide ? state.lt_fp8_input : state.fp8_split_partials;
    const size_t dense_bytes = wide ? dense.bytes : std::min(dense.bytes, kMainPartialsCap * sizeof(float));
    const bool fp8_row_aligned = tensor->dtype == FLASH422B_FP8_E4M3 &&
        tensor->scale_mode == FLASH422B_FP8_SCALE_ROW &&
        (output_count % 16) == 0 && (input_count % 16) == 0 &&
        (ld_a % 16) == 0 && (column_offset % 16) == 0;
    if (!packed && rows >= 16 && fp8_row_aligned) {
        const Flash422bStatus lt_status = lt_row_fp8(state, weights, tensor->scales,
            input, output, rows, output_count, input_count, ld_a, column_offset);
        if (lt_status != FLASH422B_ERR_UNSUPPORTED) {
            return lt_status;
        }
    }
    if (tensor->dtype == FLASH422B_FP8_E4M3 &&
        (!packed || packed_block_projection(rows, state.packed_prompts, state.packed_count,
            tensor->dtype, tensor->scale_mode, inputs, outputs))) {
        if (state.use_h200_fp8 && !column_shard && tensor->scale_mode <= 2u &&
            (input_count & 15) == 0 &&
            (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
            (reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
            const bool cache_blocks = rows > 8 && (input_count & 127) == 0 &&
                tensor->scale_mode == FLASH422B_FP8_SCALE_BLK128X128;
            const bool reuse = cache_blocks && allow_fp8_cache && state.fp8_cache_src == input &&
                state.fp8_cache_workspace == dense.ptr && state.fp8_cache_m == rows &&
                state.fp8_cache_k == input_count && state.fp8_cache_mode == tensor->scale_mode;
            const auto *w = static_cast<const uint8_t *>(weights);
            const auto *scales = static_cast<const float *>(tensor->scales);
            const H200Status h_rc = reuse
                ? h200_fp8_matmul_from_blocks(w, scales, output, rows, output_count, input_count,
                    state.stream, dense.ptr, dense_bytes)
                : h200_fp8_matmul_scaled_workspace(w, scales, static_cast<int>(tensor->scale_mode),
                    input, output, rows, output_count, input_count, state.stream, dense.ptr, dense_bytes);
            if (h_rc == H200_OK && cache_blocks) {
                state.fp8_cache_src = input;
                state.fp8_cache_workspace = dense.ptr;
                state.fp8_cache_m = rows;
                state.fp8_cache_k = input_count;
                state.fp8_cache_mode = tensor->scale_mode;
            } else {
                state.fp8_cache_src = nullptr;
            }
            if (h_rc != H200_ERR_UNSUPPORTED) {
                return from_h200(h_rc);
            }
        }
        if (!packed) {
            return fp8_gemv(state, weights, static_cast<const float *>(tensor->scales),
                tensor->scale_mode, input, output, rows, output_count, input_count, ld_a,
                column_offset, allow_fp8_cache);
        }
    }
    if (packed) {
        size_t offset = 0;
        for (size_t i = 0; i < state.packed_count; ++i) {
            const size_t count = state.packed_prompts[i].token_count;
            if (count == 0 || count >= static_cast<size_t>(rows) ||
                count > static_cast<size_t>(rows) - offset) {
                return FLASH422B_ERR_INVALID;
            }
            FLASH422B_CHECK(linear_impl(state, table, input + offset * inputs,
                static_cast<int>(count), output + offset * outputs, false, name));
            offset += count;
        }
        return offset == static_cast<size_t>(rows) ? FLASH422B_OK : FLASH422B_ERR_INVALID;
    }
    state.fp8_cache_src = nullptr;
    if ((!column_shard || rows >= 16) && (input_count & 31) == 0 && output_count >= 32 &&
        (reinterpret_cast<uintptr_t>(weights) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(input) & 15u) == 0) {
        if (column_shard) {
            return from_h200(h200_bf16_strided(
                static_cast<const uint16_t *>(weights) + column_offset,
                input, output, rows, output_count, input_count, ld_a, state.stream));
        }
        return from_h200(h200_bf16_lm_head(static_cast<const uint16_t *>(weights),
            input, output, rows, output_count, input_count, state.stream));
    }
    const bool aligned = (input_count & 15) == 0 && (ld_a & 15) == 0 &&
        (column_offset & 15) == 0;
    if (aligned) {
        flash422b_dense_gemv_kernel<<<dim3(output_count, rows), 128, 0, state.stream>>>(
            static_cast<const uint16_t *>(weights), input, output, rows,
            output_count, input_count, ld_a, column_offset);
        return launch_status();
    }
    const dim3 grid((output_count + 15) / 16, (rows + 15) / 16);
    const dim3 block(16, 16);
    tiled_gemm_kernel<<<grid, block, 0, state.stream>>>(static_cast<const uint16_t *>(weights),
        input, output, rows, output_count, input_count, ld_a, column_offset);
    return launch_status();
}

Flash422bStatus linear(State &state, Table &table, const uint16_t *input, int rows,
                       float *output, const char *format, ...) {
    char name[256];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(name, sizeof(name), format, arguments);
    va_end(arguments);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(name)) {
        return FLASH422B_ERR_INVALID;
    }
    return linear_impl(state, table, input, rows, output, false, name);
}

Flash422bStatus linear_cached(State &state, Table &table, const uint16_t *input, int rows,
                              float *output, const char *format, ...) {
    char name[256];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(name, sizeof(name), format, arguments);
    va_end(arguments);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(name)) {
        return FLASH422B_ERR_INVALID;
    }
    return linear_impl(state, table, input, rows, output, true, name);
}

Flash422bStatus to_bf16(State &state, const float *input, uint16_t *output, size_t count) {
    if (!input || !output || count == 0 ||
        count > scratch_capacity(state, input) / sizeof(float) ||
        count > scratch_capacity(state, output) / sizeof(uint16_t)) {
        return FLASH422B_ERR_INVALID;
    }
    return launch_pdl(state.stream, dim3((count + 255u) / 256u), dim3(256), state.pdl_enabled,
        convert_bf16_kernel, input, output, count, state.pdl_enabled ? 1 : 0);
}

enum WideKind {
    WideAttention,
    WideFfn,
    WideShortcut,
    WideFinal
};

Flash422bStatus resolve_wide_read(State &state, uint32_t sublayer, WideKind kind,
                                   Flash422bTensorDesc **read_out,
                                   Flash422bTensorDesc **norm_out) {
    char read_name[256];
    char norm_name[256];
    if (kind == WideFinal) {
        std::strcpy(read_name, "wide_residual_readout.read_logit");
        std::strcpy(norm_name, "norm.weight");
    } else if (kind == WideShortcut) {
        std::snprintf(read_name, sizeof(read_name), "layers.%u.shortcut_moe_reader.read_logit", sublayer);
        std::snprintf(norm_name, sizeof(norm_name), "layers.%u.shortcut_moe_pre_norm.weight", sublayer);
    } else {
        const char *branch = kind == WideAttention ? "attention" : "ffn";
        std::snprintf(read_name, sizeof(read_name), "layers.%u.%s_connection.reader.read_logit", sublayer, branch);
        std::snprintf(norm_name, sizeof(norm_name), "layers.%u.%s_norm.weight", sublayer, branch);
    }
    Flash422bTensorDesc *read = table_find(state.core, read_name);
    Flash422bTensorDesc *norm = table_find(state.core, norm_name);
    if (!read || !norm) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (read->dtype != FLASH422B_BF16 || norm->dtype != FLASH422B_BF16 ||
        !has_tensor_elements(read, 3) || !has_tensor_elements(norm, kHidden)) {
        return FLASH422B_ERR_INVALID;
    }
    *read_out = read;
    *norm_out = norm;
    return FLASH422B_OK;
}

Flash422bStatus wide_read(State &state, HotSlot &hot, uint16_t *output,
                          uint32_t sublayer) {
    Flash422bTensorDesc *read = nullptr;
    Flash422bTensorDesc *norm = nullptr;
    FLASH422B_CHECK(resolve_wide_read(state, sublayer, WideAttention, &read, &norm));
    wide_read_kernel<<<1, 512, 0, state.stream>>>(static_cast<const float *>(hot.streams.ptr),
        read->data, norm->data, output, kHidden);
    return launch_status();
}

Flash422bStatus wide_write_read(State &state, HotSlot &hot, const float *update, const float *extra,
                                uint32_t write_sublayer, WideKind write_kind,
                                uint32_t read_sublayer, WideKind read_kind, uint16_t *output,
                                uint32_t shortcut_sublayer = 0u, uint16_t *shortcut_output = nullptr) {
    if (write_kind != WideAttention && write_kind != WideFfn) {
        return FLASH422B_ERR_INVALID;
    }
    const char *branch = write_kind == WideAttention ? "attention" : "ffn";
    char write_name[256];
    char retention_name[256];
    std::snprintf(write_name, sizeof(write_name), "layers.%u.%s_connection.writer.write_logit",
        write_sublayer, branch);
    std::snprintf(retention_name, sizeof(retention_name),
        "layers.%u.%s_connection.writer.discount.retention_logit", write_sublayer, branch);
    Flash422bTensorDesc *write = table_find(state.core, write_name);
    Flash422bTensorDesc *retention = table_find(state.core, retention_name);
    if (!write || !retention) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (write->dtype != FLASH422B_BF16 || retention->dtype != FLASH422B_BF16 ||
        !has_tensor_elements(write, 3) || !has_tensor_elements(retention, 3)) {
        return FLASH422B_ERR_INVALID;
    }
    Flash422bTensorDesc *read = nullptr;
    Flash422bTensorDesc *norm = nullptr;
    FLASH422B_CHECK(resolve_wide_read(state, read_sublayer, read_kind, &read, &norm));
    Flash422bTensorDesc *sc_read = nullptr;
    Flash422bTensorDesc *sc_norm = nullptr;
    if (shortcut_output) {
        FLASH422B_CHECK(resolve_wide_read(state, shortcut_sublayer, WideShortcut, &sc_read, &sc_norm));
    }
    return launch_pdl(state.stream, dim3(1), dim3(512), state.pdl_enabled,
        !extra && !shortcut_output ? flash422b_wide_write_read_rows_kernel<true, true>
                                   : flash422b_wide_write_read_rows_kernel<true>,
        static_cast<float *>(hot.streams.ptr), update, extra, write->data, retention->data,
        read->data, norm->data, output,
        sc_read ? sc_read->data : nullptr, sc_norm ? sc_norm->data : nullptr,
        shortcut_output, 1, state.pdl_enabled ? 1 : 0);
}

Flash422bStatus wide_read_rows(State &state, uint16_t *output, uint32_t sublayer, int rows) {
    Flash422bTensorDesc *read = nullptr;
    Flash422bTensorDesc *norm = nullptr;
    FLASH422B_CHECK(resolve_wide_read(state, sublayer, WideAttention, &read, &norm));
    if (rows <= 0 || rows > static_cast<int>(state.prefill_rows) ||
        static_cast<uint64_t>(rows) * kHidden > scratch_capacity(state, output) / sizeof(uint16_t)) {
        return FLASH422B_ERR_INVALID;
    }
    flash422b_wide_read_rows_kernel<<<rows, 512, 0, state.stream>>>(
        batch<float>(state, BatchStreams), read->data, norm->data, output, rows, kHidden);
    return launch_status();
}

Flash422bStatus wide_write_read_rows(State &state, const float *update, const float *extra,
                                     uint32_t write_sublayer, WideKind write_kind,
                                     uint32_t read_sublayer, WideKind read_kind,
                                     uint16_t *output, uint32_t shortcut_sublayer,
                                     uint16_t *shortcut_output, int rows) {
    if ((write_kind != WideAttention && write_kind != WideFfn) ||
        rows <= 0 || rows > static_cast<int>(state.prefill_rows)) {
        return FLASH422B_ERR_INVALID;
    }
    const char *branch = write_kind == WideAttention ? "attention" : "ffn";
    char write_name[256];
    char retention_name[256];
    std::snprintf(write_name, sizeof(write_name), "layers.%u.%s_connection.writer.write_logit",
        write_sublayer, branch);
    std::snprintf(retention_name, sizeof(retention_name),
        "layers.%u.%s_connection.writer.discount.retention_logit", write_sublayer, branch);
    Flash422bTensorDesc *write = table_find(state.core, write_name);
    Flash422bTensorDesc *retention = table_find(state.core, retention_name);
    if (!write || !retention) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (write->dtype != FLASH422B_BF16 || retention->dtype != FLASH422B_BF16 ||
        !has_tensor_elements(write, 3) || !has_tensor_elements(retention, 3)) {
        return FLASH422B_ERR_INVALID;
    }
    Flash422bTensorDesc *read = nullptr;
    Flash422bTensorDesc *norm = nullptr;
    FLASH422B_CHECK(resolve_wide_read(state, read_sublayer, read_kind, &read, &norm));
    Flash422bTensorDesc *sc_read = nullptr;
    Flash422bTensorDesc *sc_norm = nullptr;
    if (shortcut_output) {
        FLASH422B_CHECK(resolve_wide_read(state, shortcut_sublayer, WideShortcut, &sc_read, &sc_norm));
    }
    const bool plain = !extra && !shortcut_output;
    auto kernel = rows <= 128
        ? (plain ? flash422b_wide_write_read_rows_kernel<true, true>
                 : flash422b_wide_write_read_rows_kernel<true>)
        : (plain ? flash422b_wide_write_read_rows_kernel<false, true>
                 : flash422b_wide_write_read_rows_kernel<false>);
    kernel<<<rows, 512, 0, state.stream>>>(
        batch<float>(state, BatchStreams), update, extra, write->data, retention->data,
        read->data, norm->data, output,
        sc_read ? sc_read->data : nullptr, sc_norm ? sc_norm->data : nullptr,
        shortcut_output, rows, 0);
    return launch_status();
}

Flash422bStatus rms_bf16(State &state, Table &table, const uint16_t *input, uint16_t *output,
                         int rows, int count, float epsilon, const char *format, ...) {
    char name[256];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(name, sizeof(name), format, arguments);
    va_end(arguments);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(name) ||
        !input || !output || rows <= 0 || count <= 0 ||
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(count) >
            scratch_capacity(state, input) / sizeof(uint16_t) ||
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(count) >
            scratch_capacity(state, output) / sizeof(uint16_t)) {
        return FLASH422B_ERR_INVALID;
    }
    Flash422bTensorDesc *weight = table_find(table, name);
    if (!weight) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (!has_tensor_elements(weight, static_cast<uint64_t>(count))) {
        return FLASH422B_ERR_INVALID;
    }
    rms_norm_bf16_kernel<<<rows, 256, 0, state.stream>>>(input, weight->data, weight->dtype,
        weight->scales, output, rows, count, epsilon);
    return launch_status();
}

Flash422bStatus rms_float(State &state, Table &table, const float *input, uint16_t *output,
                          int rows, int count, float epsilon, const char *format, ...) {
    char name[256];
    va_list arguments;
    va_start(arguments, format);
    const int written = std::vsnprintf(name, sizeof(name), format, arguments);
    va_end(arguments);
    if (written < 0 || static_cast<size_t>(written) >= sizeof(name) ||
        !input || !output || rows <= 0 || count <= 0 ||
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(count) >
            scratch_capacity(state, input) / sizeof(float) ||
        static_cast<uint64_t>(rows) * static_cast<uint64_t>(count) >
            scratch_capacity(state, output) / sizeof(uint16_t)) {
        return FLASH422B_ERR_INVALID;
    }
    Flash422bTensorDesc *weight = table_find(table, name);
    if (!weight) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (!has_tensor_elements(weight, static_cast<uint64_t>(count))) {
        return FLASH422B_ERR_INVALID;
    }
    rms_norm_float_kernel<<<rows, 256, 0, state.stream>>>(input, weight->data, weight->dtype,
        weight->scales, output, rows, count, epsilon);
    return launch_status();
}

struct SwapHeader {
    uint64_t magic;
    uint64_t generation;
    uint64_t position;
    uint64_t draft_position;
    uint64_t page_count;
    uint64_t token_bytes;
    uint64_t recurrent_bytes;
    uint64_t conv_bytes;
    uint32_t rank;
    uint32_t mode;
    uint32_t mtp_depth;
    uint32_t predicted;
    uint32_t draft_predicted;
    uint32_t input_token;
    uint32_t predicted_emitted;
    uint32_t reserved;
};

constexpr uint64_t kSwapMagic = 0x46534842323243ull;
constexpr uint32_t kSwapVersion = 3;
constexpr size_t kSwapBufferCount = 5;

DeviceBuffer *swap_buffer(HotSlot &hot, size_t index) {
    switch (index) {
        case 0: return &hot.recurrent;
        case 1: return &hot.conv;
        case 2: return &hot.target_hidden;
        case 3: return &hot.draft_hidden;
        case 4: return &hot.current_logits;
        default: return &hot.current_logits;
    }
}

Flash422bStatus zero_hot(State &state, HotSlot &hot) {
    auto first = cuda_status(cudaMemsetAsync(hot.l2_arena.ptr, 0, hot.l2_arena.bytes, state.stream));
    record_error(cuda_status(cudaMemsetAsync(hot.device_pages.ptr, 0,
        hot.device_pages.bytes, state.stream)), first);
    return first;
}

Flash422bStatus set_l2_window(State &state, HotSlot &hot) {
    cudaAccessPolicyWindow window = {};
    void *base = hot.l2_arena.ptr ? hot.l2_arena.ptr : hot.recurrent.ptr;
    const uint64_t bytes = hot.l2_arena.ptr ? hot.l2_arena.bytes : hot.recurrent.bytes;
    window.base_ptr = base;
    const uint64_t configured = std::min<uint64_t>(
        std::min<uint64_t>(state.config.access_policy_max_window_bytes,
            state.config.physical_l2_bytes),
        state.persisting_l2_cap_bytes);
    window.num_bytes = static_cast<size_t>(std::min<uint64_t>(bytes, configured));
    window.hitRatio = 1.0f;
    window.hitProp = cudaAccessPropertyPersisting;
    window.missProp = cudaAccessPropertyNormal;
    cudaLaunchAttributeValue attribute = {};
    attribute.accessPolicyWindow = window;
    return cuda_status(cudaStreamSetAttribute(state.stream,
        cudaStreamAttributeAccessPolicyWindow, &attribute));
}

uint8_t *physical_page(State &state, uint32_t physical) {
    return static_cast<uint8_t *>(state.page_pool.ptr) + static_cast<size_t>(physical) * state.page_bytes;
}

Flash422bStatus allocate_physical(State &state, uint32_t *physical) {
    if (state.free_count == 0) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    const uint32_t next = state.free_pages[state.free_count - 1u];
    if (next >= state.config.max_pages) return FLASH422B_ERR_INVALID;
    const size_t end = (static_cast<size_t>(next) + 1) * state.page_bytes;
    if (!state.page_pool.ensure(end, reinterpret_cast<CUstream>(state.stream))) {
        return FLASH422B_ERR_CUDA;
    }
    --state.free_count;
    *physical = next;
    return FLASH422B_OK;
}

Flash422bStatus release_physical(State &state, uint32_t physical, bool already_scrubbed = false) {
    if (physical == kInvalidIndex) {
        return FLASH422B_OK;
    }
    if (physical >= state.config.max_pages || state.free_count >= state.config.max_pages) {
        return FLASH422B_ERR_INVALID;
    }
    if (!already_scrubbed) {
        FLASH422B_CHECK(cuda_status(cudaMemsetAsync(physical_page(state, physical), 0,
            state.page_bytes, state.stream)));
    }
    state.free_pages[state.free_count++] = physical;
    return FLASH422B_OK;
}

Flash422bStatus swap_out(State &state, uint32_t index) {
    if (index >= state.config.max_virtual_slots) {
        return FLASH422B_ERR_INVALID;
    }
    Slot &slot = state.slots[index];
    if (slot.hot == kInvalidIndex) {
        return slot.host_ptr ? FLASH422B_OK : FLASH422B_ERR_INVALID;
    }
    if (slot.host_ptr) {
        FLASH422B_CHECK(free_host_slot(state, slot));
    }
    if (slot.page_count > state.max_pages_per_slot) {
        return FLASH422B_ERR_INVALID;
    }
    const uint32_t hot_index = slot.hot;
    HotSlot &hot = state.hot[hot_index];
    size_t bytes = sizeof(SwapHeader);
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const size_t amount = swap_buffer(hot, buffer)->bytes;
        if (amount > SIZE_MAX - bytes) {
            return FLASH422B_ERR_INVALID;
        }
        bytes += amount;
    }
    if (slot.page_count > (SIZE_MAX - bytes) / sizeof(PageRef)) {
        return FLASH422B_ERR_INVALID;
    }
    bytes += static_cast<size_t>(slot.page_count) * sizeof(PageRef);
    for (uint32_t page = 0; page < slot.page_count; ++page) {
        const PageRef &ref = slot.pages[page];
        if (ref.tokens > state.local_page_tokens ||
            (ref.tokens != 0 && (ref.physical == kInvalidIndex ||
                                 ref.physical >= state.config.max_pages))) {
            return FLASH422B_ERR_INVALID;
        }
        const size_t amount = static_cast<size_t>(ref.tokens) * state.token_bytes;
        if (amount > SIZE_MAX - bytes) {
            return FLASH422B_ERR_INVALID;
        }
        bytes += amount;
    }
    const uint64_t budget = state.config.max_host_swap_bytes;
    if (static_cast<uint64_t>(bytes) > budget ||
        static_cast<uint64_t>(state.host_swap_bytes) > budget - static_cast<uint64_t>(bytes)) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(set_device(state));
    SwapSlab &cached = state.free_swap_slab;
    void *host = nullptr;
    if (cached.ptr && cached.bytes == bytes) {
        host = cached.ptr;
        cached = {};
    } else {
        if (cached.ptr) {
            FLASH422B_CHECK(cuda_status(cudaFreeHost(cached.ptr)));
            cached = {};
        }
        FLASH422B_CHECK(cuda_status(cudaHostAlloc(&host, bytes, cudaHostAllocDefault)));
    }
    slot.host_ptr = host;
    slot.host_bytes = bytes;
    state.host_swap_bytes += bytes;
    uint8_t *cursor = static_cast<uint8_t *>(host);
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    header.magic = kSwapMagic;
    header.generation = slot.generation;
    header.position = slot.position;
    header.draft_position = slot.draft_position;
    header.page_count = slot.page_count;
    header.token_bytes = state.token_bytes;
    header.recurrent_bytes = state.recurrent_bytes;
    header.conv_bytes = state.conv_bytes;
    header.rank = state.config.rank;
    header.mode = state.config.mode;
    header.mtp_depth = state.config.mtp_depth;
    header.predicted = slot.predicted;
    header.draft_predicted = slot.draft_predicted;
    header.input_token = slot.input_token;
    header.predicted_emitted = slot.predicted_emitted;
    header.reserved = kSwapVersion | (state.config.page_tokens << 16);
    std::memcpy(cursor, &header, sizeof(header));
    cursor += sizeof(header);
    Flash422bStatus status = FLASH422B_OK;
    for (size_t buffer = 0; buffer < kSwapBufferCount && status == FLASH422B_OK; ++buffer) {
        DeviceBuffer *source = swap_buffer(hot, buffer);
        status = cuda_status(cudaMemcpyAsync(cursor, source->ptr, source->bytes,
            cudaMemcpyDeviceToHost, state.stream));
        cursor += source->bytes;
    }
    if (status == FLASH422B_OK && slot.page_count > 0) {
        std::memcpy(cursor, slot.pages, static_cast<size_t>(slot.page_count) * sizeof(PageRef));
        cursor += static_cast<size_t>(slot.page_count) * sizeof(PageRef);
        for (uint32_t page = 0; page < slot.page_count && status == FLASH422B_OK; ++page) {
            const size_t amount = static_cast<size_t>(slot.pages[page].tokens) * state.token_bytes;
            if (amount > 0) {
                status = cuda_status(cudaMemcpyAsync(cursor, physical_page(state, slot.pages[page].physical),
                    amount, cudaMemcpyDeviceToHost, state.stream));
                cursor += amount;
            }
        }
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaStreamSynchronize(state.stream));
    }
    if (status != FLASH422B_OK) {
        record_error(free_host_slot(state, slot), status);
        return status;
    }
    for (uint32_t page = 0; page < slot.page_count; ++page) {
        FLASH422B_CHECK(release_physical(state, slot.pages[page].physical));
        slot.pages[page].physical = kInvalidIndex;
        slot.pages[page].tokens = 0;
    }
    invalidate_batch_graphs_for_slot(state, index);
    state.hot_owner[hot_index] = -1;
    slot.hot = kInvalidIndex;
    return FLASH422B_OK;
}

Flash422bStatus swap_in(State &state, uint32_t index, uint32_t hot_index) {
    if (index >= state.config.max_virtual_slots || hot_index >= state.config.hot_slots) {
        return FLASH422B_ERR_INVALID;
    }
    Slot &slot = state.slots[index];
    if (!slot.host_ptr || slot.hot != kInvalidIndex || state.hot_owner[hot_index] >= 0 ||
        slot.host_bytes < sizeof(SwapHeader)) {
        return FLASH422B_ERR_INVALID;
    }
    const uint8_t *host = static_cast<const uint8_t *>(slot.host_ptr);
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    std::memcpy(&header, host, sizeof(header));
    if (header.magic != kSwapMagic || header.generation != slot.generation ||
        header.position != slot.position || header.draft_position != slot.draft_position ||
        header.predicted != slot.predicted || header.draft_predicted != slot.draft_predicted ||
        header.input_token != slot.input_token ||
        header.predicted_emitted != slot.predicted_emitted || slot.predicted_emitted > 2u ||
        header.page_count != slot.page_count ||
        header.token_bytes != state.token_bytes || header.recurrent_bytes != state.recurrent_bytes ||
        header.conv_bytes != state.conv_bytes || header.rank != static_cast<uint32_t>(state.config.rank) ||
        header.mode != state.config.mode || header.mtp_depth != state.config.mtp_depth ||
        header.page_count > state.max_pages_per_slot ||
        header.reserved != (kSwapVersion | (state.config.page_tokens << 16))) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(set_device(state));
    HotSlot &hot = state.hot[hot_index];
    FLASH422B_CHECK(allocate_hot(state, hot));
    size_t persistent_bytes = sizeof(SwapHeader);
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const size_t amount = swap_buffer(hot, buffer)->bytes;
        if (amount > SIZE_MAX - persistent_bytes) {
            return FLASH422B_ERR_INVALID;
        }
        persistent_bytes += amount;
    }
    if (slot.page_count > (SIZE_MAX - persistent_bytes) / sizeof(PageRef)) {
        return FLASH422B_ERR_INVALID;
    }
    const size_t refs_bytes = static_cast<size_t>(slot.page_count) * sizeof(PageRef);
    if (persistent_bytes > slot.host_bytes || refs_bytes > slot.host_bytes - persistent_bytes) {
        return FLASH422B_ERR_INVALID;
    }
    std::vector<PageRef> refs(slot.page_count);
    if (slot.page_count > 0) {
        std::memcpy(refs.data(), host + persistent_bytes, refs_bytes);
    }
    size_t expected = persistent_bytes + refs_bytes;
    for (uint32_t page = 0; page < slot.page_count; ++page) {
        if (refs[page].tokens > state.local_page_tokens || refs[page].generation != slot.generation) {
            return FLASH422B_ERR_INVALID;
        }
        const size_t amount = static_cast<size_t>(refs[page].tokens) * state.token_bytes;
        if (amount > SIZE_MAX - expected) {
            return FLASH422B_ERR_INVALID;
        }
        expected += amount;
    }
    if (expected != slot.host_bytes) {
        return FLASH422B_ERR_INVALID;
    }
    if (slot.page_count > state.free_count) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(zero_hot(state, hot));
    const uint8_t *cursor = host + sizeof(SwapHeader);
    Flash422bStatus status = FLASH422B_OK;
    for (size_t buffer = 0; buffer < kSwapBufferCount && status == FLASH422B_OK; ++buffer) {
        DeviceBuffer *destination = swap_buffer(hot, buffer);
        status = cuda_status(cudaMemcpyAsync(destination->ptr, cursor, destination->bytes,
            cudaMemcpyHostToDevice, state.stream));
        cursor += destination->bytes;
    }
    cursor += refs_bytes;
    uint32_t allocated = 0;
    for (uint32_t page = 0; page < slot.page_count && status == FLASH422B_OK; ++page) {
        uint32_t physical = kInvalidIndex;
        status = allocate_physical(state, &physical);
        if (status != FLASH422B_OK) {
            break;
        }
        refs[page].physical = physical;
        ++allocated;
        const size_t amount = static_cast<size_t>(refs[page].tokens) * state.token_bytes;
        if (amount > 0) {
            status = cuda_status(cudaMemcpyAsync(physical_page(state, physical), cursor, amount,
                cudaMemcpyHostToDevice, state.stream));
            cursor += amount;
        }
    }
    if (status == FLASH422B_OK && slot.page_count > 0) {
        std::memcpy(slot.pages, refs.data(), refs_bytes);
        status = cuda_status(cudaMemcpyAsync(hot.device_pages.ptr, refs.data(), refs_bytes,
            cudaMemcpyHostToDevice, state.stream));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaStreamSynchronize(state.stream));
    }
    if (status != FLASH422B_OK) {
        for (uint32_t page = 0; page < allocated; ++page) {
            record_error(release_physical(state, refs[page].physical), status);
        }
        for (uint32_t page = 0; page < slot.page_count; ++page) {
            slot.pages[page].physical = kInvalidIndex;
            slot.pages[page].tokens = 0;
        }
        record_error(zero_hot(state, hot), status);
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
        return status;
    }
    for (uint32_t page = slot.page_count; page < state.max_pages_per_slot; ++page) {
        slot.pages[page].physical = kInvalidIndex;
        slot.pages[page].tokens = 0;
    }
    slot.hot = hot_index;
    slot.logits_fresh = false;
    state.hot_owner[hot_index] = static_cast<int32_t>(index);
    return free_host_slot(state, slot);
}

Flash422bStatus activate(State &state, uint32_t index, Slot **slot_out, HotSlot **hot_out) {
    if (index >= state.config.max_virtual_slots) {
        return FLASH422B_ERR_INVALID;
    }
    Slot &slot = state.slots[index];
    if (slot.hot == kInvalidIndex) {
        uint32_t hot_index = kInvalidIndex;
        for (uint32_t candidate = 0; candidate < state.config.hot_slots; ++candidate) {
            if (state.hot_owner[candidate] < 0) {
                hot_index = candidate;
                break;
            }
        }
        if (hot_index == kInvalidIndex) {
            uint64_t oldest = UINT64_MAX;
            for (uint32_t candidate = 0; candidate < state.config.hot_slots; ++candidate) {
                const int32_t owner = state.hot_owner[candidate];
                if (owner >= 0 && state.slots[owner].last_used < oldest) {
                    oldest = state.slots[owner].last_used;
                    hot_index = candidate;
                }
            }
            if (hot_index == kInvalidIndex) {
                return FLASH422B_ERR_CUDA;
            }
            FLASH422B_CHECK(swap_out(state, static_cast<uint32_t>(state.hot_owner[hot_index])));
        }
        if (slot.host_ptr) {
            FLASH422B_CHECK(swap_in(state, index, hot_index));
        } else {
            FLASH422B_CHECK(allocate_hot(state, state.hot[hot_index]));
            FLASH422B_CHECK(zero_hot(state, state.hot[hot_index]));
            for (uint32_t page = 0; page < state.max_pages_per_slot; ++page) {
                slot.pages[page].physical = kInvalidIndex;
            }
            slot.hot = hot_index;
            slot.position = 0;
            slot.draft_position = 0;
            slot.page_count = 0;
            slot.predicted = 0;
            slot.draft_predicted = 0;
            slot.input_token = 0;
            slot.predicted_emitted = 0;
            slot.active = 0;
            slot.logits_fresh = false;
            state.hot_owner[hot_index] = static_cast<int32_t>(index);
        }
    }
    HotSlot &hot = state.hot[slot.hot];
    slot.last_used = ++state.clock;
    FLASH422B_CHECK(set_l2_window(state, hot));
    *slot_out = &slot;
    *hot_out = &hot;
    return FLASH422B_OK;
}

Flash422bStatus prepare_slot(State &state, uint32_t index, uint64_t generation,
                             Slot **slot_out, HotSlot **hot_out) {
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(activate(state, index, &slot, &hot));
    if (slot->active && slot->generation != generation) {
        return FLASH422B_ERR_INVALID;
    }
    if (!slot->active) {
        slot->generation = generation;
        slot->position = 0;
        slot->draft_position = 0;
        slot->page_count = 0;
        slot->predicted = 0;
        slot->draft_predicted = 0;
        slot->input_token = 0;
        slot->predicted_emitted = 0;
        slot->active = 1;
        slot->logits_fresh = false;
    }
    if (slot->hot == 0u && state.hot_owner[0] >= 0) {
        FLASH422B_CHECK(set_l2_window(state, state.hot[0]));
    }
    *slot_out = slot;
    *hot_out = hot;
    return FLASH422B_OK;
}

Flash422bStatus ensure_page(State &state, Slot &slot, HotSlot &hot, uint32_t ordinal,
                            uint64_t logical, uint64_t generation, uint32_t *physical) {
    if (ordinal >= state.max_pages_per_slot || ordinal > slot.page_count || generation != slot.generation) {
        return FLASH422B_ERR_INVALID;
    }
    PageRef &ref = slot.pages[ordinal];
    if (ordinal < slot.page_count) {
        if (ref.logical != logical || ref.generation != generation || ref.physical == kInvalidIndex) {
            return FLASH422B_ERR_INVALID;
        }
        *physical = ref.physical;
        return FLASH422B_OK;
    }
    if (ref.physical != kInvalidIndex && (ref.logical != logical || ref.generation != generation)) {
        FLASH422B_CHECK(release_physical(state, ref.physical));
        ref.physical = kInvalidIndex;
    }
    if (ref.physical == kInvalidIndex) {
        FLASH422B_CHECK(allocate_physical(state, &ref.physical));
    }
    ref.logical = logical;
    ref.generation = generation;
    ref.tokens = 0;
    ++slot.page_count;
    *physical = ref.physical;
    return cuda_status(cudaMemcpyAsync(static_cast<PageRef *>(hot.device_pages.ptr) + ordinal,
        &ref, sizeof(ref), cudaMemcpyHostToDevice, state.stream));
}

Flash422bStatus flash422b_gdp_forward_one(
        State &state, const uint16_t *q, const uint16_t *k, const uint16_t *v,
        const uint16_t *gate, const float *decay, const float *beta,
        const float *a_log, const float *dt_bias, const float *output_norm,
        const float *conv_weight, float *recurrent, uint16_t *conv_state,
        float *output, int tokens, bool prefill) {
    const uint32_t conv_len = 3u + state.config.mtp_depth;
    if (prefill || tokens > 1) {
        const H200GdpPrompt prompt{recurrent, conv_state, tokens};
        return from_h200(h200_gdp_prefill_prepared(q, k, v, gate, decay, beta,
            a_log, dt_bias, output_norm, conv_weight, &prompt, 1, output, tokens,
            kGdpHeads, kGdpKeyDim, kGdpValueDim, kGdpConvChannels, conv_len,
            state.workspace.ptr, state.workspace.bytes, state.stream));
    }
    return from_h200(h200_gdp_decode(q, k, v, gate, decay, beta,
        a_log, dt_bias, output_norm, conv_weight, recurrent, conv_state, output,
        kGdpHeads, kGdpKeyDim, kGdpValueDim, kGdpConvChannels, conv_len, state.stream));
}

Flash422bStatus gdp_project_inputs(State &state, uint32_t sublayer, const uint16_t *input, int rows,
                                  float *projected, uint16_t *query, uint16_t *key,
                                  uint16_t *value, uint16_t *gate) {
    if (!input || rows < 1 ||
        static_cast<size_t>(rows) * kHidden > scratch_capacity(state, input) / sizeof(uint16_t)) {
        return FLASH422B_ERR_INVALID;
    }
    constexpr const char *suffix[] = {"wq", "wk", "wv", "wo_gate"};
    constexpr uint32_t widths[] = {kGdpQueryWidth, kGdpKeyWidth, kGdpValueWidth, kGdpOutputWidth};
    uint16_t *outputs[] = {query, key, value, gate};
    const uint8_t *weights[4]{};
    const float *scales[4]{};
    char names[4][64];
    bool grouped = state.use_h200_fp8 && rows <= static_cast<int>(kPrefillRows) &&
        !(rows == state.packed_rows && state.packed_prompts);
    for (int i = 0; i < 4; ++i) {
        if (!outputs[i] ||
            static_cast<size_t>(rows) * widths[i] > scratch_capacity(state, outputs[i]) / sizeof(uint16_t)) {
            return FLASH422B_ERR_INVALID;
        }
        const int written = std::snprintf(names[i], sizeof(names[i]), "layers.%u.attention.%s.weight",
                                          sublayer, suffix[i]);
        if (written < 0 || static_cast<size_t>(written) >= sizeof(names[i])) return FLASH422B_ERR_INVALID;
        if (!grouped) continue;
        const auto *tensor = table_find(state.core, names[i]);
        if (!tensor) return FLASH422B_ERR_INCOMPLETE;
        if (tensor->shape_count != 2 || tensor->shape[0] != widths[i] || tensor->shape[1] != kHidden) {
            return FLASH422B_ERR_INVALID;
        }
        grouped = tensor->dtype == FLASH422B_FP8_E4M3 && tensor->scale_mode == FLASH422B_FP8_SCALE_BLK128X128;
        weights[i] = static_cast<const uint8_t *>(tensor->data);
        scales[i] = static_cast<const float *>(tensor->scales);
    }
    if (grouped) {
        const bool wide = rows > static_cast<int>(kBatchRows);
        const auto &dense = wide ? state.lt_fp8_input : state.fp8_split_partials;
        const size_t dense_bytes = wide ? dense.bytes : std::min(dense.bytes, kMainPartialsCap * sizeof(float));
        return from_h200(h200_fp8_gdp_project(weights, scales, input, outputs, rows, state.stream,
            dense.ptr, dense_bytes));
    }
    for (int i = 0; i < 4; ++i) {
        FLASH422B_CHECK(linear_impl(state, state.core, input, rows, projected, i != 0, names[i]));
        FLASH422B_CHECK(to_bf16(state, projected, outputs[i], static_cast<size_t>(rows) * widths[i]));
    }
    return FLASH422B_OK;
}

Flash422bStatus gdp_forward(State &state, HotSlot &hot, const uint16_t *input,
                            uint32_t sublayer, uint32_t layer, float *update, bool prefill) {
    state.fp8_cache_src = nullptr;
    float *projected = scratch<float>(state, ScratchProjFloat);
    uint16_t *query = scratch<uint16_t>(state, ScratchQBf16);
    uint16_t *key = scratch<uint16_t>(state, ScratchKBf16);
    uint16_t *value = scratch<uint16_t>(state, ScratchVBf16);
    uint16_t *gate = scratch<uint16_t>(state, ScratchGateBf16);
    FLASH422B_CHECK(gdp_project_inputs(state, sublayer, input, 1, projected, query, key, value, gate));
    float *decay = scratch<float>(state, ScratchDecayFloat);
    float *beta = scratch<float>(state, ScratchBetaFloat);
    FLASH422B_CHECK(linear_cached(state, state.core, input, 1, decay, "layers.%u.attention.w_decay.weight", sublayer));
    FLASH422B_CHECK(linear_cached(state, state.core, input, 1, beta, "layers.%u.attention.w_beta.weight", sublayer));
    const auto &[a_log, dt_bias, output_norm, conv] = gdp_weights(state, layer);
    float *recurrent = static_cast<float *>(hot.recurrent.ptr) +
        static_cast<size_t>(layer) * kGdpHeads * kGdpValueDim * kGdpKeyDim;
    const uint32_t conv_len = 3u + state.config.mtp_depth;
    uint16_t *conv_state = static_cast<uint16_t *>(hot.conv.ptr) +
        static_cast<size_t>(layer) * kGdpConvChannels * conv_len;
    float *output = scratch<float>(state, ScratchGdpOutFloat);
    FLASH422B_CHECK(flash422b_gdp_forward_one(state, query, key, value, gate, decay, beta,
        a_log, dt_bias, output_norm, conv, recurrent, conv_state, output, 1, prefill));
    uint16_t *projected_bf16 = scratch<uint16_t>(state, ScratchProjBf16);
    FLASH422B_CHECK(to_bf16(state, output, projected_bf16, kGdpOutputWidth));
    FLASH422B_CHECK(linear(state, state.core, projected_bf16, 1, projected,
        "layers.%u.attention.wo.weight", sublayer));
    return allreduce_float(state, projected, update, kHidden);
}

static_assert(kBatchRows == GdpUploads::capacity);

Flash422bStatus prepare_gdp_batch_device(State &state, BatchItem *items, int rows,
                                         bool prefill, const int32_t *step_snap_ids) {
    state.gdp_batch_ready = false;
    state.gdp_batch_num_seqs = 0u;
    state.gdp_batch_max_steps = 0u;
    if (prefill || !items || rows <= 0 || rows > GdpUploads::capacity) {
        return FLASH422B_OK;
    }
    if (!state.gdp_batch.ptr || !state.gdp_uploads.pinned || state.mtp_step_snap_cap > INT16_MAX) {
        return FLASH422B_ERR_INVALID;
    }
    H200GdpDecode *descriptors = nullptr;
    FLASH422B_CHECK(cuda_status(state.gdp_uploads.reserve(descriptors)));
    uint64_t occupied[64] = {};
    int num_seqs = 0;
    int max_steps = 0;
    for (int start = 0; start < rows;) {
        const BatchItem &item = items[start];
        int end = start + 1;
        while (end < rows && items[end].slot == item.slot && items[end].hot == item.hot &&
               items[end].row.position == items[end - 1].row.position + 1u) {
            ++end;
        }
        const int run_len = end - start;
        if (run_len > 5) return FLASH422B_OK;
        const uint32_t hot = item.slot->hot;
        if (hot >= state.config.hot_slots || hot >= 4096u || state.hot + hot != item.hot) {
            return FLASH422B_ERR_INVALID;
        }
        const uint64_t bit = uint64_t{1} << (hot & 63u);
        if (occupied[hot >> 6] & bit) return FLASH422B_OK;
        occupied[hot >> 6] |= bit;
        H200GdpDecode &desc = descriptors[num_seqs++];
        desc = {static_cast<float *>(item.hot->recurrent.ptr), static_cast<uint16_t *>(item.hot->conv.ptr),
            static_cast<uint16_t>(start), static_cast<uint16_t>(run_len), {-1, -1, -1, -1, -1}, 0u};
        if (step_snap_ids) {
            for (int i = 0; i < run_len; ++i) {
                const int32_t snap = step_snap_ids[start + i];
                if (snap >= 0 && static_cast<uint32_t>(snap) < state.mtp_step_snap_cap) {
                    desc.snaps[i] = static_cast<int16_t>(snap);
                }
            }
        }
        max_steps = std::max(max_steps, run_len);
        start = end;
    }
    FLASH422B_CHECK(cuda_status(state.gdp_uploads.publish(state.gdp_batch.ptr, num_seqs, state.stream)));
    state.gdp_batch_ready = true;
    state.gdp_batch_num_seqs = static_cast<uint32_t>(num_seqs);
    state.gdp_batch_max_steps = static_cast<uint32_t>(max_steps);
    return FLASH422B_OK;
}

Flash422bStatus gdp_forward_rows(State &state, BatchItem *items, int rows,
                                 uint32_t sublayer, uint32_t layer, float *update,
                                 bool prefill, const int32_t *step_snap_ids = nullptr) {
    state.fp8_cache_src = nullptr;
    const uint16_t *input = batch<uint16_t>(state, BatchHidden);
    float *projected = batch<float>(state, BatchProjFloat);
    uint16_t *query = batch<uint16_t>(state, BatchGdpQuery);
    uint16_t *key = batch<uint16_t>(state, BatchGdpKey);
    uint16_t *value = batch<uint16_t>(state, BatchGdpValue);
    uint16_t *gate = batch<uint16_t>(state, BatchGdpGate);
    FLASH422B_CHECK(gdp_project_inputs(state, sublayer, input, rows, projected, query, key, value, gate));
    float *decay = batch<float>(state, BatchGdpDecay);
    float *beta = batch<float>(state, BatchGdpBeta);
    FLASH422B_CHECK(linear_cached(state, state.core, input, rows, decay,
        "layers.%u.attention.w_decay.weight", sublayer));
    FLASH422B_CHECK(linear_cached(state, state.core, input, rows, beta,
        "layers.%u.attention.w_beta.weight", sublayer));
    const auto &[a_log, dt_bias, output_norm, conv] = gdp_weights(state, layer);
    float *output = batch<float>(state, BatchGdpOutput);
    const uint32_t conv_len = 3u + state.config.mtp_depth;
    const size_t layer_rec_elems = static_cast<size_t>(kGdpHeads) * kGdpValueDim * kGdpKeyDim;
    const size_t layer_rec_bytes = layer_rec_elems * sizeof(float);
    const size_t layer_conv_elems = static_cast<size_t>(kGdpConvChannels) * conv_len;
    const size_t layer_conv_bytes = layer_conv_elems * sizeof(uint16_t);
    for (int row = 1; row < rows; ++row) {
        if (items[row].row.sequence == items[row - 1].row.sequence &&
            (items[row].slot != items[row - 1].slot || items[row].hot != items[row - 1].hot ||
                items[row].row.time != items[row - 1].row.time + 1u ||
                items[row].row.position != items[row - 1].row.position + 1u)) {
            return FLASH422B_ERR_INVALID;
        }
    }
    if (prefill && !step_snap_ids && items[0].hot != items[rows - 1].hot) {
        H200GdpPrompt prompts[H200_GDP_MAX_PROMPTS];
        int sequences = 0;
        int first = 0;
        while (first < rows) {
            if (sequences == H200_GDP_MAX_PROMPTS) {
                return FLASH422B_ERR_INVALID;
            }
            HotSlot &hot = *items[first].hot;
            int end = first + 1;
            while (end < rows && items[end].hot == &hot &&
                   items[end].row.sequence == items[first].row.sequence) {
                ++end;
            }
            prompts[sequences++] = {
                static_cast<float *>(hot.recurrent.ptr) + static_cast<size_t>(layer) * layer_rec_elems,
                static_cast<uint16_t *>(hot.conv.ptr) + static_cast<size_t>(layer) * layer_conv_elems,
                end - first
            };
            first = end;
        }
        FLASH422B_CHECK(from_h200(h200_gdp_prefill_prepared(query, key, value, gate, decay, beta,
            a_log, dt_bias, output_norm, conv, prompts, sequences, output, rows,
            kGdpHeads, kGdpKeyDim, kGdpValueDim, kGdpConvChannels, conv_len,
            state.workspace.ptr, state.workspace.bytes, state.stream)));
    } else if (state.gdp_batch_ready && !prefill && state.gdp_batch_num_seqs > 0u &&
        state.gdp_batch_max_steps >= 1u && state.gdp_batch_max_steps <= 5u) {
        const bool with_snaps = step_snap_ids != nullptr && state.mtp_step_snap_cap > 0u &&
            state.mtp_step_recurrent.ptr && state.mtp_step_conv.ptr;
        float *rec_snaps = with_snaps
            ? static_cast<float *>(state.mtp_step_recurrent.ptr) +
                static_cast<size_t>(layer) * layer_rec_elems
            : nullptr;
        uint16_t *conv_snaps = with_snaps
            ? static_cast<uint16_t *>(state.mtp_step_conv.ptr) +
                static_cast<size_t>(layer) * layer_conv_elems
            : nullptr;
        const H200GdpLayer desc{static_cast<const H200GdpDecode *>(state.gdp_batch.ptr),
            static_cast<size_t>(layer) * layer_rec_elems, static_cast<size_t>(layer) * layer_conv_elems};
        FLASH422B_CHECK(from_h200(h200_gdp_decode_batch_snap(
            query, key, value, gate, decay, beta, a_log, dt_bias, output_norm, conv,
            desc, output, rec_snaps, conv_snaps,
            state.recurrent_bytes / sizeof(float), state.conv_bytes / sizeof(uint16_t),
            with_snaps ? static_cast<int>(state.mtp_step_snap_cap) : 0,
            static_cast<int>(state.gdp_batch_num_seqs), static_cast<int>(state.gdp_batch_max_steps),
            static_cast<int>(kGdpHeads), static_cast<int>(kGdpKeyDim),
            static_cast<int>(kGdpValueDim), static_cast<int>(kGdpConvChannels),
            static_cast<int>(conv_len), state.stream)));
    } else {
        int start = 0;
        while (start < rows) {
            int end = start + 1;
            while (end < rows && items[end].slot == items[start].slot &&
                   items[end].hot == items[start].hot &&
                   items[end].row.position == items[end - 1].row.position + 1u) {
                ++end;
            }
            const int run_len = end - start;
            BatchItem &item = items[start];
            float *recurrent = static_cast<float *>(item.hot->recurrent.ptr) +
                static_cast<size_t>(layer) * layer_rec_elems;
            uint16_t *conv_state = static_cast<uint16_t *>(item.hot->conv.ptr) +
                static_cast<size_t>(layer) * layer_conv_elems;
            bool need_step_snaps = false;
            if (step_snap_ids) {
                for (int r = start; r < end; ++r) {
                    if (step_snap_ids[r] >= 0) {
                        need_step_snaps = true;
                        break;
                    }
                }
            }
            if (need_step_snaps && run_len > 1 && run_len <= 5) {
                int32_t local_snaps[5] = {-1, -1, -1, -1, -1};
                for (int i = 0; i < run_len; ++i) {
                    const int32_t snap = step_snap_ids[start + i];
                    if (snap >= 0 && static_cast<uint32_t>(snap) < state.mtp_step_snap_cap) {
                        local_snaps[i] = snap;
                    }
                }
                const size_t offset = static_cast<size_t>(start);
                float *rec_snaps = static_cast<float *>(state.mtp_step_recurrent.ptr) +
                    static_cast<size_t>(layer) * layer_rec_elems;
                uint16_t *conv_snaps = static_cast<uint16_t *>(state.mtp_step_conv.ptr) +
                    static_cast<size_t>(layer) * layer_conv_elems;
                FLASH422B_CHECK(from_h200(h200_gdp_decode_steps_snap(
                    query + offset * kGdpQueryWidth, key + offset * kGdpKeyWidth,
                    value + offset * kGdpValueWidth, gate + offset * kGdpOutputWidth,
                    decay + offset * kGdpHeads, beta + offset * kGdpHeads * 3u,
                    a_log, dt_bias, output_norm, conv, recurrent, conv_state,
                    output + offset * kGdpOutputWidth, local_snaps,
                    rec_snaps, conv_snaps,
                    state.recurrent_bytes / sizeof(float),
                    state.conv_bytes / sizeof(uint16_t),
                    static_cast<int>(state.mtp_step_snap_cap), run_len,
                    static_cast<int>(kGdpHeads), static_cast<int>(kGdpKeyDim),
                    static_cast<int>(kGdpValueDim), static_cast<int>(kGdpConvChannels),
                    static_cast<int>(conv_len), state.stream)));
            } else {
                const int group = need_step_snaps ? 1 : run_len;
                for (int r = start; r < end; r += group) {
                    const size_t offset = static_cast<size_t>(r);
                    FLASH422B_CHECK(flash422b_gdp_forward_one(state,
                        query + offset * kGdpQueryWidth, key + offset * kGdpKeyWidth,
                        value + offset * kGdpValueWidth, gate + offset * kGdpOutputWidth,
                        decay + offset * kGdpHeads, beta + offset * kGdpHeads * 3u,
                        a_log, dt_bias, output_norm, conv, recurrent, conv_state,
                        output + offset * kGdpOutputWidth, group, group > 1 || (prefill && run_len == 1)));
                    const int32_t snap = step_snap_ids && group == 1 ? step_snap_ids[r] : -1;
                    if (snap >= 0 && static_cast<uint32_t>(snap) < state.mtp_step_snap_cap) {
                        uint8_t *rec_dst = static_cast<uint8_t *>(state.mtp_step_recurrent.ptr) +
                            static_cast<size_t>(snap) * state.recurrent_bytes +
                            static_cast<size_t>(layer) * layer_rec_bytes;
                        uint8_t *conv_dst = static_cast<uint8_t *>(state.mtp_step_conv.ptr) +
                            static_cast<size_t>(snap) * state.conv_bytes +
                            static_cast<size_t>(layer) * layer_conv_bytes;
                        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(rec_dst, recurrent,
                            layer_rec_bytes, cudaMemcpyDeviceToDevice, state.stream)));
                        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(conv_dst, conv_state,
                            layer_conv_bytes, cudaMemcpyDeviceToDevice, state.stream)));
                    }
                }
            }
            start = end;
        }
    }
    uint16_t *projected_bf16 = batch<uint16_t>(state, BatchProjBf16);
    FLASH422B_CHECK(to_bf16(state, output, projected_bf16,
        static_cast<size_t>(rows) * kGdpOutputWidth));
    FLASH422B_CHECK(linear(state, state.core, projected_bf16, rows, projected,
        "layers.%u.attention.wo.weight", sublayer));
    return allreduce_float(state, projected, update, static_cast<size_t>(rows) * kHidden);
}

Flash422bStatus dense_forward(State &state, const uint16_t *input, uint32_t sublayer,
                              float *update) {
    float *projected = scratch<float>(state, ScratchProjFloat);
    float *activated = scratch<float>(state, ScratchProj2Float);
    uint16_t *activated_bf16 = scratch<uint16_t>(state, ScratchProjBf16);
    FLASH422B_CHECK(linear(state, state.core, input, 1, projected, "layers.%u.ffn.ffn.w1.weight", sublayer));
    FLASH422B_CHECK(from_h200(h200_clamped_relu2(projected, activated, 11264u,
        kClampScale, state.stream)));
    if (state.profile_sparsity) {
        unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
        flash422b_sparsity_probe_f32_kernel<<<16, 256, 0, state.stream>>>(
            activated, 11264u, counters + 4, counters + 5);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(to_bf16(state, activated, activated_bf16, 11264u));
    FLASH422B_CHECK(linear(state, state.core, activated_bf16, 1, projected,
        "layers.%u.ffn.ffn.w2.weight", sublayer));
    return allreduce_float(state, projected, update, kHidden);
}

Flash422bStatus dense_forward_rows(State &state, int rows, uint32_t sublayer, float *update) {
    const uint16_t *input = batch<uint16_t>(state, BatchNormed);
    float *projected = batch<float>(state, BatchProjFloat);
    float *activated = batch<float>(state, BatchProj2Float);
    uint16_t *activated_bf16 = batch<uint16_t>(state, BatchProjBf16);
    FLASH422B_CHECK(linear(state, state.core, input, rows, projected,
        "layers.%u.ffn.ffn.w1.weight", sublayer));
    FLASH422B_CHECK(from_h200(h200_clamped_relu2(projected, activated,
        static_cast<size_t>(rows) * 11264u, kClampScale, state.stream)));
    if (state.profile_sparsity) {
        unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
        flash422b_sparsity_probe_f32_kernel<<<32, 256, 0, state.stream>>>(
            activated, static_cast<size_t>(rows) * 11264u, counters + 4, counters + 5);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(to_bf16(state, activated, activated_bf16,
        static_cast<size_t>(rows) * 11264u));
    FLASH422B_CHECK(linear(state, state.core, activated_bf16, rows, projected,
        "layers.%u.ffn.ffn.w2.weight", sublayer));
    return allreduce_float(state, projected, update, static_cast<size_t>(rows) * kHidden);
}

Flash422bStatus shortcut_prepare_overlap(State &state, const ExpertDevicePtrs *expert_table,
                                         const char *prefix, const uint16_t *shortcut,
                                         bool &started_out) {
    started_out = false;
    if (!state.shortcut_overlap_enabled || state.green_ctx_active ||
        !state.shortcut_stream || !state.shortcut_start_event || !state.shortcut_done_event ||
        !state.shortcut_proj.ptr || !state.shortcut_fp8_input.ptr ||
        !state.shortcut_fp8_scales.ptr || !expert_table) {
        return FLASH422B_OK;
    }
    char gate_name[256];
    char bias_name[256];
    char down_name[256];
    std::snprintf(gate_name, sizeof(gate_name), "%s.gate.weight", prefix);
    std::snprintf(bias_name, sizeof(bias_name), "%s.router_biases", prefix);
    std::snprintf(down_name, sizeof(down_name), "%s.routed_expert_down_proj.weight", prefix);
    Flash422bTensorDesc *gate = table_find(state.core, gate_name);
    Flash422bTensorDesc *bias = table_find(state.core, bias_name);
    Flash422bTensorDesc *down = table_find(state.core, down_name);
    if (!gate || !bias || !down ||
        gate->shape_count != 2 || gate->shape[0] != kExperts || gate->shape[1] != kHidden ||
        down->shape_count != 2 || down->shape[0] != 1536u || down->shape[1] != kHidden ||
        bias->dtype != FLASH422B_F32 || !has_tensor_elements(bias, kExperts) ||
        (gate->dtype != FLASH422B_FP8_E4M3 && gate->dtype != FLASH422B_BF16) ||
        (down->dtype != FLASH422B_FP8_E4M3 && down->dtype != FLASH422B_BF16)) {
        return FLASH422B_OK;
    }
    FLASH422B_CHECK(cuda_status(cudaEventRecord(state.shortcut_start_event, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamWaitEvent(state.shortcut_stream,
        state.shortcut_start_event, 0)));
    started_out = true;
    cudaStream_t aux = state.shortcut_stream;
    uint8_t *fp8_in = static_cast<uint8_t *>(state.shortcut_fp8_input.ptr);
    float *fp8_scales = static_cast<float *>(state.shortcut_fp8_scales.ptr);
    float *router_logits = scratch<float>(state, ScratchRouterLogits);
    bool quantized = false;
    if (gate->dtype == FLASH422B_FP8_E4M3) {
        FLASH422B_CHECK(fp8_gemv_on_stream(state, aux, fp8_in, fp8_scales, gate->data,
            static_cast<const float *>(gate->scales), gate->scale_mode,
            shortcut, router_logits, 1, static_cast<int>(kExperts),
            static_cast<int>(kHidden), static_cast<int>(kHidden), 0, true));
        quantized = true;
    } else {
        flash422b_dense_gemv_kernel<<<dim3(kExperts, 1), 128, 0, aux>>>(
            static_cast<const uint16_t *>(gate->data), shortcut, router_logits, 1, static_cast<int>(kExperts),
            static_cast<int>(kHidden), static_cast<int>(kHidden), 0);
        FLASH422B_CHECK(launch_status());
    }
    uint32_t *device_ids = scratch<uint32_t>(state, ScratchRouterIds);
    float *device_weights = scratch<float>(state, ScratchRouterWeights);
    FLASH422B_CHECK(from_h200(h200_shortcut_router(router_logits,
        static_cast<const float *>(bias->data),
        device_ids, device_weights, 1, kExperts, kTopk, kRoutedScale, aux)));
    float *down_out = static_cast<float *>(state.shortcut_proj.ptr);
    if (down->dtype == FLASH422B_FP8_E4M3) {
        FLASH422B_CHECK(fp8_gemv_on_stream(state, aux, fp8_in, fp8_scales, down->data,
            static_cast<const float *>(down->scales), down->scale_mode,
            shortcut, down_out, 1, 1536, static_cast<int>(kHidden),
            static_cast<int>(kHidden), 0, !quantized));
    } else {
        flash422b_dense_gemv_kernel<<<dim3(1536, 1), 128, 0, aux>>>(
            static_cast<const uint16_t *>(down->data), shortcut, down_out, 1, 1536, static_cast<int>(kHidden),
            static_cast<int>(kHidden), 0);
        FLASH422B_CHECK(launch_status());
    }
    uint16_t *latent = scratch<uint16_t>(state, ScratchLatentBf16);
    convert_bf16_kernel<<<(1536u + 255u) / 256u, 256, 0, aux>>>(down_out, latent, 1536u);
    FLASH422B_CHECK(launch_status());
    if (state.prefetch_bytes_per_expert > 0u) {
        constexpr uint32_t kW1Bytes = 3584u * 1536u / 2u;
        constexpr uint32_t kW2Bytes = 1536u * 3584u / 2u;
        flash422b_prefetch_experts_l2_kernel<<<kTopk, 1, 0, aux>>>(
            expert_table, device_ids, static_cast<int>(kTopk),
            kW1Bytes, kW2Bytes, state.prefetch_bytes_per_expert, state.prefetch_w2);
        FLASH422B_CHECK(launch_status());
    }
    return cuda_status(cudaEventRecord(state.shortcut_done_event, aux));
}

Flash422bStatus moe_forward(State &state, Table &table, const ExpertDevicePtrs *expert_table,
                            const char *prefix, const uint16_t *input, const uint16_t *shortcut,
                            float *routed_update, const float **shared_update_out,
                            bool shortcut_precomputed = false) {
    if (!expert_table || !shared_update_out) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    state.fp8_cache_src = nullptr;
    float *projected = scratch<float>(state, ScratchProjFloat);
    float *projected2 = scratch<float>(state, ScratchProj2Float);
    uint32_t *device_ids = scratch<uint32_t>(state, ScratchRouterIds);
    float *device_weights = scratch<float>(state, ScratchRouterWeights);
    uint16_t *latent = scratch<uint16_t>(state, ScratchLatentBf16);
    if (shortcut_precomputed) {
        FLASH422B_CHECK(cuda_status(cudaStreamWaitEvent(state.stream, state.shortcut_done_event, 0)));
    } else {
        float *router_logits = scratch<float>(state, ScratchRouterLogits);
        FLASH422B_CHECK(linear(state, table, shortcut, 1, router_logits, "%s.gate.weight", prefix));
        char bias_name[256];
        std::snprintf(bias_name, sizeof(bias_name), "%s.router_biases", prefix);
        Flash422bTensorDesc *bias = table_find(table, bias_name);
        if (!bias) {
            return FLASH422B_ERR_INCOMPLETE;
        }
        if (bias->dtype != FLASH422B_F32 || !has_tensor_elements(bias, kExperts)) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(from_h200(h200_shortcut_router(router_logits,
            static_cast<const float *>(bias->data), device_ids, device_weights, 1, kExperts,
            kTopk, kRoutedScale, state.stream)));
        FLASH422B_CHECK(linear_cached(state, table, shortcut, 1, projected,
            "%s.routed_expert_down_proj.weight", prefix));
        FLASH422B_CHECK(to_bf16(state, projected, latent, 1536u));
    }
    uint16_t *expert_bf16 = batch<uint16_t>(state, BatchExpertBf16);
    float *route_output = batch<float>(state, BatchRouteOutput);
    const bool fused_w1_ok = state.fused_w1 &&
        ((reinterpret_cast<uintptr_t>(latent) |
          reinterpret_cast<uintptr_t>(expert_bf16)) & 15u) == 0u;
    const bool row_w2_ok = state.fused_row_w2 && fused_w1_ok &&
        ((reinterpret_cast<uintptr_t>(projected) & 15u) == 0u);
    h200_gemm::ScopedMoeWorkspace expert_workspace(state.workspace.ptr, state.workspace.bytes, state.stream);
    if (fused_w1_ok) {
        FLASH422B_CHECK(from_h200(h200_mxfp4_w1_act_fused(
            expert_table, device_ids, latent, expert_bf16, kClampScale, state.stream)));
    } else {
        FLASH422B_CHECK(launch_pdl(state.stream, dim3((3584 + 15) / 16, kTopk), dim3(128),
            state.pdl_enabled, flash422b_moe_w1_act_device_kernel,
            expert_table, device_ids, latent, expert_bf16, static_cast<int>(kTopk),
            3584, 1536, kClampScale, state.pdl_enabled ? 1 : 0));
    }
    if (state.profile_sparsity) {
        unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
        flash422b_sparsity_probe_bf16_kernel<<<32, 256, 0, state.stream>>>(
            expert_bf16, static_cast<size_t>(kTopk) * 3584u, counters + 0, counters + 1);
        FLASH422B_CHECK(launch_status());
    }
    if (row_w2_ok) {
        FLASH422B_CHECK(from_h200(h200_mxfp4_w2_row_fused(
            expert_table, device_ids, device_weights, expert_bf16, projected, state.stream)));
    } else {
        flash422b_moe_w2_device_kernel<<<dim3((1536 + 15) / 16, kTopk), 128, 0, state.stream>>>(
            expert_table, device_ids, expert_bf16, route_output, static_cast<int>(kTopk),
            1536, 3584);
        FLASH422B_CHECK(launch_status());
        flash422b_reduce_routes_kernel<<<(1536 + 255) / 256, 256, 0, state.stream>>>(
            route_output, device_weights, projected, 1, 1536);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(linear(state, table, input, 1, projected2, "%s.shared_experts.w1.weight", prefix));
    FLASH422B_CHECK(from_h200(h200_clamped_relu2(projected2, projected2, 3584u,
        kClampScale, state.stream)));
    if (state.profile_sparsity) {
        unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
        flash422b_sparsity_probe_f32_kernel<<<16, 256, 0, state.stream>>>(
            projected2, 3584u, counters + 2, counters + 3);
        FLASH422B_CHECK(launch_status());
    }
    uint16_t *shared_bf16 = scratch<uint16_t>(state, ScratchExpertBf16);
    FLASH422B_CHECK(to_bf16(state, projected2, shared_bf16, 3584u));
    FLASH422B_CHECK(linear(state, table, shared_bf16, 1, projected + 1536u,
        "%s.shared_experts.w2.weight", prefix));
    FLASH422B_CHECK(allreduce_float(state, projected, projected2, 1536u + kHidden));
    FLASH422B_CHECK(rms_float(state, table, projected2, latent, 1, 1536, kNormEps,
        "%s.routed_expert_norm.weight", prefix));
    FLASH422B_CHECK(linear(state, table, latent, 1, routed_update,
        "%s.routed_expert_up_proj.weight", prefix));
    *shared_update_out = projected2 + 1536u;
    return FLASH422B_OK;
}

Flash422bStatus grouped_input_projection(State &state, Table &table, const char *prefix, int rows,
        const uint16_t *input, const uint16_t *other, float *first, float *second, float *third, bool &grouped) {
    grouped = false;
    if (!state.use_h200_fp8 || &table != &state.core || rows < 9 || rows > static_cast<int>(kPrefillRows)) {
        return FLASH422B_OK;
    }
    const bool pair = third == nullptr;
    if (!prefix || !input || !first || !second || (other != nullptr) != pair ||
        static_cast<size_t>(rows) * kHidden > scratch_capacity(state, input) / sizeof(uint16_t) ||
        (other && static_cast<size_t>(rows) * kHidden > scratch_capacity(state, other) / sizeof(uint16_t))) {
        return FLASH422B_ERR_INVALID;
    }
    if ((reinterpret_cast<uintptr_t>(input) | reinterpret_cast<uintptr_t>(other)) & 15u) return FLASH422B_OK;
    const int count = pair ? 2 : 3;
    const char *suffix[] = {pair ? "routed_expert_down_proj" : "wq", pair ? "shared_experts.w1" : "wk", "wv"};
    const uint32_t widths[] = {pair ? 1536u : 4096u, pair ? 3584u : 256u, 256u};
    float *outputs[] = {first, second, third};
    const uint8_t *weights[3]{};
    const float *scales[3]{};
    for (int i = 0; i < count; ++i) {
        if (static_cast<size_t>(rows) * widths[i] > scratch_capacity(state, outputs[i]) / sizeof(float)) {
            return FLASH422B_ERR_INVALID;
        }
        char name[256];
        const int n = std::snprintf(name, sizeof(name), "%s.%s.weight", prefix, suffix[i]);
        if (n < 0 || static_cast<size_t>(n) >= sizeof(name)) return FLASH422B_ERR_INVALID;
        const auto *tensor = table_find(table, name);
        if (!tensor) return FLASH422B_ERR_INCOMPLETE;
        if (tensor->shape_count != 2 || tensor->shape[0] != widths[i] || tensor->shape[1] != kHidden) {
            return FLASH422B_ERR_INVALID;
        }
        if (tensor->dtype != FLASH422B_FP8_E4M3 || tensor->scale_mode != FLASH422B_FP8_SCALE_BLK128X128 ||
            (reinterpret_cast<uintptr_t>(tensor->data) & 15u) ||
            (state.packed_prompts && rows == state.packed_rows && !packed_block_projection(rows,
                state.packed_prompts, state.packed_count, tensor->dtype, tensor->scale_mode, kHidden, widths[i]))) {
            return FLASH422B_OK;
        }
        weights[i] = static_cast<const uint8_t *>(tensor->data);
        scales[i] = static_cast<const float *>(tensor->scales);
    }
    const bool wide = rows > static_cast<int>(kBatchRows);
    const auto &dense = wide ? state.lt_fp8_input : state.fp8_split_partials;
    const size_t bytes = wide ? dense.bytes : std::min(dense.bytes, kMainPartialsCap * sizeof(float));
    grouped = true;
    state.fp8_cache_src = nullptr;
    return from_h200(h200_fp8_grouped_inputs(weights, scales, input, other, outputs, count, rows,
        state.stream, dense.ptr, bytes));
}

Flash422bStatus moe_forward_rows(State &state, Table &table, const ExpertDevicePtrs *expert_table,
                                 const char *prefix, const uint16_t *input, const uint16_t *shortcut,
                                 int rows, float *routed_update, const float **shared_update_out) {
    if (rows <= 0 || rows > static_cast<int>(kPrefillRows) || !expert_table || !shared_update_out) {
        return FLASH422B_ERR_INVALID;
    }
    state.fp8_cache_src = nullptr;
    float *projected = batch<float>(state, BatchProjFloat);
    float *projected2 = batch<float>(state, BatchProj2Float);
    float *router_logits = batch<float>(state, BatchRouterLogits);
    FLASH422B_CHECK(linear(state, table, shortcut, rows, router_logits, "%s.gate.weight", prefix));
    char bias_name[256];
    std::snprintf(bias_name, sizeof(bias_name), "%s.router_biases", prefix);
    Flash422bTensorDesc *bias = table_find(table, bias_name);
    if (!bias) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (bias->dtype != FLASH422B_F32 || !has_tensor_elements(bias, kExperts)) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t *device_ids = batch<uint32_t>(state, BatchRouterIds);
    float *device_weights = batch<float>(state, BatchRouterWeights);
    FLASH422B_CHECK(from_h200(h200_shortcut_router(router_logits,
        static_cast<const float *>(bias->data), device_ids, device_weights, rows, kExperts,
        kTopk, kRoutedScale, state.stream)));
    bool grouped = false;
    FLASH422B_CHECK(grouped_input_projection(state, table, prefix, rows, shortcut, input,
        projected, projected2, nullptr, grouped));
    if (!grouped) {
        FLASH422B_CHECK(linear_cached(state, table, shortcut, rows, projected,
            "%s.routed_expert_down_proj.weight", prefix));
    }
    uint16_t *latent = batch<uint16_t>(state, BatchLatent);
    FLASH422B_CHECK(to_bf16(state, projected, latent, static_cast<size_t>(rows) * 1536u));
    const int total_routes = rows * static_cast<int>(kTopk);
    uint16_t *expert_bf16 = batch<uint16_t>(state, BatchExpertBf16);
    float *route_output = batch<float>(state, BatchRouteOutput);
    const bool fused_w1_ok = state.fused_w1 &&
        ((reinterpret_cast<uintptr_t>(latent) |
          reinterpret_cast<uintptr_t>(expert_bf16)) & 15u) == 0u;
    const bool row_w2_ok = state.fused_row_w2 && fused_w1_ok &&
        ((reinterpret_cast<uintptr_t>(projected) & 15u) == 0u);
    const bool wgmma_ok = state.moe_wgmma_enabled && rows >= state.moe_wgmma_min_rows &&
        fused_w1_ok && ((reinterpret_cast<uintptr_t>(projected) & 15u) == 0u);
    const uint32_t max_active = flash422b_route_groups(total_routes, wgmma_ok, h200_expert_tile_rows(total_routes));
    static_assert(kPrefillRows <= h200_gemm::kMoeMaxRows && kTopk == 10u);
    static_assert(kWorkspaceBytes >= h200_gemm::kMoeMaxRoutes *
        (3584u * sizeof(uint16_t) + (3584u / 128u) * sizeof(float)));
    h200_gemm::ScopedMoeWorkspace expert_workspace(state.workspace.ptr, state.workspace.bytes, state.stream);
    if (!wgmma_ok && state.packed_prompts && rows == state.packed_rows && &table == &state.core) {
        if (state.packed_count > h200_gemm::MoeRouteBoundaries::capacity) return FLASH422B_ERR_INVALID;
        size_t processed = 0;
        for (size_t i = 0; i < state.packed_count; ++i) {
            const size_t length = state.packed_prompts[i].token_count;
            if (!length || length > static_cast<size_t>(rows) - processed) return FLASH422B_ERR_INVALID;
            processed += length;
            expert_workspace.boundaries.ends[i] = static_cast<uint16_t>(processed * kTopk);
        }
        if (processed != static_cast<size_t>(rows)) return FLASH422B_ERR_INVALID;
    }
    if (rows > 1) {
        uint32_t *sorted_routes = batch<uint32_t>(state, BatchGroupIndices);
        uint32_t *expert_offsets = batch<uint32_t>(state, BatchExpertOffsets);
        uint32_t *active_experts = batch<uint32_t>(state, BatchActiveExperts);
        uint32_t *active_count = batch<uint32_t>(state, BatchActiveExpertCount);
        uint32_t *group_offsets = batch<uint32_t>(state, BatchGroupOffsets);
        uint32_t *group_counts = batch<uint32_t>(state, BatchGroupCounts);
        flash422b_group_routes(device_ids, total_routes, max_active, wgmma_ok, sorted_routes, expert_offsets,
            active_experts, active_count, group_offsets, group_counts, state.stream);
        FLASH422B_CHECK(launch_status());
        if (wgmma_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w1_act_grouped_wgmma(
                expert_table, active_experts, group_offsets, group_counts,
                sorted_routes, latent, expert_bf16,
                static_cast<int>(max_active), total_routes, static_cast<int>(kTopk),
                3584, 1536, kClampScale, state.stream)));
        } else if (fused_w1_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w1_act_grouped_fused(
                expert_table, active_experts, group_offsets, group_counts,
                sorted_routes, latent, expert_bf16, static_cast<int>(max_active),
                total_routes, kClampScale, state.stream)));
        } else {
            flash422b_moe_w1_act_grouped_kernel<<<dim3((3584 + 3) / 4, max_active), 128, 0, state.stream>>>(
                expert_table, sorted_routes, expert_offsets, active_experts, active_count,
                latent, expert_bf16, 3584, 1536, kClampScale);
            FLASH422B_CHECK(launch_status());
        }
        if (state.profile_sparsity) {
            unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
            flash422b_sparsity_probe_bf16_kernel<<<32, 256, 0, state.stream>>>(
                expert_bf16, static_cast<size_t>(total_routes) * 3584u, counters + 0, counters + 1);
            FLASH422B_CHECK(launch_status());
        }
        if (wgmma_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w2_routes_wgmma(
                expert_table, active_experts, group_offsets, group_counts,
                sorted_routes, expert_bf16, route_output, static_cast<int>(max_active),
                total_routes, 1536, 3584, state.stream)));
        } else if (row_w2_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w2_row_grouped_fused(
                expert_table, active_experts, group_offsets, group_counts,
                sorted_routes, expert_bf16, route_output, static_cast<int>(max_active),
                total_routes, state.stream)));
        } else {
            flash422b_moe_w2_grouped_kernel<<<dim3((1536 + 3) / 4, max_active), 128, 0, state.stream>>>(
                expert_table, sorted_routes, expert_offsets, active_experts, active_count,
                expert_bf16, route_output, 1536, 3584);
            FLASH422B_CHECK(launch_status());
        }
        flash422b_reduce_routes_kernel<<<(rows * 1536 + 255) / 256, 256, 0, state.stream>>>(
            route_output, device_weights, projected, rows, 1536);
        FLASH422B_CHECK(launch_status());
    } else {
        if (fused_w1_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w1_act_fused(
                expert_table, device_ids, latent, expert_bf16, kClampScale, state.stream)));
        } else {
            flash422b_moe_w1_act_device_kernel<<<dim3((3584 + 15) / 16, total_routes), 128, 0, state.stream>>>(
                expert_table, device_ids, latent, expert_bf16, total_routes, 3584, 1536, kClampScale);
            FLASH422B_CHECK(launch_status());
        }
        if (state.profile_sparsity) {
            unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
            flash422b_sparsity_probe_bf16_kernel<<<32, 256, 0, state.stream>>>(
                expert_bf16, static_cast<size_t>(total_routes) * 3584u, counters + 0, counters + 1);
            FLASH422B_CHECK(launch_status());
        }
        if (row_w2_ok) {
            FLASH422B_CHECK(from_h200(h200_mxfp4_w2_row_fused(
                expert_table, device_ids, device_weights, expert_bf16, projected, state.stream)));
        } else {
            flash422b_moe_w2_device_kernel<<<dim3((1536 + 15) / 16, total_routes), 128, 0, state.stream>>>(
                expert_table, device_ids, expert_bf16, route_output, total_routes, 1536, 3584);
            FLASH422B_CHECK(launch_status());
            flash422b_reduce_routes_kernel<<<(rows * 1536 + 255) / 256, 256, 0, state.stream>>>(
                route_output, device_weights, projected, rows, 1536);
            FLASH422B_CHECK(launch_status());
        }
    }
    if (!grouped) {
        FLASH422B_CHECK(linear(state, table, input, rows, projected2, "%s.shared_experts.w1.weight", prefix));
    }
    FLASH422B_CHECK(from_h200(h200_clamped_relu2(projected2, projected2,
        static_cast<size_t>(rows) * 3584u, kClampScale, state.stream)));
    if (state.profile_sparsity) {
        unsigned long long *counters = scratch<unsigned long long>(state, ScratchSparsityCounters);
        flash422b_sparsity_probe_f32_kernel<<<32, 256, 0, state.stream>>>(
            projected2, static_cast<size_t>(rows) * 3584u, counters + 2, counters + 3);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(to_bf16(state, projected2, expert_bf16,
        static_cast<size_t>(rows) * 3584u));
    const size_t routed_elems = static_cast<size_t>(rows) * 1536u;
    const size_t packed_elems = static_cast<size_t>(rows) * (1536u + kHidden);
    FLASH422B_CHECK(linear(state, table, expert_bf16, rows, projected + routed_elems,
        "%s.shared_experts.w2.weight", prefix));
    FLASH422B_CHECK(allreduce_float(state, projected, projected2, packed_elems));
    FLASH422B_CHECK(rms_float(state, table, projected2, latent, rows, 1536, kNormEps,
        "%s.routed_expert_norm.weight", prefix));
    FLASH422B_CHECK(linear(state, table, latent, rows, routed_update,
        "%s.routed_expert_up_proj.weight", prefix));
    *shared_update_out = projected2 + routed_elems;
    return FLASH422B_OK;
}

uint32_t host_kv_offset(uint32_t layer, uint32_t dtype) {
    return layer * host_kv_row_bytes(dtype);
}

uint32_t host_indexer_offset(uint32_t layer, uint32_t dtype) {
    return 12u * host_kv_row_bytes(dtype) + layer * kIndexerRowBytes;
}

uint32_t host_draft_kv_offset(uint32_t dtype) {
    return 12u * host_kv_row_bytes(dtype) + 12u * kIndexerRowBytes;
}

uint32_t host_draft_indexer_offset(uint32_t dtype, uint32_t draft_dtype) {
    return host_draft_kv_offset(dtype) + host_kv_row_bytes(draft_dtype);
}

uint64_t flash422b_logical_ordinal(const State &state, uint64_t position) {
    return position / state.config.page_tokens;
}

uint64_t flash422b_local_ordinal(const State &state, uint64_t local) {
    return local / state.local_page_tokens;
}

Flash422bStatus page_at(State &state, Slot &slot, HotSlot &hot, uint64_t global,
                        uint64_t logical, uint32_t *physical, bool *owner, uint32_t *within,
                        uint32_t pending_in_page = 0) {
    const uint64_t local = state.config.mode == FLASH422B_DCP2 ? global / 2u : global;
    *owner = state.config.mode != FLASH422B_DCP2 || global % 2u == static_cast<uint64_t>(state.config.rank);
    *within = static_cast<uint32_t>(local % state.local_page_tokens);
    if (!*owner) {
        *physical = kInvalidIndex;
        return FLASH422B_OK;
    }
    const uint32_t ordinal = static_cast<uint32_t>(flash422b_logical_ordinal(state, global));
    FLASH422B_CHECK(ensure_page(state, slot, hot, ordinal, logical, slot.generation, physical));
    if (slot.pages[ordinal].tokens + pending_in_page < *within) {
        return FLASH422B_ERR_INVALID;
    }
    return FLASH422B_OK;
}

Flash422bStatus current_page(State &state, Slot &slot, HotSlot &hot, uint64_t logical,
                             uint32_t *physical, bool *owner, uint32_t *within) {
    return page_at(state, slot, hot, slot.position, logical, physical, owner, within);
}

Flash422bStatus complete_current(State &state, Slot &slot, HotSlot &hot, bool owner,
                                 uint32_t physical, uint32_t within) {
    if (owner) {
        const uint64_t ordinal = flash422b_logical_ordinal(state, slot.position);
        PageRef &ref = slot.pages[ordinal];
        if (ref.physical != physical) {
            return FLASH422B_ERR_CUDA;
        }
        ref.tokens = std::max(ref.tokens, within + 1u);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(static_cast<PageRef *>(hot.device_pages.ptr) + ordinal,
            &ref, sizeof(ref), cudaMemcpyHostToDevice, state.stream)));
    }
    ++slot.position;
    return FLASH422B_OK;
}

uint32_t local_context_at(const State &state, uint64_t global) {
    if (state.config.mode != FLASH422B_DCP2) {
        return static_cast<uint32_t>(global + 1u);
    }
    return static_cast<uint32_t>((global + 1u + (state.config.rank == 0 ? 1u : 0u)) / 2u);
}

Flash422bStatus compute_topk_step(State &state, HotSlot &hot, const StepState *step_state,
                                  uint32_t bucket_ceiling, const uint8_t *query,
                                  const float *query_scales, const float *head_weights,
                                  uint32_t layer, bool draft, const int **owned_count_out) {
    uint32_t *indices = scratch<uint32_t>(state, ScratchTopkIndicesA);
    float *scores = scratch<float>(state, ScratchTopkScoresA);
    int *count = scratch<int>(state, ScratchTopkCount);
    const uint32_t offset = draft
        ? host_draft_indexer_offset(state.config.kv_dtype, state.config.draft_kv_dtype)
        : host_indexer_offset(layer, state.config.kv_dtype);
    const uint32_t ceiling = std::max(1u, bucket_ceiling);
    FLASH422B_CHECK(from_h200(h200_indexer_topk_shared_paged(
        hot.device_pages.ptr, static_cast<const uint8_t *>(state.page_pool.ptr),
        &step_state->local_context, state.local_page_tokens, state.page_bytes,
        state.token_bytes, offset, query, query_scales, head_weights, ceiling, 1, true, 1,
        state.workspace.ptr, state.workspace.bytes, indices, scores, count, state.stream)));
    if (state.config.mode != FLASH422B_DCP2) {
        *owned_count_out = count;
        return FLASH422B_OK;
    }
    const uint32_t rank = state.config.rank;
    int *owned = scratch<int>(state, ScratchTopkOwnedCount);
    uint32_t *positions = scratch<uint32_t>(state, ScratchTopkPositions);
    const uint32_t *index0;
    const uint32_t *index1;
    const float *scores0;
    const float *scores1;
    if (state.config.collective) {
        uint32_t *gather_indices = scratch<uint32_t>(state, ScratchTopkGatherIndices);
        float *gather_scores = scratch<float>(state, ScratchTopkGatherScores);
        const auto collective = static_cast<ncclComm_t>(state.config.collective);
        FLASH422B_CHECK(nccl_status(ncclAllGather(indices, gather_indices, kAttentionTopk,
            ncclUint32, collective, state.stream)));
        FLASH422B_CHECK(nccl_status(ncclAllGather(scores, gather_scores, kAttentionTopk,
            ncclFloat, collective, state.stream)));
        index0 = gather_indices;
        index1 = gather_indices + kAttentionTopk;
        scores0 = gather_scores;
        scores1 = gather_scores + kAttentionTopk;
    } else {
        constexpr size_t bytes = kAttentionTopk * sizeof(uint32_t);
        auto *local = static_cast<uint8_t *>(state.config.peer_view.output);
        const auto *remote = static_cast<const uint8_t *>(state.config.peer_view.input);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(local, indices, bytes, cudaMemcpyDeviceToDevice, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(local + bytes, scores, bytes, cudaMemcpyDeviceToDevice, state.stream)));
        FLASH422B_CHECK(barrier(state));
        const auto *remote_indices = reinterpret_cast<const uint32_t *>(remote);
        const auto *remote_scores = reinterpret_cast<const float *>(remote + bytes);
        index0 = rank == 0u ? indices : remote_indices;
        index1 = rank == 0u ? remote_indices : indices;
        scores0 = rank == 0u ? scores : remote_scores;
        scores1 = rank == 0u ? remote_scores : scores;
    }
    FLASH422B_CHECK(from_h200(h200_dcp2_topk_merge_sorted(index0, scores0, index1, scores1,
        indices, scores, count, rank, positions, owned, state.stream)));
    if (!state.config.collective) FLASH422B_CHECK(barrier(state));
    *owned_count_out = owned;
    return FLASH422B_OK;
}

H200AttentionMode attention_mode(const State &state, uint32_t dtype) {
    if (dtype == FLASH422B_BF16) return H200AttentionMode::OrderedBf16;
    return state.use_sparse_mqa_paged ? H200AttentionMode::SplitFp8 : H200AttentionMode::OrderedFp8;
}

Flash422bStatus sparse_forward_rows(State &state, BatchItem *items, int rows, Table &table,
                                    const char *prefix, uint32_t layer, bool draft,
                                    const uint16_t *input, float *update,
                                    const StepState *step_states, uint32_t bucket_ceiling,
                                    float *residual_add = nullptr, uint32_t active_context = 0u) {
    if (rows <= 0 || rows > static_cast<int>(kPrefillRows) ||
        (rows > static_cast<int>(kBatchRows) && (draft || items[0].hot != items[rows - 1].hot))) {
        return FLASH422B_ERR_INVALID;
    }
    state.fp8_cache_src = nullptr;
    float *projected = batch<float>(state, BatchProjFloat);
    uint16_t *query = batch<uint16_t>(state, BatchSparseQuery);
    const uint32_t local_values = kSparseLocalHeads * kHeadDim;
    const uint32_t full_values = kSparseHeads * kHeadDim;
    float *key = batch<float>(state, BatchSparseKey);
    float *value = batch<float>(state, BatchSparseValue);
    bool grouped = false;
    FLASH422B_CHECK(grouped_input_projection(state, table, prefix, rows, input, nullptr,
        projected, key, value, grouped));
    if (!grouped) {
        FLASH422B_CHECK(linear(state, table, input, rows, projected, "%s.wq.weight", prefix));
        FLASH422B_CHECK(linear_cached(state, table, input, rows, key, "%s.wk.weight", prefix));
        FLASH422B_CHECK(linear_cached(state, table, input, rows, value, "%s.wv.weight", prefix));
    }
    FLASH422B_CHECK(to_bf16(state, projected, query, static_cast<size_t>(rows) * local_values));
    const bool dcp = state.config.mode == FLASH422B_DCP2;
    const uint32_t kv_dtype = draft ? state.config.draft_kv_dtype : state.config.kv_dtype;
    const uint32_t row_kv_off = draft ? host_draft_kv_offset(state.config.kv_dtype)
        : host_kv_offset(layer, state.config.kv_dtype);
    const uint32_t indexer_off = draft
        ? host_draft_indexer_offset(state.config.kv_dtype, state.config.draft_kv_dtype)
        : host_indexer_offset(layer, state.config.kv_dtype);
    const H200AttentionMode mode = attention_mode(state, kv_dtype);
    const bool ordered = mode != H200AttentionMode::SplitFp8;
    const bool identity_topk_ok = !dcp && bucket_ceiling <= kAttentionTopk;
    const uint32_t batch_max_tile = std::min(state.config.max_context, indexer_tile_capacity());
    char norm_name[256];
    char bias_name[256];
    Flash422bTensorDesc *norm = nullptr;
    Flash422bTensorDesc *bias = nullptr;
    float *indexer_query = batch<float>(state, BatchIndexerQuery);
    float *indexer_key = batch<float>(state, BatchIndexerKey);
    float *head_weights = batch<float>(state, BatchHeadWeights);
    if (!identity_topk_ok) {
        std::snprintf(norm_name, sizeof(norm_name), "%s.indexer.q_input_norm.weight", prefix);
        std::snprintf(bias_name, sizeof(bias_name), "%s.indexer.q_input_norm.bias", prefix);
        norm = table_find(table, norm_name);
        bias = table_find(table, bias_name);
        if (!norm || !bias) {
            return FLASH422B_ERR_INCOMPLETE;
        }
        if (norm->dtype != FLASH422B_BF16 || bias->dtype != FLASH422B_BF16 ||
            !has_tensor_elements(norm, kHidden) || !has_tensor_elements(bias, kHidden)) {
            return FLASH422B_ERR_INVALID;
        }
        uint16_t *normed = batch<uint16_t>(state, BatchProjBf16);
        layer_norm_bf16_kernel<<<rows, 256, 0, state.stream>>>(input, norm->data, bias->data,
            normed, rows, kHidden, kIndexerEps);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(linear(state, table, normed, rows, indexer_query, "%s.indexer.wq_b.weight", prefix));
        FLASH422B_CHECK(linear_cached(state, table, input, rows, head_weights, "%s.indexer.weights_proj.weight", prefix));
    }
    FLASH422B_CHECK(linear(state, table, input, rows, indexer_key, "%s.indexer.wk.weight", prefix));
    std::snprintf(norm_name, sizeof(norm_name), "%s.indexer.k_norm.weight", prefix);
    std::snprintf(bias_name, sizeof(bias_name), "%s.indexer.k_norm.bias", prefix);
    norm = table_find(table, norm_name);
    bias = table_find(table, bias_name);
    if (!norm || !bias) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (norm->dtype != FLASH422B_BF16 || bias->dtype != FLASH422B_BF16 ||
        !has_tensor_elements(norm, kIndexerDim) || !has_tensor_elements(bias, kIndexerDim)) {
        return FLASH422B_ERR_INVALID;
    }
    uint8_t *query_fp8 = batch<uint8_t>(state, BatchIndexerQueryFp8);
    float *query_scales = batch<float>(state, BatchIndexerScales);
    store_sparse_rows(batch<BatchRow>(state, BatchMetadata), nullptr,
        static_cast<uint8_t *>(state.page_pool.ptr), key, value, indexer_key, norm->data, bias->data,
        identity_topk_ok ? nullptr : indexer_query, query_fp8, query_scales, rows,
        state.page_bytes, state.token_bytes, state.config.kv_dtype, state.config.draft_kv_dtype,
        draft, layer, state.stream);
    FLASH422B_CHECK(launch_status());
    if (dcp) {
        const size_t count = static_cast<size_t>(rows) * local_values;
        convert_float_kernel<<<(count + 255u) / 256u, 256, 0, state.stream>>>(query,
            FLASH422B_BF16, nullptr, projected, count);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(allgather_float_rows(state, projected, local_values, rows,
            batch<float>(state, BatchFullQuery)));
        FLASH422B_CHECK(to_bf16(state, batch<float>(state, BatchFullQuery),
            batch<uint16_t>(state, BatchSparseFullQueryBf16),
            static_cast<size_t>(rows) * full_values));
    }
    const uint32_t heads = dcp ? kSparseHeads : kSparseLocalHeads;
    constexpr int max_paged_rows = static_cast<int>(std::min(kBatchRows, 256u));
    const auto slice_ceiling = [&](int row) {
        if (rows <= max_paged_rows) {
            return bucket_ceiling;
        }
        const int end = std::min(rows, (row / max_paged_rows + 1) * max_paged_rows);
        return bucket_for_context(local_context_at(state, items[end - 1].row.position),
            state.config.max_context);
    };
    if (!dcp) {
        if (!state.workspace.ptr || !state.topk_batch_counts.ptr ||
            (!identity_topk_ok && (!state.topk_batch_indices.ptr || !state.topk_batch_scores.ptr ||
                                  !state.topk_batch_contexts.ptr))) {
            return FLASH422B_ERR_INCOMPLETE;
        }
        const int max_cnt = static_cast<int>(std::min(bucket_ceiling, kAttentionTopk));
        uint32_t *next_indices = nullptr;
        float *batch_sc = static_cast<float *>(state.topk_batch_scores.ptr);
        int *batch_cnt = static_cast<int *>(state.topk_batch_counts.ptr);
        uint32_t *contexts = static_cast<uint32_t *>(state.topk_batch_contexts.ptr);
        if (identity_topk_ok) {
            flash422b_fill_topk_counts_batch_kernel<<<1, 256, 0, state.stream>>>(
                step_states, batch_cnt, rows, static_cast<uint32_t>(max_cnt));
        } else {
            flash422b_copy_topk_contexts_kernel<<<1, 256, 0, state.stream>>>(
                step_states, contexts, rows);
        }
        FLASH422B_CHECK(launch_status());
        int start = 0;
        while (start < rows) {
            auto pages = H200PageGroup::gather(std::min(max_paged_rows, rows - start),
                identity_topk_ok ? max_paged_rows : 4,
                [&](int i) { return items[start + i].hot->device_pages.ptr; });
            const int chunk_rows = pages.rows();
            const uint32_t tile_tokens = slice_ceiling(start);
            pages.identity = tile_tokens <= kAttentionTopk;
            pages.mode = mode;
            const int *counts = pages.identity && !identity_topk_ok
                ? reinterpret_cast<const int *>(contexts + start) : batch_cnt + start;
            auto *batch_idx = static_cast<uint32_t *>(state.topk_batch_indices.ptr);
            if (next_indices) {
                batch_idx = next_indices;
                next_indices = nullptr;
            } else if (!pages.identity) {
                const bool paired = active_context && state.peer_exchange_ready &&
                    pages.width == max_paged_rows && rows - start >= 2 * max_paged_rows &&
                    slice_ceiling(start + max_paged_rows) == tile_tokens &&
                    std::all_of(items + start + max_paged_rows, items + start + 2 * max_paged_rows,
                        [&](const auto &item) { return item.hot == items[start].hot; });
                const int first = start + (paired ? state.config.rank * max_paged_rows : 0);
                int *local_counts = paired ? batch<int>(state, BatchExchangeMax) : batch_cnt + start;
                const uint32_t scored_tokens = active_context ? std::min(active_context, tile_tokens) : tile_tokens;
                if (active_context && scored_tokens > 131072u && pages.count == 1) {
                    pages.packed = batch<uint8_t>(state, BatchSparsePacked);
                    pages.packed_bytes = H200PageGroup::kPackedBytes;
                }
                const int max_score_rows = std::max(1, std::min(static_cast<int>(kBatchRows),
                    static_cast<int>(batch_max_tile / tile_tokens)));
                FLASH422B_CHECK(from_h200(h200_indexer_topk_shared_paged(
                    pages, static_cast<const uint8_t *>(state.page_pool.ptr),
                    contexts + first, state.local_page_tokens, state.page_bytes,
                    state.token_bytes, indexer_off,
                    query_fp8 + static_cast<size_t>(first) * kIndexerHeads * kIndexerDim,
                    query_scales + static_cast<size_t>(first) * kIndexerHeads,
                    head_weights + static_cast<size_t>(first) * kIndexerHeads,
                    scored_tokens, chunk_rows, ordered || tile_tokens > batch_max_tile, max_score_rows,
                    state.workspace.ptr, state.workspace.bytes,
                    batch_idx, batch_sc, local_counts, state.stream)));
                if (paired) {
                    constexpr size_t entries = max_paged_rows * kAttentionTopk;
                    auto *gathered = batch<float>(state, BatchExchange);
                    FLASH422B_CHECK(allgather_float(state, reinterpret_cast<const float *>(batch_idx),
                        entries, gathered));
                    FLASH422B_CHECK(allgather_float(state, reinterpret_cast<const float *>(local_counts),
                        max_paged_rows, reinterpret_cast<float *>(batch_cnt + start)));
                    batch_idx = reinterpret_cast<uint32_t *>(gathered);
                    next_indices = batch_idx + entries;
                }
            }
            FLASH422B_CHECK(from_h200(h200_sparse_mqa_split_paged(
                query + static_cast<size_t>(start) * local_values,
                static_cast<const uint8_t *>(state.page_pool.ptr), pages,
                pages.identity ? nullptr : batch_idx, counts, max_cnt,
                state.local_page_tokens, state.page_bytes,
                state.token_bytes, row_kv_off, 0,
                batch<float>(state, BatchSparseOutput) + static_cast<size_t>(start) * local_values,
                batch<float>(state, BatchSparseMax) + static_cast<size_t>(start) * kSparseHeads,
                batch<float>(state, BatchSparseLse) + static_cast<size_t>(start) * kSparseHeads,
                chunk_rows, static_cast<int>(heads), static_cast<int>(kHeadDim),
                state.workspace.ptr, state.workspace.bytes, state.stream)));
            start += chunk_rows;
        }
    } else {
        for (int row = 0; row < rows; ++row) {
            BatchItem &item = items[row];
            const int *owned_ptr = nullptr;
            const uint32_t ceiling = slice_ceiling(row);
            FLASH422B_CHECK(compute_topk_step(state, *item.hot, step_states + row, ceiling,
                query_fp8 + static_cast<size_t>(row) * kIndexerHeads * kIndexerDim,
                query_scales + static_cast<size_t>(row) * kIndexerHeads,
                head_weights + static_cast<size_t>(row) * kIndexerHeads,
                layer, draft, &owned_ptr));
            const int max_cnt = static_cast<int>(std::min(ceiling, kAttentionTopk));
            H200PageGroup pages(item.hot->device_pages.ptr);
            pages.mode = mode;
            FLASH422B_CHECK(from_h200(h200_sparse_mqa_split_paged(
                batch<uint16_t>(state, BatchSparseFullQueryBf16) + static_cast<size_t>(row) * full_values,
                static_cast<const uint8_t *>(state.page_pool.ptr), pages,
                scratch<uint32_t>(state, ScratchTopkPositions), owned_ptr,
                max_cnt, state.local_page_tokens, state.page_bytes, state.token_bytes, row_kv_off, 1,
                batch<float>(state, BatchFullQuery) + static_cast<size_t>(row) * full_values,
                batch<float>(state, BatchSparseMax) + static_cast<size_t>(row) * kSparseHeads,
                batch<float>(state, BatchSparseLse) + static_cast<size_t>(row) * kSparseHeads,
                1, static_cast<int>(heads), static_cast<int>(kHeadDim),
                state.workspace.ptr, state.workspace.bytes, state.stream)));
        }
        float *all_attn = batch<float>(state, BatchFullQuery);
        float *all_max = batch<float>(state, BatchSparseMax);
        float *all_lse = batch<float>(state, BatchSparseLse);
        float *all_ex = batch<float>(state, BatchExchange);
        float *all_ex_max = batch<float>(state, BatchExchangeMax);
        float *all_ex_lse = batch<float>(state, BatchExchangeLse);
        FLASH422B_CHECK(allgather_float_rows(state, all_attn, full_values, rows, all_ex));
        FLASH422B_CHECK(allgather_float_rows(state, all_max, kSparseHeads, rows, all_ex_max));
        FLASH422B_CHECK(allgather_float_rows(state, all_lse, kSparseHeads, rows, all_ex_lse));
        for (int row = 0; row < rows; ++row) {
            float *attention = all_attn + static_cast<size_t>(row) * full_values;
            float *max_logits = all_max + static_cast<size_t>(row) * kSparseHeads;
            float *log_sum_exps = all_lse + static_cast<size_t>(row) * kSparseHeads;
            float *exchange = all_ex + static_cast<size_t>(row) * 2u * full_values;
            float *exchange_max = all_ex_max + static_cast<size_t>(row) * 2u * kSparseHeads;
            float *exchange_lse = all_ex_lse + static_cast<size_t>(row) * 2u * kSparseHeads;
            FLASH422B_CHECK(from_h200(h200_dcp2_lse_combine(exchange, exchange + full_values,
                exchange_max, exchange_max + kSparseHeads, exchange_lse,
                exchange_lse + kSparseHeads, attention, max_logits, log_sum_exps,
                kSparseHeads, kHeadDim, state.stream)));
            select_heads_kernel<<<kSparseLocalHeads, 256, 0, state.stream>>>(attention,
                batch<float>(state, BatchSparseOutput) + static_cast<size_t>(row) * local_values,
                state.config.rank, kSparseLocalHeads, kHeadDim);
            FLASH422B_CHECK(launch_status());
        }
    }
    uint16_t *projected_bf16 = batch<uint16_t>(state, BatchProjBf16);
    FLASH422B_CHECK(to_bf16(state, batch<float>(state, BatchSparseOutput), projected_bf16,
        static_cast<size_t>(rows) * local_values));
    FLASH422B_CHECK(linear(state, table, projected_bf16, rows, projected, "%s.wo.weight", prefix));
    if (residual_add) {
        return allreduce_residual_float(state, projected, residual_add, residual_add,
            update, static_cast<size_t>(rows) * kHidden);
    }
    return allreduce_float(state, projected, update, static_cast<size_t>(rows) * kHidden);
}

Flash422bStatus sparse_forward(State &state, HotSlot &hot, Table &table,
                               const char *prefix, uint32_t layer, bool draft,
                               const uint16_t *input, float *update,
                               const StepState *step_state, uint32_t bucket_ceiling,
                               float *residual_add = nullptr) {
    state.fp8_cache_src = nullptr;
    float *projected = scratch<float>(state, ScratchProjFloat);
    uint16_t *query = scratch<uint16_t>(state, ScratchQBf16);
    FLASH422B_CHECK(linear(state, table, input, 1, projected, "%s.wq.weight", prefix));
    FLASH422B_CHECK(to_bf16(state, projected, query, kSparseLocalHeads * kHeadDim));
    float *key = scratch<float>(state, ScratchKeyFloat);
    float *value = scratch<float>(state, ScratchValueFloat);
    FLASH422B_CHECK(linear_cached(state, table, input, 1, key, "%s.wk.weight", prefix));
    FLASH422B_CHECK(linear_cached(state, table, input, 1, value, "%s.wv.weight", prefix));
    char norm_name[256];
    char bias_name[256];
    const bool dcp = state.config.mode == FLASH422B_DCP2;
    const bool identity_topk = !dcp && bucket_ceiling <= kAttentionTopk;
    Flash422bTensorDesc *norm = nullptr;
    Flash422bTensorDesc *bias = nullptr;
    float *head_weights = scratch<float>(state, ScratchHeadWeightsFloat);
    float *indexer_query = scratch<float>(state, ScratchIndexerQFloat);
    uint8_t *query_fp8 = scratch<uint8_t>(state, ScratchIndexerQFp8);
    float *query_scales = scratch<float>(state, ScratchIndexerQScales);
    if (!identity_topk) {
        std::snprintf(norm_name, sizeof(norm_name), "%s.indexer.q_input_norm.weight", prefix);
        std::snprintf(bias_name, sizeof(bias_name), "%s.indexer.q_input_norm.bias", prefix);
        norm = table_find(table, norm_name);
        bias = table_find(table, bias_name);
        if (!norm || !bias) {
            return FLASH422B_ERR_INCOMPLETE;
        }
        if (norm->dtype != FLASH422B_BF16 || bias->dtype != FLASH422B_BF16 ||
            !has_tensor_elements(norm, kHidden) || !has_tensor_elements(bias, kHidden)) {
            return FLASH422B_ERR_INVALID;
        }
        uint16_t *normed = scratch<uint16_t>(state, ScratchIndexerInputBf16);
        layer_norm_bf16_kernel<<<1, 256, 0, state.stream>>>(input, norm->data, bias->data,
            normed, 1, kHidden, kIndexerEps);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(linear(state, table, normed, 1, indexer_query, "%s.indexer.wq_b.weight", prefix));
        FLASH422B_CHECK(linear_cached(state, table, input, 1, head_weights, "%s.indexer.weights_proj.weight", prefix));
    }
    float *indexer_key = scratch<float>(state, ScratchIndexerKFloat);
    FLASH422B_CHECK(linear(state, table, input, 1, indexer_key, "%s.indexer.wk.weight", prefix));
    std::snprintf(norm_name, sizeof(norm_name), "%s.indexer.k_norm.weight", prefix);
    std::snprintf(bias_name, sizeof(bias_name), "%s.indexer.k_norm.bias", prefix);
    norm = table_find(table, norm_name);
    bias = table_find(table, bias_name);
    if (!norm || !bias) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (norm->dtype != FLASH422B_BF16 || bias->dtype != FLASH422B_BF16 ||
        !has_tensor_elements(norm, kIndexerDim) || !has_tensor_elements(bias, kIndexerDim)) {
        return FLASH422B_ERR_INVALID;
    }
    store_sparse_rows(step_state, static_cast<PageRef *>(hot.device_pages.ptr),
        static_cast<uint8_t *>(state.page_pool.ptr), key, value, indexer_key, norm->data, bias->data,
        identity_topk ? nullptr : indexer_query, query_fp8, query_scales, 1,
        state.page_bytes, state.token_bytes, state.config.kv_dtype, state.config.draft_kv_dtype,
        draft, layer, state.stream);
    FLASH422B_CHECK(launch_status());
    const uint32_t kv_dtype = draft ? state.config.draft_kv_dtype : state.config.kv_dtype;
    const uint32_t row_kv_off = draft ? host_draft_kv_offset(state.config.kv_dtype)
        : host_kv_offset(layer, state.config.kv_dtype);
    H200PageGroup pages(hot.device_pages.ptr);
    pages.identity = identity_topk;
    pages.mode = attention_mode(state, kv_dtype);
    const int *owned_ptr = nullptr;
    if (pages.identity) {
        static_assert(sizeof(int) == sizeof(step_state->local_context));
        owned_ptr = reinterpret_cast<const int *>(&step_state->local_context);
    } else {
        FLASH422B_CHECK(compute_topk_step(state, hot, step_state, bucket_ceiling,
            query_fp8, query_scales, head_weights, layer, draft, &owned_ptr));
    }
    const uint32_t heads = dcp ? kSparseHeads : kSparseLocalHeads;
    float *attention = scratch<float>(state, ScratchSparseOutFloat);
    float *max_logits = scratch<float>(state, ScratchMaxLogits);
    float *log_sum_exps = scratch<float>(state, ScratchLse);
    if (dcp) {
        convert_float_kernel<<<16, 256, 0, state.stream>>>(query, FLASH422B_BF16, nullptr,
            projected, kSparseLocalHeads * kHeadDim);
        FLASH422B_CHECK(launch_status());
        float *full_query = scratch<float>(state, ScratchFullQueryFloat);
        FLASH422B_CHECK(allgather_float(state, projected, kSparseLocalHeads * kHeadDim, full_query));
        FLASH422B_CHECK(to_bf16(state, full_query,
            scratch<uint16_t>(state, ScratchFullQueryBf16), kSparseHeads * kHeadDim));
        query = scratch<uint16_t>(state, ScratchFullQueryBf16);
    }
    const int max_cnt = static_cast<int>(std::min(bucket_ceiling, kAttentionTopk));
    FLASH422B_CHECK(from_h200(h200_sparse_mqa_split_paged(
        query, static_cast<const uint8_t *>(state.page_pool.ptr), pages,
        pages.identity ? nullptr : scratch<uint32_t>(state, dcp ? ScratchTopkPositions : ScratchTopkIndicesA),
        owned_ptr, max_cnt, state.local_page_tokens, state.page_bytes,
        state.token_bytes, row_kv_off, dcp ? 1 : 0,
        attention, max_logits, log_sum_exps, 1, static_cast<int>(heads),
        static_cast<int>(kHeadDim), state.workspace.ptr, state.workspace.bytes, state.stream)));
    float *selected = attention;
    if (state.config.mode == FLASH422B_DCP2) {
        float *exchange = scratch<float>(state, ScratchExchangeOutFloat);
        float *exchange_max = scratch<float>(state, ScratchExchangeMax);
        float *exchange_lse = scratch<float>(state, ScratchExchangeLse);
        FLASH422B_CHECK(allgather_float(state, attention, kSparseHeads * kHeadDim, exchange));
        FLASH422B_CHECK(allgather_float(state, max_logits, kSparseHeads, exchange_max));
        FLASH422B_CHECK(allgather_float(state, log_sum_exps, kSparseHeads, exchange_lse));
        selected = scratch<float>(state, ScratchCombinedOutFloat);
        FLASH422B_CHECK(from_h200(h200_dcp2_lse_combine(exchange,
            exchange + kSparseHeads * kHeadDim, exchange_max, exchange_max + kSparseHeads,
            exchange_lse, exchange_lse + kSparseHeads, selected,
            scratch<float>(state, ScratchCombinedMax), scratch<float>(state, ScratchCombinedLse),
            kSparseHeads, kHeadDim, state.stream)));
        select_heads_kernel<<<16, 256, 0, state.stream>>>(selected, projected,
            state.config.rank, kSparseLocalHeads, kHeadDim);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(to_bf16(state, projected, scratch<uint16_t>(state, ScratchProjBf16),
            kSparseLocalHeads * kHeadDim));
    } else {
        FLASH422B_CHECK(to_bf16(state, selected, scratch<uint16_t>(state, ScratchProjBf16),
            kSparseLocalHeads * kHeadDim));
    }
    FLASH422B_CHECK(linear(state, table, scratch<uint16_t>(state, ScratchProjBf16), 1,
        projected, "%s.wo.weight", prefix));
    if (residual_add) {
        return allreduce_residual_float(state, projected, residual_add, residual_add,
            update, kHidden);
    }
    return allreduce_float(state, projected, update, kHidden);
}

struct StreamSwapGuard {
    State &state;
    cudaStream_t saved;
    cudaStream_t target;
    bool active;

    StreamSwapGuard(State &s, cudaStream_t next_stream)
        : state(s), saved(s.stream), target(next_stream), active(false) {
        if (!target || !state.green_sync_event || target == saved) {
            return;
        }
        cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(saved, &capture_status) == cudaSuccess &&
            capture_status != cudaStreamCaptureStatusNone) {
            return;
        }
        if (cudaEventRecord(state.green_sync_event, saved) == cudaSuccess &&
            cudaStreamWaitEvent(target, state.green_sync_event, 0) == cudaSuccess) {
            state.stream = target;
            active = true;
        }
    }

    ~StreamSwapGuard() {
        if (!active) {
            return;
        }
        (void)cudaEventRecord(state.green_sync_event, target);
        state.stream = saved;
        (void)cudaStreamWaitEvent(saved, state.green_sync_event, 0);
    }
};

Flash422bStatus forward_token(State &state, Slot &slot, HotSlot &hot, uint32_t token,
                              uint64_t logical_page, bool prefill, float *logits_destination,
                              bool use_external_step = false, uint32_t external_bucket = 0u) {
    StreamSwapGuard stream_guard(state,
        state.green_ctx_active ? reinterpret_cast<cudaStream_t>(state.decode_green_stream) : nullptr);
    if (token >= kVocab || slot.position >= state.config.max_context || !state.gdp_fp32_ready) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t physical = kInvalidIndex;
    bool owner = false;
    uint32_t within = 0;
    FLASH422B_CHECK(current_page(state, slot, hot, logical_page, &physical, &owner, &within));
    StepState *step_state = scratch<StepState>(state, ScratchStepState);
    uint32_t bucket_ceiling = external_bucket;
    if (!use_external_step) {
        StepState host_step = {};
        ScopedWipe wipe_host_step(host_step);
        host_step.token = token;
        host_step.position = static_cast<uint32_t>(slot.position);
        host_step.local_context = local_context_at(state, slot.position);
        host_step.page_ordinal = static_cast<uint32_t>(flash422b_logical_ordinal(state, slot.position));
        host_step.physical = physical;
        host_step.within = within;
        host_step.owner = owner ? 1u : 0u;
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(step_state, &host_step, sizeof(host_step),
            cudaMemcpyHostToDevice, state.stream)));
        bucket_ceiling = bucket_for_context(host_step.local_context, state.config.max_context);
    } else if (bucket_ceiling == 0u) {
        bucket_ceiling = bucket_for_context(local_context_at(state, slot.position),
            state.config.max_context);
    }
    Flash422bTensorDesc *embedding = table_find(state.core, "tok_embeddings.weight");
    if (!embedding || embedding->dtype != FLASH422B_BF16 || embedding->shape_count != 2 ||
        embedding->shape[0] != kLocalVocab || embedding->shape[1] != kHidden) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    float *embedded = scratch<float>(state, ScratchEmbeddingFloat);
    embedding_shard_kernel<<<22, 256, 0, state.stream>>>(
        static_cast<const uint16_t *>(embedding->data), &step_state->token, embedded,
        state.config.rank, kLocalVocab, kHidden);
    FLASH422B_CHECK(launch_status());
    float *full = scratch<float>(state, ScratchExtraFloat);
    FLASH422B_CHECK(allreduce_float(state, embedded, full, kHidden));
    residual_init_kernel<<<22, 256, 0, state.stream>>>(full,
        static_cast<float *>(hot.streams.ptr), kHidden);
    FLASH422B_CHECK(launch_status());
    uint16_t *hidden = scratch<uint16_t>(state, ScratchHiddenBf16);
    uint16_t *normed = scratch<uint16_t>(state, ScratchNormedBf16);
    uint16_t *shortcut = scratch<uint16_t>(state, ScratchShortcutBf16);
    float *update = scratch<float>(state, ScratchUpdateFloat);
    FLASH422B_CHECK(wide_read(state, hot, hidden, state.blocks[0].mixer_sublayer));
    for (uint32_t block = 0; block < kBlocks; ++block) {
        const BlockSpec &spec = state.blocks[block];
        bool shortcut_ready = false;
        if (spec.moe) {
            char moe_prefix[128];
            std::snprintf(moe_prefix, sizeof(moe_prefix), "layers.%u", spec.ffn_sublayer);
            FLASH422B_CHECK(shortcut_prepare_overlap(state,
                static_cast<const ExpertDevicePtrs *>(state.core_experts[spec.moe_index].ptr),
                moe_prefix, shortcut, shortcut_ready));
        }
        if (spec.sparse) {
            char prefix[128];
            std::snprintf(prefix, sizeof(prefix), "layers.%u.attention", spec.mixer_sublayer);
            FLASH422B_CHECK(sparse_forward(state, hot, state.core, prefix,
                spec.sparse_index, false, hidden, update, step_state, bucket_ceiling));
        } else {
            FLASH422B_CHECK(gdp_forward(state, hot, hidden, spec.mixer_sublayer,
                spec.gdp_index, update, prefill));
        }
        const bool has_next = (block + 1u) < kBlocks;
        if (spec.ffn_sublayer != kInvalidIndex) {
            FLASH422B_CHECK(wide_write_read(state, hot, update, nullptr,
                spec.mixer_sublayer, WideAttention, spec.ffn_sublayer, WideFfn, normed));
            const float *extra = nullptr;
            if (spec.moe) {
                char prefix[128];
                std::snprintf(prefix, sizeof(prefix), "layers.%u", spec.ffn_sublayer);
                FLASH422B_CHECK(moe_forward(state, state.core,
                    static_cast<const ExpertDevicePtrs *>(state.core_experts[spec.moe_index].ptr),
                    prefix, normed, shortcut, update, &extra, shortcut_ready));
            } else {
                FLASH422B_CHECK(dense_forward(state, normed, spec.ffn_sublayer, update));
            }
            if (has_next) {
                const BlockSpec &next_spec = state.blocks[block + 1u];
                FLASH422B_CHECK(wide_write_read(state, hot, update, extra,
                    spec.ffn_sublayer, WideFfn, next_spec.mixer_sublayer, WideAttention, hidden,
                    next_spec.moe ? next_spec.ffn_sublayer : 0u,
                    next_spec.moe ? shortcut : nullptr));
            } else {
                FLASH422B_CHECK(wide_write_read(state, hot, update, extra,
                    spec.ffn_sublayer, WideFfn, 0u, WideFinal, hidden));
            }
        } else if (has_next) {
            const BlockSpec &next_spec = state.blocks[block + 1u];
            FLASH422B_CHECK(wide_write_read(state, hot, update, nullptr,
                spec.mixer_sublayer, WideAttention, next_spec.mixer_sublayer, WideAttention, hidden,
                next_spec.moe ? next_spec.ffn_sublayer : 0u,
                next_spec.moe ? shortcut : nullptr));
        } else {
            FLASH422B_CHECK(wide_write_read(state, hot, update, nullptr,
                spec.mixer_sublayer, WideAttention, 0u, WideFinal, hidden));
        }
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.target_hidden.ptr, hidden,
        kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream)));
    Flash422bTensorDesc *output = table_find(state.core, "output.weight");
    if (!output || output->shape_count != 2 || output->shape[0] != kLocalVocab ||
        output->shape[1] != kHidden) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    float *local_logits = scratch<float>(state, ScratchLocalLogits);
    FLASH422B_CHECK(linear(state, state.core, hidden, 1, local_logits, "output.weight"));
    FLASH422B_CHECK(allgather_float(state, local_logits, kLocalVocab,
        static_cast<float *>(hot.current_logits.ptr)));
    if (logits_destination && logits_destination != hot.current_logits.ptr) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(logits_destination, hot.current_logits.ptr,
            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
    }
    slot.input_token = token;
    if (state.profile_sparsity) {
        ++state.sparsity_steps;
        if ((state.sparsity_steps & 127ull) == 0ull) {
            report_sparsity_stats(state, true);
        }
    }
    if (use_external_step) {
        ++slot.position;
        return FLASH422B_OK;
    }
    return complete_current(state, slot, hot, owner, physical, within);
}

BatchRow *next_pinned_batch_rows(State &state) {
    if (!state.pinned_batch_rows) {
        return nullptr;
    }
    const uint32_t slot = state.batch_rows_slot & 7u;
    state.batch_rows_slot = (slot + 1u) & 7u;
    return state.pinned_batch_rows + static_cast<size_t>(slot) * kPrefillRows;
}

#include "prefill_pages_sm90a.cuh"
#include "decode_scatter_sm90a.cuh"

Flash422bStatus forward_rows(State &state, BatchItem *items, int rows, bool prefill,
        const uint32_t *embedding_positions, const uint16_t *embedding_values,
        size_t embedding_count, size_t embedding_base,
        StepState *external_steps = nullptr, uint32_t external_bucket = 0u,
        bool inside_capture = false, float *logits_out_override = nullptr,
        const int32_t *step_snap_ids = nullptr,
        const uint32_t *patch_tokens_dev = nullptr,
        int emit_logits_mode = 2) {
    StreamSwapGuard stream_guard(state,
        state.green_ctx_active ? reinterpret_cast<cudaStream_t>(state.prefill_green_stream) : nullptr);
    const uint32_t limit = prefill && emit_logits_mode <= 1 ? state.prefill_rows : kBatchRows;
    if (!items || rows <= 0 || rows > static_cast<int>(limit) || !state.gdp_fp32_ready ||
        embedding_count > kMaxPatches / 4u ||
        (embedding_count != 0 && (!embedding_positions || !embedding_values)) ||
        (embedding_count == 0 && (embedding_positions || embedding_values))) {
        return FLASH422B_ERR_INVALID;
    }
    BatchRow *metadata = inside_capture ? nullptr : next_pinned_batch_rows(state);
    if (!inside_capture && !metadata) {
        return FLASH422B_ERR_CUDA;
    }
    uint32_t max_local_ctx = 1u;
    for (int row = 0; row < rows; ++row) {
        BatchItem &item = items[row];
        if (!item.slot || !item.hot || item.row.token >= kVocab ||
            item.row.position >= state.config.max_context || !valid_batch_position(items, row)) {
            return FLASH422B_ERR_INVALID;
        }
        if (metadata) metadata[row] = item.row;
        const uint32_t lctx = local_context_at(state, item.row.position);
        if (lctx > max_local_ctx) {
            max_local_ctx = lctx;
        }
    }
    StepState *step_states = external_steps ? external_steps : batch<StepState>(state, BatchStepStates);
    uint32_t bucket_ceiling = external_bucket;
    if (!inside_capture) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(batch<BatchRow>(state, BatchMetadata), metadata,
            static_cast<size_t>(rows) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
    }
    if (bucket_ceiling == 0u) {
        bucket_ceiling = bucket_for_context(max_local_ctx, state.config.max_context);
    }
    if (patch_tokens_dev && !inside_capture) {
        flash422b_patch_batch_tokens_kernel<<<1, static_cast<unsigned int>(rows), 0, state.stream>>>(
            patch_tokens_dev, batch<BatchRow>(state, BatchMetadata),
            static_cast<uint32_t>(rows));
        FLASH422B_CHECK(launch_status());
    }
    Flash422bTensorDesc *embedding = table_find(state.core, "tok_embeddings.weight");
    if (!embedding || embedding->dtype != FLASH422B_BF16 || embedding->shape_count != 2 ||
        embedding->shape[0] != kLocalVocab || embedding->shape[1] != kHidden) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    float *embedded = batch<float>(state, BatchProjFloat);
    float *full = batch<float>(state, BatchUpdate);
    static_assert(kHidden % 4u == 0);
    flash422b_embedding_rows_kernel<<<dim3((kHidden + 511u) / 512u, rows), 128, 0, state.stream>>>(
        static_cast<const uint16_t *>(embedding->data), batch<BatchRow>(state, BatchMetadata),
        embedded, rows, kLocalVocab, kHidden, state.config.rank, step_states, state.config.page_tokens,
        state.config.mode == FLASH422B_DCP2);
    FLASH422B_CHECK(launch_status());
    FLASH422B_CHECK(allreduce_float(state, embedded, full, static_cast<size_t>(rows) * kHidden));
    if (embedding_count != 0) {
        flash422b_embedding_override_rows_kernel<<<dim3((kHidden + 255u) / 256u,
            static_cast<unsigned int>(embedding_count)), 256, 0, state.stream>>>(
            full, embedding_positions, embedding_values, embedding_count, embedding_base,
            rows, kHidden);
        FLASH422B_CHECK(launch_status());
    }
    flash422b_residual_init_rows_kernel<<<dim3((kHidden + 255u) / 256u, rows, 3), 256, 0, state.stream>>>(
        full, batch<float>(state, BatchStreams), rows, kHidden);
    FLASH422B_CHECK(launch_status());
    GdpBatchResetGuard gdp_reset{state.gdp_batch_ready, !inside_capture};
    if (!inside_capture) {
        FLASH422B_CHECK(prepare_gdp_batch_device(state, items, rows, prefill, step_snap_ids));
    }
    uint16_t *hidden = batch<uint16_t>(state, BatchHidden);
    uint16_t *normed = batch<uint16_t>(state, BatchNormed);
    uint16_t *shortcut = batch<uint16_t>(state, BatchShortcut);
    float *update = batch<float>(state, BatchUpdate);
    uint16_t *target = batch<uint16_t>(state, BatchTargetHidden);
    FLASH422B_CHECK(wide_read_rows(state, hidden, state.blocks[0].mixer_sublayer, rows));
    for (uint32_t block = 0; block < kBlocks; ++block) {
        const BlockSpec &spec = state.blocks[block];
        if (spec.sparse) {
            char prefix[128];
            std::snprintf(prefix, sizeof(prefix), "layers.%u.attention", spec.mixer_sublayer);
            FLASH422B_CHECK(sparse_forward_rows(state, items, rows, state.core, prefix,
                spec.sparse_index, false, hidden, update, step_states, bucket_ceiling, nullptr,
                prefill && !inside_capture && !external_steps ? max_local_ctx : 0u));
        } else {
            FLASH422B_CHECK(gdp_forward_rows(state, items, rows, spec.mixer_sublayer,
                spec.gdp_index, update, prefill, step_snap_ids));
        }
        const bool has_next = (block + 1u) < kBlocks;
        if (spec.ffn_sublayer != kInvalidIndex) {
            FLASH422B_CHECK(wide_write_read_rows(state, update, nullptr,
                spec.mixer_sublayer, WideAttention, spec.ffn_sublayer, WideFfn,
                normed, 0u, nullptr, rows));
            const float *extra = nullptr;
            if (spec.moe) {
                char prefix[128];
                std::snprintf(prefix, sizeof(prefix), "layers.%u", spec.ffn_sublayer);
                FLASH422B_CHECK(moe_forward_rows(state, state.core,
                    static_cast<const ExpertDevicePtrs *>(state.core_experts[spec.moe_index].ptr),
                    prefix, normed, shortcut, rows, update, &extra));
            } else {
                FLASH422B_CHECK(dense_forward_rows(state, rows, spec.ffn_sublayer, update));
            }
            if (has_next) {
                const BlockSpec &next_spec = state.blocks[block + 1u];
                FLASH422B_CHECK(wide_write_read_rows(state, update, extra,
                    spec.ffn_sublayer, WideFfn, next_spec.mixer_sublayer, WideAttention, hidden,
                    next_spec.moe ? next_spec.ffn_sublayer : 0u,
                    next_spec.moe ? shortcut : nullptr, rows));
            } else {
                FLASH422B_CHECK(wide_write_read_rows(state, update, extra,
                    spec.ffn_sublayer, WideFfn, 0u, WideFinal, target, 0u, nullptr, rows));
            }
        } else if (has_next) {
            const BlockSpec &next_spec = state.blocks[block + 1u];
            FLASH422B_CHECK(wide_write_read_rows(state, update, nullptr,
                spec.mixer_sublayer, WideAttention, next_spec.mixer_sublayer, WideAttention, hidden,
                next_spec.moe ? next_spec.ffn_sublayer : 0u,
                next_spec.moe ? shortcut : nullptr, rows));
        } else {
            FLASH422B_CHECK(wide_write_read_rows(state, update, nullptr,
                spec.mixer_sublayer, WideAttention, 0u, WideFinal, target, 0u, nullptr, rows));
        }
    }
    float *local_logits = batch<float>(state, BatchLocalLogits);
    float *logits = logits_out_override ? logits_out_override : batch<float>(state, BatchLogits);
    if (emit_logits_mode != 0) {
        Flash422bTensorDesc *output = table_find(state.core, "output.weight");
        if (!output || output->shape_count != 2 || output->shape[0] != kLocalVocab ||
            output->shape[1] != kHidden) {
            return FLASH422B_ERR_INCOMPLETE;
        }
        if (emit_logits_mode == 1) {
            FLASH422B_CHECK(linear(state, state.core,
                target + static_cast<size_t>(rows - 1) * kHidden, 1,
                local_logits, "output.weight"));
            FLASH422B_CHECK(allgather_float(state, local_logits, kLocalVocab,
                static_cast<float *>(items[rows - 1].hot->current_logits.ptr)));
        } else {
            FLASH422B_CHECK(linear(state, state.core, target, rows, local_logits, "output.weight"));
            FLASH422B_CHECK(allgather_float_rows(state, local_logits, kLocalVocab, rows, logits));
        }
    }
    if (step_snap_ids) {
        for (int row = 0; row < rows; ++row) {
            const int32_t snap = step_snap_ids[row];
            if (snap < 0 || static_cast<uint32_t>(snap) >= state.mtp_step_snap_cap) {
                continue;
            }
            float *snap_streams = static_cast<float *>(state.mtp_step_streams.ptr) +
                static_cast<size_t>(snap) * 3u * kHidden;
            for (uint32_t stream = 0; stream < 3; ++stream) {
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    snap_streams + static_cast<size_t>(stream) * kHidden,
                    batch<float>(state, BatchStreams) +
                        (static_cast<size_t>(stream) * rows + row) * kHidden,
                    kHidden * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
            }
            uint16_t *snap_target = static_cast<uint16_t *>(state.mtp_step_target_hidden.ptr) +
                static_cast<size_t>(snap) * kHidden;
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(snap_target,
                target + static_cast<size_t>(row) * kHidden, kHidden * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, state.stream)));
        }
    }
    const bool scatter = !prefill && !step_snap_ids && !logits_out_override && emit_logits_mode == 2 &&
        rows >= 4 && state.gdp_batch_ready && state.gdp_batch_max_steps == 1u &&
        state.gdp_batch_num_seqs == static_cast<uint32_t>(rows);
    if (scatter) {
        DecodeTargets destinations{};
        ScopedWipe wipe_destinations(destinations);
        for (int row = 0; row < rows; ++row) {
            const BatchItem &item = items[row];
            const Slot &slot = *item.slot;
            const HotSlot &hot = *item.hot;
            if (item.row.owner) {
                const uint32_t ordinal = static_cast<uint32_t>(flash422b_logical_ordinal(state, item.row.position));
                if (ordinal >= slot.page_count) return FLASH422B_ERR_INVALID;
                const PageRef &ref = slot.pages[ordinal];
                if (ref.physical != item.row.physical || ref.logical != item.row.logical_page ||
                    ref.generation != slot.generation) return FLASH422B_ERR_CUDA;
            }
            destinations.rows[row] = {static_cast<uint4 *>(hot.streams.ptr),
                static_cast<uint4 *>(hot.target_hidden.ptr), static_cast<uint4 *>(hot.current_logits.ptr),
                static_cast<PageRef *>(hot.device_pages.ptr)};
        }
        flash422b_scatter_decode_kernel<<<dim3(kScatterBlocks, rows), 256, 0, state.stream>>>(
            batch<uint4>(state, BatchStreams), reinterpret_cast<const uint4 *>(target),
            reinterpret_cast<const uint4 *>(logits), destinations, step_states, rows);
        FLASH422B_CHECK(launch_status());
        if (!inside_capture) {
            for (int row = 0; row < rows; ++row) {
                BatchItem &item = items[row];
                if (item.row.owner) {
                    PageRef &ref = item.slot->pages[flash422b_logical_ordinal(state, item.row.position)];
                    ref.tokens = std::max(ref.tokens, item.row.within + 1u);
                }
                item.slot->input_token = item.row.token;
                ++item.slot->position;
            }
        }
        return FLASH422B_OK;
    } else {
        for (int row = 0; row < rows; ++row) {
            if (row + 1 < rows && items[row + 1].hot == items[row].hot) {
                continue;
            }
            HotSlot &hot = *items[row].hot;
            for (uint32_t stream = 0; stream < 3; ++stream) {
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    static_cast<float *>(hot.streams.ptr) + static_cast<size_t>(stream) * kHidden,
                    batch<float>(state, BatchStreams) +
                        (static_cast<size_t>(stream) * rows + row) * kHidden,
                    kHidden * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
            }
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.target_hidden.ptr,
                target + static_cast<size_t>(row) * kHidden, kHidden * sizeof(uint16_t),
                cudaMemcpyDeviceToDevice, state.stream)));
            if (emit_logits_mode == 2) {
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.current_logits.ptr,
                    logits + static_cast<size_t>(row) * kVocab, kVocab * sizeof(float),
                    cudaMemcpyDeviceToDevice, state.stream)));
            }
        }
    }
    if (prefill && !inside_capture) {
        return complete_prefill_pages(state, items, rows);
    }
    for (int row = 0; row < rows; ++row) {
        BatchItem &item = items[row];
        item.slot->input_token = item.row.token;
        if (inside_capture) {
            flash422b_bump_page_tokens_step_kernel<<<1, 1, 0, state.stream>>>(
                step_states + row, static_cast<PageRef *>(item.hot->device_pages.ptr));
            FLASH422B_CHECK(launch_status());
            ++item.slot->position;
        } else {
            FLASH422B_CHECK(complete_current(state, *item.slot, *item.hot, item.row.owner != 0u,
                item.row.physical, item.row.within));
        }
    }
    return FLASH422B_OK;
}

bool batch_graph_vote(const State &state, int rows, bool ready) {
    if (!state.bootstrap_registered) return false;
    std::unique_lock<std::mutex> lock(tp2_bootstrap_mutex);
    const auto found = tp2_bootstrap_channels.find(state.config.bootstrap_group);
    if (found == tp2_bootstrap_channels.end()) return false;
    BootstrapChannel &channel = found->second;
    const auto paired = [&] {
        return channel.generation == state.bootstrap_generation && channel.live == 2 &&
            !channel.failed && !channel.graphs_disabled;
    };
    if (!paired()) return false;
    const uint32_t rank_bit = 1u << state.config.rank;
    if (channel.graph_pending) {
        channel.graph_agreed = (channel.graph_pending | rank_bit) == 3u && ready &&
            channel.graph_rows == rows && rows > 0;
        channel.graph_pending = 0u;
        ++channel.graph_round;
        tp2_bootstrap_cv.notify_all();
        return channel.graph_agreed;
    }
    const uint64_t round = channel.graph_round;
    channel.graph_pending = rank_bit;
    channel.graph_rows = ready ? rows : 0;
    if (!tp2_bootstrap_cv.wait_for(lock, std::chrono::milliseconds(500), [&] {
            return !paired() || channel.graph_round != round;
        })) {
        channel.graphs_disabled = true;
        return false;
    }
    return paired() && channel.graph_agreed;
}

Flash422bStatus run_forward_rows_graphed(State &state, BatchItem *items, int rows,
        uint32_t kind, const int32_t *step_snap_ids = nullptr,
        const uint32_t *patch_tokens_dev = nullptr) {
    const int emit_logits_mode = (kind == 1u || kind == 3u) ? 3 : 2;
    const auto &policy = state.batch_graphs_policy;
    const bool ready = state.batch_graphs_policy.allow(items, rows, kind, state.peer_exchange_ready) &&
        state.peer_ipc_ready && !state.green_ctx_active && items && rows > 0 &&
        rows <= static_cast<int>(kBatchRows) && state.pinned_batch_rows;
    if ((!policy.forced && (!policy.automatic || kind || rows < 12)) ||
        !batch_graph_vote(state, rows, ready)) {
        return forward_rows(state, items, rows, false, nullptr, nullptr, 0, 0,
            nullptr, 0u, false, nullptr, step_snap_ids, patch_tokens_dev, emit_logits_mode);
    }
    uint32_t cur_slots[kBatchRows] = {};
    ScopedWipe wipe_cur_slots(cur_slots);
    uint32_t cur_hots[kBatchRows] = {};
    ScopedWipe wipe_cur_hots(cur_hots);
    uint64_t cur_gens[kBatchRows] = {};
    ScopedWipe wipe_cur_gens(cur_gens);
    int32_t cur_snaps[kBatchRows] = {};
    ScopedWipe wipe_cur_snaps(cur_snaps);
    uint32_t max_local_ctx = 1u;
    BatchRow *meta = next_pinned_batch_rows(state);
    for (int r = 0; r < rows; ++r) {
        BatchItem &item = items[r];
        if (!item.slot || !item.hot || (!patch_tokens_dev && item.row.token >= kVocab) ||
            item.row.position >= state.config.max_context) {
            return FLASH422B_ERR_INVALID;
        }
        cur_slots[r] = static_cast<uint32_t>(item.slot - state.slots);
        cur_hots[r] = item.slot->hot;
        cur_gens[r] = item.slot->generation;
        cur_snaps[r] = step_snap_ids ? step_snap_ids[r] : -1;
        meta[r] = item.row;
        const uint32_t lctx = local_context_at(state, item.row.position);
        if (lctx > max_local_ctx) {
            max_local_ctx = lctx;
        }
    }
    GdpBatchResetGuard gdp_reset{state.gdp_batch_ready};
    FLASH422B_CHECK(prepare_gdp_batch_device(state, items, rows, false, step_snap_ids));
    const uint32_t bucket_ceiling = bucket_for_context(max_local_ctx, state.config.max_context);
    int match_idx = -1;
    int victim_idx = 0;
    uint64_t oldest_used = UINT64_MAX;
    for (uint32_t i = 0; i < kBatchGraphSlots; ++i) {
        BatchGraphEntry &e = state.batch_graphs[i];
        if (!e.ready) {
            victim_idx = static_cast<int>(i);
            oldest_used = 0u;
            continue;
        }
        if (e.last_used < oldest_used) {
            oldest_used = e.last_used;
            victim_idx = static_cast<int>(i);
        }
        if (e.kind == kind && e.rows == rows && bucket_ceiling == e.bucket &&
            e.gdp_ready == state.gdp_batch_ready &&
            e.gdp_num_seqs == state.gdp_batch_num_seqs &&
            e.gdp_max_steps == state.gdp_batch_max_steps) {
            bool same = true;
            for (int r = 0; r < rows; ++r) {
                if (e.slots[r] != cur_slots[r] || e.hots[r] != cur_hots[r] ||
                    e.generations[r] != cur_gens[r] || e.step_snaps[r] != cur_snaps[r]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                match_idx = static_cast<int>(i);
                break;
            }
        }
    }
    BatchRow *dev_meta = batch<BatchRow>(state, BatchMetadata);
    StepState *dev_steps = batch<StepState>(state, BatchStepStates);
    if (match_idx < 0) {
        BatchGraphEntry &dst = state.batch_graphs[victim_idx];
        destroy_batch_graph_entry(dst);
        (void)h200_tp2_init_p2p(state.config.rank, state.config.peer);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(dev_meta, meta,
            static_cast<size_t>(rows) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
        Slot saved_slots[kBatchRows];
        ScopedWipe wipe_saved_slots(saved_slots);
        uint32_t saved_slot_ids[kBatchRows];
        ScopedWipe wipe_saved_slot_ids(saved_slot_ids);
        int saved_count = 0;
        for (int r = 0; r < rows; ++r) {
            bool seen = false;
            for (int p = 0; p < saved_count; ++p) {
                if (saved_slot_ids[p] == cur_slots[r]) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                saved_slot_ids[saved_count] = cur_slots[r];
                saved_slots[saved_count] = *items[r].slot;
                ++saved_count;
            }
        }
        if (cudaStreamBeginCapture(state.stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            Flash422bStatus cap_status = forward_rows(state, items, rows, false,
                nullptr, nullptr, 0, 0, dev_steps, bucket_ceiling, true, nullptr,
                step_snap_ids, nullptr, emit_logits_mode);
            cudaGraph_t captured = nullptr;
            const cudaError_t end_err = cudaStreamEndCapture(state.stream, &captured);
            for (int p = 0; p < saved_count; ++p) {
                state.slots[saved_slot_ids[p]] = saved_slots[p];
            }
            if (cap_status == FLASH422B_OK && end_err == cudaSuccess && captured) {
                dst.graph = captured;
                if (cudaGraphInstantiate(&dst.exec, dst.graph, nullptr, nullptr, 0) == cudaSuccess) {
                    dst.ready = true;
                    dst.kind = kind;
                    dst.rows = rows;
                    dst.bucket = bucket_ceiling;
                    dst.gdp_ready = state.gdp_batch_ready;
                    dst.gdp_num_seqs = state.gdp_batch_num_seqs;
                    dst.gdp_max_steps = state.gdp_batch_max_steps;
                    dst.last_used = ++state.clock;
                    std::memcpy(dst.slots, cur_slots, static_cast<size_t>(rows) * sizeof(uint32_t));
                    std::memcpy(dst.hots, cur_hots, static_cast<size_t>(rows) * sizeof(uint32_t));
                    std::memcpy(dst.generations, cur_gens, static_cast<size_t>(rows) * sizeof(uint64_t));
                    std::memcpy(dst.step_snaps, cur_snaps, static_cast<size_t>(rows) * sizeof(int32_t));
                    match_idx = victim_idx;
                } else {
                    destroy_batch_graph_entry(dst);
                }
            } else if (captured) {
                (void)cudaGraphDestroy(captured);
            }
        } else {
            for (int p = 0; p < saved_count; ++p) {
                state.slots[saved_slot_ids[p]] = saved_slots[p];
            }
        }
    }
    if (!batch_graph_vote(state, rows, match_idx >= 0)) {
        destroy_batch_graphs(state);
        return forward_rows(state, items, rows, false, nullptr, nullptr, 0, 0,
            nullptr, 0u, false, nullptr, step_snap_ids, patch_tokens_dev, emit_logits_mode);
    }
    BatchGraphEntry &entry = state.batch_graphs[match_idx];
    entry.last_used = ++state.clock;
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(dev_meta, meta,
        static_cast<size_t>(rows) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
    if (patch_tokens_dev) {
        flash422b_patch_batch_tokens_kernel<<<1, static_cast<unsigned int>(rows), 0, state.stream>>>(
            patch_tokens_dev, dev_meta, static_cast<uint32_t>(rows));
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(cuda_status(cudaGraphLaunch(entry.exec, state.stream)));
    for (int r = 0; r < rows; ++r) {
        BatchItem &item = items[r];
        item.slot->input_token = item.row.token;
        if (item.row.owner != 0u) {
            const uint64_t ord = flash422b_logical_ordinal(state, items[r].row.position);
            item.slot->pages[ord].tokens = std::max(item.slot->pages[ord].tokens,
                item.row.within + 1u);
        }
        ++item.slot->position;
    }
    return FLASH422B_OK;
}

Flash422bStatus forward_mtp_token(State &state, Slot &slot, HotSlot &hot, uint32_t token,
                                  uint64_t logical_page, const uint16_t *hidden_input,
                                  const uint32_t *device_token_ptr = nullptr,
                                  StepState *external_step = nullptr,
                                  uint32_t external_bucket = 0u,
                                  bool inside_capture = false,
                                  bool skip_lm_head = false) {
    if ((!device_token_ptr && !inside_capture && token >= kVocab) ||
        slot.position >= state.config.max_context || state.mtp.count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t physical = kInvalidIndex;
    bool owner = false;
    uint32_t within = 0;
    FLASH422B_CHECK(current_page(state, slot, hot, logical_page, &physical, &owner, &within));
    Flash422bTensorDesc *embedding = table_find(state.core, "tok_embeddings.weight");
    if (!embedding) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    if (embedding->dtype != FLASH422B_BF16 || embedding->shape_count != 2 ||
        embedding->shape[0] != kLocalVocab || embedding->shape[1] != kHidden) {
        return FLASH422B_ERR_INVALID;
    }
    StepState *step_state = external_step ? external_step : scratch<StepState>(state, ScratchStepState);
    uint32_t bucket_ceiling = external_bucket;
    if (!inside_capture) {
        StepState host_step = {};
        ScopedWipe wipe_host_step(host_step);
        host_step.token = device_token_ptr ? 0u : token;
        host_step.position = static_cast<uint32_t>(slot.position);
        host_step.local_context = local_context_at(state, slot.position);
        host_step.page_ordinal = static_cast<uint32_t>(flash422b_logical_ordinal(state, slot.position));
        host_step.physical = physical;
        host_step.within = within;
        host_step.owner = owner ? 1u : 0u;
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(step_state, &host_step, sizeof(host_step),
            cudaMemcpyHostToDevice, state.stream)));
        if (device_token_ptr) {
            flash422b_copy_u32_kernel<<<1, 1, 0, state.stream>>>(
                device_token_ptr, &step_state->token);
            FLASH422B_CHECK(launch_status());
        }
        bucket_ceiling = bucket_for_context(host_step.local_context,
            state.config.max_context);
    } else if (bucket_ceiling == 0u) {
        bucket_ceiling = bucket_for_context(local_context_at(state, slot.position),
            state.config.max_context);
    }
    float *embedded = scratch<float>(state, ScratchEmbeddingFloat);
    embedding_shard_kernel<<<22, 256, 0, state.stream>>>(
        static_cast<const uint16_t *>(embedding->data), &step_state->token, embedded,
        state.config.rank, kLocalVocab, kHidden);
    FLASH422B_CHECK(launch_status());
    float *full = scratch<float>(state, ScratchExtraFloat);
    FLASH422B_CHECK(allreduce_float(state, embedded, full, kHidden));
    uint16_t *input = scratch<uint16_t>(state, ScratchProjBf16);
    if (state.config.rank == 0) {
        uint16_t *embedded_bf16 = scratch<uint16_t>(state, ScratchMtpEmbeddingBf16);
        FLASH422B_CHECK(to_bf16(state, full, embedded_bf16, kHidden));
        FLASH422B_CHECK(rms_bf16(state, state.mtp, embedded_bf16, input,
            1, kHidden, kNormEps, "mtp_norm_e.weight"));
    } else {
        FLASH422B_CHECK(rms_bf16(state, state.mtp, hidden_input,
            input, 1, kHidden, kNormEps, "mtp_norm_h.weight"));
    }
    float *projected = scratch<float>(state, ScratchProjFloat);
    float *residual = scratch<float>(state, ScratchEmbeddingFloat);
    float *update = scratch<float>(state, ScratchUpdateFloat);
    FLASH422B_CHECK(linear(state, state.mtp, input, 1, projected, "mtp_linear.weight"));
    FLASH422B_CHECK(allreduce_float(state, projected, residual, kHidden));
    uint16_t *normed = scratch<uint16_t>(state, ScratchNormedBf16);
    FLASH422B_CHECK(rms_float(state, state.mtp, residual, normed, 1, kHidden, kNormEps,
        "mtp_layers.0.attention_norm.weight"));
    FLASH422B_CHECK(sparse_forward(state, hot, state.mtp, "mtp_layers.0.attention",
        0, true, normed, update, step_state, bucket_ceiling, residual));
    FLASH422B_CHECK(rms_float(state, state.mtp, residual, normed, 1, kHidden, kNormEps,
        "mtp_layers.0.ffn_norm.weight"));
    const float *extra = nullptr;
    FLASH422B_CHECK(moe_forward(state, state.mtp,
        static_cast<const ExpertDevicePtrs *>(state.mtp_experts.ptr),
        "mtp_layers.0", normed, normed, update, &extra));
    flash422b_add2_float_kernel<<<22, 256, 0, state.stream>>>(residual, update, extra, kHidden);
    FLASH422B_CHECK(launch_status());
    uint16_t *lm_hidden = state.mtp_prenorm_hidden
        ? scratch<uint16_t>(state, ScratchMtpHiddenBf16)
        : static_cast<uint16_t *>(hot.draft_hidden.ptr);
    FLASH422B_CHECK(rms_float(state, state.mtp, residual, lm_hidden, 1, kHidden, kNormEps,
        "mtp_norm.weight"));
    if (state.mtp_prenorm_hidden) {
        FLASH422B_CHECK(to_bf16(state, residual,
            static_cast<uint16_t *>(hot.draft_hidden.ptr), kHidden));
    }
    if (!skip_lm_head) {
        float *local_logits = scratch<float>(state, ScratchLocalLogits);
        FLASH422B_CHECK(linear(state, state.core, lm_hidden, 1, local_logits, "output.weight"));
        FLASH422B_CHECK(allgather_float(state, local_logits, kLocalVocab,
            static_cast<float *>(hot.draft_logits.ptr)));
    }
    if (inside_capture) {
        flash422b_bump_page_tokens_step_kernel<<<1, 1, 0, state.stream>>>(
            step_state, static_cast<PageRef *>(hot.device_pages.ptr));
        FLASH422B_CHECK(launch_status());
        ++slot.position;
        return FLASH422B_OK;
    }
    return complete_current(state, slot, hot, owner, physical, within);
}

Flash422bStatus forward_mtp_rows(State &state, BatchItem *items, int rows,
                                 const uint16_t *hidden_inputs,
                                 const uint32_t *patch_tokens_dev = nullptr,
                                 bool skip_lm_head = false,
                                 bool copy_draft_logits = true) {
    if (!items || !hidden_inputs || rows <= 0 || rows > static_cast<int>(kBatchRows) ||
        state.mtp.count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    BatchRow *metadata = next_pinned_batch_rows(state);
    if (!metadata) {
        return FLASH422B_ERR_CUDA;
    }
    uint32_t max_local_ctx = 1u;
    for (int row = 0; row < rows; ++row) {
        BatchItem &item = items[row];
        if (!item.slot || !item.hot || (!patch_tokens_dev && item.row.token >= kVocab) ||
            item.row.position >= state.config.max_context) {
            return FLASH422B_ERR_INVALID;
        }
        for (int prev = 0; prev < row; ++prev) {
            if (items[prev].slot == item.slot || items[prev].hot == item.hot) {
                return FLASH422B_ERR_INVALID;
            }
        }
        metadata[row] = item.row;
        const uint32_t lctx = local_context_at(state, item.row.position);
        if (lctx > max_local_ctx) {
            max_local_ctx = lctx;
        }
    }
    BatchRow *dev_meta = batch<BatchRow>(state, BatchMetadata);
    StepState *dev_steps = batch<StepState>(state, BatchStepStates);
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(dev_meta, metadata,
        static_cast<size_t>(rows) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
    if (patch_tokens_dev) {
        flash422b_patch_batch_tokens_kernel<<<1, static_cast<unsigned int>(rows), 0, state.stream>>>(
            patch_tokens_dev, dev_meta, static_cast<uint32_t>(rows));
        FLASH422B_CHECK(launch_status());
    }
    const uint32_t bucket_ceiling = bucket_for_context(max_local_ctx, state.config.max_context);
    Flash422bTensorDesc *embedding = table_find(state.core, "tok_embeddings.weight");
    if (!embedding || embedding->dtype != FLASH422B_BF16 || embedding->shape_count != 2 ||
        embedding->shape[0] != kLocalVocab || embedding->shape[1] != kHidden) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    const size_t total_hidden = static_cast<size_t>(rows) * kHidden;
    float *embedded = batch<float>(state, BatchProjFloat);
    float *full = batch<float>(state, BatchUpdate);
    static_assert(kHidden % 4u == 0);
    flash422b_embedding_rows_kernel<<<dim3((kHidden + 511u) / 512u, rows), 128, 0, state.stream>>>(
        static_cast<const uint16_t *>(embedding->data), dev_meta,
        embedded, rows, kLocalVocab, kHidden, state.config.rank, dev_steps, state.config.page_tokens,
        state.config.mode == FLASH422B_DCP2);
    FLASH422B_CHECK(launch_status());
    FLASH422B_CHECK(allreduce_float(state, embedded, full, total_hidden));
    uint16_t *normed = batch<uint16_t>(state, BatchNormed);
    if (state.config.rank == 0) {
        uint16_t *embedded_bf16 = batch<uint16_t>(state, BatchProjBf16);
        FLASH422B_CHECK(to_bf16(state, full, embedded_bf16, total_hidden));
        FLASH422B_CHECK(rms_bf16(state, state.mtp, embedded_bf16, normed,
            rows, kHidden, kNormEps, "mtp_norm_e.weight"));
    } else {
        FLASH422B_CHECK(rms_bf16(state, state.mtp, hidden_inputs, normed,
            rows, kHidden, kNormEps, "mtp_norm_h.weight"));
    }
    float *projected = batch<float>(state, BatchProjFloat);
    float *residual = batch<float>(state, BatchStreams);
    float *update = batch<float>(state, BatchUpdate);
    FLASH422B_CHECK(linear(state, state.mtp, normed, rows, projected, "mtp_linear.weight"));
    FLASH422B_CHECK(allreduce_float(state, projected, residual, total_hidden));
    uint16_t *hidden = batch<uint16_t>(state, BatchHidden);
    FLASH422B_CHECK(to_bf16(state, residual, hidden, total_hidden));
    FLASH422B_CHECK(rms_bf16(state, state.mtp, hidden, normed, rows, kHidden, kNormEps,
        "mtp_layers.0.attention_norm.weight"));
    FLASH422B_CHECK(sparse_forward_rows(state, items, rows, state.mtp,
        "mtp_layers.0.attention", 0, true, normed, update, dev_steps, bucket_ceiling, residual));
    FLASH422B_CHECK(rms_float(state, state.mtp, residual, normed, rows, kHidden, kNormEps,
        "mtp_layers.0.ffn_norm.weight"));
    const float *extra = nullptr;
    FLASH422B_CHECK(moe_forward_rows(state, state.mtp,
        static_cast<const ExpertDevicePtrs *>(state.mtp_experts.ptr),
        "mtp_layers.0", normed, normed, rows, update, &extra));
    flash422b_add2_float_kernel<<<(total_hidden + 255u) / 256u, 256, 0, state.stream>>>(
        residual, update, extra, total_hidden);
    FLASH422B_CHECK(launch_status());
    FLASH422B_CHECK(rms_float(state, state.mtp, residual, hidden, rows, kHidden, kNormEps,
        "mtp_norm.weight"));
    const uint16_t *draft_h_src = hidden;
    if (state.mtp_prenorm_hidden) {
        uint16_t *prenorm = batch<uint16_t>(state, BatchShortcut);
        FLASH422B_CHECK(to_bf16(state, residual, prenorm, total_hidden));
        draft_h_src = prenorm;
    }
    for (int row = 0; row < rows; ++row) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(items[row].hot->draft_hidden.ptr,
            draft_h_src + static_cast<size_t>(row) * kHidden,
            kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream)));
    }
    if (!skip_lm_head) {
        float *local_logits = batch<float>(state, BatchLocalLogits);
        float *all_logits = batch<float>(state, BatchLogits);
        FLASH422B_CHECK(linear(state, state.core, hidden, rows, local_logits, "output.weight"));
        FLASH422B_CHECK(allgather_float_rows(state, local_logits, kLocalVocab, rows, all_logits));
        if (copy_draft_logits) {
            for (int row = 0; row < rows; ++row) {
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    items[row].hot->draft_logits.ptr,
                    all_logits + static_cast<size_t>(row) * kVocab,
                    kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
            }
        }
    }
    for (int row = 0; row < rows; ++row) {
        BatchItem &item = items[row];
        FLASH422B_CHECK(complete_current(state, *item.slot, *item.hot, item.row.owner != 0u,
            item.row.physical, item.row.within));
    }
    return FLASH422B_OK;
}

Flash422bStatus refresh_mtp_logits(State &state, HotSlot &hot) {
    Flash422bTensorDesc *output = table_find(state.core, "output.weight");
    if (!output || output->shape_count != 2 || output->shape[0] != kLocalVocab ||
        output->shape[1] != kHidden) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    float *local = scratch<float>(state, ScratchLocalLogits);
    FLASH422B_CHECK(linear(state, state.core, static_cast<const uint16_t *>(hot.target_hidden.ptr),
        1, local, "output.weight"));
    FLASH422B_CHECK(allgather_float(state, local, kLocalVocab,
        static_cast<float *>(hot.current_logits.ptr)));
    FLASH422B_CHECK(linear(state, state.core, static_cast<const uint16_t *>(hot.draft_hidden.ptr),
        1, local, "output.weight"));
    return allgather_float(state, local, kLocalVocab, static_cast<float *>(hot.draft_logits.ptr));
}

Flash422bStatus compute_sequence_lse_fast(State &state, const float *logits,
                                          int vocab, float *out_lse) {
    if (vocab <= 4096) {
        sequence_lse_kernel<<<1, 256, 0, state.stream>>>(logits, vocab, out_lse);
        return launch_status();
    }
    constexpr int kParts = 64;
    float *part_max = scratch<float>(state, ScratchLsePartMax);
    float *part_sum = scratch<float>(state, ScratchLsePartSum);
    float *max_val = scratch<float>(state, ScratchLseMaxVal);
    flash422b_sequence_lse_max_kernel<<<kParts, 256, 0, state.stream>>>(
        logits, vocab, part_max);
    FLASH422B_CHECK(launch_status());
    flash422b_sequence_lse_sum_kernel<<<kParts, 256, 0, state.stream>>>(
        logits, vocab, part_max, kParts, part_sum, max_val);
    FLASH422B_CHECK(launch_status());
    flash422b_sequence_lse_finalize_kernel<<<1, 1, 0, state.stream>>>(
        part_sum, kParts, max_val, out_lse);
    return launch_status();
}

Flash422bStatus sample_distribution_fast(State &state, const float *probabilities,
                                         int vocab, uint64_t seed, uint64_t step,
                                         uint64_t domain, uint32_t *token,
                                         float *logprob) {
    return from_h200(h200_sampling::draw(probabilities, vocab, seed, step, domain,
        scratch<double>(state, ScratchSamplePartSum), scratch<uint32_t>(state, ScratchSamplePartLast),
        token, logprob, state.stream));
}

#include "sample_readback_sm90a.cuh"

Flash422bStatus sample_current(State &state, const float *logits,
                               uint32_t *next_token, float *logprob,
                               bool synchronize_host, bool notify) {
    const SampleOutput<1> sampled{scratch<uint32_t>(state, ScratchCurrent), 1};
    uint32_t *device_token = sampled.tokens;
    float *device_lse = scratch<float>(state, ScratchSequenceLse);
    float *device_logprob = sampled.scores();
    FLASH422B_CHECK(from_h200(h200_argmax(logits, kVocab, device_token, state.stream)));
    FLASH422B_CHECK(compute_sequence_lse_fast(state, logits, static_cast<int>(kVocab), device_lse));
    selected_logprob_kernel<<<1, 1, 0, state.stream>>>(
        logits, device_lse, device_token, kVocab, device_logprob);
    FLASH422B_CHECK(launch_status());
    if (notify && state.config.token_doorbell) {
        token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
            device_token, device_logprob, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    return synchronize_host ? sampled.publish(state, next_token, logprob) : FLASH422B_OK;
}

Flash422bStatus sample_current_configured(State &state, HotSlot &hot,
        const Flash422bSampling &sampling, uint32_t *next_token, float *logprob) {
    if (sampling.retire_draft != 0u || sampling.greedy > 1u ||
        (sampling.mask_words != 0 && !sampling.mask) ||
        (sampling.mask_words == 0 && sampling.mask)) {
        return FLASH422B_ERR_INVALID;
    }
    const float *logits = static_cast<const float *>(hot.current_logits.ptr);
    if (sampling.mask_words != 0) {
        const size_t mask_bytes = sampling.mask_words * sizeof(uint64_t);
        if (sampling.mask_words != kVocab / 64u) {
            return FLASH422B_ERR_INVALID;
        }
        float *masked = scratch<float>(state, ScratchSampleLogits);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(masked, logits,
            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
        uint64_t *device_mask = scratch<uint64_t>(state, ScratchGrammarMask);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_mask, sampling.mask,
            mask_bytes, cudaMemcpyHostToDevice, state.stream)));
        flash422b_apply_grammar_mask_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
            masked, device_mask, sampling.mask_words, kVocab);
        FLASH422B_CHECK(launch_status());
        logits = masked;
    }
    if (sampling.greedy) {
        return sample_current(state, logits, next_token, logprob, true, true);
    }
    float *probabilities = scratch<float>(state, ScratchSampleProbs);
    FLASH422B_CHECK(from_h200(h200_min_p(logits, probabilities, kVocab,
        sampling.temperature, sampling.top_p, sampling.min_p, state.stream)));
    const SampleOutput<1> sampled{scratch<uint32_t>(state, ScratchCurrent), 1};
    uint32_t *device_token = sampled.tokens;
    float *device_logprob = sampled.scores();
    FLASH422B_CHECK(sample_distribution_fast(state, probabilities, static_cast<int>(kVocab),
        sampling.seed, sampling.step, sampling.domain, device_token, device_logprob));
    if (state.config.token_doorbell) {
        token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
            device_token, device_logprob, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    return sampled.publish(state, next_token, logprob);
}

Flash422bStatus sample_rows(State &state, BatchItem *items, int rows, bool notify,
                            bool emitted, uint32_t *next_tokens, float *logprobs) {
    if (!items || rows <= 0 || rows > static_cast<int>(kBatchRows) ||
        (next_tokens == nullptr) != (logprobs == nullptr)) {
        return FLASH422B_ERR_INVALID;
    }
    const SampleOutput<kBatchRows> sampled{batch<uint32_t>(state, BatchSamples), rows};
    uint32_t *device_tokens = sampled.tokens;
    float *device_logprobs = sampled.scores();
    flash422b_sample_rows_kernel<<<rows, 256, 0, state.stream>>>(
        batch<float>(state, BatchLogits), device_tokens, device_logprobs, rows, kVocab);
    FLASH422B_CHECK(launch_status());
    if (notify && state.config.token_doorbell) {
        if ((reinterpret_cast<uintptr_t>(state.config.token_doorbell) & 3u) != 0) {
            return FLASH422B_ERR_INVALID;
        }
        token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
            device_tokens + rows - 1, device_logprobs + rows - 1, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    return sampled.publish(state, next_tokens, logprobs, items, emitted);
}

Flash422bStatus ensure_verification(State &state, size_t sequences, size_t steps) {
    if (!sequences || sequences > state.mtp_max_batch_seqs || steps > state.mtp_step_snap_cap) {
        return FLASH422B_ERR_INVALID;
    }
    const auto stream = reinterpret_cast<CUstream>(state.stream);
    const size_t rollback_bytes = sequences * state.hot[0].l2_arena.bytes;
    const size_t step_bytes = steps * state.recurrent_bytes;
    if (rollback_bytes <= state.rollback_snapshots.bytes &&
        step_bytes <= state.mtp_step_recurrent.bytes) return FLASH422B_OK;
    FLASH422B_CHECK(set_device(state));
    if (!state.rollback_snapshots.ensure(rollback_bytes, stream) ||
        (step_bytes && !state.mtp_step_recurrent.ensure(step_bytes, stream))) {
        return FLASH422B_ERR_CUDA;
    }
    return FLASH422B_OK;
}

uint8_t *rollback_view(State &state, HotSlot &hot, size_t snapshot) {
    return rollback_window(state.rollback_snapshots.ptr, state.rollback_snapshots.bytes,
        hot.l2_arena.bytes, snapshot);
}

Flash422bStatus snapshot_hot(State &state, HotSlot &hot, size_t snapshot) {
    uint8_t *destination = rollback_view(state, hot, snapshot);
    if (!destination) return FLASH422B_ERR_INVALID;
    return cuda_status(cudaMemcpyAsync(destination, hot.l2_arena.ptr,
        hot.l2_arena.bytes, cudaMemcpyDeviceToDevice, state.stream));
}

Flash422bStatus restore_hot(State &state, HotSlot &hot, size_t snapshot) {
    const uint8_t *source = rollback_view(state, hot, snapshot);
    if (!source) return FLASH422B_ERR_INVALID;
    FLASH422B_CHECK(from_h200(h200_gdp_rollback(static_cast<float *>(hot.recurrent.ptr),
        static_cast<uint16_t *>(hot.conv.ptr), reinterpret_cast<const float *>(source),
        reinterpret_cast<const uint16_t *>(source + state.recurrent_bytes),
        state.recurrent_bytes / sizeof(float), state.conv_bytes / sizeof(uint16_t),
        0, state.stream)));
    return cuda_status(cudaMemcpyAsync(hot.streams.ptr,
        source + state.recurrent_bytes + state.conv_bytes,
        hot.streams.bytes + hot.target_hidden.bytes, cudaMemcpyDeviceToDevice, state.stream));
}

Flash422bStatus draft_sample_device(State &state, const float *draft_logits,
                                     const Flash422bSampling *sampling,
                                     const uint64_t *device_mask, size_t mask_words,
                                     uint64_t step_offset, uint32_t *out_token_dev,
                                     float *out_probs_dev) {
    const float *src_logits = draft_logits;
    if (device_mask && mask_words != 0u) {
        float *masked = scratch<float>(state, ScratchDraftLogitsMasked);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(masked, draft_logits,
            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
        flash422b_apply_grammar_mask_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
            masked, device_mask, mask_words, kVocab);
        FLASH422B_CHECK(launch_status());
        src_logits = masked;
    }
    if (!sampling || sampling->greedy) {
        return from_h200(h200_argmax(src_logits, kVocab, out_token_dev, state.stream));
    }
    float *probs = out_probs_dev ? out_probs_dev : scratch<float>(state, ScratchSampleProbs);
    FLASH422B_CHECK(from_h200(h200_min_p(src_logits, probs, kVocab,
        sampling->temperature, sampling->top_p, sampling->min_p, state.stream)));
    return sample_distribution_fast(state, probs, static_cast<int>(kVocab),
        sampling->seed, sampling->step + step_offset, 3003ull, out_token_dev, nullptr);
}

Flash422bStatus draft_sidecar(State &state, Slot &slot, HotSlot &hot,
                              uint32_t token, uint64_t logical_page,
                              const uint16_t *hidden_input,
                              const uint32_t *device_token_ptr = nullptr,
                              bool skip_lm_head = false,
                              bool use_target_hidden = false,
                              uint32_t slot_index = kInvalidIndex) {
    if (state.config.mtp_depth == 0u || state.mtp.count == 0) {
        return FLASH422B_OK;
    }
    bool green_active = false;
    green_active = state.green_ctx_active;
    const bool try_graph = state.mtp_draft_graph_enabled && state.peer_ipc_ready &&
        !green_active && !skip_lm_head && device_token_ptr &&
        slot_index != kInvalidIndex && !state.profile_sparsity;
    if (try_graph) {
        const uint64_t target_position = slot.position;
        slot.position = slot.draft_position;
        uint32_t physical = kInvalidIndex;
        bool owner = false;
        uint32_t within = 0;
        const Flash422bStatus pg_status = current_page(
            state, slot, hot, logical_page, &physical, &owner, &within);
        if (pg_status != FLASH422B_OK) {
            slot.position = target_position;
            return pg_status;
        }
        const uint32_t lctx = local_context_at(state, slot.position);
        const uint32_t bucket_ceiling = bucket_for_context(lctx, state.config.max_context);
        const uint32_t ord = static_cast<uint32_t>(flash422b_logical_ordinal(state, slot.position));
        StepState host_step = {};
        ScopedWipe wipe_host_step(host_step);
        host_step.token = 0u;
        host_step.position = static_cast<uint32_t>(slot.position);
        host_step.local_context = lctx;
        host_step.page_ordinal = ord;
        host_step.physical = physical;
        host_step.within = within;
        host_step.owner = owner ? 1u : 0u;
        StepState *step_state = scratch<StepState>(state, ScratchStepState);
        MtpDraftGraphEntry &g = state.mtp_draft_graphs[use_target_hidden ? 0 : 1];
        const bool match = g.ready && g.exec && g.slot == slot_index &&
            g.hot == slot.hot && g.generation == slot.generation && bucket_ceiling == g.bucket;
        if (!match) {
            if (g.exec) {
                (void)cudaGraphExecDestroy(g.exec);
                g.exec = nullptr;
            }
            if (g.graph) {
                (void)cudaGraphDestroy(g.graph);
                g.graph = nullptr;
            }
            g.ready = false;
            (void)h200_tp2_init_p2p(state.config.rank, state.config.peer);
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(step_state, &host_step,
                sizeof(host_step), cudaMemcpyHostToDevice, state.stream)));
            FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
            Slot pre_slot = slot;
            ScopedWipe wipe_pre_slot(pre_slot);
            const cudaError_t begin_err = cudaStreamBeginCapture(
                state.stream, cudaStreamCaptureModeThreadLocal);
            if (begin_err == cudaSuccess) {
                const Flash422bStatus cap_status = forward_mtp_token(
                    state, slot, hot, 0u, logical_page, hidden_input,
                    nullptr, step_state, bucket_ceiling, true, false);
                cudaGraph_t captured = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(state.stream, &captured);
                slot = pre_slot;
                if (cap_status == FLASH422B_OK && end_err == cudaSuccess && captured) {
                    g.graph = captured;
                    const cudaError_t inst_err = cudaGraphInstantiate(
                        &g.exec, g.graph, nullptr, nullptr, 0);
                    if (inst_err == cudaSuccess) {
                        g.ready = true;
                        g.slot = slot_index;
                        g.hot = slot.hot;
                        g.generation = slot.generation;
                        g.bucket = bucket_ceiling;
                    } else {
                        if (!state.mtp_graph_err_logged) {
                            state.mtp_graph_err_logged = true;
                            std::fprintf(stderr, "FLASH422B_GRAPH_ERR draft_inst=%s\n",
                                cudaGetErrorString(inst_err));
                        }
                        (void)cudaGraphDestroy(g.graph);
                        g.graph = nullptr;
                    }
                } else {
                    if (!state.mtp_graph_err_logged) {
                        state.mtp_graph_err_logged = true;
                        std::fprintf(stderr, "FLASH422B_GRAPH_ERR draft_cap=%d end=%s\n",
                            static_cast<int>(cap_status), cudaGetErrorString(end_err));
                    }
                    if (captured) {
                        (void)cudaGraphDestroy(captured);
                    }
                }
            } else if (!state.mtp_graph_err_logged) {
                state.mtp_graph_err_logged = true;
                std::fprintf(stderr, "FLASH422B_GRAPH_ERR draft_begin=%s\n",
                    cudaGetErrorString(begin_err));
            }
        }
        if (g.ready && g.exec && g.slot == slot_index && g.hot == slot.hot &&
            g.generation == slot.generation && bucket_ceiling == g.bucket) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(step_state, &host_step,
                sizeof(host_step), cudaMemcpyHostToDevice, state.stream)));
            flash422b_copy_u32_kernel<<<1, 1, 0, state.stream>>>(
                device_token_ptr, &step_state->token);
            FLASH422B_CHECK(launch_status());
            const cudaError_t launch_err = cudaGraphLaunch(g.exec, state.stream);
            if (launch_err == cudaSuccess) {
                if (owner) {
                    slot.pages[ord].tokens = std::max(slot.pages[ord].tokens, within + 1u);
                }
                slot.draft_position = slot.position + 1u;
                slot.position = target_position;
                ++state.mtp_draft_graph_hits;
                return FLASH422B_OK;
            }
            slot.position = target_position;
            return cuda_status(launch_err);
        }
        ++state.mtp_draft_graph_misses;
        slot.position = target_position;
    }
    const uint64_t target_position = slot.position;
    slot.position = slot.draft_position;
    const Flash422bStatus status = forward_mtp_token(state, slot, hot, token, logical_page,
        hidden_input, device_token_ptr, nullptr, 0u, false, skip_lm_head);
    if (status == FLASH422B_OK) {
        slot.draft_position = slot.position;
    }
    slot.position = target_position;
    return status;
}

Flash422bStatus flush_pending_bonus(State &state, Slot &slot, HotSlot &hot,
                                    uint64_t logical_page = UINT64_MAX) {
    if (!slot.has_pending_bonus) {
        return FLASH422B_OK;
    }
    const bool owner = state.config.mode != FLASH422B_DCP2 ||
        slot.position % 2u == static_cast<uint64_t>(state.config.rank);
    uint64_t page = logical_page;
    if (owner && page == UINT64_MAX) {
        const uint64_t ordinal = flash422b_logical_ordinal(state, slot.position);
        if (ordinal < slot.page_count && slot.pages[ordinal].physical != kInvalidIndex) {
            page = slot.pages[ordinal].logical;
        } else {
            return FLASH422B_ERR_UNSUPPORTED;
        }
    } else if (!owner) {
        page = 0u;
    }
    const uint32_t bonus = slot.pending_bonus;
    FLASH422B_CHECK(forward_token(state, slot, hot, bonus, page, false, nullptr));
    FLASH422B_CHECK(draft_sidecar(state, slot, hot, bonus, page,
        static_cast<const uint16_t *>(hot.target_hidden.ptr)));
    slot.has_pending_bonus = false;
    slot.pending_bonus = 0u;
    slot.input_token = bonus;
    slot.predicted = bonus;
    slot.predicted_emitted = 0u;
    slot.logits_fresh = true;
    return FLASH422B_OK;
}

Flash422bStatus draft_rows(State &state, BatchItem *items, int rows) {
    if (state.config.mtp_depth == 0u || state.mtp.count == 0) {
        return FLASH422B_OK;
    }
    if (!items || rows <= 0 || rows > static_cast<int>(kBatchRows)) {
        return FLASH422B_ERR_INVALID;
    }
    for (int row = 0; row < rows; ++row) {
        const BatchItem &item = items[row];
        if (!item.slot || !item.hot || item.slot->position != item.row.position + 1u) {
            return FLASH422B_ERR_INVALID;
        }
        if (item.slot->draft_position != item.row.position) {
            return FLASH422B_ERR_UNSUPPORTED;
        }
    }
    for (int row = 0; row < rows; ++row) {
        items[row].slot->position = items[row].row.position;
    }
    const Flash422bStatus status = forward_mtp_rows(state, items, rows,
        batch<uint16_t>(state, BatchTargetHidden), nullptr);
    for (int row = 0; row < rows; ++row) {
        Slot &slot = *items[row].slot;
        if (status == FLASH422B_OK) {
            slot.draft_position = slot.position;
        }
        slot.position = items[row].row.position + 1u;
    }
    return status;
}

}

struct Flash422bEngine {
    flash422b::State state;
};

extern "C" Flash422bStatus flash422b_synchronize(Flash422bEngine *engine) {
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    return flash422b::synchronize(engine->state);
}

extern "C" Flash422bStatus flash422b_create(const Flash422bConfig *config, Flash422bEngine **out) {
    using namespace flash422b;
    if (!config || !out) {
        return FLASH422B_ERR_INVALID;
    }
    *out = nullptr;
    FLASH422B_CHECK(validate_config(*config));
    FLASH422B_CHECK(cuda_status(cudaSetDevice(config->device)));
    cudaDeviceProp properties = {};
    FLASH422B_CHECK(cuda_status(cudaGetDeviceProperties(&properties, config->device)));
    const char *model = properties.name;
    if (strncasecmp(model, "NVIDIA ", 7) == 0) {
        model += 7;
    }
    if (properties.major != 9 || properties.minor != 0 ||
        strncasecmp(model, "H200", 4) != 0 || (model[4] != '\0' && model[4] != ' ')) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    Flash422bEngine *engine = new (std::nothrow) Flash422bEngine();
    if (!engine) {
        return FLASH422B_ERR_CUDA;
    }
    std::memset(&engine->state, 0, sizeof(engine->state));
    State &state = engine->state;
    state.config = *config;
    state.prefill_rows = prefill_limit(std::getenv("FLASH422B_PREFILL_ROWS"),
        config->mode == FLASH422B_TP2);
    if (!state.prefill_rows) {
        delete engine;
        return FLASH422B_ERR_INVALID;
    }
    state.stream = static_cast<cudaStream_t>(config->stream);
    state.max_pages_per_slot = static_cast<uint32_t>(
        (config->max_context + config->page_tokens - 1u) / config->page_tokens);
    state.local_page_tokens = config->page_tokens / (config->mode == FLASH422B_DCP2 ? 2u : 1u);
    state.token_bytes = host_token_row_bytes(*config);
    const uint64_t page_bytes = static_cast<uint64_t>(state.token_bytes) * state.local_page_tokens;
    if (page_bytes > UINT32_MAX) {
        delete engine;
        return FLASH422B_ERR_INVALID;
    }
    state.page_bytes = static_cast<uint32_t>(page_bytes);
    state.persisting_l2_cap_bytes = kDefaultH200PersistingL2CapBytes;
    state.sm_count = properties.multiProcessorCount;
    const char *prof_env = std::getenv("FLASH422B_PROFILE_SPARSITY");
    state.profile_sparsity = prof_env && std::strcmp(prof_env, "1") == 0;
    const char *ovl_env = std::getenv("FLASH422B_SHORTCUT_OVERLAP");
    state.shortcut_overlap_enabled = !(ovl_env && std::strcmp(ovl_env, "0") == 0);
    const char *pref_kb_env = std::getenv("FLASH422B_PREFETCH_KB");
    if (pref_kb_env && std::atoi(pref_kb_env) >= 0) {
        const uint64_t kb = static_cast<uint64_t>(std::atoi(pref_kb_env));
        state.prefetch_bytes_per_expert = static_cast<uint32_t>(
            std::min<uint64_t>(kb * 1024ull, 3584ull * 1536ull / 2ull));
    } else {
        state.prefetch_bytes_per_expert = 524288u;
    }
    const char *pref_w2_env = std::getenv("FLASH422B_PREFETCH_W2");
    state.prefetch_w2 = pref_w2_env && std::strcmp(pref_w2_env, "1") == 0;
    const char *h200_fp8_env = std::getenv("FLASH422B_USE_H200_FP8");
    state.use_h200_fp8 = !(h200_fp8_env && std::strcmp(h200_fp8_env, "0") == 0);
    const char *paged_mqa_env = std::getenv("FLASH422B_SPARSE_MQA_PAGED");
    state.use_sparse_mqa_paged = !(paged_mqa_env && std::strcmp(paged_mqa_env, "0") == 0);
    const char *mtp_pre_env = std::getenv("FLASH422B_MTP_PRENORM_HIDDEN");
    state.mtp_prenorm_hidden = mtp_pre_env && std::strcmp(mtp_pre_env, "1") == 0;
    const char *mtp_seq_env = std::getenv("FLASH422B_MTP_VERIFY_SEQ");
    state.mtp_verify_seq = mtp_seq_env && std::strcmp(mtp_seq_env, "1") == 0;
    const char *mtp_sp_env = std::getenv("FLASH422B_MTP_SINGLE_PASS");
    state.mtp_single_pass = !(mtp_sp_env && std::strcmp(mtp_sp_env, "0") == 0);
    const char *mtp_dg_env = std::getenv("FLASH422B_MTP_DRAFT_GRAPH");
    state.mtp_draft_graph_enabled = !(mtp_dg_env && std::strcmp(mtp_dg_env, "0") == 0);
    const char *pdl_env = std::getenv("FLASH422B_PDL");
    state.pdl_enabled = pdl_env && std::strcmp(pdl_env, "1") == 0;
    const char *fused_w1_env = std::getenv("FLASH422B_FUSED_W1");
    state.fused_w1 = !(fused_w1_env && std::strcmp(fused_w1_env, "0") == 0);
    const char *fused_row_w2_env = std::getenv("FLASH422B_FUSED_ROW_W2");
    state.fused_row_w2 = !(fused_row_w2_env && std::strcmp(fused_row_w2_env, "0") == 0);
    const char *moe_wgmma_env = std::getenv("FLASH422B_MOE_WGMMA");
    state.moe_wgmma_enabled = !(moe_wgmma_env && std::strcmp(moe_wgmma_env, "0") == 0);
    state.moe_wgmma_min_rows = 64;
    const char *moe_wgmma_min_env = std::getenv("FLASH422B_MOE_WGMMA_MIN_ROWS");
    if (moe_wgmma_min_env && moe_wgmma_min_env[0] != '\0') {
        const long parsed = std::strtol(moe_wgmma_min_env, nullptr, 10);
        if (parsed >= 1l && parsed <= 256l) {
            state.moe_wgmma_min_rows = static_cast<int>(parsed);
        }
    }
    const char *mtp_bsp_env = std::getenv("FLASH422B_MTP_BATCH_SINGLE_PASS");
    state.mtp_batch_single_pass = !(mtp_bsp_env && std::strcmp(mtp_bsp_env, "0") == 0);
    const char *batch_g_env = std::getenv("FLASH422B_BATCH_GRAPHS");
    state.batch_graphs_policy.configure(batch_g_env, config->mode == FLASH422B_TP2);
    parse_blocks(state);
    Flash422bStatus status = FLASH422B_OK;
    int least_prio = 0;
    int greatest_prio = 0;
    const bool have_prio = cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess;
    if (!state.stream) {
        const cudaError_t s_err = have_prio
            ? cudaStreamCreateWithPriority(&state.stream, cudaStreamNonBlocking, greatest_prio)
            : cudaStreamCreateWithFlags(&state.stream, cudaStreamNonBlocking);
        status = cuda_status(s_err);
        state.own_stream = true;
    }
    if (status == FLASH422B_OK) status = cuda_status(cudaDeviceGetLimit(&state.previous_l2_limit,
        cudaLimitPersistingL2CacheSize));
    if (status == FLASH422B_OK) {
        const uint64_t physical_budget = config->physical_l2_bytes / 4u * 3u +
            (config->physical_l2_bytes % 4u) * 3u / 4u;
        const uint64_t requested = std::min<uint64_t>(
            std::min<uint64_t>(config->persisting_l2_max_bytes, physical_budget),
            state.persisting_l2_cap_bytes);
        if (requested == 0) {
            status = FLASH422B_ERR_INVALID;
        } else {
            status = cuda_status(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                static_cast<size_t>(requested)));
            state.l2_changed = status == FLASH422B_OK;
        }
    }
    if (status == FLASH422B_OK) {
        status = initialize_tp2_collective(state);
    }
    if (status == FLASH422B_OK && config->peer_view.input &&
        !external_view_valid(config->peer_view, config->local_doorbell)) {
        status = FLASH422B_ERR_INVALID;
    }
    if (status == FLASH422B_OK && config->peer_view.input) {
        const cudaError_t peer_status = cudaDeviceEnablePeerAccess(config->peer, 0);
        if (peer_status == cudaErrorPeerAccessAlreadyEnabled) {
            (void)cudaGetLastError();
        } else if (peer_status != cudaSuccess) {
            status = cuda_status(peer_status);
        }
        if (status == FLASH422B_OK) {
            status = from_h200(h200_tp2_init_p2p(config->rank, config->peer));
        }
        if (status == FLASH422B_OK) {
            state.peer_ipc_ready = true;
        }
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.lt_fp8_input, static_cast<size_t>(state.prefill_rows) * 22528u);
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.lt_fp8_scales,
            static_cast<size_t>(state.prefill_rows) * (22528u / 128u) * sizeof(float));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.local_ipc_buf, kPeerExchangeBytes);
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaMemsetAsync(state.local_ipc_buf.ptr, 0,
            kPeerExchangeBytes, state.stream));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.local_ipc_doorbell, sizeof(uint32_t));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaMemsetAsync(state.local_ipc_doorbell.ptr, 0,
            sizeof(uint32_t), state.stream));
    }
    if (status == FLASH422B_OK) {
        status = from_h200(h200_tp2_alloc_barriers(&state.p2p_barriers));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaEventCreateWithFlags(&state.green_sync_event,
            cudaEventDisableTiming));
    }
    if (status == FLASH422B_OK) {
        const cudaError_t sc_err = have_prio
            ? cudaStreamCreateWithPriority(&state.shortcut_stream, cudaStreamNonBlocking, greatest_prio)
            : cudaStreamCreateWithFlags(&state.shortcut_stream, cudaStreamNonBlocking);
        status = cuda_status(sc_err);
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaEventCreateWithFlags(&state.shortcut_start_event,
            cudaEventDisableTiming));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaEventCreateWithFlags(&state.shortcut_done_event,
            cudaEventDisableTiming));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.shortcut_proj, 1536u * sizeof(float));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.shortcut_fp8_input, kHidden);
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.shortcut_fp8_scales, (kHidden / 128u) * sizeof(float));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.fp8_split_partials, kFp8SplitPartialsCap * sizeof(float));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.topk_batch_indices,
            static_cast<size_t>(kBatchRows) * static_cast<size_t>(kAttentionTopk) * sizeof(uint32_t));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.topk_batch_scores,
            static_cast<size_t>(kBatchRows) * static_cast<size_t>(kAttentionTopk) * sizeof(float));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.topk_batch_counts,
            static_cast<size_t>(kPrefillRows) * sizeof(int));
    }
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.topk_batch_contexts,
            static_cast<size_t>(kPrefillRows) * sizeof(uint32_t));
    }
    if (status == FLASH422B_OK) {
        state.hot = static_cast<HotSlot *>(std::calloc(config->hot_slots, sizeof(HotSlot)));
        state.slots = static_cast<Slot *>(std::calloc(config->max_virtual_slots, sizeof(Slot)));
        state.free_pages = static_cast<uint32_t *>(std::malloc(config->max_pages * sizeof(uint32_t)));
        state.hot_owner = static_cast<int32_t *>(std::malloc(config->hot_slots * sizeof(int32_t)));
        if (!state.hot || !state.slots || !state.free_pages || !state.hot_owner) {
            status = FLASH422B_ERR_CUDA;
        }
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaHostAlloc(reinterpret_cast<void **>(&state.pinned_batch_rows),
            8u * kPrefillRows * sizeof(BatchRow), cudaHostAllocDefault));
    }
    for (uint32_t index = 0; status == FLASH422B_OK && index < config->max_pages; ++index) {
        state.free_pages[index] = config->max_pages - 1u - index;
    }
    state.free_count = config->max_pages;
    for (uint32_t index = 0; status == FLASH422B_OK && index < config->hot_slots; ++index) {
        state.hot_owner[index] = -1;
    }
    if (status == FLASH422B_OK) status = allocate_hot(state, state.hot[0]);
    for (uint32_t index = 0; status == FLASH422B_OK && index < config->max_virtual_slots; ++index) {
        state.slots[index].hot = kInvalidIndex;
        state.slots[index].pages = static_cast<PageRef *>(std::calloc(state.max_pages_per_slot, sizeof(PageRef)));
        if (!state.slots[index].pages) {
            status = FLASH422B_ERR_CUDA;
        }
    }
    if (status == FLASH422B_OK && !state.page_pool.reserve(
            static_cast<size_t>(state.page_bytes) * config->max_pages, config->device)) {
        status = FLASH422B_ERR_CUDA;
    }
    if (status == FLASH422B_OK) status = allocate_buffer(state.workspace, kWorkspaceBytes);
    if (status == FLASH422B_OK) status = allocate_scratch(state);
    if (status == FLASH422B_OK) {
        const float unit_scale = 1.0f;
        status = cuda_status(cudaMemcpy(scratch<float>(state, ScratchLtUnitScale), &unit_scale,
            sizeof(float), cudaMemcpyHostToDevice));
    }
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaMemsetAsync(
            scratch<unsigned long long>(state, ScratchSparsityCounters), 0,
            6u * sizeof(unsigned long long), state.stream));
    }
    if (status == FLASH422B_OK) status = allocate_batch(state);
    if (status == FLASH422B_OK) {
        status = allocate_buffer(state.gdp_batch, GdpUploads::device_bytes);
        if (status == FLASH422B_OK) status = cuda_status(state.gdp_uploads.initialize());
    }
    if (status == FLASH422B_OK && config->mtp_depth > 0u) {
        const uint32_t max_d = std::min<uint32_t>(config->mtp_depth, 5u);
        const uint32_t max_seqs = std::min(config->hot_slots, config->mtp_max_batch_seqs);
        const uint32_t per_seq_snaps = state.mtp_batch_single_pass
            ? max_d : (max_d > 1u ? (max_d - 1u) : 1u);
        state.mtp_max_batch_seqs = max_seqs;
        state.mtp_draft_probs_cap = std::max<uint32_t>(5u, max_seqs * max_d);
        status = allocate_buffer(state.mtp_draft_probs,
            static_cast<size_t>(state.mtp_draft_probs_cap) * kVocab * sizeof(float));
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_drafts,
                static_cast<size_t>(kBatchRows) * 6u * sizeof(uint32_t));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_flat_drafts,
                static_cast<size_t>(kBatchRows) * sizeof(uint32_t));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_accepted,
                static_cast<size_t>(kBatchRows) * sizeof(int));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_output,
                static_cast<size_t>(kBatchRows) * 6u * sizeof(uint32_t));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_logprobs,
                static_cast<size_t>(kBatchRows) * 6u * sizeof(float));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_batch_gather_offsets,
                7u * static_cast<size_t>(kBatchRows) * sizeof(uint32_t));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_draft_descs,
                5u * static_cast<size_t>(kBatchRows) * sizeof(H200DraftSampleDesc));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_verify_descs,
                static_cast<size_t>(kBatchRows) * sizeof(H200MtpVerifyDesc));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(reinterpret_cast<void **>(&state.pinned_mtp_accepted),
                static_cast<size_t>(kBatchRows) * sizeof(int), cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(reinterpret_cast<void **>(&state.pinned_mtp_output),
                static_cast<size_t>(kBatchRows) * 6u * sizeof(uint32_t), cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(reinterpret_cast<void **>(&state.pinned_mtp_logprobs),
                static_cast<size_t>(kBatchRows) * 6u * sizeof(float), cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(reinterpret_cast<void **>(&state.pinned_mtp_drafts),
                static_cast<size_t>(kBatchRows) * 6u * sizeof(uint32_t), cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(
                reinterpret_cast<void **>(&state.pinned_mtp_gather_offsets),
                7u * static_cast<size_t>(kBatchRows) * sizeof(uint32_t), cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(
                reinterpret_cast<void **>(&state.pinned_mtp_draft_descs),
                5u * static_cast<size_t>(kBatchRows) * sizeof(H200DraftSampleDesc),
                cudaHostAllocDefault));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaHostAlloc(
                reinterpret_cast<void **>(&state.pinned_mtp_verify_descs),
                static_cast<size_t>(kBatchRows) * sizeof(H200MtpVerifyDesc),
                cudaHostAllocDefault));
        }
        state.mtp_step_snap_cap = std::max<uint32_t>(max_d, max_seqs * per_seq_snaps);
        if (status == FLASH422B_OK) {
            if (!state.mtp_step_recurrent.reserve(
                    static_cast<size_t>(state.mtp_step_snap_cap) * state.recurrent_bytes,
                    config->device)) status = FLASH422B_ERR_CUDA;
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_step_conv,
                static_cast<size_t>(state.mtp_step_snap_cap) * state.conv_bytes);
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_step_streams,
                static_cast<size_t>(state.mtp_step_snap_cap) * 3u * kHidden * sizeof(float));
        }
        if (status == FLASH422B_OK) {
            status = allocate_buffer(state.mtp_step_target_hidden,
                static_cast<size_t>(state.mtp_step_snap_cap) * kHidden * sizeof(uint16_t));
        }
    }
    if (status == FLASH422B_OK) {
        state.mtp_max_batch_seqs = std::max(1u, state.mtp_max_batch_seqs);
        if (!state.rollback_snapshots.reserve(state.mtp_max_batch_seqs *
                state.hot[0].l2_arena.bytes, config->device)) status = FLASH422B_ERR_CUDA;
    }
    if (status == FLASH422B_OK && state.hot_owner[0] >= 0) {
        status = set_l2_window(state, state.hot[0]);
    }
    if (status != FLASH422B_OK) {
        (void)destroy_state(state);
        delete engine;
        return status;
    }
    *out = engine;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_destroy(Flash422bEngine *engine) {
    if (!engine) {
        return FLASH422B_OK;
    }
    const Flash422bStatus status = flash422b::destroy_state(engine->state);
    delete engine;
    return status;
}

extern "C" Flash422bStatus flash422b_l2_readback(Flash422bEngine *engine,
        Flash422bL2Readback *out) {
    using namespace flash422b;
    if (!engine || !out) {
        return FLASH422B_ERR_INVALID;
    }
    std::memset(out, 0, sizeof(*out));
    State &state = engine->state;
    FLASH422B_CHECK(set_device(state));
    cudaDeviceProp properties = {};
    FLASH422B_CHECK(cuda_status(cudaGetDeviceProperties(&properties, state.config.device)));
    size_t persisting_limit = 0;
    FLASH422B_CHECK(cuda_status(cudaDeviceGetLimit(&persisting_limit,
        cudaLimitPersistingL2CacheSize)));
    cudaLaunchAttributeValue attribute = {};
    FLASH422B_CHECK(cuda_status(cudaStreamGetAttribute(state.stream,
        cudaStreamAttributeAccessPolicyWindow, &attribute)));
    out->physical_l2_bytes = properties.l2CacheSize;
    out->persisting_l2_limit_bytes = persisting_limit;
    out->access_policy_window_bytes = attribute.accessPolicyWindow.num_bytes;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_set_l2_cap(Flash422bEngine *engine,
        uint64_t persisting_cap_bytes) {
    using namespace flash422b;
    if (!engine || persisting_cap_bytes == 0) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    FLASH422B_CHECK(set_device(state));
    const uint64_t physical_budget = state.config.physical_l2_bytes / 4u * 3u +
        (state.config.physical_l2_bytes % 4u) * 3u / 4u;
    const uint64_t cap = std::min<uint64_t>(
        std::min<uint64_t>(persisting_cap_bytes, physical_budget),
        kDefaultH200PersistingL2CapBytes);
    if (cap == 0) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(cuda_status(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
        static_cast<size_t>(cap))));
    state.l2_changed = true;
    state.persisting_l2_cap_bytes = cap;
    if (state.hot_owner[0] >= 0) {
        return set_l2_window(state, state.hot[0]);
    }
    cudaAccessPolicyWindow window = {};
    window.num_bytes = 0;
    cudaLaunchAttributeValue attribute = {};
    attribute.accessPolicyWindow = window;
    return cuda_status(cudaStreamSetAttribute(state.stream,
        cudaStreamAttributeAccessPolicyWindow, &attribute));
}

extern "C" Flash422bStatus flash422b_export_peer_ipc(Flash422bEngine *engine,
        Flash422bIpcExport *out) {
    using namespace flash422b;
    if (!engine || !out) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!state.local_ipc_buf.ptr || !state.local_ipc_doorbell.ptr) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(set_device(state));
    if (state.local_ipc_buf.bytes < kPeerExchangeBytes) {
        return FLASH422B_ERR_INVALID;
    }
    state.peer_contract = h200_peer::contract(state.config.rank,
        exchange_supported(state.config.device, state.config.peer));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
        static_cast<uint8_t *>(state.local_ipc_buf.ptr) + h200_peer::kHeaderOffset,
        &state.peer_contract, sizeof(state.peer_contract), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    H200IpcHandle data_handle = {};
    H200IpcHandle doorbell_handle = {};
    FLASH422B_CHECK(from_h200(h200_ipc_export(state.local_ipc_buf.ptr, &data_handle)));
    FLASH422B_CHECK(from_h200(h200_ipc_export(state.local_ipc_doorbell.ptr, &doorbell_handle)));
    std::memcpy(out->data_handle, data_handle.bytes, sizeof(out->data_handle));
    std::memcpy(out->doorbell_handle, doorbell_handle.bytes, sizeof(out->doorbell_handle));
    {
        const int slot = state.config.rank & 1;
        std::lock_guard<std::mutex> lock(g_local_ipc_mutex);
        LocalIpcEntry entry = {};
        std::memcpy(entry.data, out->data_handle, sizeof(entry.data));
        std::memcpy(entry.bell, out->doorbell_handle, sizeof(entry.bell));
        entry.bytes = state.local_ipc_buf.bytes;
        entry.contract = state.peer_contract;
        entry.buf = state.local_ipc_buf.ptr;
        entry.doorbell = static_cast<uint32_t *>(state.local_ipc_doorbell.ptr);
        entry.valid = true;
        g_local_ipc_entries[slot] = entry;
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_open_peer_ipc(Flash422bEngine *engine,
        const Flash422bIpcExport *peer_export) {
    using namespace flash422b;
    if (!engine || !peer_export) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!state.local_ipc_buf.ptr || !state.local_ipc_doorbell.ptr) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(set_device(state));
    FLASH422B_CHECK(release_peer_bindings(state));
    H200IpcHandle data_handle = {};
    H200IpcHandle doorbell_handle = {};
    std::memcpy(data_handle.bytes, peer_export->data_handle, sizeof(data_handle.bytes));
    std::memcpy(doorbell_handle.bytes, peer_export->doorbell_handle, sizeof(doorbell_handle.bytes));
    void *peer_input = nullptr;
    void *peer_doorbell = nullptr;
    h200_peer::Contract remote = {};
    size_t available = 0;
    bool same_process = false;
    {
        const int peer_slot = state.config.peer & 1;
        std::lock_guard<std::mutex> lock(g_local_ipc_mutex);
        const LocalIpcEntry &entry = g_local_ipc_entries[peer_slot];
        if (entry.valid && entry.buf && entry.doorbell &&
            std::memcmp(entry.data, peer_export->data_handle, sizeof(entry.data)) == 0 &&
            std::memcmp(entry.bell, peer_export->doorbell_handle, sizeof(entry.bell)) == 0) {
            remote = entry.contract;
            available = entry.bytes;
            peer_input = entry.buf;
            peer_doorbell = entry.doorbell;
            same_process = true;
        }
    }
    Flash422bStatus status = FLASH422B_OK;
    if (!same_process) {
        status = from_h200(h200_ipc_open(&data_handle, &peer_input));
        if (status == FLASH422B_OK) {
            status = from_h200(h200_ipc_open(&doorbell_handle, &peer_doorbell));
            if (status != FLASH422B_OK) {
                (void)cudaIpcCloseMemHandle(peer_input);
            }
        }
    }
    if (status != FLASH422B_OK) {
        return status;
    }
    if (!same_process) {
        state.opened_peer_input = peer_input;
        state.opened_peer_doorbell = static_cast<uint32_t *>(peer_doorbell);
        if (!peer_buffer_covers(peer_input, kPeerExchangeBytes) ||
            !peer_buffer_covers(peer_doorbell, sizeof(uint32_t))) {
            close_opened_peer_ipc(state);
            return FLASH422B_ERR_UNSUPPORTED;
        }
        status = cuda_status(cudaMemcpy(&remote,
            static_cast<const uint8_t *>(peer_input) + h200_peer::kHeaderOffset,
            sizeof(remote), cudaMemcpyDeviceToHost));
        if (status != FLASH422B_OK) {
            close_opened_peer_ipc(state);
            return status;
        }
        available = kPeerExchangeBytes;
    }
    if (!h200_peer::compatible(remote, state.config.peer, available) ||
        !h200_peer::compatible(state.peer_contract, state.config.rank, state.local_ipc_buf.bytes)) {
        close_opened_peer_ipc(state);
        return FLASH422B_ERR_UNSUPPORTED;
    }
    if (state.config.rank == 0) {
        std::fprintf(stderr, "tp2_transport=%s peer_bytes=%u\n",
            state.peer_contract.enabled && remote.enabled ? "striped_fp32" : "nccl",
            kPeerExchangeBytes);
    }
    if (!state.peer_contract.enabled || !remote.enabled) {
        close_opened_peer_ipc(state);
        return state.config.collective ? FLASH422B_OK : FLASH422B_ERR_UNSUPPORTED;
    }
    state.config.peer_view.input = peer_input;
    state.config.peer_view.output = state.local_ipc_buf.ptr;
    state.config.peer_view.doorbell = static_cast<uint32_t *>(peer_doorbell);
    state.config.local_doorbell = static_cast<uint32_t *>(state.local_ipc_doorbell.ptr);
    status = from_h200(h200_tp2_reset_barriers(state.p2p_barriers));
    if (status == FLASH422B_OK) {
        status = from_h200(h200_tp2_init_p2p(state.config.rank, state.config.peer));
    }
    if (status != FLASH422B_OK) {
        close_opened_peer_ipc(state);
        return status;
    }
    state.peer_ipc_ready = true;
    state.peer_exchange_ready = true;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_bind_peer_ipc(Flash422bEngine *engine,
        const Flash422bPeerView *peer_view, uint32_t *local_doorbell) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!peer_view) {
        FLASH422B_CHECK(set_device(state));
        FLASH422B_CHECK(release_peer_bindings(state));
        state.config.local_doorbell = local_doorbell;
        return FLASH422B_OK;
    }
    if (!peer_view->input || !peer_view->output || !peer_view->doorbell || !local_doorbell) {
        return FLASH422B_ERR_INVALID;
    }
    const uintptr_t doorbell_align = reinterpret_cast<uintptr_t>(peer_view->doorbell) |
        reinterpret_cast<uintptr_t>(local_doorbell);
    if ((doorbell_align & 3u) != 0 || peer_view->doorbell == local_doorbell ||
        (reinterpret_cast<uintptr_t>(peer_view->input) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(peer_view->output) & 15u) != 0) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(set_device(state));
    if (!external_view_valid(*peer_view, local_doorbell)) {
        return FLASH422B_ERR_INVALID;
    }
    const cudaError_t peer_status = cudaDeviceEnablePeerAccess(state.config.peer, 0);
    if (peer_status == cudaErrorPeerAccessAlreadyEnabled) {
        (void)cudaGetLastError();
    } else if (peer_status != cudaSuccess) {
        return cuda_status(peer_status);
    }
    FLASH422B_CHECK(from_h200(h200_tp2_init_p2p(state.config.rank, state.config.peer)));
    FLASH422B_CHECK(release_peer_bindings(state));
    state.config.peer_view = *peer_view;
    state.config.local_doorbell = local_doorbell;
    state.peer_ipc_ready = true;
    state.peer_exchange_ready = false;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_set_green_ctx_split(Flash422bEngine *engine,
        uint32_t decode_sm_count, uint32_t prefill_sm_count) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    FLASH422B_CHECK(set_device(state));
    if (decode_sm_count == 0 && prefill_sm_count == 0) {
        destroy_green_ctxs(state);
        return FLASH422B_OK;
    }
    if (decode_sm_count == 0 || prefill_sm_count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    destroy_green_ctxs(state);
    CUdevice cu_dev = 0;
    FLASH422B_CHECK(driver_status(cuInit(0)));
    FLASH422B_CHECK(driver_status(cuDeviceGet(&cu_dev, state.config.device)));
    CUdevResource sm_resource = {};
    FLASH422B_CHECK(driver_status(cuDeviceGetDevResource(cu_dev, &sm_resource,
        CU_DEV_RESOURCE_TYPE_SM)));
    CUdevResource decode_group = {};
    CUdevResource remaining = {};
    unsigned int split_count = 1u;
    Flash422bStatus status = driver_status(cuDevSmResourceSplitByCount(
        &decode_group, &split_count, &sm_resource, &remaining, 0u, decode_sm_count));
    CUdevResource prefill_group = {};
    CUdevResource unused = {};
    if (status == FLASH422B_OK && split_count == 1u) {
        unsigned int prefill_count = 1u;
        status = driver_status(cuDevSmResourceSplitByCount(
            &prefill_group, &prefill_count, &remaining, &unused, 0u, prefill_sm_count));
        if (status == FLASH422B_OK && prefill_count != 1u) {
            status = FLASH422B_ERR_UNSUPPORTED;
        }
    } else if (status == FLASH422B_OK) {
        status = FLASH422B_ERR_UNSUPPORTED;
    }
    CUdevResourceDesc decode_desc = nullptr;
    CUdevResourceDesc prefill_desc = nullptr;
    if (status == FLASH422B_OK) {
        status = driver_status(cuDevResourceGenerateDesc(&decode_desc, &decode_group, 1u));
    }
    if (status == FLASH422B_OK) {
        status = driver_status(cuDevResourceGenerateDesc(&prefill_desc, &prefill_group, 1u));
    }
    if (status == FLASH422B_OK) {
        status = driver_status(cuGreenCtxCreate(&state.decode_green_ctx, decode_desc,
            cu_dev, CU_GREEN_CTX_DEFAULT_STREAM));
    }
    if (status == FLASH422B_OK) {
        status = driver_status(cuGreenCtxCreate(&state.prefill_green_ctx, prefill_desc,
            cu_dev, CU_GREEN_CTX_DEFAULT_STREAM));
    }
    if (status == FLASH422B_OK) {
        status = driver_status(cuGreenCtxStreamCreate(&state.decode_green_stream,
            state.decode_green_ctx, CU_STREAM_NON_BLOCKING, 0));
    }
    if (status == FLASH422B_OK) {
        status = driver_status(cuGreenCtxStreamCreate(&state.prefill_green_stream,
            state.prefill_green_ctx, CU_STREAM_NON_BLOCKING, 0));
    }
    if (status != FLASH422B_OK) {
        destroy_green_ctxs(state);
        return status;
    }
    state.green_ctx_active = true;
    const uint32_t min_sms = std::min(decode_sm_count, prefill_sm_count);
    state.p2p_max_blocks = static_cast<int>(std::min<uint32_t>(min_sms, 64u));
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_decode_graph_capture(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t page, uint64_t generation, uint32_t token) {
    using namespace flash422b;
    if (!engine || token >= kVocab) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    if (slot->position == 0 || slot->predicted_emitted != 1u ||
        state.config.mtp_depth > 0u || !state.gdp_fp32_ready) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    const uint64_t ordinal = flash422b_logical_ordinal(state, slot->position);
    const uint64_t local = state.config.mode == FLASH422B_DCP2 ? slot->position / 2u : slot->position;
    const bool owner = state.config.mode != FLASH422B_DCP2 ||
        slot->position % 2u == static_cast<uint64_t>(state.config.rank);
    if (owner && ordinal >= slot->page_count) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    destroy_decode_graph(state);
    FLASH422B_CHECK(from_h200(h200_sampling_prewarm(static_cast<int>(kVocab), state.stream)));
    if (state.peer_ipc_ready) {
        FLASH422B_CHECK(from_h200(h200_tp2_init_p2p(state.config.rank, state.config.peer)));
    }
    const uint32_t local_ctx = local_context_at(state, slot->position);
    const uint32_t bucket_ceiling = bucket_for_context(local_ctx, state.config.max_context);
    StepState host_step = {};
    ScopedWipe wipe_host_step(host_step);
    host_step.token = token;
    host_step.position = static_cast<uint32_t>(slot->position);
    host_step.local_context = local_ctx;
    host_step.page_ordinal = static_cast<uint32_t>(ordinal);
    host_step.physical = owner ? slot->pages[ordinal].physical : kInvalidIndex;
    host_step.within = static_cast<uint32_t>(local % state.local_page_tokens);
    host_step.owner = owner ? 1u : 0u;
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(scratch<StepState>(state, ScratchStepState),
        &host_step, sizeof(host_step), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    Slot initial_slot = *slot;
    ScopedWipe wipe_initial_slot(initial_slot);
    const PageRef initial_page = owner ? slot->pages[ordinal] : PageRef{};
    Flash422bStatus status = cuda_status(cudaStreamBeginCapture(state.stream,
        cudaStreamCaptureModeThreadLocal));
    if (status == FLASH422B_OK) {
        status = forward_token(state, *slot, *hot, token, page, false, nullptr, true, bucket_ceiling);
        if (status == FLASH422B_OK) {
            status = sample_current(state, static_cast<const float *>(hot->current_logits.ptr),
                nullptr, nullptr, false, false);
        }
        cudaGraph_t captured = nullptr;
        const Flash422bStatus end_status = cuda_status(cudaStreamEndCapture(state.stream, &captured));
        if (status == FLASH422B_OK) {
            status = end_status;
        }
        if (status == FLASH422B_OK) {
            state.decode_graph = captured;
            status = cuda_status(cudaGraphInstantiate(&state.decode_graph_exec,
                state.decode_graph, nullptr, nullptr, 0));
        } else if (captured) {
            (void)cudaGraphDestroy(captured);
        }
    }
    *slot = initial_slot;
    if (owner) {
        slot->pages[ordinal] = initial_page;
    }
    if (status != FLASH422B_OK) {
        destroy_decode_graph(state);
        return status;
    }
    state.decode_graph_ready = true;
    state.decode_graph_slot = slot_index;
    state.decode_graph_hot = slot->hot;
    state.decode_graph_generation = generation;
    state.decode_graph_bucket = bucket_ceiling;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_decode_graph_launch(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t page, uint64_t generation, uint32_t token,
        uint32_t *next_token, float *logprob) {
    using namespace flash422b;
    if (!engine || !next_token || !logprob || token >= kVocab) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!state.decode_graph_ready || !state.decode_graph_exec ||
        state.decode_graph_slot != slot_index ||
        state.decode_graph_generation != generation ||
        state.config.mtp_depth > 0u || state.profile_sparsity) {
        return flash422b_decode(engine, slot_index, page, generation, token, next_token, logprob);
    }
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    const uint32_t local_ctx = local_context_at(state, slot->position);
    if (slot->hot != state.decode_graph_hot || slot->position == 0 ||
        slot->position >= state.config.max_context ||
        slot->predicted_emitted != 1u || slot->predicted != token ||
        bucket_for_context(local_ctx, state.config.max_context) != state.decode_graph_bucket) {
        return flash422b_decode(engine, slot_index, page, generation, token, next_token, logprob);
    }
    uint32_t physical = kInvalidIndex;
    bool owner = false;
    uint32_t within = 0;
    FLASH422B_CHECK(current_page(state, *slot, *hot, page, &physical, &owner, &within));
    const uint64_t ordinal = flash422b_logical_ordinal(state, slot->position);
    StepState host_step = {};
    ScopedWipe wipe_host_step(host_step);
    host_step.token = token;
    host_step.position = static_cast<uint32_t>(slot->position);
    host_step.local_context = local_ctx;
    host_step.page_ordinal = static_cast<uint32_t>(ordinal);
    host_step.physical = physical;
    host_step.within = within;
    host_step.owner = owner ? 1u : 0u;
    StepState *device_step = scratch<StepState>(state, ScratchStepState);
    const SampleOutput<1> sampled{scratch<uint32_t>(state, ScratchCurrent), 1};
    uint32_t *out_token = sampled.tokens;
    float *out_logprob = sampled.scores();
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_step, &host_step, sizeof(host_step),
        cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaGraphLaunch(state.decode_graph_exec, state.stream)));
    if (state.config.token_doorbell) {
        token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
            out_token, out_logprob, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(sampled.publish(state, next_token, logprob));
    if (owner) {
        slot->pages[ordinal].tokens = std::max(slot->pages[ordinal].tokens, within + 1u);
    }
    slot->input_token = token;
    ++slot->position;
    slot->predicted = *next_token;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_bind_rank(Flash422bEngine *engine, const Flash422bRankWeights *weights) {
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(flash422b::set_device(engine->state));
    if (engine->state.core.count) {
        auto &state = engine->state;
        FLASH422B_CHECK(flash422b::cuda_status(cudaStreamSynchronize(state.stream)));
        flash422b::destroy_decode_graph(state);
        flash422b::destroy_mtp_verify_graph(state);
        flash422b::destroy_mtp_draft_graphs(state);
        flash422b::destroy_batch_graphs(state);
    }
    FLASH422B_CHECK(flash422b::replace_table(engine->state.core, weights, flash422b::kCoreEntries,
        engine->state, false, true));
    engine->state.gdp_fp32_ready = false;
    FLASH422B_CHECK(flash422b::build_core_expert_tables(engine->state, engine->state.core));
    return flash422b::build_gdp_fp32_tables(engine->state);
}

extern "C" Flash422bStatus flash422b_bind_mtp(Flash422bEngine *engine, const Flash422bRankWeights *weights) {
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(flash422b::set_device(engine->state));
    FLASH422B_CHECK(flash422b::replace_table(engine->state.mtp, weights, flash422b::kMtpEntries,
        engine->state, false, true));
    if (weights && engine->state.mtp.count > 0) {
        FLASH422B_CHECK(flash422b::build_expert_table(engine->state, engine->state.mtp,
            "mtp_layers.0", engine->state.mtp_experts));
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_bind_vision(Flash422bEngine *engine, const Flash422bRankWeights *weights) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!weights) {
        table_destroy(state.vision);
        state.vision_world_size = 0;
        return free_buffer(state, state.vision_scratch.storage);
    }
    FLASH422B_CHECK(set_device(state));
    FLASH422B_CHECK(replace_table(state.vision, weights, kVisionEntries, state, true));
    state.vision_world_size = weights->world_size;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_bind_token_doorbell(Flash422bEngine *engine, uint32_t *mapped_ptr) {
    if (!engine || (mapped_ptr && (reinterpret_cast<uintptr_t>(mapped_ptr) & 3u) != 0)) {
        return FLASH422B_ERR_INVALID;
    }
    engine->state.config.token_doorbell = mapped_ptr;
    if (mapped_ptr) {
        return flash422b::from_h200(h200_token_doorbell(mapped_ptr, 0, engine->state.stream));
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_scrub_vision(Flash422bEngine *engine) {
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    return flash422b::scrub_vision_state(engine->state);
}

#include "prefill_head_sm90a.cuh"
#include "prefill_batch_sm90a.cuh"

extern "C" Flash422bStatus flash422b_prefill_ex(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint32_t *tokens, size_t token_count, const uint32_t *embedding_positions,
        const uint16_t *embedding_values, size_t embedding_count, uint32_t emit_logits) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    VisionScrubGuard vision_scrub{engine->state};
    if (!pages || page_count == 0 || page_count > engine->state.max_pages_per_slot ||
        !tokens || token_count == 0 || token_count > engine->state.config.max_batch_tokens ||
        embedding_count > token_count ||
        (embedding_count != 0 && (!embedding_positions || !embedding_values)) ||
        (embedding_count == 0 && (embedding_positions || embedding_values))) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    for (size_t index = 0; index < embedding_count; ++index) {
        if (embedding_positions[index] >= token_count ||
            (index != 0 && embedding_positions[index] <= embedding_positions[index - 1u])) {
            return FLASH422B_ERR_INVALID;
        }
    }
    for (size_t index = 0; index < token_count; ++index) {
        if (tokens[index] >= kVocab) {
            return FLASH422B_ERR_INVALID;
        }
    }
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    slot->predicted_emitted = 0;
    slot->has_pending_bonus = false;
    slot->pending_bonus = 0u;
    for (size_t base = 0; base < token_count;) {
        static_assert(kDefaultPrefillRows <= kMaxPatches / 4u);
        const int rows = static_cast<int>(
            prefill_chunk(token_count - base, state.prefill_rows, embedding_count != 0));
        PrefillItems<kPrefillRows> batch_items(static_cast<size_t>(rows));
        BatchItem *items = batch_items.rows;
        FLASH422B_CHECK(fill_prefill_rows(state, slot_index, *slot, *hot, pages, page_count,
            tokens, base, static_cast<size_t>(rows), items));
        const uint32_t *active_positions = nullptr;
        const uint16_t *active_values = nullptr;
        size_t active_count = 0;
        if (embedding_count != 0) {
            const uint32_t *begin = std::lower_bound(embedding_positions,
                embedding_positions + embedding_count, static_cast<uint32_t>(base));
            const uint32_t *end = std::lower_bound(begin, embedding_positions + embedding_count,
                static_cast<uint32_t>(base + static_cast<size_t>(rows)));
            active_count = static_cast<size_t>(end - begin);
            if (active_count > kMaxPatches / 4u) return FLASH422B_ERR_INVALID;
            if (active_count != 0) {
                if (state.vision.count == 0) return FLASH422B_ERR_INVALID;
                FLASH422B_CHECK(set_device(state));
                FLASH422B_CHECK(allocate_vision_scratch(state));
                state.vision_touched = true;
                uint32_t *device_positions = vision_scratch<uint32_t>(state, VisionPositions);
                uint16_t *device_values = vision_scratch<uint16_t>(state, VisionOutput);
                const size_t offset = static_cast<size_t>(begin - embedding_positions);
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_positions, begin,
                    active_count * sizeof(uint32_t), cudaMemcpyHostToDevice, state.stream)));
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_values,
                    embedding_values + offset * kHidden,
                    active_count * kHidden * sizeof(uint16_t), cudaMemcpyHostToDevice, state.stream)));
                FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
                active_positions = device_positions;
                active_values = device_values;
            }
        }
        const bool is_final = base + static_cast<size_t>(rows) == token_count;
        const bool want_logits = is_final && emit_logits != 0u;
        FLASH422B_CHECK(forward_rows(state, items, rows, true, active_positions, active_values,
            active_count, base, nullptr, 0u, false, nullptr, nullptr, nullptr,
            want_logits ? 1 : 0));
        base += static_cast<size_t>(rows);
        if (want_logits) {
            FLASH422B_CHECK(finish_prefill_logits(state, items[rows - 1]));
        } else {
            slot->logits_fresh = false;
            FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
        }
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_prefill(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint32_t *tokens, size_t token_count, const uint32_t *embedding_positions,
        const uint16_t *embedding_values, size_t embedding_count) {
    return flash422b_prefill_ex(engine, slot_index, generation, pages, page_count,
        tokens, token_count, embedding_positions, embedding_values, embedding_count, 1u);
}

static Flash422bStatus advance_pending_token(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t page, uint64_t generation, uint32_t token, bool resume) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, page));
    }
    if (slot->position == 0 || slot->predicted_emitted != 1u || slot->predicted != token) {
        return FLASH422B_ERR_INVALID;
    }
    const bool enabled = state.config.mtp_depth > 0u && state.mtp.count > 0;
    if ((resume && !enabled) || (enabled && slot->draft_position != 0u &&
            slot->draft_position != slot->position)) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(forward_token(state, *slot, *hot, token, page, false, nullptr));
    if (enabled && (resume || slot->draft_position != 0u)) {
        slot->draft_position = slot->position - 1u;
        FLASH422B_CHECK(draft_sidecar(state, *slot, *hot, token, page,
            static_cast<const uint16_t *>(hot->target_hidden.ptr)));
        slot->logits_fresh = true;
    } else {
        slot->logits_fresh = false;
    }
    slot->predicted_emitted = 0;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_advance_token(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t page, uint64_t generation, uint32_t token) {
    return advance_pending_token(engine, slot_index, page, generation, token, false);
}

extern "C" Flash422bStatus flash422b_advance_with_draft(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t page, uint64_t generation, uint32_t token) {
    return advance_pending_token(engine, slot_index, page, generation, token, true);
}

extern "C" Flash422bStatus flash422b_sample_current(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, uint32_t *next_token, float *logprob) {
    using namespace flash422b;
    if (!engine || !next_token || !logprob) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(sample_current(state, static_cast<const float *>(hot->current_logits.ptr),
        next_token, logprob, true, true));
    slot->predicted = *next_token;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_sample_current_with(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, const Flash422bSampling *sampling,
        uint32_t *next_token, float *logprob) {
    using namespace flash422b;
    if (!engine || !sampling || !next_token || !logprob) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(sample_current_configured(state, *hot, *sampling, next_token, logprob));
    slot->logits_fresh = false;
    slot->predicted = *next_token;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_sample_current_partial(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, Flash422bPartialView *partial) {
    using namespace flash422b;
    if (!engine || !partial || !partial->indices || !partial->scores ||
        partial->capacity < kVocab || engine->state.config.mode != FLASH422B_DCP2) {
        return FLASH422B_ERR_INVALID;
    }
    partial->count = 0;
    partial->has_token = 0;
    partial->reserved = 0;
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    if (kVocab <= 4096u) {
        sequence_lse_kernel<<<1, 256, 0, state.stream>>>(
            static_cast<const float *>(hot->current_logits.ptr), kVocab,
            scratch<float>(state, ScratchSequenceLse));
        FLASH422B_CHECK(launch_status());
    } else {
        FLASH422B_CHECK(compute_sequence_lse_fast(state,
            static_cast<const float *>(hot->current_logits.ptr), static_cast<int>(kVocab),
            scratch<float>(state, ScratchSequenceLse)));
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->scores,
        static_cast<const float *>(hot->current_logits.ptr), kVocab * sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&partial->sequence_lse,
        scratch<float>(state, ScratchSequenceLse), sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    if (!std::isfinite(partial->sequence_lse)) {
        return FLASH422B_ERR_CUDA;
    }
    for (uint32_t index = 0; index < kVocab; ++index) {
        partial->indices[index] = index;
        if (!std::isfinite(partial->scores[index])) {
            return FLASH422B_ERR_CUDA;
        }
    }
    partial->count = kVocab;
    partial->heads = 0;
    partial->dim = 0;
    partial->token = 0;
    partial->logprob = 0.0f;
    slot->predicted_emitted = 2;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_sample_host_current_with(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, const float *logits, size_t logit_count,
        const Flash422bSampling *sampling, uint32_t *next_token, float *logprob) {
    using namespace flash422b;
    if (!engine || !logits || logit_count != kVocab || !sampling || !next_token || !logprob) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 2u) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot->current_logits.ptr, logits,
        kVocab * sizeof(float), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(sample_current_configured(state, *hot, *sampling, next_token, logprob));
    slot->logits_fresh = false;
    slot->predicted = *next_token;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_sample_current_partial_with(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, const Flash422bSampling *sampling,
        Flash422bPartialView *partial) {
    using namespace flash422b;
    if (!engine || !sampling || !partial || !partial->indices || !partial->scores ||
        partial->capacity < kVocab || engine->state.config.mode != FLASH422B_DCP2 ||
        sampling->retire_draft != 0u || sampling->greedy > 1u ||
        (sampling->mask_words != 0 && !sampling->mask) ||
        (sampling->mask_words == 0 && sampling->mask)) {
        return FLASH422B_ERR_INVALID;
    }
    partial->count = 0;
    partial->has_token = 0;
    partial->reserved = 0;
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    float *logits = scratch<float>(state, ScratchSampleLogits);
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(logits, hot->current_logits.ptr,
        kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
    if (sampling->mask_words != 0) {
        const size_t mask_bytes = sampling->mask_words * sizeof(uint64_t);
        if (sampling->mask_words != kVocab / 64u) {
            return FLASH422B_ERR_INVALID;
        }
        uint64_t *device_mask = scratch<uint64_t>(state, ScratchGrammarMask);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_mask, sampling->mask,
            mask_bytes, cudaMemcpyHostToDevice, state.stream)));
        flash422b_apply_grammar_mask_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
            logits, device_mask, sampling->mask_words, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(compute_sequence_lse_fast(state, logits, static_cast<int>(kVocab),
        scratch<float>(state, ScratchSequenceLse)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->scores, logits,
        kVocab * sizeof(float), cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&partial->sequence_lse,
        scratch<float>(state, ScratchSequenceLse), sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    if (!std::isfinite(partial->sequence_lse)) {
        return FLASH422B_ERR_CUDA;
    }
    for (uint32_t index = 0; index < kVocab; ++index) {
        partial->indices[index] = index;
        if (std::isnan(partial->scores[index]) ||
            (std::isinf(partial->scores[index]) && partial->scores[index] > 0.0f)) {
            return FLASH422B_ERR_CUDA;
        }
    }
    partial->count = kVocab;
    partial->heads = 0;
    partial->dim = 0;
    partial->token = 0;
    partial->logprob = 0.0f;
    slot->predicted_emitted = 2;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_commit_current(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, uint32_t token, float logprob) {
    using namespace flash422b;
    if (!engine || token >= kVocab || !std::isfinite(logprob)) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    (void)hot;
    if (slot->predicted_emitted != 2u) {
        return FLASH422B_ERR_INVALID;
    }
    slot->predicted = token;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_decode(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t page, uint64_t generation, uint32_t token,
        uint32_t *next_token, float *logprob) {
    if (!engine || !next_token || !logprob) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(flash422b_advance_token(engine, slot_index, page, generation, token));
    return flash422b_sample_current(engine, slot_index, generation, next_token, logprob);
}

extern "C" Flash422bStatus flash422b_decode_batch(Flash422bEngine *engine, const uint32_t *slots,
        const uint64_t *pages, const uint64_t *generations, const uint32_t *tokens,
        size_t count, uint32_t *next_tokens, float *logprobs) {
    using namespace flash422b;
    if (!engine || !slots || !pages || !generations || !tokens || !next_tokens || !logprobs ||
        count == 0 || count > engine->state.config.max_batch_tokens) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    std::vector<uint8_t> seen(state.config.max_virtual_slots, 0);
    for (size_t index = 0; index < count; ++index) {
        const uint32_t slot = slots[index];
        if (slot >= state.config.max_virtual_slots || tokens[index] >= kVocab || seen[slot] != 0 ||
            (state.slots[slot].active && state.slots[slot].generation != generations[index])) {
            return FLASH422B_ERR_INVALID;
        }
        seen[slot] = 1;
    }
    const size_t chunk = std::min(static_cast<size_t>(kBatchRows),
        static_cast<size_t>(state.config.hot_slots));
    for (size_t base = 0; base < count; base += chunk) {
        const int rows = static_cast<int>(std::min(chunk, count - base));
        BatchItem items[kBatchRows];
        ScopedWipe wipe_items(items);
        for (int row = 0; row < rows; ++row) {
            const size_t index = base + row;
            Slot *slot = nullptr;
            HotSlot *hot = nullptr;
            FLASH422B_CHECK(prepare_slot(state, slots[index], generations[index], &slot, &hot));
            if (slot->has_pending_bonus) {
                FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, pages[index]));
            }
            if (slot->position == 0 || slot->predicted_emitted != 1u ||
                slot->predicted != tokens[index]) {
                return FLASH422B_ERR_INVALID;
            }
            items[row].slot = slot;
            items[row].hot = hot;
            items[row].row = BatchRow{};
            items[row].row.position = slot->position;
            items[row].row.logical_page = pages[index];
            items[row].row.token = tokens[index];
            items[row].row.sequence = slots[index];
            uint32_t physical = kInvalidIndex;
            bool owner = false;
            uint32_t within = 0;
            FLASH422B_CHECK(current_page(state, *slot, *hot, pages[index],
                &physical, &owner, &within));
            items[row].row.physical = physical;
            items[row].row.owner = owner ? 1u : 0u;
            items[row].row.within = within;
        }
        FLASH422B_CHECK(run_forward_rows_graphed(state, items, rows, 0u));
        FLASH422B_CHECK(sample_rows(state, items, rows, true, true,
            next_tokens + base, logprobs + base));
        FLASH422B_CHECK(draft_rows(state, items, rows));
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_swap_slot_out(Flash422bEngine *engine, uint32_t slot) {
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    return flash422b::swap_out(engine->state, slot);
}

extern "C" Flash422bStatus flash422b_swap_slot_in(Flash422bEngine *engine, uint32_t slot, uint32_t hot_slot) {
    using namespace flash422b;
    if (!engine || hot_slot >= engine->state.config.hot_slots) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    const int32_t owner = state.hot_owner[hot_slot];
    if (owner >= 0 && static_cast<uint32_t>(owner) != slot) {
        FLASH422B_CHECK(swap_out(state, static_cast<uint32_t>(owner)));
    }
    return swap_in(state, slot, hot_slot);
}

namespace flash422b {

Flash422bStatus validate_scrub_group(const State &state, const uint32_t *slot_indices,
        const uint64_t *generations, size_t count) {
    if (!slot_indices || !generations || !count || count > state.config.max_virtual_slots ||
        state.config.max_virtual_slots > 4096) return FLASH422B_ERR_INVALID;
    uint64_t seen[64]{};
    ScopedWipe wipe_seen(seen);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t index = slot_indices[i];
        if (index >= state.config.max_virtual_slots) return FLASH422B_ERR_INVALID;
        const uint64_t bit = 1ull << (index & 63u);
        if (seen[index / 64u] & bit) return FLASH422B_ERR_INVALID;
        seen[index / 64u] |= bit;
        const Slot &slot = state.slots[index];
        if ((slot.active && slot.generation != generations[i]) || slot.page_count > state.max_pages_per_slot ||
            (slot.hot != kInvalidIndex && (slot.hot >= state.config.hot_slots ||
                state.hot_owner[slot.hot] != static_cast<int32_t>(index)))) return FLASH422B_ERR_INVALID;
        for (uint32_t page = 0; page < slot.page_count; ++page) {
            const uint32_t physical = slot.pages[page].physical;
            if (physical != kInvalidIndex && physical >= state.config.max_pages) return FLASH422B_ERR_INVALID;
        }
    }
    return FLASH422B_OK;
}

}

extern "C" Flash422bStatus flash422b_scrub_slot(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation) {
    return flash422b_scrub_slots(engine, &slot_index, &generation, 1);
}

extern "C" Flash422bStatus flash422b_scrub_slots(Flash422bEngine *engine, const uint32_t *slot_indices,
        const uint64_t *generations, size_t count) {
    using namespace flash422b;
    if (!engine) return FLASH422B_ERR_INVALID;
    State &state = engine->state;
    FLASH422B_CHECK(validate_scrub_group(state, slot_indices, generations, count));
    FLASH422B_CHECK(set_device(state));
    for (size_t i = 0; i < count; ++i) {
        invalidate_batch_graphs_for_slot(state, slot_indices[i]);
    }
    FLASH422B_CHECK(from_h200(h200_gemm::scrub_stream(state.stream, false)));
    if (state.shortcut_stream) {
        FLASH422B_CHECK(from_h200(h200_gemm::scrub_stream(state.shortcut_stream, false)));
    }
    for (auto stream : {state.decode_green_stream, state.prefill_green_stream}) {
        if (stream) {
            FLASH422B_CHECK(from_h200(h200_gemm::scrub_stream(reinterpret_cast<cudaStream_t>(stream), false)));
        }
    }
    state.fp8_cache_src = nullptr;
    std::vector<H200BufferView> views;
    const auto add_buffer = [&views](const auto &buffer) {
        if (buffer.ptr && buffer.bytes != 0) {
            views.push_back(H200BufferView{buffer.ptr, buffer.bytes});
        }
    };
    const auto add_hot = [&add_buffer](HotSlot &hot) {
        add_buffer(hot.l2_arena);
        add_buffer(hot.device_pages);
    };
    for (size_t i = 0; i < count; ++i) {
        const Slot &slot = state.slots[slot_indices[i]];
        if (slot.hot != kInvalidIndex) add_hot(state.hot[slot.hot]);
    }
    for (uint32_t index = 0; index < state.config.hot_slots; ++index) {
        if (state.hot_owner[index] < 0) add_hot(state.hot[index]);
    }
    add_buffer(state.fp8_split_partials);
    add_buffer(state.restore_staging);
    add_buffer(state.mtp_draft_probs);
    add_buffer(state.mtp_batch_drafts);
    add_buffer(state.mtp_batch_flat_drafts);
    add_buffer(state.mtp_batch_accepted);
    add_buffer(state.mtp_batch_output);
    add_buffer(state.mtp_batch_logprobs);
    add_buffer(state.mtp_batch_gather_offsets);
    add_buffer(state.mtp_draft_descs);
    add_buffer(state.mtp_verify_descs);
    FLASH422B_CHECK(cuda_status(state.gdp_uploads.order_on(state.stream)));
    add_buffer(state.gdp_batch);
    add_buffer(state.rollback_snapshots);
    add_buffer(state.mtp_step_recurrent);
    add_buffer(state.mtp_step_conv);
    add_buffer(state.mtp_step_streams);
    add_buffer(state.mtp_step_target_hidden);
    if (state.local_ipc_buf.ptr) {
        if (state.local_ipc_buf.bytes < h200_peer::kPayloadTailOffset) {
            return FLASH422B_ERR_INVALID;
        }
        const auto payload = h200_peer::peer_payload_views(state.local_ipc_buf.ptr,
            state.local_ipc_buf.bytes);
        views.insert(views.end(), payload.begin(), payload.end());
    }
    add_buffer(state.topk_batch_indices);
    add_buffer(state.topk_batch_scores);
    add_buffer(state.topk_batch_counts);
    add_buffer(state.topk_batch_contexts);
    add_buffer(state.lt_workspace);
    add_buffer(state.lt_fp8_input);
    add_buffer(state.lt_fp8_scales);
    add_buffer(state.shortcut_proj);
    add_buffer(state.shortcut_fp8_input);
    add_buffer(state.shortcut_fp8_scales);
    add_buffer(state.scratch.storage);
    add_buffer(state.workspace);
    add_buffer(state.batch.storage);
    add_buffer(state.vision_scratch.storage);
    for (size_t i = 0; i < count; ++i) {
        const Slot &slot = state.slots[slot_indices[i]];
        for (uint32_t page = 0; page < slot.page_count;) {
            const uint32_t physical = slot.pages[page++].physical;
            if (physical == kInvalidIndex) continue;
            uint32_t run = 1;
            while (page < slot.page_count && slot.pages[page].physical != kInvalidIndex &&
                   slot.pages[page].physical == physical + run) {
                ++run;
                ++page;
            }
            views.push_back(H200BufferView{physical_page(state, physical),
                static_cast<size_t>(run) * state.page_bytes});
        }
    }
    H200BufferView sampler_views[4 * H200_SAMPLING_VIEWS];
    size_t sampler_count = 0;
    const auto add_sampler = [&](void *stream) -> Flash422bStatus {
        if (stream) {
            size_t count = 0;
            FLASH422B_CHECK(from_h200(h200_sampling_views(
                stream, sampler_views + sampler_count, H200_SAMPLING_VIEWS, &count)));
            sampler_count += count;
        }
        return FLASH422B_OK;
    };
    FLASH422B_CHECK(add_sampler(state.stream));
    FLASH422B_CHECK(add_sampler(state.shortcut_stream));
    FLASH422B_CHECK(add_sampler(state.decode_green_stream));
    FLASH422B_CHECK(add_sampler(state.prefill_green_stream));
    views.insert(views.end(), sampler_views, sampler_views + sampler_count);
    FLASH422B_CHECK(from_h200(h200_zdr_scrub(views.data(), views.size(), state.stream)));
    FLASH422B_CHECK(cuda_status(state.gdp_uploads.readback(state.gdp_batch.ptr, state.stream)));
    const float unit_scale = 1.0f;
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(scratch<float>(state, ScratchLtUnitScale),
        &unit_scale, sizeof(unit_scale), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    Flash422bStatus first = state.gdp_uploads.clear(secure_zero, true) ? FLASH422B_OK : FLASH422B_ERR_CUDA;
    for (size_t i = 0; i < count; ++i) {
        Slot &slot = state.slots[slot_indices[i]];
        if (slot.host_ptr) record_error(free_host_slot(state, slot), first);
    }
    if (state.pinned_restore_buf.ptr) {
        secure_zero(state.pinned_restore_buf.ptr, state.pinned_restore_buf.bytes);
    }
    if (state.pinned_mtp_draft_descs) {
        secure_zero(state.pinned_mtp_draft_descs, 5u * kBatchRows * sizeof(H200DraftSampleDesc));
    }
    if (state.pinned_mtp_verify_descs) {
        secure_zero(state.pinned_mtp_verify_descs, kBatchRows * sizeof(H200MtpVerifyDesc));
    }
    if (state.pinned_batch_rows) {
        secure_zero(state.pinned_batch_rows, 8u * kPrefillRows * sizeof(BatchRow));
    }
    if (state.pinned_mtp_accepted) {
        secure_zero(state.pinned_mtp_accepted, kBatchRows * sizeof(int));
    }
    if (state.pinned_mtp_output) {
        secure_zero(state.pinned_mtp_output, kBatchRows * 6u * sizeof(uint32_t));
    }
    if (state.pinned_mtp_logprobs) {
        secure_zero(state.pinned_mtp_logprobs, kBatchRows * 6u * sizeof(float));
    }
    if (state.pinned_mtp_drafts) {
        secure_zero(state.pinned_mtp_drafts, kBatchRows * 6u * sizeof(uint32_t));
    }
    if (state.pinned_mtp_gather_offsets) {
        secure_zero(state.pinned_mtp_gather_offsets, 7u * kBatchRows * sizeof(uint32_t));
    }
    for (size_t i = 0; i < count; ++i) {
        const uint32_t slot_index = slot_indices[i];
        Slot &slot = state.slots[slot_index];
        if (state.decode_graph_ready && state.decode_graph_slot == slot_index) {
            destroy_decode_graph(state);
        }
        if (state.mtp_verify_graph_ready && state.mtp_verify_graph_slot == slot_index) {
            destroy_mtp_verify_graph(state);
        }
        if (state.mtp_draft_graphs[0].slot == slot_index ||
            state.mtp_draft_graphs[1].slot == slot_index) {
            destroy_mtp_draft_graphs(state);
        }
        for (uint32_t page = 0; page < slot.page_count; ++page) {
            const uint32_t physical = slot.pages[page].physical;
            if (physical == kInvalidIndex) {
                continue;
            }
            const Flash422bStatus status = release_physical(state, physical, true);
            if (status == FLASH422B_OK) {
                slot.pages[page].physical = kInvalidIndex;
                slot.pages[page].tokens = 0;
            }
            record_error(status, first);
        }
    }
    if (first != FLASH422B_OK) {
        return first;
    }
    for (size_t i = 0; i < count; ++i) {
        Slot &slot = state.slots[slot_indices[i]];
        if (slot.hot != kInvalidIndex) {
            state.hot_owner[slot.hot] = -1;
        }
        for (uint32_t page = 0; page < state.max_pages_per_slot; ++page) {
            slot.pages[page].physical = kInvalidIndex;
            slot.pages[page].tokens = 0;
        }
        slot.hot = kInvalidIndex;
        slot.active = 0;
        slot.generation = 0;
        slot.position = 0;
        slot.draft_position = 0;
        slot.page_count = 0;
        slot.predicted = 0;
        slot.draft_predicted = 0;
        slot.pending_bonus = 0;
        slot.input_token = 0;
        slot.predicted_emitted = 0;
        slot.last_used = 0;
        slot.logits_fresh = false;
        slot.has_pending_bonus = false;
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_decode_partial(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t page, uint64_t generation, uint32_t token, Flash422bPartialView *partial) {
    using namespace flash422b;
    if (!engine || !partial || (partial->indices == nullptr) != (partial->scores == nullptr) ||
        (partial->capacity != 0 && !partial->indices) ||
        (partial->output && (!partial->max_logits || !partial->log_sum_exps))) {
        return FLASH422B_ERR_INVALID;
    }
    partial->has_token = 0;
    partial->reserved = 0;
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, page));
    }
    if (slot->position == 0 || slot->predicted_emitted != 1u || slot->predicted != token) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(forward_token(state, *slot, *hot, token, page, false, nullptr));
    if (state.config.mtp_depth > 0u && state.mtp.count > 0) {
        if (slot->draft_position == slot->position - 1u) {
            FLASH422B_CHECK(draft_sidecar(state, *slot, *hot, token, page,
                static_cast<const uint16_t *>(hot->target_hidden.ptr)));
            slot->logits_fresh = true;
        } else if (slot->draft_position != 0u) {
            return FLASH422B_ERR_UNSUPPORTED;
        } else {
            slot->logits_fresh = false;
        }
    } else {
        slot->logits_fresh = false;
    }
    uint32_t next = 0;
    float logprob = 0.0f;
    FLASH422B_CHECK(sample_current(state, static_cast<const float *>(hot->current_logits.ptr),
        &next, &logprob, true, false));
    if (next >= kVocab || !std::isfinite(logprob)) {
        return FLASH422B_ERR_CUDA;
    }
    slot->predicted = next;
    uint32_t count = 0;
    if (partial->indices && (state.config.mode == FLASH422B_DCP2 || slot->position > kAttentionTopk)) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&count, scratch<int>(state, ScratchTopkCount),
            sizeof(count), cudaMemcpyDeviceToHost, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
        if (count > kAttentionTopk || count > partial->capacity) {
            return FLASH422B_ERR_INVALID;
        }
    }
    const uint32_t heads = state.config.mode == FLASH422B_DCP2 ? kSparseHeads : kSparseLocalHeads;
    partial->count = count;
    partial->heads = heads;
    partial->dim = kHeadDim;
    if (count > 0u) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->indices,
            scratch<uint32_t>(state, ScratchTopkIndicesA), count * sizeof(uint32_t),
            cudaMemcpyDeviceToHost, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->scores,
            scratch<float>(state, ScratchTopkScoresA), count * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream)));
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&partial->sequence_lse,
        scratch<float>(state, ScratchSequenceLse), sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    if (partial->output) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->output,
            scratch<float>(state, ScratchSparseOutFloat), heads * kHeadDim * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->max_logits,
            scratch<float>(state, ScratchMaxLogits), heads * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(partial->log_sum_exps,
            scratch<float>(state, ScratchLse), heads * sizeof(float),
            cudaMemcpyDeviceToHost, state.stream)));
    }
    const Flash422bStatus status = cuda_status(cudaStreamSynchronize(state.stream));
    if (status == FLASH422B_OK) {
        partial->token = next;
        partial->logprob = logprob;
        partial->has_token = 1;
        slot->predicted_emitted = 1;
    }
    return status;
}

extern "C" Flash422bStatus flash422b_dcp2_logits_combine(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation,
        const float *left_scores, float left_lse,
        const float *right_scores, float right_lse,
        const Flash422bSampling *sampling,
        uint32_t *token_out, float *logprob_out, float *sequence_lse_out) {
    using namespace flash422b;
    if (!engine || !left_scores || !right_scores || !token_out || !logprob_out ||
        !sequence_lse_out || engine->state.config.mode != FLASH422B_DCP2 ||
        !std::isfinite(left_lse) || !std::isfinite(right_lse)) {
        return FLASH422B_ERR_INVALID;
    }
    if (sampling && (sampling->retire_draft != 0u || sampling->greedy > 1u ||
        (sampling->mask_words != 0 && !sampling->mask) ||
        (sampling->mask_words == 0 && sampling->mask) ||
        (sampling->mask_words != 0 && sampling->mask_words != kVocab / 64u))) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot));
    }
    if (slot->position == 0 || slot->predicted_emitted != 2u) {
        return FLASH422B_ERR_INVALID;
    }
    float *left_dev = scratch<float>(state, ScratchSampleLogits);
    float *right_dev = scratch<float>(state, ScratchSampleProbs);
    float *combined_dev = scratch<float>(state, ScratchVerifyLogits);
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(left_dev, left_scores,
        kVocab * sizeof(float), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(right_dev, right_scores,
        kVocab * sizeof(float), cudaMemcpyHostToDevice, state.stream)));
    flash422b_dcp2_combine_logits_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
        left_dev, right_dev, combined_dev, static_cast<int>(kVocab));
    FLASH422B_CHECK(launch_status());
    const SampleOutput<1> sampled{scratch<uint32_t>(state, ScratchCurrent), 1};
    float *device_lse = sampled.lse();
    FLASH422B_CHECK(compute_sequence_lse_fast(state, combined_dev, static_cast<int>(kVocab),
        device_lse));
    if (sampling && sampling->mask_words != 0) {
        uint64_t *device_mask = scratch<uint64_t>(state, ScratchGrammarMask);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_mask, sampling->mask,
            sampling->mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream)));
        flash422b_apply_grammar_mask_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
            combined_dev, device_mask, sampling->mask_words, static_cast<int>(kVocab));
        FLASH422B_CHECK(launch_status());
    }
    uint32_t *device_token = sampled.tokens;
    float *device_logprob = sampled.scores();
    const bool greedy = !sampling || sampling->greedy != 0u;
    if (greedy) {
        FLASH422B_CHECK(from_h200(h200_argmax(combined_dev, static_cast<int>(kVocab),
            device_token, state.stream)));
        FLASH422B_CHECK(compute_sequence_lse_fast(state, combined_dev, static_cast<int>(kVocab),
            scratch<float>(state, ScratchCombinedLse)));
        selected_logprob_kernel<<<1, 1, 0, state.stream>>>(combined_dev,
            scratch<float>(state, ScratchCombinedLse), device_token, kVocab, device_logprob);
        FLASH422B_CHECK(launch_status());
    } else {
        FLASH422B_CHECK(from_h200(h200_min_p(combined_dev, right_dev, static_cast<int>(kVocab),
            sampling->temperature, sampling->top_p, sampling->min_p, state.stream)));
        FLASH422B_CHECK(sample_distribution_fast(state, right_dev, static_cast<int>(kVocab),
            sampling->seed, sampling->step, sampling->domain, device_token, device_logprob));
    }
    if (state.config.token_doorbell) {
        token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
            device_token, device_logprob, kVocab);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(sampled.publish(state, token_out, logprob_out, nullptr, true, sequence_lse_out));
    slot->predicted = *token_out;
    slot->predicted_emitted = 1;
    return FLASH422B_OK;
}

static size_t checkpoint_page_span(const flash422b::State &state,
        const flash422b::PageRef *refs, size_t count, uint32_t &page) {
    size_t tokens = refs[page++].tokens;
    if (!tokens) return 0;
    while (page < count && refs[page - 1u].tokens == state.local_page_tokens &&
           refs[page].tokens && refs[page].physical == refs[page - 1u].physical + 1u) {
        tokens += refs[page++].tokens;
    }
    return tokens * state.token_bytes;
}

static Flash422bStatus checkpoint_commit_hot(flash422b::State &state, flash422b::HotSlot &hot,
        const uint8_t *staging) {
    using namespace flash422b;
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        DeviceBuffer *destination = swap_buffer(hot, buffer);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(destination->ptr, staging,
            destination->bytes, cudaMemcpyDeviceToDevice, state.stream)));
        staging += destination->bytes;
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_snapshot_state(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, uint8_t *out, size_t capacity, size_t *out_bytes) {
    using namespace flash422b;
    if (!engine || !out_bytes || slot_index >= engine->state.config.max_virtual_slots) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot &slot = state.slots[slot_index];
    if (!slot.active || slot.generation != generation || slot.hot == kInvalidIndex ||
        slot.page_count > state.max_pages_per_slot) {
        return FLASH422B_ERR_INVALID;
    }
    HotSlot &hot = state.hot[slot.hot];
    if (slot.has_pending_bonus) {
        FLASH422B_CHECK(set_device(state));
        FLASH422B_CHECK(flush_pending_bonus(state, slot, hot));
    }
    size_t bytes = sizeof(SwapHeader);
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const size_t amount = swap_buffer(hot, buffer)->bytes;
        if (amount > SIZE_MAX - bytes) {
            return FLASH422B_ERR_INVALID;
        }
        bytes += amount;
    }
    if (slot.page_count > (SIZE_MAX - bytes) / sizeof(PageRef)) {
        return FLASH422B_ERR_INVALID;
    }
    bytes += static_cast<size_t>(slot.page_count) * sizeof(PageRef);
    for (uint32_t page = 0; page < slot.page_count; ++page) {
        const PageRef &ref = slot.pages[page];
        if (ref.tokens > state.local_page_tokens ||
            (ref.tokens != 0 && (ref.physical == kInvalidIndex ||
                                 ref.physical >= state.config.max_pages))) {
            return FLASH422B_ERR_INVALID;
        }
        const size_t amount = static_cast<size_t>(ref.tokens) * state.token_bytes;
        if (amount > SIZE_MAX - bytes) {
            return FLASH422B_ERR_INVALID;
        }
        bytes += amount;
    }
    *out_bytes = bytes;
    if (!out && capacity == 0) {
        return FLASH422B_OK;
    }
    if (!out || capacity < bytes) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(set_device(state));
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    header.magic = kSwapMagic;
    header.generation = slot.generation;
    header.position = slot.position;
    header.draft_position = slot.draft_position;
    header.page_count = slot.page_count;
    header.token_bytes = state.token_bytes;
    header.recurrent_bytes = state.recurrent_bytes;
    header.conv_bytes = state.conv_bytes;
    header.rank = state.config.rank;
    header.mode = state.config.mode;
    header.mtp_depth = state.config.mtp_depth;
    header.predicted = slot.predicted;
    header.draft_predicted = slot.draft_predicted;
    header.input_token = slot.input_token;
    header.predicted_emitted = slot.predicted_emitted;
    header.reserved = kSwapVersion | (state.config.page_tokens << 16);
    std::memcpy(out, &header, sizeof(header));
    uint8_t *cursor = out + sizeof(header);
    constexpr size_t stage_bytes = kReadbackWindowBytes / 2u;
    constexpr size_t threshold = kReadbackWindowBytes / 8u;
    auto *window = reserve_pinned_slab(state, state.pinned_restore_buf, kReadbackWindowBytes) == FLASH422B_OK
        ? static_cast<uint8_t *>(state.pinned_restore_buf.ptr) : nullptr;
    uint8_t *previous = nullptr;
    uint8_t *destination = nullptr;
    size_t ready = 0;
    Flash422bStatus status = FLASH422B_OK;
    auto readback = [&](const void *source, size_t amount) {
        if (!window || amount < threshold) {
            status = cuda_status(cudaMemcpyAsync(cursor, source, amount,
                cudaMemcpyDeviceToHost, state.stream));
            if (status == FLASH422B_OK) cursor += amount;
            return;
        }
        auto *src = static_cast<const uint8_t *>(source);
        while (amount) {
            auto *next = previous == window ? window + stage_bytes : window;
            const size_t chunk = std::min(amount, stage_bytes);
            status = cuda_status(cudaMemcpyAsync(next, src, chunk, cudaMemcpyDeviceToHost, state.stream));
            if (status != FLASH422B_OK) return;
            if (ready) std::memcpy(destination, previous, ready);
            status = cuda_status(cudaStreamSynchronize(state.stream));
            if (status != FLASH422B_OK) return;
            previous = next;
            destination = cursor;
            ready = chunk;
            src += chunk;
            cursor += chunk;
            amount -= chunk;
        }
    };
    for (size_t buffer = 0; buffer < kSwapBufferCount && status == FLASH422B_OK; ++buffer) {
        const DeviceBuffer &source = *swap_buffer(hot, buffer);
        readback(source.ptr, source.bytes);
    }
    if (slot.page_count && status == FLASH422B_OK) {
        const size_t refs_bytes = static_cast<size_t>(slot.page_count) * sizeof(PageRef);
        std::memcpy(cursor, slot.pages, refs_bytes);
        cursor += refs_bytes;
        for (uint32_t page = 0; page < slot.page_count && status == FLASH422B_OK;) {
            const auto physical = slot.pages[page].physical;
            const size_t length = checkpoint_page_span(state, slot.pages, slot.page_count, page);
            if (length) readback(physical_page(state, physical), length);
        }
    }
    record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
    if (status == FLASH422B_OK) {
        if (cursor != out + bytes) return FLASH422B_ERR_INVALID;
        if (ready) std::memcpy(destination, previous, ready);
    }
    return status;
}

extern "C" Flash422bStatus flash422b_restore_state(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint8_t *data, size_t bytes) {
    using namespace flash422b;
    if (!engine || !data || bytes < sizeof(SwapHeader) ||
        slot_index >= engine->state.config.max_virtual_slots ||
        (page_count != 0 && !pages)) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kSwapMagic || header.generation == 0u ||
        header.page_count != page_count || header.predicted_emitted > 2u ||
        header.position > state.config.max_context ||
        header.draft_position > state.config.max_context ||
        header.token_bytes != state.token_bytes || header.recurrent_bytes != state.recurrent_bytes ||
        header.conv_bytes != state.conv_bytes ||
        header.rank != static_cast<uint32_t>(state.config.rank) ||
        header.mode != state.config.mode || header.mtp_depth != state.config.mtp_depth ||
        header.page_count > state.max_pages_per_slot ||
        header.reserved != (kSwapVersion | (state.config.page_tokens << 16))) {
        return FLASH422B_ERR_INVALID;
    }
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    size_t persistent_bytes = sizeof(SwapHeader);
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const size_t amount = swap_buffer(*hot, buffer)->bytes;
        if (amount > SIZE_MAX - persistent_bytes) {
            return FLASH422B_ERR_INVALID;
        }
        persistent_bytes += amount;
    }
    if (page_count > (SIZE_MAX - persistent_bytes) / sizeof(PageRef)) {
        return FLASH422B_ERR_INVALID;
    }
    const size_t refs_bytes = page_count * sizeof(PageRef);
    if (persistent_bytes > bytes || refs_bytes > bytes - persistent_bytes) {
        return FLASH422B_ERR_INVALID;
    }
    std::vector<PageRef> refs(page_count);
    if (page_count > 0) {
        std::memcpy(refs.data(), data + persistent_bytes, refs_bytes);
    }
    size_t expected = persistent_bytes + refs_bytes;
    std::unordered_set<uint64_t> seen_pages;
    seen_pages.reserve(page_count * 2u + 1u);
    uint64_t total_ref_tokens = 0;
    for (size_t page = 0; page < page_count; ++page) {
        if (refs[page].tokens > state.local_page_tokens ||
            refs[page].generation != header.generation ||
            (page + 1u < page_count && refs[page].tokens != state.local_page_tokens)) {
            return FLASH422B_ERR_INVALID;
        }
        if (!seen_pages.insert(pages[page]).second) {
            return FLASH422B_ERR_INVALID;
        }
        total_ref_tokens += refs[page].tokens;
        const size_t amount = static_cast<size_t>(refs[page].tokens) * state.token_bytes;
        if (amount > SIZE_MAX - expected) {
            return FLASH422B_ERR_INVALID;
        }
        expected += amount;
    }
    if (expected != bytes || total_ref_tokens > static_cast<uint64_t>(page_count) * state.local_page_tokens) {
        return FLASH422B_ERR_INVALID;
    }
    if (page_count > state.free_count) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    FLASH422B_CHECK(set_device(state));
    const size_t hot_bytes = persistent_bytes - sizeof(SwapHeader);
    if (refs_bytes > hot->device_pages.bytes || refs_bytes > SIZE_MAX - hot_bytes) {
        return FLASH422B_ERR_INVALID;
    }
    std::vector<uint32_t> staged_pages;
    staged_pages.reserve(page_count);
    Flash422bStatus status = FLASH422B_OK;
    for (size_t page = 0; page < page_count; ++page) {
        uint32_t physical = kInvalidIndex;
        status = allocate_physical(state, &physical);
        if (status != FLASH422B_OK) {
            for (uint32_t allocated : staged_pages) {
                record_error(release_physical(state, allocated), status);
            }
            return status;
        }
        staged_pages.push_back(physical);
        refs[page].logical = pages[page];
        refs[page].generation = generation;
        refs[page].physical = physical;
    }
    status = reserve_buffer(state, state.restore_staging, hot_bytes + refs_bytes);
    if (status == FLASH422B_OK) {
        auto *staging = static_cast<uint8_t *>(state.restore_staging.ptr);
        status = cuda_status(cudaMemcpyAsync(staging, data + sizeof(SwapHeader), hot_bytes,
            cudaMemcpyHostToDevice, state.stream));
        if (status == FLASH422B_OK && refs_bytes) {
            status = cuda_status(cudaMemcpyAsync(staging + hot_bytes, refs.data(), refs_bytes,
                cudaMemcpyHostToDevice, state.stream));
        }
        const uint8_t *cursor = data + persistent_bytes + refs_bytes;
        for (uint32_t page = 0; page < page_count && status == FLASH422B_OK;) {
            const auto physical = refs[page].physical;
            const size_t length = checkpoint_page_span(state, refs.data(), page_count, page);
            if (!length) continue;
            status = cuda_status(cudaMemcpyAsync(physical_page(state, physical), cursor, length,
                cudaMemcpyHostToDevice, state.stream));
            cursor += length;
        }
        if (status == FLASH422B_OK && cursor != data + bytes) status = FLASH422B_ERR_INVALID;
        if (status == FLASH422B_OK) status = checkpoint_commit_hot(state, *hot, staging);
        if (status == FLASH422B_OK && refs_bytes) {
            status = cuda_status(cudaMemcpyAsync(hot->device_pages.ptr, staging + hot_bytes, refs_bytes,
                cudaMemcpyDeviceToDevice, state.stream));
        }
        if (status == FLASH422B_OK && hot->device_pages.bytes > refs_bytes) {
            status = cuda_status(cudaMemsetAsync(static_cast<uint8_t *>(hot->device_pages.ptr) + refs_bytes,
                0, hot->device_pages.bytes - refs_bytes, state.stream));
        }
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
    }
    if (status != FLASH422B_OK) {
        for (uint32_t physical : staged_pages) {
            record_error(release_physical(state, physical), status);
        }
        return status;
    }
    for (uint32_t page = 0; page < slot->page_count; ++page) {
        if (slot->pages[page].physical != kInvalidIndex) {
            record_error(release_physical(state, slot->pages[page].physical), status);
        }
    }
    if (page_count > 0) {
        std::memcpy(slot->pages, refs.data(), refs_bytes);
    }
    for (uint32_t page = static_cast<uint32_t>(page_count); page < state.max_pages_per_slot; ++page) {
        slot->pages[page].physical = kInvalidIndex;
        slot->pages[page].tokens = 0;
    }
    slot->page_count = static_cast<uint32_t>(page_count);
    slot->position = header.position;
    slot->draft_position = header.draft_position;
    slot->predicted = header.predicted;
    slot->draft_predicted = header.draft_predicted;
    slot->pending_bonus = 0u;
    slot->input_token = header.input_token;
    slot->predicted_emitted = header.predicted_emitted;
    slot->logits_fresh = false;
    slot->has_pending_bonus = false;
    if (state.mtp_verify_graph_ready && state.mtp_verify_graph_slot == slot_index) {
        destroy_mtp_verify_graph(state);
    }
    if (state.mtp_draft_graphs[0].slot == slot_index ||
        state.mtp_draft_graphs[1].slot == slot_index) {
        destroy_mtp_draft_graphs(state);
    }
    invalidate_batch_graphs_for_slot(state, slot_index);
    return status;
}

extern "C" Flash422bStatus flash422b_restore_state_resident(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint8_t *data, size_t bytes) {
    using namespace flash422b;
    if (!engine || !data || bytes < sizeof(SwapHeader) ||
        slot_index >= engine->state.config.max_virtual_slots ||
        (page_count != 0 && !pages)) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot &slot = state.slots[slot_index];
    if (!slot.active || slot.generation != generation || slot.hot == kInvalidIndex ||
        slot.page_count < page_count || slot.page_count > state.max_pages_per_slot) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kSwapMagic || header.generation == 0u ||
        header.page_count != page_count || header.predicted_emitted > 2u ||
        header.position > state.config.max_context ||
        header.draft_position > state.config.max_context ||
        header.token_bytes != state.token_bytes || header.recurrent_bytes != state.recurrent_bytes ||
        header.conv_bytes != state.conv_bytes ||
        header.rank != static_cast<uint32_t>(state.config.rank) ||
        header.mode != state.config.mode || header.mtp_depth != state.config.mtp_depth ||
        header.page_count > state.max_pages_per_slot ||
        header.reserved != (kSwapVersion | (state.config.page_tokens << 16))) {
        return FLASH422B_ERR_INVALID;
    }
    HotSlot &hot = state.hot[slot.hot];
    size_t persistent_bytes = sizeof(SwapHeader);
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const size_t amount = swap_buffer(hot, buffer)->bytes;
        if (amount > SIZE_MAX - persistent_bytes) {
            return FLASH422B_ERR_INVALID;
        }
        persistent_bytes += amount;
    }
    if (page_count > (SIZE_MAX - persistent_bytes) / sizeof(PageRef)) {
        return FLASH422B_ERR_INVALID;
    }
    const size_t refs_bytes = page_count * sizeof(PageRef);
    if (persistent_bytes > bytes || refs_bytes > bytes - persistent_bytes) {
        return FLASH422B_ERR_INVALID;
    }
    std::vector<PageRef> refs(page_count);
    if (page_count > 0) {
        std::memcpy(refs.data(), data + persistent_bytes, refs_bytes);
    }
    bool trim = slot.page_count > page_count;
    size_t full_expected = persistent_bytes + refs_bytes;
    for (size_t page = 0; page < page_count; ++page) {
        const PageRef &exp = refs[page];
        if (exp.tokens > state.local_page_tokens ||
            exp.generation != header.generation ||
            (page + 1u < page_count && exp.tokens != state.local_page_tokens)) {
            return FLASH422B_ERR_INVALID;
        }
        const size_t amount = static_cast<size_t>(exp.tokens) * state.token_bytes;
        if (amount > SIZE_MAX - full_expected) {
            return FLASH422B_ERR_INVALID;
        }
        full_expected += amount;
        const PageRef &live = slot.pages[page];
        if (live.physical == kInvalidIndex || live.logical != pages[page] ||
            live.generation != generation || live.tokens < exp.tokens || live.tokens > state.local_page_tokens) {
            return FLASH422B_ERR_UNSUPPORTED;
        }
        trim |= live.tokens > exp.tokens;
    }
    if (bytes != persistent_bytes + refs_bytes && bytes != full_expected) {
        return FLASH422B_ERR_INVALID;
    }
    if (trim) {
        if (header.generation != generation || header.position >= slot.position ||
            state.config.mode != FLASH422B_TP2 || page_count == 0 || state.local_page_tokens == 0 ||
            header.position != (page_count - 1u) * state.local_page_tokens + refs.back().tokens ||
            refs.back().tokens == 0 || slot.page_count > hot.device_pages.bytes / sizeof(PageRef) ||
            slot.page_count - page_count > state.config.max_pages ||
            state.free_count > state.config.max_pages - (slot.page_count - page_count)) {
            return FLASH422B_ERR_UNSUPPORTED;
        }
        std::unordered_set<uint32_t> seen;
        for (uint32_t page = 0; page < slot.page_count; ++page) {
            const PageRef &live = slot.pages[page];
            if (live.generation != generation || live.physical >= state.config.max_pages ||
                !seen.insert(live.physical).second || live.tokens > state.local_page_tokens ||
                (page < page_count && (live.logical != refs[page].logical ||
                    live.physical != refs[page].physical))) {
                return FLASH422B_ERR_UNSUPPORTED;
            }
        }
    }
    FLASH422B_CHECK(set_device(state));
    const size_t hot_bytes = persistent_bytes - sizeof(SwapHeader);
    if (hot_bytes > 0) {
        FLASH422B_CHECK(reserve_buffer(state, state.restore_staging, hot_bytes));
        auto *staging = static_cast<uint8_t *>(state.restore_staging.ptr);
        auto status = cuda_status(cudaMemcpyAsync(staging, data + sizeof(SwapHeader), hot_bytes,
            cudaMemcpyHostToDevice, state.stream));
        if (status == FLASH422B_OK) status = checkpoint_commit_hot(state, hot, staging);
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
        FLASH422B_CHECK(status);
    }
    if (trim) {
        const PageRef &last = refs.back();
        const size_t keep_bytes = static_cast<size_t>(last.tokens) * state.token_bytes;
        const size_t capacity = static_cast<size_t>(state.local_page_tokens) * state.token_bytes;
        auto *device = static_cast<PageRef *>(hot.device_pages.ptr);
        Flash422bStatus status = FLASH422B_OK;
        if (capacity > keep_bytes) {
            status = cuda_status(cudaMemsetAsync(physical_page(state, last.physical) + keep_bytes,
                0, capacity - keep_bytes, state.stream));
        }
        for (size_t page = page_count; page < slot.page_count && status == FLASH422B_OK; ++page) {
            status = cuda_status(cudaMemsetAsync(physical_page(state, slot.pages[page].physical),
                0, capacity, state.stream));
        }
        if (status == FLASH422B_OK && slot.page_count > page_count) {
            status = cuda_status(cudaMemsetAsync(device + page_count, 0,
                (slot.page_count - page_count) * sizeof(PageRef), state.stream));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaMemcpyAsync(device + page_count - 1u, &last, sizeof(PageRef),
                cudaMemcpyHostToDevice, state.stream));
        }
        record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
        FLASH422B_CHECK(status);
        for (size_t page = page_count; page < slot.page_count; ++page) {
            FLASH422B_CHECK(release_physical(state, slot.pages[page].physical, true));
            slot.pages[page] = PageRef{0, 0, kInvalidIndex, 0};
        }
        slot.pages[page_count - 1u] = last;
        slot.page_count = static_cast<uint32_t>(page_count);
    }
    slot.position = header.position;
    slot.draft_position = header.draft_position;
    slot.predicted = header.predicted;
    slot.draft_predicted = header.draft_predicted;
    slot.pending_bonus = 0u;
    slot.input_token = header.input_token;
    slot.predicted_emitted = header.predicted_emitted;
    slot.logits_fresh = false;
    slot.has_pending_bonus = false;
    if (state.mtp_verify_graph_ready && state.mtp_verify_graph_slot == slot_index) {
        destroy_mtp_verify_graph(state);
    }
    if (state.mtp_draft_graphs[0].slot == slot_index ||
        state.mtp_draft_graphs[1].slot == slot_index) {
        destroy_mtp_draft_graphs(state);
    }
    invalidate_batch_graphs_for_slot(state, slot_index);
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_verify_state(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint8_t *data, size_t bytes) {
    using namespace flash422b;
    if (!engine || !data || bytes < sizeof(SwapHeader) ||
        slot_index >= engine->state.config.max_virtual_slots ||
        (page_count != 0 && !pages)) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot &slot = state.slots[slot_index];
    if (!slot.active || slot.generation != generation || slot.hot == kInvalidIndex ||
        slot.page_count != page_count) {
        return FLASH422B_ERR_INVALID;
    }
    if (slot.has_pending_bonus) {
        FLASH422B_CHECK(set_device(state));
        FLASH422B_CHECK(flush_pending_bonus(state, slot, state.hot[slot.hot]));
    }
    SwapHeader header = {};
    ScopedWipe wipe_header(header);
    std::memcpy(&header, data, sizeof(header));
    if (header.magic != kSwapMagic || header.generation == 0u ||
        header.position != slot.position || header.draft_position != slot.draft_position ||
        header.page_count != slot.page_count || header.predicted != slot.predicted ||
        header.draft_predicted != slot.draft_predicted ||
        header.input_token != slot.input_token ||
        header.predicted_emitted != slot.predicted_emitted ||
        header.token_bytes != state.token_bytes || header.recurrent_bytes != state.recurrent_bytes ||
        header.conv_bytes != state.conv_bytes ||
        header.rank != static_cast<uint32_t>(state.config.rank) ||
        header.mode != state.config.mode || header.mtp_depth != state.config.mtp_depth ||
        header.reserved != (kSwapVersion | (state.config.page_tokens << 16))) {
        return FLASH422B_ERR_INVALID;
    }
    size_t live_bytes = 0;
    FLASH422B_CHECK(flash422b_snapshot_state(engine, slot_index, generation, nullptr, 0, &live_bytes));
    if (live_bytes != bytes) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(set_device(state));
    uint8_t fallback[std::min<size_t>(4096u, kReadbackWindowBytes)];
    const bool pinned = reserve_pinned_slab(state, state.pinned_restore_buf, kReadbackWindowBytes)
        == FLASH422B_OK && state.pinned_restore_buf.ptr;
    struct VerificationWindow {
        uint8_t *ptr;
        size_t capacity;
        size_t touched;
        ~VerificationWindow() {
            if (touched) secure_zero(ptr, touched);
        }
    } window{
        pinned ? static_cast<uint8_t *>(state.pinned_restore_buf.ptr) : fallback,
        pinned ? kReadbackWindowBytes : sizeof(fallback), 0u
    };
    const uint8_t *cursor = data + sizeof(SwapHeader);
    auto compare = [&](const void *source, size_t remaining) -> Flash422bStatus {
        auto *src = static_cast<const uint8_t *>(source);
        while (remaining) {
            const size_t chunk = std::min(window.capacity, remaining);
            window.touched = std::max(window.touched, chunk);
            auto status = cuda_status(cudaMemcpyAsync(window.ptr, src, chunk,
                cudaMemcpyDeviceToHost, state.stream));
            record_error(cuda_status(cudaStreamSynchronize(state.stream)), status);
            if (status != FLASH422B_OK) return status;
            if (std::memcmp(window.ptr, cursor, chunk) != 0) return FLASH422B_ERR_INVALID;
            cursor += chunk;
            src += chunk;
            remaining -= chunk;
        }
        return FLASH422B_OK;
    };
    HotSlot &hot = state.hot[slot.hot];
    for (size_t buffer = 0; buffer < kSwapBufferCount; ++buffer) {
        const DeviceBuffer &source = *swap_buffer(hot, buffer);
        FLASH422B_CHECK(compare(source.ptr, source.bytes));
    }
    for (size_t page = 0; page < page_count; ++page) {
        PageRef expected_ref = {};
        std::memcpy(&expected_ref, cursor, sizeof(PageRef));
        cursor += sizeof(PageRef);
        const PageRef &actual_ref = slot.pages[page];
        if (actual_ref.logical != pages[page] ||
            actual_ref.generation != slot.generation ||
            expected_ref.generation != header.generation ||
            actual_ref.tokens != expected_ref.tokens) {
            return FLASH422B_ERR_INVALID;
        }
    }
    for (uint32_t page = 0; page < slot.page_count;) {
        const auto physical = slot.pages[page].physical;
        const size_t length = checkpoint_page_span(state, slot.pages, slot.page_count, page);
        if (length) FLASH422B_CHECK(compare(physical_page(state, physical), length));
    }
    return cursor == data + bytes ? FLASH422B_OK : FLASH422B_ERR_INVALID;
}

namespace flash422b {

uint64_t owned_prefix(const State &state, uint64_t position) {
    if (state.config.mode != FLASH422B_DCP2) {
        return position;
    }
    return (position + (state.config.rank == 0 ? 1u : 0u)) / 2u;
}

uint32_t page_prefix_tokens(const State &state, uint64_t local, uint64_t page) {
    const uint64_t start = page * state.local_page_tokens;
    if (local <= start) {
        return 0;
    }
    return static_cast<uint32_t>(std::min<uint64_t>(local - start, state.local_page_tokens));
}

struct MtpWork {
    uint32_t drafts[5] = {};
    uint32_t output[6] = {};
    float logprobs[6] = {};
    int accepted = 0;
};

bool validate_mtp_pages(State &state, Slot &slot) {
    const uint64_t local = owned_prefix(state, slot.position);
    const uint64_t required = flash422b_local_ordinal(state, local + state.local_page_tokens - 1u);
    return required <= slot.page_count && required <= state.max_pages_per_slot;
}

Flash422bStatus rollback_mtp(State &state, Slot &slot, HotSlot &hot, const Slot &initial_slot,
                             const std::vector<PageRef> &initial_pages,
                             const std::vector<uint32_t> &initial_free,
                             uint64_t initial, uint64_t maximum, size_t snapshot = 0) {
    const uint8_t *saved = rollback_view(state, hot, snapshot);
    if (!saved) return FLASH422B_ERR_INVALID;
    Flash422bStatus first = FLASH422B_OK;
    const uint64_t tail_start = owned_prefix(state, initial);
    const uint64_t tail_end = owned_prefix(state, maximum);
    for (uint32_t page = 0; page < slot.page_count; ++page) {
        const uint32_t physical = slot.pages[page].physical;
        if (physical == kInvalidIndex) {
            continue;
        }
        if (page >= initial_slot.page_count) {
            record_error(cuda_status(cudaMemsetAsync(physical_page(state, physical), 0,
                state.page_bytes, state.stream)), first);
            continue;
        }
        const uint64_t page_start = static_cast<uint64_t>(page) * state.local_page_tokens;
        const uint64_t page_end = page_start + state.local_page_tokens;
        const uint64_t begin = std::max(tail_start, page_start);
        const uint64_t end = std::min(tail_end, page_end);
        if (begin < end) {
            record_error(cuda_status(cudaMemsetAsync(physical_page(state, physical) +
                static_cast<size_t>(begin - page_start) * state.token_bytes, 0,
                static_cast<size_t>(end - begin) * state.token_bytes, state.stream)), first);
        }
    }
    if (initial_free.size() > state.config.max_pages ||
        initial_pages.size() > state.max_pages_per_slot) {
        return FLASH422B_ERR_INVALID;
    }
    if (!initial_free.empty()) {
        std::memcpy(state.free_pages, initial_free.data(),
            initial_free.size() * sizeof(uint32_t));
    }
    state.free_count = static_cast<uint32_t>(initial_free.size());
    if (!initial_pages.empty()) {
        std::memcpy(slot.pages, initial_pages.data(),
            initial_pages.size() * sizeof(PageRef));
    }
    slot.position = initial_slot.position;
    slot.draft_position = initial_slot.draft_position;
    slot.last_used = initial_slot.last_used;
    slot.predicted = initial_slot.predicted;
    slot.draft_predicted = initial_slot.draft_predicted;
    slot.pending_bonus = initial_slot.pending_bonus;
    slot.has_pending_bonus = initial_slot.has_pending_bonus;
    slot.input_token = initial_slot.input_token;
    slot.predicted_emitted = initial_slot.predicted_emitted;
    slot.page_count = initial_slot.page_count;
    slot.logits_fresh = initial_slot.logits_fresh;
    record_error(cuda_status(cudaMemcpyAsync(hot.l2_arena.ptr, saved,
        hot.l2_arena.bytes, cudaMemcpyDeviceToDevice, state.stream)), first);
    record_error(cuda_status(cudaMemsetAsync(hot.device_pages.ptr, 0,
        hot.device_pages.bytes, state.stream)), first);
    if (slot.page_count != 0) {
        record_error(cuda_status(cudaMemcpyAsync(hot.device_pages.ptr, slot.pages,
            slot.page_count * sizeof(PageRef), cudaMemcpyHostToDevice, state.stream)), first);
    }
    record_error(cuda_status(cudaStreamSynchronize(state.stream)), first);
    return first;
}

Flash422bStatus stage_verify_logits(State &state, const HotSlot &hot, const float *batch_logits,
                                    uint32_t row_base, uint32_t depth) {
    if (depth == 0u || depth > 5u || row_base > kBatchRows - depth) return FLASH422B_ERR_INVALID;
    float *scores = scratch<float>(state, ScratchVerifyLogits);
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(scores, hot.current_logits.ptr, kVocab * sizeof(float),
        cudaMemcpyDeviceToDevice, state.stream)));
    return cuda_status(cudaMemcpyAsync(scores + kVocab,
        batch_logits + static_cast<size_t>(row_base) * kVocab,
        static_cast<size_t>(depth) * kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream));
}

Flash422bStatus valid_sampling(const Flash422bSampling *sampling, bool plain_batch = false) {
    if (!sampling) {
        return FLASH422B_OK;
    }
    if (!sampling->greedy && (!(sampling->temperature > 0.0f) || !std::isfinite(sampling->temperature) ||
        !(sampling->top_p > 0.0f && sampling->top_p <= 1.0f) ||
        !(sampling->min_p >= 0.0f && sampling->min_p <= 1.0f))) {
        return FLASH422B_ERR_INVALID;
    }
    if (sampling->retire_draft > static_cast<uint32_t>(plain_batch) || sampling->greedy > 1u ||
        (sampling->mask_words != 0 && !sampling->mask) ||
        (sampling->mask_words == 0 && sampling->mask) ||
        (sampling->mask_words != 0 && sampling->mask_words != kVocab / 64u)) {
        return FLASH422B_ERR_INVALID;
    }
    return FLASH422B_OK;
}

Flash422bStatus restore_step_snapshot(State &state, HotSlot &hot, uint32_t snap) {
    if (snap >= state.mtp_step_snap_cap) {
        return FLASH422B_ERR_INVALID;
    }
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.recurrent.ptr,
        static_cast<const uint8_t *>(state.mtp_step_recurrent.ptr) +
            static_cast<size_t>(snap) * state.recurrent_bytes,
        state.recurrent_bytes, cudaMemcpyDeviceToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.conv.ptr,
        static_cast<const uint8_t *>(state.mtp_step_conv.ptr) +
            static_cast<size_t>(snap) * state.conv_bytes,
        state.conv_bytes, cudaMemcpyDeviceToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.streams.ptr,
        static_cast<const uint8_t *>(state.mtp_step_streams.ptr) +
            static_cast<size_t>(snap) * 3u * kHidden * sizeof(float),
        3u * kHidden * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
    return cuda_status(cudaMemcpyAsync(hot.target_hidden.ptr,
        static_cast<const uint8_t *>(state.mtp_step_target_hidden.ptr) +
            static_cast<size_t>(snap) * kHidden * sizeof(uint16_t),
        kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream));
}

Flash422bStatus attempt_mtp(State &state, uint32_t slot_index, Slot &slot, HotSlot &hot,
                            const uint64_t *pages, size_t page_count, uint8_t depth,
                            uint64_t initial, const Flash422bSampling *sampling, MtpWork &work) {
    const uint64_t *device_mask = nullptr;
    size_t mask_words = 0;
    if (sampling && sampling->mask_words != 0) {
        if (sampling->mask_words != kVocab / 64u || !sampling->mask) {
            return FLASH422B_ERR_INVALID;
        }
        uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(mask_buf, sampling->mask,
            sampling->mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream)));
        device_mask = mask_buf;
        mask_words = sampling->mask_words;
    }
    const bool use_draft_probs = sampling && !sampling->greedy && state.mtp_draft_probs.ptr;
    float *draft_probs_base = use_draft_probs
        ? static_cast<float *>(state.mtp_draft_probs.ptr) : nullptr;
    uint32_t *draft_tokens_dev = scratch<uint32_t>(state, ScratchDraftTokens);
    FLASH422B_CHECK(draft_sample_device(state,
        static_cast<const float *>(hot.draft_logits.ptr),
        sampling, device_mask, mask_words, 0ull,
        draft_tokens_dev + 0u,
        draft_probs_base ? draft_probs_base : nullptr));
    for (uint32_t step = 1; step <= depth; ++step) {
        const uint64_t position = initial + step - 1u;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(draft_sidecar(state, slot, hot, 0u,
            owner ? pages[ordinal] : 0,
            static_cast<const uint16_t *>(hot.draft_hidden.ptr),
            draft_tokens_dev + (step - 1u)));
        if (step < depth) {
            FLASH422B_CHECK(draft_sample_device(state,
                static_cast<const float *>(hot.draft_logits.ptr),
                sampling, device_mask, mask_words, static_cast<uint64_t>(step),
                draft_tokens_dev + step,
                draft_probs_base ? draft_probs_base + static_cast<size_t>(step) * kVocab : nullptr));
        }
    }
    BatchItem items[kBatchRows];
    ScopedWipe wipe_items(items);
    int32_t step_snaps[kBatchRows];
    for (uint32_t i = 0; i < kBatchRows; ++i) {
        step_snaps[i] = -1;
    }
    BatchRow *meta = next_pinned_batch_rows(state);
    uint32_t max_local_ctx = 1u;
    uint64_t prev_ordinal = UINT64_MAX;
    uint32_t pending_in_page = 0;
    for (uint32_t step = 0; step < depth; ++step) {
        const uint64_t position = initial + step;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        uint32_t pending = 0;
        if (owner) {
            if (ordinal == prev_ordinal) {
                ++pending_in_page;
            } else {
                prev_ordinal = ordinal;
                pending_in_page = 0;
            }
            pending = pending_in_page;
        }
        uint32_t physical = kInvalidIndex;
        bool is_owner = false;
        uint32_t within = 0;
        FLASH422B_CHECK(page_at(state, slot, hot, position, owner ? pages[ordinal] : 0,
            &physical, &is_owner, &within, pending));
        items[step].slot = &slot;
        items[step].hot = &hot;
        items[step].row = BatchRow{};
        items[step].row.position = position;
        items[step].row.logical_page = owner ? pages[ordinal] : 0;
        items[step].row.physical = physical;
        items[step].row.within = within;
        items[step].row.token = 0u;
        items[step].row.sequence = 0;
        items[step].row.time = step;
        items[step].row.owner = is_owner ? 1u : 0u;
        if (step + 1u < depth && step < state.mtp_step_snap_cap) {
            step_snaps[step] = static_cast<int32_t>(step);
        }
        if (meta) {
            meta[step] = items[step].row;
        }
        const uint32_t lctx = local_context_at(state, position);
        if (lctx > max_local_ctx) {
            max_local_ctx = lctx;
        }
    }
    const uint32_t bucket_ceiling = bucket_for_context(max_local_ctx, state.config.max_context);
    float *verify_dst = scratch<float>(state, ScratchVerifyLogits) + kVocab;
    bool ran_verify_graph = false;
    if (state.mtp_verify_seq) {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.drafts, draft_tokens_dev,
            depth * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream)));
        FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
        for (uint32_t step = 0; step < depth; ++step) {
            if (work.drafts[step] >= kVocab) {
                return FLASH422B_ERR_CUDA;
            }
            FLASH422B_CHECK(forward_token(state, slot, hot, work.drafts[step],
                items[step].row.logical_page, false, verify_dst + static_cast<size_t>(step) * kVocab));
            if (step + 1u < depth && step < state.mtp_step_snap_cap) {
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    static_cast<uint8_t *>(state.mtp_step_recurrent.ptr) +
                        static_cast<size_t>(step) * state.recurrent_bytes,
                    hot.recurrent.ptr, state.recurrent_bytes, cudaMemcpyDeviceToDevice, state.stream)));
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    static_cast<uint8_t *>(state.mtp_step_conv.ptr) +
                        static_cast<size_t>(step) * state.conv_bytes,
                    hot.conv.ptr, state.conv_bytes, cudaMemcpyDeviceToDevice, state.stream)));
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    static_cast<uint8_t *>(state.mtp_step_streams.ptr) +
                        static_cast<size_t>(step) * 3u * kHidden * sizeof(float),
                    hot.streams.ptr, 3u * kHidden * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(
                    static_cast<uint8_t *>(state.mtp_step_target_hidden.ptr) +
                        static_cast<size_t>(step) * kHidden * sizeof(uint16_t),
                    hot.target_hidden.ptr, kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream)));
            }
        }
        ran_verify_graph = true;
    }
    if (!ran_verify_graph && !state.profile_sparsity && meta) {
        StepState *device_steps = batch<StepState>(state, BatchStepStates);
        const bool match = state.mtp_verify_graph_ready && state.mtp_verify_graph_exec &&
            state.mtp_verify_graph_slot == slot_index &&
            state.mtp_verify_graph_hot == slot.hot &&
            state.mtp_verify_graph_generation == slot.generation &&
            state.mtp_verify_graph_depth == depth &&
            state.mtp_verify_graph_rows == depth &&
            bucket_ceiling == state.mtp_verify_graph_bucket;
        if (!match) {
            destroy_mtp_verify_graph(state);
            if (state.peer_ipc_ready) {
                (void)h200_tp2_init_p2p(state.config.rank, state.config.peer);
            }
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(batch<BatchRow>(state, BatchMetadata), meta,
                static_cast<size_t>(depth) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
            FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
            Slot pre_slot = slot;
            ScopedWipe wipe_pre_slot(pre_slot);
            const cudaError_t begin_err = cudaStreamBeginCapture(
                state.stream, cudaStreamCaptureModeThreadLocal);
            if (begin_err == cudaSuccess) {
                Flash422bStatus cap_status = forward_rows(state, items, static_cast<int>(depth),
                    false, nullptr, nullptr, 0, 0, device_steps, bucket_ceiling, true,
                    verify_dst, step_snaps, nullptr);
                cudaGraph_t captured = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(state.stream, &captured);
                if (cap_status == FLASH422B_OK && end_err != cudaSuccess) {
                    cap_status = cuda_status(end_err);
                }
                if (cap_status == FLASH422B_OK && captured) {
                    state.mtp_verify_graph = captured;
                    const cudaError_t inst_err = cudaGraphInstantiate(&state.mtp_verify_graph_exec,
                        state.mtp_verify_graph, nullptr, nullptr, 0);
                    cap_status = cuda_status(inst_err);
                    if (inst_err != cudaSuccess && !state.mtp_graph_err_logged) {
                        state.mtp_graph_err_logged = true;
                        std::fprintf(stderr, "FLASH422B_GRAPH_ERR verify_inst=%s\n",
                            cudaGetErrorString(inst_err));
                    }
                } else {
                    if (!state.mtp_graph_err_logged) {
                        state.mtp_graph_err_logged = true;
                        std::fprintf(stderr, "FLASH422B_GRAPH_ERR verify_cap=%d end=%s\n",
                            static_cast<int>(cap_status), cudaGetErrorString(end_err));
                    }
                    if (captured) {
                        (void)cudaGraphDestroy(captured);
                    }
                }
                slot = pre_slot;
                if (cap_status == FLASH422B_OK) {
                    state.mtp_verify_graph_ready = true;
                    state.mtp_verify_graph_slot = slot_index;
                    state.mtp_verify_graph_hot = slot.hot;
                    state.mtp_verify_graph_generation = slot.generation;
                    state.mtp_verify_graph_depth = depth;
                    state.mtp_verify_graph_rows = depth;
                    state.mtp_verify_graph_bucket = bucket_ceiling;
                } else {
                    destroy_mtp_verify_graph(state);
                }
            } else if (!state.mtp_graph_err_logged) {
                state.mtp_graph_err_logged = true;
                std::fprintf(stderr, "FLASH422B_GRAPH_ERR verify_begin=%s\n",
                    cudaGetErrorString(begin_err));
            }
        }
        if (state.mtp_verify_graph_ready && state.mtp_verify_graph_exec &&
            state.mtp_verify_graph_slot == slot_index &&
            state.mtp_verify_graph_hot == slot.hot &&
            state.mtp_verify_graph_generation == slot.generation &&
            state.mtp_verify_graph_depth == depth &&
            state.mtp_verify_graph_rows == depth &&
            bucket_ceiling == state.mtp_verify_graph_bucket) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(batch<BatchRow>(state, BatchMetadata), meta,
                static_cast<size_t>(depth) * sizeof(BatchRow), cudaMemcpyHostToDevice, state.stream)));
            flash422b_patch_batch_tokens_kernel<<<1, depth, 0, state.stream>>>(
                draft_tokens_dev, batch<BatchRow>(state, BatchMetadata), depth);
            FLASH422B_CHECK(launch_status());
            FLASH422B_CHECK(cuda_status(cudaGraphLaunch(state.mtp_verify_graph_exec, state.stream)));
            for (uint32_t step = 0; step < depth; ++step) {
                if (items[step].row.owner != 0u) {
                    const uint64_t ord = flash422b_logical_ordinal(state, items[step].row.position);
                    slot.pages[ord].tokens = std::max(slot.pages[ord].tokens,
                        items[step].row.within + 1u);
                }
                slot.input_token = items[step].row.token;
                ++slot.position;
            }
            ++state.mtp_verify_graph_hits;
            ran_verify_graph = true;
        } else {
            ++state.mtp_verify_graph_misses;
        }
    }
    if (!ran_verify_graph) {
        FLASH422B_CHECK(forward_rows(state, items, static_cast<int>(depth), false,
            nullptr, nullptr, 0, 0, nullptr, 0u, false, verify_dst, step_snaps,
            draft_tokens_dev));
    }
    if (!validate_mtp_pages(state, slot)) {
        return FLASH422B_ERR_INVALID;
    }
    int *device_accepted = scratch<int>(state, ScratchAccepted);
    uint32_t *device_output = scratch<uint32_t>(state, ScratchOutputTokens);
    float *device_logprobs = scratch<float>(state, ScratchLogprobs);
    const float temperature = sampling ? sampling->temperature : 1.0f;
    const float top_p = sampling ? sampling->top_p : 1.0f;
    const float min_p = sampling ? sampling->min_p : 0.005f;
    const int greedy = sampling ? static_cast<int>(sampling->greedy) : 1;
    const uint64_t seed = sampling ? sampling->seed : 0ull;
    const uint64_t step_id = sampling ? sampling->step : 0ull;
    FLASH422B_CHECK(from_h200(h200_mtp_verify_leviathan(
        draft_tokens_dev,
        scratch<float>(state, ScratchVerifyLogits),
        draft_probs_base, device_mask, mask_words, static_cast<int>(depth),
        static_cast<int>(kVocab), temperature, top_p, min_p, greedy,
        seed, step_id, device_accepted, device_output, device_logprobs, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.drafts, draft_tokens_dev,
        depth * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&work.accepted, device_accepted, sizeof(int),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.output, device_output,
        (static_cast<size_t>(depth) + 1u) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.logprobs, device_logprobs,
        (static_cast<size_t>(depth) + 1u) * sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    if (work.accepted < 0 || work.accepted > depth) {
        return FLASH422B_ERR_CUDA;
    }
    for (uint32_t step = 0; step < depth; ++step) {
        if (work.drafts[step] >= kVocab) {
            return FLASH422B_ERR_CUDA;
        }
    }
    for (int index = 0; index <= work.accepted; ++index) {
        if (work.output[index] >= kVocab || !std::isfinite(work.logprobs[index])) {
            return FLASH422B_ERR_CUDA;
        }
    }
    return FLASH422B_OK;
}

Flash422bStatus commit_mtp_state_only(State &state, Slot &slot, HotSlot &hot,
                                      uint8_t depth, uint64_t initial,
                                      int accepted, uint32_t snap_base,
                                      size_t snapshot = 0) {
    if (accepted < 0 || accepted > depth) return FLASH422B_ERR_INVALID;
    const uint64_t maximum = initial + depth + 1u;
    const uint64_t selected = initial + static_cast<uint64_t>(accepted);
    if (accepted != depth) {
        const uint64_t tail_start = owned_prefix(state, selected);
        const uint64_t tail_end = owned_prefix(state, maximum);
        for (uint32_t page = 0; page < slot.page_count && tail_start < tail_end; ++page) {
            const uint32_t physical = slot.pages[page].physical;
            if (physical == kInvalidIndex) {
                continue;
            }
            const uint64_t page_start = static_cast<uint64_t>(page) * state.local_page_tokens;
            const uint64_t page_end = page_start + state.local_page_tokens;
            const uint64_t begin = std::max(tail_start, page_start);
            const uint64_t end = std::min(tail_end, page_end);
            if (begin < end) {
                FLASH422B_CHECK(cuda_status(cudaMemsetAsync(physical_page(state, physical) +
                    static_cast<size_t>(begin - page_start) * state.token_bytes, 0,
                    static_cast<size_t>(end - begin) * state.token_bytes, state.stream)));
            }
        }
        if (accepted == 0) {
            FLASH422B_CHECK(restore_hot(state, hot, snapshot));
        } else {
            FLASH422B_CHECK(restore_step_snapshot(state, hot,
                snap_base + static_cast<uint32_t>(accepted - 1)));
        }
        const uint64_t selected_local = owned_prefix(state, selected);
        const uint32_t keep_pages = static_cast<uint32_t>(flash422b_local_ordinal(state,
            selected_local + state.local_page_tokens - 1u));
        if (keep_pages > slot.page_count || keep_pages > state.max_pages_per_slot) {
            return FLASH422B_ERR_INVALID;
        }
        for (uint32_t page = keep_pages; page < slot.page_count; ++page) {
            if (slot.pages[page].physical != kInvalidIndex) {
                FLASH422B_CHECK(release_physical(state, slot.pages[page].physical));
                slot.pages[page].physical = kInvalidIndex;
                slot.pages[page].tokens = 0;
            }
        }
        for (uint32_t page = 0; page < keep_pages; ++page) {
            slot.pages[page].tokens = page_prefix_tokens(state, selected_local, page);
        }
        slot.page_count = keep_pages;
        FLASH422B_CHECK(cuda_status(cudaMemsetAsync(hot.device_pages.ptr, 0,
            hot.device_pages.bytes, state.stream)));
        if (slot.page_count != 0) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.device_pages.ptr, slot.pages,
                slot.page_count * sizeof(PageRef), cudaMemcpyHostToDevice, state.stream)));
        }
    }
    slot.position = selected;
    slot.draft_position = selected;
    return FLASH422B_OK;
}

Flash422bStatus attempt_mtp_single_pass(State &state, uint32_t slot_index, Slot &slot,
                                        HotSlot &hot, const uint64_t *pages, size_t page_count,
                                        uint8_t depth, uint64_t initial,
                                        const Flash422bSampling *sampling, MtpWork &work) {
    const uint64_t *device_mask = nullptr;
    size_t mask_words = 0;
    if (sampling && sampling->mask_words != 0) {
        if (sampling->mask_words != kVocab / 64u || !sampling->mask) {
            return FLASH422B_ERR_INVALID;
        }
        uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(mask_buf, sampling->mask,
            sampling->mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream)));
        device_mask = mask_buf;
        mask_words = sampling->mask_words;
    }
    const uint32_t bonus_token = slot.pending_bonus;
    if (bonus_token >= kVocab) {
        return FLASH422B_ERR_INVALID;
    }
    uint32_t *verify_tokens_dev = scratch<uint32_t>(state, ScratchDraftTokens);
    if (state.pinned_mtp_drafts) {
        state.pinned_mtp_drafts[0] = bonus_token;
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(verify_tokens_dev, state.pinned_mtp_drafts,
            sizeof(uint32_t), cudaMemcpyHostToDevice, state.stream)));
    } else {
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(verify_tokens_dev, &bonus_token,
            sizeof(uint32_t), cudaMemcpyHostToDevice, state.stream)));
    }
    const bool use_draft_probs = sampling && !sampling->greedy && state.mtp_draft_probs.ptr;
    float *draft_probs_base = use_draft_probs
        ? static_cast<float *>(state.mtp_draft_probs.ptr) : nullptr;
    for (uint32_t step = 0; step < depth; ++step) {
        const uint64_t position = initial + step;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        const uint16_t *hidden_in = step == 0u
            ? static_cast<const uint16_t *>(hot.target_hidden.ptr)
            : static_cast<const uint16_t *>(hot.draft_hidden.ptr);
        FLASH422B_CHECK(draft_sidecar(state, slot, hot, 0u,
            owner ? pages[ordinal] : 0u, hidden_in,
            verify_tokens_dev + step, false, step == 0u, slot_index));
        FLASH422B_CHECK(draft_sample_device(state,
            static_cast<const float *>(hot.draft_logits.ptr),
            sampling, device_mask, mask_words, static_cast<uint64_t>(step),
            verify_tokens_dev + (step + 1u),
            draft_probs_base ? draft_probs_base + static_cast<size_t>(step) * kVocab : nullptr));
    }
    const uint32_t verify_rows = static_cast<uint32_t>(depth) + 1u;
    BatchItem items[kBatchRows];
    ScopedWipe wipe_items(items);
    int32_t step_snaps[kBatchRows];
    for (uint32_t i = 0; i < kBatchRows; ++i) {
        step_snaps[i] = -1;
    }
    BatchRow *meta = next_pinned_batch_rows(state);
    uint32_t max_local_ctx = 1u;
    uint64_t prev_ordinal = UINT64_MAX;
    uint32_t pending_in_page = 0u;
    for (uint32_t row = 0; row < verify_rows; ++row) {
        const uint64_t position = initial + row;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        uint32_t pending = 0u;
        if (owner) {
            if (ordinal == prev_ordinal) {
                ++pending_in_page;
            } else {
                prev_ordinal = ordinal;
                pending_in_page = 0u;
            }
            pending = pending_in_page;
        }
        uint32_t physical = kInvalidIndex;
        bool is_owner = false;
        uint32_t within = 0u;
        FLASH422B_CHECK(page_at(state, slot, hot, position, owner ? pages[ordinal] : 0u,
            &physical, &is_owner, &within, pending));
        items[row].slot = &slot;
        items[row].hot = &hot;
        items[row].row = BatchRow{};
        items[row].row.position = position;
        items[row].row.logical_page = owner ? pages[ordinal] : 0u;
        items[row].row.physical = physical;
        items[row].row.within = within;
        items[row].row.token = 0u;
        items[row].row.sequence = 0u;
        items[row].row.time = row;
        items[row].row.owner = is_owner ? 1u : 0u;
        if (row < depth && row < state.mtp_step_snap_cap) {
            step_snaps[row] = static_cast<int32_t>(row);
        }
        if (meta) {
            meta[row] = items[row].row;
        }
        const uint32_t lctx = local_context_at(state, position);
        if (lctx > max_local_ctx) {
            max_local_ctx = lctx;
        }
    }
    const uint32_t bucket_ceiling = bucket_for_context(max_local_ctx, state.config.max_context);
    float *verify_dst = scratch<float>(state, ScratchVerifyLogits);
    bool ran_verify_graph = false;
    if (!state.profile_sparsity && meta) {
        StepState *device_steps = batch<StepState>(state, BatchStepStates);
        const bool match = state.mtp_verify_graph_ready && state.mtp_verify_graph_exec &&
            state.mtp_verify_graph_slot == slot_index &&
            state.mtp_verify_graph_hot == slot.hot &&
            state.mtp_verify_graph_generation == slot.generation &&
            state.mtp_verify_graph_depth == depth &&
            state.mtp_verify_graph_rows == verify_rows &&
            bucket_ceiling == state.mtp_verify_graph_bucket;
        if (!match) {
            destroy_mtp_verify_graph(state);
            if (state.peer_ipc_ready) {
                (void)h200_tp2_init_p2p(state.config.rank, state.config.peer);
            }
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(batch<BatchRow>(state, BatchMetadata), meta,
                static_cast<size_t>(verify_rows) * sizeof(BatchRow),
                cudaMemcpyHostToDevice, state.stream)));
            FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
            Slot pre_slot = slot;
            ScopedWipe wipe_pre_slot(pre_slot);
            const cudaError_t begin_err = cudaStreamBeginCapture(
                state.stream, cudaStreamCaptureModeThreadLocal);
            if (begin_err == cudaSuccess) {
                Flash422bStatus cap_status = forward_rows(state, items, static_cast<int>(verify_rows),
                    false, nullptr, nullptr, 0, 0, device_steps, bucket_ceiling, true,
                    verify_dst, step_snaps, nullptr);
                cudaGraph_t captured = nullptr;
                const cudaError_t end_err = cudaStreamEndCapture(state.stream, &captured);
                if (cap_status == FLASH422B_OK && end_err != cudaSuccess) {
                    cap_status = cuda_status(end_err);
                }
                if (cap_status == FLASH422B_OK && captured) {
                    state.mtp_verify_graph = captured;
                    const cudaError_t inst_err = cudaGraphInstantiate(&state.mtp_verify_graph_exec,
                        state.mtp_verify_graph, nullptr, nullptr, 0);
                    cap_status = cuda_status(inst_err);
                    if (inst_err != cudaSuccess && !state.mtp_graph_err_logged) {
                        state.mtp_graph_err_logged = true;
                        std::fprintf(stderr, "FLASH422B_GRAPH_ERR sp_verify_inst=%s\n",
                            cudaGetErrorString(inst_err));
                    }
                } else {
                    if (!state.mtp_graph_err_logged) {
                        state.mtp_graph_err_logged = true;
                        std::fprintf(stderr, "FLASH422B_GRAPH_ERR sp_verify_cap=%d end=%s\n",
                            static_cast<int>(cap_status), cudaGetErrorString(end_err));
                    }
                    if (captured) {
                        (void)cudaGraphDestroy(captured);
                    }
                }
                slot = pre_slot;
                if (cap_status == FLASH422B_OK) {
                    state.mtp_verify_graph_ready = true;
                    state.mtp_verify_graph_slot = slot_index;
                    state.mtp_verify_graph_hot = slot.hot;
                    state.mtp_verify_graph_generation = slot.generation;
                    state.mtp_verify_graph_depth = depth;
                    state.mtp_verify_graph_rows = verify_rows;
                    state.mtp_verify_graph_bucket = bucket_ceiling;
                } else {
                    destroy_mtp_verify_graph(state);
                }
            } else if (!state.mtp_graph_err_logged) {
                state.mtp_graph_err_logged = true;
                std::fprintf(stderr, "FLASH422B_GRAPH_ERR sp_verify_begin=%s\n",
                    cudaGetErrorString(begin_err));
            }
        }
        if (state.mtp_verify_graph_ready && state.mtp_verify_graph_exec &&
            state.mtp_verify_graph_slot == slot_index &&
            state.mtp_verify_graph_hot == slot.hot &&
            state.mtp_verify_graph_generation == slot.generation &&
            state.mtp_verify_graph_depth == depth &&
            state.mtp_verify_graph_rows == verify_rows &&
            bucket_ceiling == state.mtp_verify_graph_bucket) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(batch<BatchRow>(state, BatchMetadata), meta,
                static_cast<size_t>(verify_rows) * sizeof(BatchRow),
                cudaMemcpyHostToDevice, state.stream)));
            flash422b_patch_batch_tokens_kernel<<<1, verify_rows, 0, state.stream>>>(
                verify_tokens_dev, batch<BatchRow>(state, BatchMetadata), verify_rows);
            FLASH422B_CHECK(launch_status());
            FLASH422B_CHECK(cuda_status(cudaGraphLaunch(state.mtp_verify_graph_exec, state.stream)));
            for (uint32_t row = 0; row < verify_rows; ++row) {
                if (items[row].row.owner != 0u) {
                    const uint64_t ord = flash422b_logical_ordinal(state, items[row].row.position);
                    slot.pages[ord].tokens = std::max(slot.pages[ord].tokens,
                        items[row].row.within + 1u);
                }
                slot.input_token = items[row].row.token;
                ++slot.position;
            }
            ++state.mtp_verify_graph_hits;
            ran_verify_graph = true;
        } else {
            ++state.mtp_verify_graph_misses;
        }
    }
    if (!ran_verify_graph) {
        FLASH422B_CHECK(forward_rows(state, items, static_cast<int>(verify_rows), false,
            nullptr, nullptr, 0, 0, nullptr, 0u, false, verify_dst, step_snaps,
            verify_tokens_dev));
    }
    if (!validate_mtp_pages(state, slot)) {
        return FLASH422B_ERR_INVALID;
    }
    int *device_accepted = scratch<int>(state, ScratchAccepted);
    uint32_t *device_output = scratch<uint32_t>(state, ScratchOutputTokens);
    float *device_logprobs = scratch<float>(state, ScratchLogprobs);
    const float temperature = sampling ? sampling->temperature : 1.0f;
    const float top_p = sampling ? sampling->top_p : 1.0f;
    const float min_p = sampling ? sampling->min_p : 0.005f;
    const int greedy = sampling ? static_cast<int>(sampling->greedy) : 1;
    const uint64_t seed = sampling ? sampling->seed : 0ull;
    const uint64_t step_id = sampling ? sampling->step : 0ull;
    FLASH422B_CHECK(from_h200(h200_mtp_verify_leviathan(
        verify_tokens_dev + 1u,
        verify_dst,
        draft_probs_base, device_mask, mask_words, static_cast<int>(depth),
        static_cast<int>(kVocab), temperature, top_p, min_p, greedy,
        seed, step_id, device_accepted, device_output, device_logprobs, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.drafts, verify_tokens_dev + 1u,
        depth * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(&work.accepted, device_accepted, sizeof(int),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.output, device_output,
        (static_cast<size_t>(depth) + 1u) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(work.logprobs, device_logprobs,
        (static_cast<size_t>(depth) + 1u) * sizeof(float),
        cudaMemcpyDeviceToHost, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaStreamSynchronize(state.stream)));
    if (work.accepted < 0 || work.accepted > depth) {
        return FLASH422B_ERR_CUDA;
    }
    for (uint32_t step = 0; step < depth; ++step) {
        if (work.drafts[step] >= kVocab) {
            return FLASH422B_ERR_CUDA;
        }
    }
    for (int index = 0; index <= work.accepted; ++index) {
        if (work.output[index] >= kVocab || !std::isfinite(work.logprobs[index])) {
            return FLASH422B_ERR_CUDA;
        }
    }
    return FLASH422B_OK;
}

Flash422bStatus commit_mtp_single_pass(State &state, Slot &slot, HotSlot &hot,
                                       const uint64_t *pages, size_t page_count,
                                       uint8_t depth, uint64_t initial,
                                       uint32_t prev_bonus, MtpWork &work) {
    const int accepted = work.accepted;
    const uint64_t selected = initial + 1u + static_cast<uint64_t>(accepted);
    const uint64_t maximum = initial + static_cast<uint64_t>(depth) + 1u;
    if (accepted == depth) {
        slot.position = selected;
        slot.draft_position = initial + depth;
        const uint64_t last_pos = initial + depth;
        const uint64_t ordinal = flash422b_logical_ordinal(state, last_pos);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            last_pos % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(draft_sidecar(state, slot, hot, work.drafts[depth - 1u],
            owner ? pages[ordinal] : 0u,
            static_cast<const uint16_t *>(state.mtp_step_target_hidden.ptr) +
                static_cast<size_t>(depth - 1u) * kHidden,
            nullptr, true, true));
    } else {
        const uint64_t tail_start = owned_prefix(state, selected);
        const uint64_t tail_end = owned_prefix(state, maximum);
        for (uint32_t page = 0; page < slot.page_count && tail_start < tail_end; ++page) {
            const uint32_t physical = slot.pages[page].physical;
            if (physical == kInvalidIndex) {
                continue;
            }
            const uint64_t page_start = static_cast<uint64_t>(page) * state.local_page_tokens;
            const uint64_t page_end = page_start + state.local_page_tokens;
            const uint64_t begin = std::max(tail_start, page_start);
            const uint64_t end = std::min(tail_end, page_end);
            if (begin < end) {
                FLASH422B_CHECK(cuda_status(cudaMemsetAsync(physical_page(state, physical) +
                    static_cast<size_t>(begin - page_start) * state.token_bytes, 0,
                    static_cast<size_t>(end - begin) * state.token_bytes, state.stream)));
            }
        }
        FLASH422B_CHECK(restore_step_snapshot(state, hot, static_cast<uint32_t>(accepted)));
        const uint64_t selected_local = owned_prefix(state, selected);
        const uint32_t keep_pages = static_cast<uint32_t>(flash422b_local_ordinal(state,
            selected_local + state.local_page_tokens - 1u));
        if (keep_pages > slot.page_count || keep_pages > state.max_pages_per_slot) {
            return FLASH422B_ERR_INVALID;
        }
        const bool shrunk = keep_pages < slot.page_count;
        for (uint32_t page = keep_pages; page < slot.page_count; ++page) {
            if (slot.pages[page].physical != kInvalidIndex) {
                FLASH422B_CHECK(release_physical(state, slot.pages[page].physical));
                slot.pages[page].physical = kInvalidIndex;
                slot.pages[page].tokens = 0u;
            }
        }
        for (uint32_t page = 0; page < keep_pages; ++page) {
            slot.pages[page].tokens = page_prefix_tokens(state, selected_local, page);
        }
        slot.page_count = keep_pages;
        if (shrunk) {
            FLASH422B_CHECK(cuda_status(cudaMemsetAsync(hot.device_pages.ptr, 0,
                hot.device_pages.bytes, state.stream)));
        }
        if (slot.page_count != 0) {
            FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(hot.device_pages.ptr, slot.pages,
                slot.page_count * sizeof(PageRef), cudaMemcpyHostToDevice, state.stream)));
        }
    }
    slot.position = selected;
    slot.draft_position = selected;
    slot.input_token = accepted == 0 ? prev_bonus : work.drafts[accepted - 1];
    slot.pending_bonus = work.output[accepted];
    slot.has_pending_bonus = true;
    slot.predicted = slot.pending_bonus;
    slot.predicted_emitted = 0u;
    slot.logits_fresh = false;
    return FLASH422B_OK;
}

Flash422bStatus commit_mtp(State &state, Slot &slot, HotSlot &hot,
                           const uint64_t *pages, size_t page_count,
                           uint8_t depth, uint64_t initial, MtpWork &work) {
    const int accepted = work.accepted;
    const uint64_t selected = initial + static_cast<uint64_t>(accepted);
    const uint32_t bonus = work.output[accepted];
    FLASH422B_CHECK(commit_mtp_state_only(state, slot, hot, depth, initial, accepted, 0u));
    if (state.mtp_single_pass && depth <= state.mtp_step_snap_cap) {
        slot.pending_bonus = bonus;
        slot.has_pending_bonus = true;
        slot.predicted = bonus;
        slot.predicted_emitted = 0u;
        slot.logits_fresh = false;
        return FLASH422B_OK;
    }
    const uint64_t ordinal = flash422b_logical_ordinal(state, selected);
    const bool owner = state.config.mode != FLASH422B_DCP2 ||
        selected % 2u == static_cast<uint64_t>(state.config.rank);
    if (owner && ordinal >= page_count) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t logical = owner ? pages[ordinal] : 0;
    FLASH422B_CHECK(forward_token(state, slot, hot, bonus, logical, false, nullptr));
    FLASH422B_CHECK(draft_sidecar(state, slot, hot, bonus, logical,
        static_cast<const uint16_t *>(hot.target_hidden.ptr)));
    slot.position = selected + 1;
    slot.draft_position = selected + 1;
    slot.input_token = bonus;
    slot.predicted = bonus;
    slot.predicted_emitted = 0;
    slot.logits_fresh = true;
    return cuda_status(cudaStreamSynchronize(state.stream));
}

}

extern "C" Flash422bStatus flash422b_mtp(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count, uint8_t depth,
        uint32_t *tokens, size_t *token_count) {
    return flash422b_mtp_with(engine, slot_index, generation, pages, page_count, depth,
        nullptr, tokens, nullptr, token_count);
}

extern "C" Flash422bStatus flash422b_mtp_with(Flash422bEngine *engine, uint32_t slot_index,
        uint64_t generation, const uint64_t *pages, size_t page_count, uint8_t depth,
        const Flash422bSampling *sampling, uint32_t *tokens, float *logprobs,
        size_t *token_count) {
    using namespace flash422b;
    if (!engine || !pages || page_count == 0 || page_count > engine->state.max_pages_per_slot ||
        !tokens || !token_count || depth == 0 || depth > engine->state.config.mtp_depth ||
        depth > 5 || *token_count < static_cast<size_t>(depth) + 1u || engine->state.mtp.count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    if (sampling && (sampling->retire_draft != 0u || sampling->greedy > 1u ||
        (sampling->mask_words != 0 && !sampling->mask) ||
        (sampling->mask_words == 0 && sampling->mask) ||
        (sampling->mask_words != 0 && sampling->mask_words != kVocab / 64u))) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if ((!state.mtp_single_pass || depth > state.mtp_step_snap_cap) && slot->has_pending_bonus) {
        const uint64_t ord = flash422b_logical_ordinal(state, slot->position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            slot->position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ord >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, owner ? pages[ord] : 0u));
    }
    if (slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t initial = slot->position;
    if (initial == 0 || slot->draft_position != initial) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    bool use_single_pass = state.mtp_single_pass && slot->has_pending_bonus &&
        depth <= state.mtp_step_snap_cap;
    if (use_single_pass) {
        const bool can_fit_ctx = initial <= state.config.max_context &&
            depth + 2u <= state.config.max_context - initial;
        const uint64_t max_sp = initial + depth + 2u;
        const uint64_t init_loc = owned_prefix(state, initial);
        const uint64_t max_loc = owned_prefix(state, max_sp);
        const uint64_t init_req = flash422b_local_ordinal(state,
            init_loc + state.local_page_tokens - 1u);
        const uint64_t req_sp = flash422b_local_ordinal(state,
            max_loc + state.local_page_tokens - 1u);
        bool pages_ok = can_fit_ctx && req_sp <= state.max_pages_per_slot &&
            req_sp >= init_req && req_sp - init_req <= state.free_count;
        if (pages_ok) {
            for (uint32_t step = 0; step <= depth + 1u; ++step) {
                const uint64_t pos = initial + step;
                const uint64_t ord = flash422b_logical_ordinal(state, pos);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    pos % 2u == static_cast<uint64_t>(state.config.rank);
                if (owner && ord >= page_count) {
                    pages_ok = false;
                    break;
                }
            }
        }
        if (!pages_ok) {
            const uint64_t ord = flash422b_logical_ordinal(state, initial);
            const bool owner = state.config.mode != FLASH422B_DCP2 ||
                initial % 2u == static_cast<uint64_t>(state.config.rank);
            if (owner && ord >= page_count) {
                return FLASH422B_ERR_INVALID;
            }
            FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, owner ? pages[ord] : 0u));
            use_single_pass = false;
        }
    }
    const uint64_t step_initial = slot->position;
    if (step_initial > state.config.max_context ||
        (use_single_pass ? depth + 2u : depth + 1u) > state.config.max_context - step_initial) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t maximum = step_initial + (use_single_pass ? depth + 2u : depth + 1u);
    const uint64_t initial_local = owned_prefix(state, step_initial);
    const uint64_t maximum_local = owned_prefix(state, maximum);
    const uint64_t initial_required = flash422b_local_ordinal(state,
        initial_local + state.local_page_tokens - 1u);
    const uint64_t required = flash422b_local_ordinal(state,
        maximum_local + state.local_page_tokens - 1u);
    if (initial_required != slot->page_count || required > state.max_pages_per_slot ||
        required < initial_required || required - initial_required > state.free_count) {
        return FLASH422B_ERR_INVALID;
    }
    for (uint32_t page = 0; page < slot->page_count; ++page) {
        const PageRef &ref = slot->pages[page];
        if (ref.physical == kInvalidIndex || ref.generation != slot->generation ||
            ref.tokens != page_prefix_tokens(state, initial_local, page)) {
            return FLASH422B_ERR_INVALID;
        }
    }
    for (uint64_t page = slot->page_count; page < required; ++page) {
        if (slot->pages[page].physical != kInvalidIndex) {
            return FLASH422B_ERR_INVALID;
        }
    }
    const uint32_t check_steps = use_single_pass ? (depth + 1u) : depth;
    for (uint32_t step = 0; step <= check_steps; ++step) {
        const uint64_t position = step_initial + step;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (!owner) {
            continue;
        }
        if (ordinal >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        if (ordinal < slot->page_count &&
            (slot->pages[ordinal].logical != pages[ordinal] ||
             slot->pages[ordinal].generation != slot->generation)) {
            return FLASH422B_ERR_INVALID;
        }
    }
    MtpWork work = {};
    ScopedWipe wipe_work(work);
    if (!validate_mtp_pages(state, *slot)) {
        return FLASH422B_ERR_INVALID;
    }
    Slot initial_slot = *slot;
    ScopedWipe wipe_initial_slot(initial_slot);
    FLASH422B_CHECK(ensure_verification(state, 1, depth));
    state.rollback_pages.assign(slot->pages, slot->pages + required);
    state.rollback_free.assign(state.free_pages, state.free_pages + state.free_count);
    FLASH422B_CHECK(snapshot_hot(state, *hot, 0));
    Flash422bStatus status = FLASH422B_OK;
    if (use_single_pass) {
        const uint32_t prev_bonus = slot->pending_bonus;
        status = attempt_mtp_single_pass(state, slot_index, *slot, *hot, pages, page_count,
            depth, step_initial, sampling, work);
        if (status == FLASH422B_OK) {
            status = commit_mtp_single_pass(state, *slot, *hot, pages, page_count,
                depth, step_initial, prev_bonus, work);
        }
    } else {
        if (!slot->logits_fresh) {
            FLASH422B_CHECK(refresh_mtp_logits(state, *hot));
            slot->logits_fresh = true;
        }
        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(scratch<float>(state, ScratchVerifyLogits),
            hot->current_logits.ptr,
            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
        status = attempt_mtp(state, slot_index, *slot, *hot, pages, page_count, depth,
            step_initial, sampling, work);
        if (status == FLASH422B_OK) {
            status = commit_mtp(state, *slot, *hot, pages, page_count, depth, step_initial, work);
        }
    }
    if (status != FLASH422B_OK) {
        const Flash422bStatus restored = rollback_mtp(state, *slot, *hot, initial_slot,
            state.rollback_pages, state.rollback_free, step_initial, maximum);
        return restored == FLASH422B_OK ? status : restored;
    }
    const uint64_t total_rounds = state.mtp_verify_graph_hits + state.mtp_verify_graph_misses;
    if (total_rounds > 0u && (total_rounds & 127ull) == 0ull) {
        report_graph_stats(state);
    }
    const size_t emitted = static_cast<size_t>(work.accepted) + 1u;
    std::memcpy(tokens, work.output, emitted * sizeof(uint32_t));
    if (logprobs) {
        std::memcpy(logprobs, work.logprobs, emitted * sizeof(float));
    }
    *token_count = emitted;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_verify_drafts_with(Flash422bEngine *engine,
        uint32_t slot_index, uint64_t generation, const uint64_t *pages, size_t page_count,
        const uint32_t *drafts, size_t draft_count, const Flash422bSampling *sampling,
        uint32_t *out_tokens, float *out_logprobs, size_t *out_count) {
    using namespace flash422b;
    if (!engine || !pages || page_count == 0 || page_count > engine->state.max_pages_per_slot ||
        !drafts || draft_count == 0 || draft_count > 5 || !out_tokens || !out_count ||
        *out_count < draft_count + 1u) {
        return FLASH422B_ERR_INVALID;
    }
    for (size_t i = 0; i < draft_count; ++i) {
        if (drafts[i] >= kVocab) {
            return FLASH422B_ERR_INVALID;
        }
    }
    State &state = engine->state;
    if (draft_count - 1u > state.mtp_step_snap_cap) return FLASH422B_ERR_UNSUPPORTED;
    FLASH422B_CHECK(valid_sampling(sampling));
    Slot *slot = nullptr;
    HotSlot *hot = nullptr;
    FLASH422B_CHECK(prepare_slot(state, slot_index, generation, &slot, &hot));
    if (slot->has_pending_bonus) {
        const uint64_t ord = flash422b_logical_ordinal(state, slot->position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            slot->position % 2u == static_cast<uint64_t>(state.config.rank);
        if (owner && ord >= page_count) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, owner ? pages[ord] : 0u));
    }
    if (slot->predicted_emitted != 0u) {
        return FLASH422B_ERR_INVALID;
    }
    const uint8_t depth = static_cast<uint8_t>(draft_count);
    const uint64_t initial = slot->position;
    if (initial == 0 || initial > state.config.max_context ||
        depth + 1u > state.config.max_context - initial) {
        return FLASH422B_ERR_INVALID;
    }
    const uint64_t maximum = initial + depth + 1u;
    const uint64_t initial_local = owned_prefix(state, initial);
    const uint64_t maximum_local = owned_prefix(state, maximum);
    const uint64_t initial_required = flash422b_local_ordinal(state,
        initial_local + state.local_page_tokens - 1u);
    const uint64_t required = flash422b_local_ordinal(state,
        maximum_local + state.local_page_tokens - 1u);
    if (initial_required != slot->page_count || required > state.max_pages_per_slot ||
        required < initial_required || required - initial_required > state.free_count) {
        return FLASH422B_ERR_INVALID;
    }
    for (uint32_t page = 0; page < slot->page_count; ++page) {
        const PageRef &ref = slot->pages[page];
        if (ref.physical == kInvalidIndex || ref.generation != slot->generation ||
            ref.tokens != page_prefix_tokens(state, initial_local, page)) {
            return FLASH422B_ERR_INVALID;
        }
    }
    for (uint32_t step = 0; step <= depth; ++step) {
        const uint64_t position = initial + step;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        if (!owner) {
            continue;
        }
        if (ordinal >= page_count ||
            (ordinal < slot->page_count &&
             (slot->pages[ordinal].logical != pages[ordinal] ||
              slot->pages[ordinal].generation != slot->generation))) {
            return FLASH422B_ERR_INVALID;
        }
    }
    if (!slot->logits_fresh) {
        FLASH422B_CHECK(refresh_mtp_logits(state, *hot));
        slot->logits_fresh = true;
    }
    Slot initial_slot = *slot;
    ScopedWipe wipe_initial_slot(initial_slot);
    const std::vector<PageRef> initial_pages(slot->pages, slot->pages + required);
    FLASH422B_CHECK(ensure_verification(state, 1, draft_count - 1u));
    const std::vector<uint32_t> initial_free(state.free_pages, state.free_pages + state.free_count);
    FLASH422B_CHECK(snapshot_hot(state, *hot, 0));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(scratch<float>(state, ScratchVerifyLogits),
            hot->current_logits.ptr,
        kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
    BatchItem items[kBatchRows];
    ScopedWipe wipe_items(items);
    int32_t step_snaps[kBatchRows];
    for (uint32_t i = 0; i < kBatchRows; ++i) {
        step_snaps[i] = -1;
    }
    uint64_t prev_ordinal = UINT64_MAX;
    uint32_t pending_in_page = 0;
    Flash422bStatus status = FLASH422B_OK;
    for (uint32_t step = 0; step < depth; ++step) {
        const uint64_t position = initial + step;
        const uint64_t ordinal = flash422b_logical_ordinal(state, position);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            position % 2u == static_cast<uint64_t>(state.config.rank);
        uint32_t pending = 0;
        if (owner) {
            if (ordinal == prev_ordinal) {
                ++pending_in_page;
            } else {
                prev_ordinal = ordinal;
                pending_in_page = 0;
            }
            pending = pending_in_page;
        }
        uint32_t physical = kInvalidIndex;
        bool is_owner = false;
        uint32_t within = 0;
        status = page_at(state, *slot, *hot, position, owner ? pages[ordinal] : 0,
            &physical, &is_owner, &within, pending);
        if (status != FLASH422B_OK) {
            break;
        }
        items[step].slot = slot;
        items[step].hot = hot;
        items[step].row = BatchRow{};
        items[step].row.position = position;
        items[step].row.logical_page = owner ? pages[ordinal] : 0;
        items[step].row.physical = physical;
        items[step].row.within = within;
        items[step].row.token = drafts[step];
        items[step].row.sequence = slot_index;
        items[step].row.time = step;
        items[step].row.owner = is_owner ? 1u : 0u;
        if (step + 1u < depth && step < state.mtp_step_snap_cap) {
            step_snaps[step] = static_cast<int32_t>(step);
        }
    }
    uint32_t *drafts_dev = scratch<uint32_t>(state, ScratchDraftTokens);
    if (status == FLASH422B_OK) {
        status = cuda_status(cudaMemcpyAsync(drafts_dev, drafts,
            depth * sizeof(uint32_t), cudaMemcpyHostToDevice, state.stream));
    }
    float *verify_dst = scratch<float>(state, ScratchVerifyLogits) + kVocab;
    if (status == FLASH422B_OK) {
        status = forward_rows(state, items, static_cast<int>(depth), false,
            nullptr, nullptr, 0, 0, nullptr, 0u, false, verify_dst, step_snaps, nullptr, 2);
    }
    const uint64_t *dev_mask = nullptr;
    size_t mask_words = 0;
    if (status == FLASH422B_OK && sampling && sampling->mask_words != 0u) {
        uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
        status = cuda_status(cudaMemcpyAsync(mask_buf, sampling->mask,
            sampling->mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream));
        dev_mask = mask_buf;
        mask_words = sampling->mask_words;
    }
    MtpWork work = {};
    ScopedWipe wipe_work(work);
    if (status == FLASH422B_OK) {
        int *dev_acc = scratch<int>(state, ScratchAccepted);
        uint32_t *dev_out = scratch<uint32_t>(state, ScratchOutputTokens);
        float *dev_lp = scratch<float>(state, ScratchLogprobs);
        const float temperature = sampling ? sampling->temperature : 1.0f;
        const float top_p = sampling ? sampling->top_p : 1.0f;
        const float min_p = sampling ? sampling->min_p : 0.005f;
        const int greedy = sampling ? static_cast<int>(sampling->greedy) : 1;
        const uint64_t seed = sampling ? sampling->seed : 0ull;
        const uint64_t step_id = sampling ? sampling->step : 0ull;
        status = from_h200(h200_mtp_verify_leviathan(
            drafts_dev, scratch<float>(state, ScratchVerifyLogits),
            nullptr, dev_mask, mask_words, static_cast<int>(depth),
            static_cast<int>(kVocab), temperature, top_p, min_p, greedy,
            seed, step_id, dev_acc, dev_out, dev_lp, state.stream));
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaMemcpyAsync(&work.accepted, dev_acc, sizeof(int),
                cudaMemcpyDeviceToHost, state.stream));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaMemcpyAsync(work.output, dev_out,
                (static_cast<size_t>(depth) + 1u) * sizeof(uint32_t),
                cudaMemcpyDeviceToHost, state.stream));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaMemcpyAsync(work.logprobs, dev_lp,
                (static_cast<size_t>(depth) + 1u) * sizeof(float),
                cudaMemcpyDeviceToHost, state.stream));
        }
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaStreamSynchronize(state.stream));
        }
    }
    if (status == FLASH422B_OK) {
        if (work.accepted < 0 || work.accepted > depth) {
            status = FLASH422B_ERR_CUDA;
        } else {
            for (int k = 0; k <= work.accepted; ++k) {
                if (work.output[k] >= kVocab || !std::isfinite(work.logprobs[k])) {
                    status = FLASH422B_ERR_CUDA;
                    break;
                }
            }
        }
    }
    if (status == FLASH422B_OK) {
        status = commit_mtp_state_only(state, *slot, *hot, depth, initial,
            work.accepted, 0u);
    }
    if (status == FLASH422B_OK) {
        const uint64_t selected = initial + static_cast<uint64_t>(work.accepted);
        const uint32_t bonus = work.output[work.accepted];
        const uint64_t ordinal = flash422b_logical_ordinal(state, selected);
        const bool owner = state.config.mode != FLASH422B_DCP2 ||
            selected % 2u == static_cast<uint64_t>(state.config.rank);
        const uint64_t logical = owner ? pages[ordinal] : 0;
        status = forward_token(state, *slot, *hot, bonus, logical, false, nullptr);
        if (status == FLASH422B_OK && state.config.mtp_depth > 0u && state.mtp.count > 0) {
            slot->draft_position = selected;
            status = draft_sidecar(state, *slot, *hot, bonus, logical,
                static_cast<const uint16_t *>(hot->target_hidden.ptr));
        }
        if (status == FLASH422B_OK) {
            slot->position = selected + 1u;
            slot->draft_position = selected + 1u;
            slot->input_token = bonus;
            slot->predicted = bonus;
            slot->predicted_emitted = 0u;
            slot->logits_fresh = state.config.mtp_depth > 0u && state.mtp.count > 0;
            status = cuda_status(cudaStreamSynchronize(state.stream));
        }
    }
    if (status != FLASH422B_OK) {
        const Flash422bStatus restored = rollback_mtp(state, *slot, *hot, initial_slot,
            initial_pages, initial_free, initial, maximum);
        return restored == FLASH422B_OK ? status : restored;
    }
    const size_t emitted = static_cast<size_t>(work.accepted) + 1u;
    std::memcpy(out_tokens, work.output, emitted * sizeof(uint32_t));
    if (out_logprobs) {
        std::memcpy(out_logprobs, work.logprobs, emitted * sizeof(float));
    }
    *out_count = emitted;
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_verify_drafts_batch(
        Flash422bEngine *engine, const uint32_t *slots, const uint64_t *generations,
        const uint64_t *const *pages, const size_t *page_counts,
        const uint32_t *const *drafts, const size_t *draft_counts,
        const Flash422bSampling *samplings, size_t count,
        uint32_t *out_tokens, float *out_logprobs, size_t out_stride, size_t *out_counts) {
    using namespace flash422b;
    if (!engine || !slots || !generations || !pages || !page_counts || !drafts ||
        !draft_counts || !samplings || !out_tokens || !out_logprobs || !out_counts ||
        count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    if (!state.mtp_batch_drafts.ptr || !state.mtp_batch_accepted.ptr ||
        !state.mtp_batch_output.ptr || !state.mtp_batch_logprobs.ptr ||
        !state.pinned_mtp_accepted || !state.pinned_mtp_output ||
        !state.pinned_mtp_logprobs) {
        return FLASH422B_ERR_UNSUPPORTED;
    }
    std::vector<uint8_t> seen(state.config.max_virtual_slots, 0);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t s = slots[i];
        const size_t d = draft_counts[i];
        if (s >= state.config.max_virtual_slots || seen[s] != 0 ||
            !pages[i] || page_counts[i] == 0 || page_counts[i] > state.max_pages_per_slot ||
            !drafts[i] || d == 0 || d > 5 || out_stride < d + 1u ||
            (state.slots[s].active && state.slots[s].generation != generations[i])) {
            return FLASH422B_ERR_INVALID;
        }
        if (d - 1u > state.mtp_step_snap_cap) return FLASH422B_ERR_UNSUPPORTED;
        for (size_t k = 0; k < d; ++k) {
            if (drafts[i][k] >= kVocab) {
                return FLASH422B_ERR_INVALID;
            }
        }
        FLASH422B_CHECK(valid_sampling(&samplings[i]));
        seen[s] = 1;
    }
    if (count == 1) {
        size_t cap = out_stride;
        Flash422bStatus st = flash422b_verify_drafts_with(engine, slots[0], generations[0],
            pages[0], page_counts[0], drafts[0], draft_counts[0], &samplings[0],
            out_tokens, out_logprobs, &cap);
        if (st == FLASH422B_OK) {
            out_counts[0] = cap;
        }
        return st;
    }
    struct LookupCtx {
        bool saved;
        size_t global_idx;
        Slot *slot;
        HotSlot *hot;
        Slot initial_slot;
        std::vector<PageRef> initial_pages;
        uint64_t initial;
        uint64_t maximum;
        uint8_t depth;
        uint32_t row_base;
        uint32_t snap_base;
        int accepted;
        uint32_t output[6];
        float logprobs[6];
        ~LookupCtx() {
            secure_zero(&initial_slot, sizeof(initial_slot));
            secure_zero(output, sizeof(output));
            secure_zero(logprobs, sizeof(logprobs));
        }
    };
    const size_t max_seqs_cap = std::min<size_t>(state.mtp_max_batch_seqs, 16u);
    size_t cursor = 0;
    while (cursor < count) {
        std::vector<LookupCtx> chunk;
        chunk.reserve(max_seqs_cap);
        uint32_t total_rows = 0;
        uint32_t total_snaps = 0;
        while (cursor < count && chunk.size() < max_seqs_cap) {
            const uint8_t d = static_cast<uint8_t>(draft_counts[cursor]);
            const uint32_t need_snaps = d > 1u ? static_cast<uint32_t>(d - 1u) : 0u;
            if (!chunk.empty() &&
                (total_rows + d > kBatchRows ||
                 total_snaps + need_snaps > state.mtp_step_snap_cap)) {
                break;
            }
            if (total_rows + d > kBatchRows ||
                total_snaps + need_snaps > state.mtp_step_snap_cap) {
                size_t cap = out_stride;
                Flash422bStatus st = flash422b_verify_drafts_with(engine, slots[cursor],
                    generations[cursor], pages[cursor], page_counts[cursor],
                    drafts[cursor], draft_counts[cursor], &samplings[cursor],
                    out_tokens + cursor * out_stride, out_logprobs + cursor * out_stride, &cap);
                if (st != FLASH422B_OK) {
                    return st;
                }
                out_counts[cursor] = cap;
                ++cursor;
                continue;
            }
            LookupCtx &ctx = chunk.emplace_back();
            ctx.global_idx = cursor;
            ctx.depth = d;
            ctx.row_base = total_rows;
            ctx.snap_base = total_snaps;
            total_rows += d;
            total_snaps += need_snaps;
            ++cursor;
        }
        if (chunk.empty()) {
            continue;
        }
        if (chunk.size() == 1) {
            const size_t gi = chunk[0].global_idx;
            size_t cap = out_stride;
            Flash422bStatus st = flash422b_verify_drafts_with(engine, slots[gi],
                generations[gi], pages[gi], page_counts[gi],
                drafts[gi], draft_counts[gi], &samplings[gi],
                out_tokens + gi * out_stride, out_logprobs + gi * out_stride, &cap);
            if (st != FLASH422B_OK) {
                return st;
            }
            out_counts[gi] = cap;
            continue;
        }
        FLASH422B_CHECK(ensure_verification(state, chunk.size(), total_snaps));
        std::vector<uint32_t> chunk_initial_free(state.free_pages, state.free_pages + state.free_count);
        uint32_t host_drafts[kBatchRows] = {};
        ScopedWipe wipe_host_drafts(host_drafts);
        BatchItem verify_items[kBatchRows];
        ScopedWipe wipe_verify_items(verify_items);
        int32_t step_snaps[kBatchRows];
        for (uint32_t r = 0; r < kBatchRows; ++r) {
            step_snaps[r] = -1;
        }
        Flash422bStatus status = FLASH422B_OK;
        size_t prepared = 0;
        for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
            LookupCtx &ctx = chunk[ci];
            const size_t gi = ctx.global_idx;
            status = prepare_slot(state, slots[gi], generations[gi], &ctx.slot, &ctx.hot);
            if (status != FLASH422B_OK) {
                break;
            }
            if (ctx.slot->has_pending_bonus) {
                const uint64_t ord = flash422b_logical_ordinal(state, ctx.slot->position);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    ctx.slot->position % 2u == static_cast<uint64_t>(state.config.rank);
                if (owner && ord >= page_counts[gi]) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
                status = flush_pending_bonus(state, *ctx.slot, *ctx.hot,
                    owner ? pages[gi][ord] : 0u);
                if (status != FLASH422B_OK) {
                    break;
                }
            }
            prepared = ci + 1u;
            if (ctx.slot->predicted_emitted != 0u) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            const uint64_t initial = ctx.slot->position;
            if (initial == 0 || initial > state.config.max_context ||
                ctx.depth + 1u > state.config.max_context - initial) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            const uint64_t maximum = initial + ctx.depth + 1u;
            const uint64_t initial_local = owned_prefix(state, initial);
            const uint64_t maximum_local = owned_prefix(state, maximum);
            const uint64_t initial_required = flash422b_local_ordinal(state,
                initial_local + state.local_page_tokens - 1u);
            const uint64_t required = flash422b_local_ordinal(state,
                maximum_local + state.local_page_tokens - 1u);
            if (initial_required != ctx.slot->page_count || required > state.max_pages_per_slot ||
                required < initial_required || required - initial_required > state.free_count) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            for (uint32_t p = 0; p < ctx.slot->page_count; ++p) {
                const PageRef &ref = ctx.slot->pages[p];
                if (ref.physical == kInvalidIndex || ref.generation != ctx.slot->generation ||
                    ref.tokens != page_prefix_tokens(state, initial_local, p)) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
            }
            if (status != FLASH422B_OK) {
                break;
            }
            for (uint32_t step = 0; step <= ctx.depth; ++step) {
                const uint64_t position = initial + step;
                const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    position % 2u == static_cast<uint64_t>(state.config.rank);
                if (!owner) {
                    continue;
                }
                if (ordinal >= page_counts[gi] ||
                    (ordinal < ctx.slot->page_count &&
                     (ctx.slot->pages[ordinal].logical != pages[gi][ordinal] ||
                      ctx.slot->pages[ordinal].generation != ctx.slot->generation))) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
            }
            if (status != FLASH422B_OK) {
                break;
            }
            if (!ctx.slot->logits_fresh) {
                status = refresh_mtp_logits(state, *ctx.hot);
                if (status != FLASH422B_OK) {
                    break;
                }
                ctx.slot->logits_fresh = true;
            }
            ctx.initial = initial;
            ctx.maximum = maximum;
            ctx.initial_slot = *ctx.slot;
            ctx.initial_pages.assign(ctx.slot->pages, ctx.slot->pages + required);
            status = snapshot_hot(state, *ctx.hot, ci);
            ctx.saved = status == FLASH422B_OK;
            uint64_t prev_ordinal = UINT64_MAX;
            uint32_t pending_in_page = 0;
            for (uint32_t step = 0; step < ctx.depth && status == FLASH422B_OK; ++step) {
                const uint64_t position = initial + step;
                const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    position % 2u == static_cast<uint64_t>(state.config.rank);
                uint32_t pending = 0;
                if (owner) {
                    if (ordinal == prev_ordinal) {
                        ++pending_in_page;
                    } else {
                        prev_ordinal = ordinal;
                        pending_in_page = 0;
                    }
                    pending = pending_in_page;
                }
                uint32_t physical = kInvalidIndex;
                bool is_owner = false;
                uint32_t within = 0;
                status = page_at(state, *ctx.slot, *ctx.hot, position,
                    owner ? pages[gi][ordinal] : 0, &physical, &is_owner, &within, pending);
                if (status != FLASH422B_OK) {
                    break;
                }
                const uint32_t r = ctx.row_base + step;
                host_drafts[r] = drafts[gi][step];
                verify_items[r].slot = ctx.slot;
                verify_items[r].hot = ctx.hot;
                verify_items[r].row = BatchRow{};
                verify_items[r].row.position = position;
                verify_items[r].row.logical_page = owner ? pages[gi][ordinal] : 0;
                verify_items[r].row.physical = physical;
                verify_items[r].row.within = within;
                verify_items[r].row.token = drafts[gi][step];
                verify_items[r].row.sequence = slots[gi];
                verify_items[r].row.time = step;
                verify_items[r].row.owner = is_owner ? 1u : 0u;
                if (step + 1u < ctx.depth) {
                    step_snaps[r] = static_cast<int32_t>(ctx.snap_base + step);
                }
            }
        }
        uint32_t *all_drafts_dev = static_cast<uint32_t *>(state.mtp_batch_drafts.ptr);
        if (status == FLASH422B_OK) {
            status = cuda_status(cudaMemcpyAsync(all_drafts_dev, host_drafts,
                static_cast<size_t>(total_rows) * sizeof(uint32_t),
                cudaMemcpyHostToDevice, state.stream));
        }
        if (status == FLASH422B_OK) {
            status = run_forward_rows_graphed(state, verify_items, static_cast<int>(total_rows),
                1u, step_snaps, all_drafts_dev);
        }
        if (status == FLASH422B_OK) {
            float *batch_logits = batch<float>(state, BatchLogits);
            int *batch_acc = static_cast<int *>(state.mtp_batch_accepted.ptr);
            uint32_t *batch_out = static_cast<uint32_t *>(state.mtp_batch_output.ptr);
            float *batch_lp = static_cast<float *>(state.mtp_batch_logprobs.ptr);
            for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                LookupCtx &ctx = chunk[ci];
                const size_t gi = ctx.global_idx;
                const Flash422bSampling &s = samplings[gi];
                status = stage_verify_logits(state, *ctx.hot, batch_logits, ctx.row_base, ctx.depth);
                if (status != FLASH422B_OK) {
                    break;
                }
                const uint64_t *dev_mask = nullptr;
                size_t mask_words = 0;
                if (s.mask_words != 0u) {
                    uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                    status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                        s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream));
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    dev_mask = mask_buf;
                    mask_words = s.mask_words;
                }
                status = from_h200(h200_mtp_verify_leviathan(
                    all_drafts_dev + ctx.row_base,
                    scratch<float>(state, ScratchVerifyLogits),
                    nullptr, dev_mask, mask_words, static_cast<int>(ctx.depth),
                    static_cast<int>(kVocab), s.temperature, s.top_p, s.min_p,
                    static_cast<int>(s.greedy), s.seed, s.step,
                    batch_acc + ci, batch_out + ci * 6u, batch_lp + ci * 6u, state.stream));
            }
            if (status == FLASH422B_OK) {
                status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_accepted, batch_acc,
                    chunk.size() * sizeof(int), cudaMemcpyDeviceToHost, state.stream));
            }
            if (status == FLASH422B_OK) {
                status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_output, batch_out,
                    chunk.size() * 6u * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream));
            }
            if (status == FLASH422B_OK) {
                status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_logprobs, batch_lp,
                    chunk.size() * 6u * sizeof(float), cudaMemcpyDeviceToHost, state.stream));
            }
            if (status == FLASH422B_OK) {
                status = cuda_status(cudaStreamSynchronize(state.stream));
            }
            if (status == FLASH422B_OK) {
                for (size_t ci = 0; ci < chunk.size(); ++ci) {
                    LookupCtx &ctx = chunk[ci];
                    ctx.accepted = state.pinned_mtp_accepted[ci];
                    std::memcpy(ctx.output, state.pinned_mtp_output + ci * 6u,
                        (static_cast<size_t>(ctx.depth) + 1u) * sizeof(uint32_t));
                    std::memcpy(ctx.logprobs, state.pinned_mtp_logprobs + ci * 6u,
                        (static_cast<size_t>(ctx.depth) + 1u) * sizeof(float));
                    if (ctx.accepted < 0 || ctx.accepted > ctx.depth) {
                        status = FLASH422B_ERR_CUDA;
                        break;
                    }
                    for (int k = 0; k <= ctx.accepted; ++k) {
                        if (ctx.output[k] >= kVocab || !std::isfinite(ctx.logprobs[k])) {
                            status = FLASH422B_ERR_CUDA;
                            break;
                        }
                    }
                    if (status != FLASH422B_OK) {
                        break;
                    }
                }
            }
        }
        if (status == FLASH422B_OK) {
            BatchItem bonus_items[kBatchRows];
            ScopedWipe wipe_bonus_items(bonus_items);
            for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                LookupCtx &ctx = chunk[ci];
                const size_t gi = ctx.global_idx;
                status = commit_mtp_state_only(state, *ctx.slot, *ctx.hot, ctx.depth,
                    ctx.initial, ctx.accepted, ctx.snap_base, ci);
                if (status != FLASH422B_OK) {
                    break;
                }
                const uint64_t selected = ctx.initial + static_cast<uint64_t>(ctx.accepted);
                const uint64_t ordinal = flash422b_logical_ordinal(state, selected);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    selected % 2u == static_cast<uint64_t>(state.config.rank);
                if (owner && ordinal >= page_counts[gi]) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
                const uint64_t logical = owner ? pages[gi][ordinal] : 0;
                uint32_t physical = kInvalidIndex;
                bool is_owner = false;
                uint32_t within = 0;
                status = current_page(state, *ctx.slot, *ctx.hot, logical,
                    &physical, &is_owner, &within);
                if (status != FLASH422B_OK) {
                    break;
                }
                bonus_items[ci].slot = ctx.slot;
                bonus_items[ci].hot = ctx.hot;
                bonus_items[ci].row = BatchRow{};
                bonus_items[ci].row.position = selected;
                bonus_items[ci].row.logical_page = logical;
                bonus_items[ci].row.physical = physical;
                bonus_items[ci].row.within = within;
                bonus_items[ci].row.token = ctx.output[ctx.accepted];
                bonus_items[ci].row.sequence = slots[gi];
                bonus_items[ci].row.owner = is_owner ? 1u : 0u;
            }
            if (status == FLASH422B_OK) {
                status = run_forward_rows_graphed(state, bonus_items,
                    static_cast<int>(chunk.size()), 2u);
            }
            if (status == FLASH422B_OK) {
                status = draft_rows(state, bonus_items, static_cast<int>(chunk.size()));
            }
            if (status == FLASH422B_OK) {
                for (size_t ci = 0; ci < chunk.size(); ++ci) {
                    LookupCtx &ctx = chunk[ci];
                    const uint64_t selected = ctx.initial + static_cast<uint64_t>(ctx.accepted);
                    ctx.slot->position = selected + 1u;
                    ctx.slot->draft_position = selected + 1u;
                    ctx.slot->input_token = ctx.output[ctx.accepted];
                    ctx.slot->predicted = ctx.output[ctx.accepted];
                    ctx.slot->predicted_emitted = 0u;
                    ctx.slot->logits_fresh = state.config.mtp_depth > 0u && state.mtp.count > 0;
                }
                status = cuda_status(cudaStreamSynchronize(state.stream));
            }
        }
        if (status != FLASH422B_OK) {
            for (size_t ci = 0; ci < prepared; ++ci) {
                LookupCtx &ctx = chunk[ci];
                if (ctx.saved) {
                    const Flash422bStatus restored = rollback_mtp(state, *ctx.slot, *ctx.hot,
                        ctx.initial_slot, ctx.initial_pages, chunk_initial_free, ctx.initial, ctx.maximum, ci);
                    if (restored != FLASH422B_OK) status = restored;
                }
            }
            return status;
        }
        for (size_t ci = 0; ci < chunk.size(); ++ci) {
            LookupCtx &ctx = chunk[ci];
            const size_t gi = ctx.global_idx;
            const size_t emitted = static_cast<size_t>(ctx.accepted) + 1u;
            std::memcpy(out_tokens + gi * out_stride, ctx.output, emitted * sizeof(uint32_t));
            std::memcpy(out_logprobs + gi * out_stride, ctx.logprobs, emitted * sizeof(float));
            out_counts[gi] = emitted;
        }
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_decode_batch_sampled(
        Flash422bEngine *engine, const uint32_t *slots, const uint64_t *pages,
        const uint64_t *generations, const uint32_t *tokens,
        const Flash422bSampling *samplings, size_t count,
        uint32_t *next_tokens, float *logprobs) {
    using namespace flash422b;
    if (!engine || !slots || !pages || !generations || !tokens || !samplings ||
        !next_tokens || !logprobs || count == 0 ||
        count > engine->state.config.max_batch_tokens) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    const bool retire_draft = samplings[0].retire_draft != 0u;
    std::vector<uint8_t> seen(state.config.max_virtual_slots, 0);
    for (size_t index = 0; index < count; ++index) {
        const uint32_t slot = slots[index];
        if (slot >= state.config.max_virtual_slots || tokens[index] >= kVocab || seen[slot] != 0 ||
            (state.slots[slot].active && state.slots[slot].generation != generations[index])) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(valid_sampling(&samplings[index], true));
        if ((samplings[index].retire_draft != 0u) != retire_draft) {
            return FLASH422B_ERR_INVALID;
        }
        seen[slot] = 1;
    }
    const size_t chunk = std::min(static_cast<size_t>(kBatchRows),
        static_cast<size_t>(state.config.hot_slots));
    for (size_t base = 0; base < count; base += chunk) {
        const int rows = static_cast<int>(std::min(chunk, count - base));
        BatchItem items[kBatchRows];
        ScopedWipe wipe_items(items);
        bool all_fast_greedy = true;
        bool all_direct = true;
        for (int row = 0; row < rows; ++row) {
            const size_t index = base + row;
            Slot *slot = nullptr;
            HotSlot *hot = nullptr;
            FLASH422B_CHECK(prepare_slot(state, slots[index], generations[index], &slot, &hot));
            if (slot->has_pending_bonus) {
                FLASH422B_CHECK(flush_pending_bonus(state, *slot, *hot, pages[index]));
            }
            if (slot->position == 0 || slot->predicted_emitted != 1u ||
                slot->predicted != tokens[index]) {
                return FLASH422B_ERR_INVALID;
            }
            items[row].slot = slot;
            items[row].hot = hot;
            items[row].row = BatchRow{};
            items[row].row.position = slot->position;
            items[row].row.logical_page = pages[index];
            items[row].row.token = tokens[index];
            items[row].row.sequence = slots[index];
            uint32_t physical = kInvalidIndex;
            bool owner = false;
            uint32_t within = 0;
            FLASH422B_CHECK(current_page(state, *slot, *hot, pages[index],
                &physical, &owner, &within));
            items[row].row.physical = physical;
            items[row].row.owner = owner ? 1u : 0u;
            items[row].row.within = within;
            if (!samplings[index].greedy || samplings[index].mask_words != 0u) {
                all_fast_greedy = false;
            }
            if (samplings[index].greedy || samplings[index].mask_words != 0u ||
                samplings[index].top_p != 1.0f) {
                all_direct = false;
            }
        }
        FLASH422B_CHECK(run_forward_rows_graphed(state, items, rows, 0u));
        if (all_fast_greedy) {
            FLASH422B_CHECK(sample_rows(state, items, rows, true, true,
                next_tokens + base, logprobs + base));
        } else {
            const SampleOutput<kBatchRows> sampled{batch<uint32_t>(state, BatchSamples), rows};
            uint32_t *device_tokens = sampled.tokens;
            float *device_logprobs = sampled.scores();
            float *batch_logits = batch<float>(state, BatchLogits);
            if (all_direct) {
                static_assert(sizeof(h200_sampling::Row) <= sizeof(BatchRow));
                static_assert(sizeof(h200_sampling::Workspace) <= kLocalVocab * sizeof(float));
                auto *staging = reinterpret_cast<uint8_t *>(next_pinned_batch_rows(state));
                if (!staging) return FLASH422B_ERR_CUDA;
                for (int row = 0; row < rows; ++row) {
                    const auto &s = samplings[base + row];
                    const h200_sampling::Row cfg = {
                        1.0f / s.temperature, s.min_p > 0.0f ? logf(s.min_p) : -INFINITY,
                        s.seed, s.step, s.domain};
                    std::memcpy(staging + row * sizeof(cfg), &cfg, sizeof(cfg));
                }
                auto *options = batch<h200_sampling::Row>(state, BatchMetadata);
                FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(options, staging,
                    rows * sizeof(h200_sampling::Row), cudaMemcpyHostToDevice, state.stream)));
                FLASH422B_CHECK(from_h200(h200_sampling::sample_rows(
                    batch_logits, batch_logits, kVocab, options, rows,
                    batch<h200_sampling::Workspace>(state, BatchLocalLogits),
                    device_tokens, device_logprobs, state.stream)));
            } else {
                for (int row = 0; row < rows; ++row) {
                    const Flash422bSampling &s = samplings[base + row];
                    const float *src_logits = batch_logits + static_cast<size_t>(row) * kVocab;
                    const float *use_logits = src_logits;
                    if (s.mask_words != 0u) {
                        float *masked = scratch<float>(state, ScratchSampleLogits);
                        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(masked, src_logits,
                            kVocab * sizeof(float), cudaMemcpyDeviceToDevice, state.stream)));
                        uint64_t *device_mask = scratch<uint64_t>(state, ScratchGrammarMask);
                        FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_mask, s.mask,
                            s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice, state.stream)));
                        flash422b_apply_grammar_mask_kernel<<<(kVocab + 255u) / 256u, 256, 0, state.stream>>>(
                            masked, device_mask, s.mask_words, kVocab);
                        FLASH422B_CHECK(launch_status());
                        use_logits = masked;
                    }
                    if (s.greedy) {
                        float *device_lse = scratch<float>(state, ScratchSequenceLse);
                        FLASH422B_CHECK(from_h200(h200_argmax(use_logits, kVocab,
                            device_tokens + row, state.stream)));
                        FLASH422B_CHECK(compute_sequence_lse_fast(state, use_logits,
                            static_cast<int>(kVocab), device_lse));
                        selected_logprob_kernel<<<1, 1, 0, state.stream>>>(
                            use_logits, device_lse, device_tokens + row, kVocab, device_logprobs + row);
                        FLASH422B_CHECK(launch_status());
                    } else {
                        float *probs = scratch<float>(state, ScratchSampleProbs);
                        FLASH422B_CHECK(from_h200(h200_min_p(use_logits, probs, kVocab,
                            s.temperature, s.top_p, s.min_p, state.stream)));
                        FLASH422B_CHECK(sample_distribution_fast(state, probs, static_cast<int>(kVocab),
                            s.seed, s.step, s.domain, device_tokens + row, device_logprobs + row));
                    }
                }
            }
            if (state.config.token_doorbell) {
                token_doorbell_device_kernel<<<1, 1, 0, state.stream>>>(state.config.token_doorbell,
                    device_tokens + rows - 1, device_logprobs + rows - 1, kVocab);
                FLASH422B_CHECK(launch_status());
            }
            FLASH422B_CHECK(sampled.publish(state, next_tokens + base, logprobs + base, items));
        }
        if (retire_draft) {
            for (int row = 0; row < rows; ++row) {
                Slot &slot = *items[row].slot;
                slot.draft_position = 0u;
                slot.draft_predicted = 0u;
                slot.logits_fresh = false;
            }
        } else {
            FLASH422B_CHECK(draft_rows(state, items, rows));
        }
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_mtp_batch(
        Flash422bEngine *engine, const uint32_t *slots, const uint64_t *generations,
        const uint64_t *const *pages, const size_t *page_counts, const uint8_t *depths,
        const Flash422bSampling *samplings, size_t count,
        uint32_t *out_tokens, float *out_logprobs, size_t out_stride, size_t *out_counts) {
    using namespace flash422b;
    if (!engine || !slots || !generations || !pages || !page_counts || !depths ||
        !samplings || !out_tokens || !out_logprobs || !out_counts || count == 0 ||
        engine->state.mtp.count == 0 || engine->state.config.mtp_depth == 0u) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    std::vector<uint8_t> seen(state.config.max_virtual_slots, 0);
    for (size_t i = 0; i < count; ++i) {
        const uint32_t s = slots[i];
        const uint8_t d = depths[i];
        if (s >= state.config.max_virtual_slots || seen[s] != 0 ||
            !pages[i] || page_counts[i] == 0 || page_counts[i] > state.max_pages_per_slot ||
            d == 0 || d > state.config.mtp_depth || d > 5 ||
            out_stride < static_cast<size_t>(d) + 1u ||
            (state.slots[s].active && state.slots[s].generation != generations[i])) {
            return FLASH422B_ERR_INVALID;
        }
        FLASH422B_CHECK(valid_sampling(&samplings[i]));
        seen[s] = 1;
    }
    if (count == 1) {
        size_t cap = out_stride;
        Flash422bStatus st = flash422b_mtp_with(engine, slots[0], generations[0],
            pages[0], page_counts[0], depths[0], &samplings[0],
            out_tokens, out_logprobs, &cap);
        if (st == FLASH422B_OK) {
            out_counts[0] = cap;
        }
        return st;
    }
    struct SeqCtx {
        bool saved;
        size_t global_idx;
        Slot *slot;
        HotSlot *hot;
        Slot initial_slot;
        std::vector<PageRef> initial_pages;
        uint64_t initial;
        uint64_t maximum;
        uint32_t prev_bonus;
        uint8_t depth;
        uint32_t row_base;
        uint32_t snap_base;
        uint32_t prob_base;
        int accepted;
        uint32_t drafts[5];
        uint32_t output[6];
        float logprobs[6];
        ~SeqCtx() {
            secure_zero(&initial_slot, sizeof(initial_slot));
            secure_zero(output, sizeof(output));
            secure_zero(logprobs, sizeof(logprobs));
            secure_zero(drafts, sizeof(drafts));
            secure_zero(&prev_bonus, sizeof(prev_bonus));
        }
    };
    const size_t max_seqs_cap = state.mtp_max_batch_seqs;
    size_t cursor = 0;
    while (cursor < count) {
        const bool chunk_sp = state.mtp_batch_single_pass &&
            state.slots[slots[cursor]].active &&
            state.slots[slots[cursor]].has_pending_bonus;
        std::vector<SeqCtx> chunk;
        chunk.reserve(max_seqs_cap);
        uint32_t total_rows = 0;
        uint32_t total_snaps = 0;
        uint32_t total_probs = 0;
        while (cursor < count && chunk.size() < max_seqs_cap) {
            const bool seq_sp = state.mtp_batch_single_pass &&
                state.slots[slots[cursor]].active &&
                state.slots[slots[cursor]].has_pending_bonus;
            if (!chunk.empty() && seq_sp != chunk_sp) {
                break;
            }
            const uint8_t d = depths[cursor];
            const uint32_t need_rows = chunk_sp ? static_cast<uint32_t>(d) + 1u : static_cast<uint32_t>(d);
            const uint32_t need_snaps = chunk_sp
                ? static_cast<uint32_t>(d)
                : (d > 1u ? static_cast<uint32_t>(d - 1u) : 0u);
            const uint32_t need_probs = samplings[cursor].greedy ? 0u : static_cast<uint32_t>(d);
            if (!chunk.empty() &&
                (total_rows + need_rows > kBatchRows ||
                 total_snaps + need_snaps > state.mtp_step_snap_cap ||
                 total_probs + need_probs > state.mtp_draft_probs_cap)) {
                break;
            }
            if (total_rows + need_rows > kBatchRows ||
                total_snaps + need_snaps > state.mtp_step_snap_cap ||
                total_probs + need_probs > state.mtp_draft_probs_cap) {
                size_t cap = out_stride;
                Flash422bStatus st = flash422b_mtp_with(engine, slots[cursor], generations[cursor],
                    pages[cursor], page_counts[cursor], d, &samplings[cursor],
                    out_tokens + cursor * out_stride,
                    out_logprobs + cursor * out_stride, &cap);
                if (st != FLASH422B_OK) {
                    return st;
                }
                out_counts[cursor] = cap;
                ++cursor;
                continue;
            }
            SeqCtx &ctx = chunk.emplace_back();
            ctx.global_idx = cursor;
            ctx.depth = d;
            ctx.row_base = total_rows;
            ctx.snap_base = total_snaps;
            ctx.prob_base = total_probs;
            total_rows += need_rows;
            total_snaps += need_snaps;
            total_probs += need_probs;
            ++cursor;
        }
        if (chunk.empty()) {
            continue;
        }
        if (chunk.size() == 1) {
            const size_t gi = chunk[0].global_idx;
            size_t cap = out_stride;
            Flash422bStatus st = flash422b_mtp_with(engine, slots[gi], generations[gi],
                pages[gi], page_counts[gi], depths[gi], &samplings[gi],
                out_tokens + gi * out_stride, out_logprobs + gi * out_stride, &cap);
            if (st != FLASH422B_OK) {
                return st;
            }
            out_counts[gi] = cap;
            continue;
        }
        FLASH422B_CHECK(ensure_verification(state, chunk.size(), total_snaps));
        std::vector<uint32_t> chunk_initial_free(state.free_pages, state.free_pages + state.free_count);
        uint32_t *all_drafts_dev = static_cast<uint32_t *>(state.mtp_batch_drafts.ptr);
        uint32_t *flat_drafts_dev = static_cast<uint32_t *>(state.mtp_batch_flat_drafts.ptr);
        float *all_probs_dev = static_cast<float *>(state.mtp_draft_probs.ptr);
        H200DraftSampleDesc *draft_descs_dev =
            static_cast<H200DraftSampleDesc *>(state.mtp_draft_descs.ptr);
        H200MtpVerifyDesc *verify_descs_dev =
            static_cast<H200MtpVerifyDesc *>(state.mtp_verify_descs.ptr);
        if (!all_drafts_dev || !flat_drafts_dev || !state.mtp_batch_accepted.ptr ||
            !state.mtp_batch_output.ptr || !state.mtp_batch_logprobs.ptr ||
            !state.mtp_batch_gather_offsets.ptr || !draft_descs_dev || !verify_descs_dev ||
            !state.pinned_mtp_accepted || !state.pinned_mtp_output ||
            !state.pinned_mtp_logprobs || !state.pinned_mtp_drafts ||
            !state.pinned_mtp_gather_offsets || !state.pinned_mtp_draft_descs ||
            !state.pinned_mtp_verify_descs) {
            return FLASH422B_ERR_CUDA;
        }
        int sampling_mode = 0;
        {
            bool any_mask = false;
            bool any_greedy = false;
            bool any_minp = false;
            bool any_topp = false;
            for (size_t ci = 0; ci < chunk.size(); ++ci) {
                const Flash422bSampling &s = samplings[chunk[ci].global_idx];
                if (s.mask_words != 0u) {
                    any_mask = true;
                }
                if (s.greedy) {
                    any_greedy = true;
                } else if (s.top_p == 1.0f) {
                    any_minp = true;
                } else {
                    any_topp = true;
                }
            }
            if (!any_mask && !any_topp && chunk.size() <= 64u) {
                if (any_greedy && !any_minp) {
                    sampling_mode = 1;
                } else if (any_minp && !any_greedy) {
                    sampling_mode = 2;
                }
            }
        }
        BatchItem verify_items[kBatchRows];
        ScopedWipe wipe_verify_items(verify_items);
        int32_t step_snaps[kBatchRows];
        for (uint32_t r = 0; r < kBatchRows; ++r) {
            step_snaps[r] = -1;
        }
        Flash422bStatus status = FLASH422B_OK;
        size_t prepared = 0;
        uint8_t max_chunk_depth = 0u;
        for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
            SeqCtx &ctx = chunk[ci];
            const size_t gi = ctx.global_idx;
            status = prepare_slot(state, slots[gi], generations[gi], &ctx.slot, &ctx.hot);
            if (status != FLASH422B_OK) {
                break;
            }
            if (!chunk_sp && ctx.slot->has_pending_bonus) {
                const uint64_t ord = flash422b_logical_ordinal(state, ctx.slot->position);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    ctx.slot->position % 2u == static_cast<uint64_t>(state.config.rank);
                if (owner && ord >= page_counts[gi]) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
                status = flush_pending_bonus(state, *ctx.slot, *ctx.hot,
                    owner ? pages[gi][ord] : 0u);
                if (status != FLASH422B_OK) {
                    break;
                }
            }
            prepared = ci + 1u;
            if (ctx.slot->predicted_emitted != 0u) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            const uint64_t initial = ctx.slot->position;
            if (initial == 0 || ctx.slot->draft_position != initial) {
                status = FLASH422B_ERR_UNSUPPORTED;
                break;
            }
            if (chunk_sp && (!ctx.slot->has_pending_bonus || ctx.slot->pending_bonus >= kVocab)) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            const uint64_t maximum = initial + ctx.depth + 1u;
            if (initial > state.config.max_context ||
                ctx.depth + 1u > state.config.max_context - initial) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            const uint64_t initial_local = owned_prefix(state, initial);
            const uint64_t maximum_local = owned_prefix(state, maximum);
            const uint64_t initial_required = flash422b_local_ordinal(state,
                initial_local + state.local_page_tokens - 1u);
            const uint64_t required = flash422b_local_ordinal(state,
                maximum_local + state.local_page_tokens - 1u);
            if (initial_required != ctx.slot->page_count || required > state.max_pages_per_slot ||
                required < initial_required || required - initial_required > state.free_count) {
                status = FLASH422B_ERR_INVALID;
                break;
            }
            for (uint32_t p = 0; p < ctx.slot->page_count; ++p) {
                const PageRef &ref = ctx.slot->pages[p];
                if (ref.physical == kInvalidIndex || ref.generation != ctx.slot->generation ||
                    ref.tokens != page_prefix_tokens(state, initial_local, p)) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
            }
            if (status != FLASH422B_OK) {
                break;
            }
            for (uint32_t step = 0; step <= ctx.depth; ++step) {
                const uint64_t position = initial + step;
                const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                const bool owner = state.config.mode != FLASH422B_DCP2 ||
                    position % 2u == static_cast<uint64_t>(state.config.rank);
                if (!owner) {
                    continue;
                }
                if (ordinal >= page_counts[gi] ||
                    (ordinal < ctx.slot->page_count &&
                     (ctx.slot->pages[ordinal].logical != pages[gi][ordinal] ||
                      ctx.slot->pages[ordinal].generation != ctx.slot->generation))) {
                    status = FLASH422B_ERR_INVALID;
                    break;
                }
            }
            if (status != FLASH422B_OK) {
                break;
            }
            if (!chunk_sp && !ctx.slot->logits_fresh) {
                status = refresh_mtp_logits(state, *ctx.hot);
                if (status != FLASH422B_OK) {
                    break;
                }
                ctx.slot->logits_fresh = true;
            }
            ctx.initial = initial;
            ctx.maximum = maximum;
            ctx.prev_bonus = chunk_sp ? ctx.slot->pending_bonus : 0u;
            ctx.initial_slot = *ctx.slot;
            ctx.initial_pages.assign(ctx.slot->pages, ctx.slot->pages + required);
            if (ctx.depth > max_chunk_depth) {
                max_chunk_depth = ctx.depth;
            }
            status = snapshot_hot(state, *ctx.hot, ci);
            if (status != FLASH422B_OK) break;
            ctx.saved = true;
            if (chunk_sp) {
                state.pinned_mtp_drafts[ci * 6u] = ctx.prev_bonus;
            }
        }
        if (chunk_sp) {
            if (status == FLASH422B_OK) {
                status = cuda_status(cudaMemcpyAsync(all_drafts_dev, state.pinned_mtp_drafts,
                    chunk.size() * 6u * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, state.stream));
            }
            for (uint32_t step = 0; step < max_chunk_depth && status == FLASH422B_OK; ++step) {
                BatchItem draft_items[kBatchRows];
                ScopedWipe wipe_draft_items(draft_items);
                size_t active_ci[kBatchRows];
                uint64_t saved_pos[kBatchRows];
                int active_count = 0;
                uint16_t *draft_h_in = batch<uint16_t>(state, BatchTargetHidden);
                for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                    SeqCtx &ctx = chunk[ci];
                    if (step >= ctx.depth) {
                        continue;
                    }
                    const size_t gi = ctx.global_idx;
                    const uint64_t position = ctx.initial + step;
                    const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                    const bool owner = state.config.mode != FLASH422B_DCP2 ||
                        position % 2u == static_cast<uint64_t>(state.config.rank);
                    uint32_t physical = kInvalidIndex;
                    bool is_owner = false;
                    uint32_t within = 0;
                    if (owner && ordinal >= page_counts[gi]) {
                        status = FLASH422B_ERR_INVALID;
                        break;
                    }
                    status = page_at(state, *ctx.slot, *ctx.hot, position,
                        owner ? pages[gi][ordinal] : 0u, &physical, &is_owner, &within);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    const void *h_src = step == 0u ? ctx.hot->target_hidden.ptr
                        : ctx.hot->draft_hidden.ptr;
                    status = cuda_status(cudaMemcpyAsync(
                        draft_h_in + static_cast<size_t>(active_count) * kHidden,
                        h_src, kHidden * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, state.stream));
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    state.pinned_mtp_gather_offsets[
                        static_cast<size_t>(step) * kBatchRows + active_count] =
                        static_cast<uint32_t>(ci * 6u + step);
                    saved_pos[active_count] = ctx.slot->position;
                    ctx.slot->position = ctx.slot->draft_position;
                    draft_items[active_count].slot = ctx.slot;
                    draft_items[active_count].hot = ctx.hot;
                    draft_items[active_count].row = BatchRow{};
                    draft_items[active_count].row.position = position;
                    draft_items[active_count].row.logical_page = owner ? pages[gi][ordinal] : 0u;
                    draft_items[active_count].row.physical = physical;
                    draft_items[active_count].row.within = within;
                    draft_items[active_count].row.token = 0u;
                    draft_items[active_count].row.sequence = slots[gi];
                    draft_items[active_count].row.time = step;
                    draft_items[active_count].row.owner = is_owner ? 1u : 0u;
                    active_ci[active_count] = ci;
                    ++active_count;
                }
                if (status == FLASH422B_OK && active_count > 0) {
                    uint32_t *gather_offsets_host = state.pinned_mtp_gather_offsets +
                        static_cast<size_t>(step) * kBatchRows;
                    uint32_t *gather_offsets_dev =
                        static_cast<uint32_t *>(state.mtp_batch_gather_offsets.ptr) +
                        static_cast<size_t>(step) * kBatchRows;
                    status = cuda_status(cudaMemcpyAsync(gather_offsets_dev,
                        gather_offsets_host,
                        static_cast<size_t>(active_count) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        flash422b_gather_u32_kernel<<<1, static_cast<unsigned int>(active_count), 0, state.stream>>>(
                            all_drafts_dev, gather_offsets_dev, flat_drafts_dev,
                            static_cast<uint32_t>(active_count));
                        status = launch_status();
                    }
                    if (status == FLASH422B_OK) {
                        status = forward_mtp_rows(state, draft_items, active_count,
                            draft_h_in, flat_drafts_dev, false, false);
                    }
                    for (int a = 0; a < active_count; ++a) {
                        if (status == FLASH422B_OK) {
                            draft_items[a].slot->draft_position = draft_items[a].slot->position;
                        }
                        draft_items[a].slot->position = saved_pos[a];
                    }
                    if (status == FLASH422B_OK) {
                        float *batch_logits = batch<float>(state, BatchLogits);
                        if (sampling_mode != 0) {
                            H200DraftSampleDesc *host_descs = state.pinned_mtp_draft_descs +
                                static_cast<size_t>(step) * kBatchRows;
                            H200DraftSampleDesc *dev_descs = draft_descs_dev +
                                static_cast<size_t>(step) * kBatchRows;
                            for (int a = 0; a < active_count; ++a) {
                                const size_t ci = active_ci[a];
                                const SeqCtx &ctx = chunk[ci];
                                const Flash422bSampling &s = samplings[ctx.global_idx];
                                float *seq_probs_dev = (!s.greedy && all_probs_dev)
                                    ? (all_probs_dev + static_cast<size_t>(ctx.prob_base + step) * kVocab)
                                    : nullptr;
                                H200DraftSampleDesc d = {};
                                d.logits = batch_logits + static_cast<size_t>(a) * kVocab;
                                d.grammar_mask = nullptr;
                                d.mask_words = 0u;
                                d.temperature = s.temperature;
                                d.top_p = s.top_p;
                                d.min_p = s.min_p;
                                d.greedy = static_cast<int>(s.greedy);
                                d.seed = s.seed;
                                d.step = s.step + static_cast<uint64_t>(step);
                                d.out_token = all_drafts_dev + ci * 6u + step + 1u;
                                d.out_probs = seq_probs_dev;
                                host_descs[a] = d;
                            }
                            status = cuda_status(cudaMemcpyAsync(dev_descs, host_descs,
                                static_cast<size_t>(active_count) * sizeof(H200DraftSampleDesc),
                                cudaMemcpyHostToDevice, state.stream));
                            if (status == FLASH422B_OK) {
                                status = from_h200(h200_draft_sample_batch(
                                    dev_descs, active_count, static_cast<int>(kVocab),
                                    sampling_mode, state.stream));
                            }
                        } else {
                            for (int a = 0; a < active_count && status == FLASH422B_OK; ++a) {
                                const size_t ci = active_ci[a];
                                const SeqCtx &ctx = chunk[ci];
                                const Flash422bSampling &s = samplings[ctx.global_idx];
                                const uint64_t *dev_mask = nullptr;
                                size_t mask_words = 0;
                                if (s.mask_words != 0u) {
                                    uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                                    status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                                        s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                        state.stream));
                                    if (status != FLASH422B_OK) {
                                        break;
                                    }
                                    dev_mask = mask_buf;
                                    mask_words = s.mask_words;
                                }
                                float *seq_probs_dev = (!s.greedy && all_probs_dev)
                                    ? (all_probs_dev + static_cast<size_t>(ctx.prob_base + step) * kVocab)
                                    : nullptr;
                                status = draft_sample_device(state,
                                    batch_logits + static_cast<size_t>(a) * kVocab,
                                    &s, dev_mask, mask_words, static_cast<uint64_t>(step),
                                    all_drafts_dev + ci * 6u + step + 1u, seq_probs_dev);
                            }
                        }
                    }
                }
            }
            for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                SeqCtx &ctx = chunk[ci];
                const size_t gi = ctx.global_idx;
                uint64_t prev_ordinal = UINT64_MAX;
                uint32_t pending_in_page = 0;
                const uint32_t vrows = static_cast<uint32_t>(ctx.depth) + 1u;
                for (uint32_t row = 0; row < vrows && status == FLASH422B_OK; ++row) {
                    const uint64_t position = ctx.initial + row;
                    const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                    const bool owner = state.config.mode != FLASH422B_DCP2 ||
                        position % 2u == static_cast<uint64_t>(state.config.rank);
                    uint32_t pending = 0;
                    if (owner) {
                        if (ordinal == prev_ordinal) {
                            ++pending_in_page;
                        } else {
                            prev_ordinal = ordinal;
                            pending_in_page = 0;
                        }
                        pending = pending_in_page;
                    }
                    uint32_t physical = kInvalidIndex;
                    bool is_owner = false;
                    uint32_t within = 0;
                    status = page_at(state, *ctx.slot, *ctx.hot, position,
                        owner ? pages[gi][ordinal] : 0u, &physical, &is_owner, &within, pending);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    const uint32_t r = ctx.row_base + row;
                    state.pinned_mtp_gather_offsets[6u * kBatchRows + r] =
                        static_cast<uint32_t>(ci * 6u + row);
                    verify_items[r].slot = ctx.slot;
                    verify_items[r].hot = ctx.hot;
                    verify_items[r].row = BatchRow{};
                    verify_items[r].row.position = position;
                    verify_items[r].row.logical_page = owner ? pages[gi][ordinal] : 0u;
                    verify_items[r].row.physical = physical;
                    verify_items[r].row.within = within;
                    verify_items[r].row.token = 0u;
                    verify_items[r].row.sequence = slots[gi];
                    verify_items[r].row.time = row;
                    verify_items[r].row.owner = is_owner ? 1u : 0u;
                    if (row < ctx.depth) {
                        step_snaps[r] = static_cast<int32_t>(ctx.snap_base + row);
                    }
                }
            }
            if (status == FLASH422B_OK) {
                uint32_t *gather_offsets_host = state.pinned_mtp_gather_offsets + 6u * kBatchRows;
                uint32_t *gather_offsets_dev =
                    static_cast<uint32_t *>(state.mtp_batch_gather_offsets.ptr) + 6u * kBatchRows;
                status = cuda_status(cudaMemcpyAsync(gather_offsets_dev,
                    gather_offsets_host,
                    static_cast<size_t>(total_rows) * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, state.stream));
                if (status == FLASH422B_OK) {
                    flash422b_gather_u32_kernel<<<(total_rows + 255u) / 256u, 256, 0, state.stream>>>(
                        all_drafts_dev, gather_offsets_dev, flat_drafts_dev, total_rows);
                    status = launch_status();
                }
            }
            if (status == FLASH422B_OK) {
                status = run_forward_rows_graphed(state, verify_items, static_cast<int>(total_rows),
                    3u, step_snaps, flat_drafts_dev);
            }
            if (status == FLASH422B_OK) {
                float *batch_logits = batch<float>(state, BatchLogits);
                int *batch_acc = static_cast<int *>(state.mtp_batch_accepted.ptr);
                uint32_t *batch_out = static_cast<uint32_t *>(state.mtp_batch_output.ptr);
                float *batch_lp = static_cast<float *>(state.mtp_batch_logprobs.ptr);
                if (sampling_mode != 0) {
                    for (size_t ci = 0; ci < chunk.size(); ++ci) {
                        const SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        const float *row0 = batch_logits + static_cast<size_t>(ctx.row_base) * kVocab;
                        const float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        H200MtpVerifyDesc v = {};
                        v.drafts = all_drafts_dev + ci * 6u + 1u;
                        v.row0_logits = row0;
                        v.row1_logits = row0 + kVocab;
                        v.draft_probs = seq_probs_dev;
                        v.grammar_mask = nullptr;
                        v.mask_words = 0u;
                        v.depth = static_cast<int>(ctx.depth);
                        v.temperature = s.temperature;
                        v.top_p = s.top_p;
                        v.min_p = s.min_p;
                        v.greedy = static_cast<int>(s.greedy);
                        v.seed = s.seed;
                        v.step = s.step;
                        v.accepted = batch_acc + ci;
                        v.output = batch_out + ci * 6u;
                        v.out_logprobs = batch_lp + ci * 6u;
                        state.pinned_mtp_verify_descs[ci] = v;
                    }
                    status = cuda_status(cudaMemcpyAsync(verify_descs_dev,
                        state.pinned_mtp_verify_descs,
                        chunk.size() * sizeof(H200MtpVerifyDesc),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        status = from_h200(h200_mtp_verify_leviathan_batch(
                            verify_descs_dev, static_cast<int>(chunk.size()),
                            static_cast<int>(max_chunk_depth), static_cast<int>(kVocab),
                            sampling_mode, state.stream));
                    }
                } else {
                    for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                        const SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        const uint64_t *dev_mask = nullptr;
                        size_t mask_words = 0;
                        if (s.mask_words != 0u) {
                            uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                            status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                                s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                state.stream));
                            if (status != FLASH422B_OK) {
                                break;
                            }
                            dev_mask = mask_buf;
                            mask_words = s.mask_words;
                        }
                        const float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        status = from_h200(h200_mtp_verify_leviathan(
                            all_drafts_dev + ci * 6u + 1u,
                            batch_logits + static_cast<size_t>(ctx.row_base) * kVocab,
                            seq_probs_dev, dev_mask, mask_words, static_cast<int>(ctx.depth),
                            static_cast<int>(kVocab), s.temperature, s.top_p, s.min_p,
                            static_cast<int>(s.greedy), s.seed, s.step,
                            batch_acc + ci, batch_out + ci * 6u, batch_lp + ci * 6u, state.stream));
                    }
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_drafts, all_drafts_dev,
                        chunk.size() * 6u * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_accepted, batch_acc,
                        chunk.size() * sizeof(int), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_output, batch_out,
                        chunk.size() * 6u * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_logprobs, batch_lp,
                        chunk.size() * 6u * sizeof(float), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaStreamSynchronize(state.stream));
                }
                if (status == FLASH422B_OK) {
                    for (size_t ci = 0; ci < chunk.size(); ++ci) {
                        SeqCtx &ctx = chunk[ci];
                        ctx.accepted = state.pinned_mtp_accepted[ci];
                        std::memcpy(ctx.drafts, state.pinned_mtp_drafts + ci * 6u + 1u,
                            ctx.depth * sizeof(uint32_t));
                        std::memcpy(ctx.output, state.pinned_mtp_output + ci * 6u,
                            (static_cast<size_t>(ctx.depth) + 1u) * sizeof(uint32_t));
                        std::memcpy(ctx.logprobs, state.pinned_mtp_logprobs + ci * 6u,
                            (static_cast<size_t>(ctx.depth) + 1u) * sizeof(float));
                        if (ctx.accepted < 0 || ctx.accepted > ctx.depth) {
                            status = FLASH422B_ERR_CUDA;
                            break;
                        }
                        for (int k = 0; k <= ctx.accepted; ++k) {
                            if (ctx.output[k] >= kVocab || !std::isfinite(ctx.logprobs[k])) {
                                status = FLASH422B_ERR_CUDA;
                                break;
                            }
                        }
                        if (status != FLASH422B_OK) {
                            break;
                        }
                    }
                }
            }
            if (status == FLASH422B_OK) {
                BatchItem bonus_draft_items[kBatchRows];
                ScopedWipe wipe_bonus_draft_items(bonus_draft_items);
                size_t bonus_ci[kBatchRows];
                uint64_t bonus_selected[kBatchRows];
                int bonus_count = 0;
                uint16_t *draft_h_in = batch<uint16_t>(state, BatchTargetHidden);
                for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                    SeqCtx &ctx = chunk[ci];
                    const size_t gi = ctx.global_idx;
                    const int accepted = ctx.accepted;
                    const uint64_t selected = ctx.initial + 1u + static_cast<uint64_t>(accepted);
                    const uint64_t maximum = ctx.initial + static_cast<uint64_t>(ctx.depth) + 1u;
                    if (accepted == ctx.depth) {
                        const uint64_t last_pos = ctx.initial + ctx.depth;
                        const uint64_t ordinal = flash422b_logical_ordinal(state, last_pos);
                        const bool owner = state.config.mode != FLASH422B_DCP2 ||
                            last_pos % 2u == static_cast<uint64_t>(state.config.rank);
                        if (owner && ordinal >= page_counts[gi]) {
                            status = FLASH422B_ERR_INVALID;
                            break;
                        }
                        ctx.slot->position = last_pos;
                        uint32_t physical = kInvalidIndex;
                        bool is_owner = false;
                        uint32_t within = 0;
                        status = page_at(state, *ctx.slot, *ctx.hot, last_pos,
                            owner ? pages[gi][ordinal] : 0u, &physical, &is_owner, &within);
                        if (status != FLASH422B_OK) {
                            break;
                        }
                        status = cuda_status(cudaMemcpyAsync(
                            draft_h_in + static_cast<size_t>(bonus_count) * kHidden,
                            static_cast<const uint16_t *>(state.mtp_step_target_hidden.ptr) +
                                static_cast<size_t>(ctx.snap_base + ctx.depth - 1u) * kHidden,
                            kHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream));
                        if (status != FLASH422B_OK) {
                            break;
                        }
                        state.pinned_mtp_drafts[bonus_count] = ctx.drafts[ctx.depth - 1u];
                        bonus_draft_items[bonus_count].slot = ctx.slot;
                        bonus_draft_items[bonus_count].hot = ctx.hot;
                        bonus_draft_items[bonus_count].row = BatchRow{};
                        bonus_draft_items[bonus_count].row.position = last_pos;
                        bonus_draft_items[bonus_count].row.logical_page =
                            owner ? pages[gi][ordinal] : 0u;
                        bonus_draft_items[bonus_count].row.physical = physical;
                        bonus_draft_items[bonus_count].row.within = within;
                        bonus_draft_items[bonus_count].row.token = ctx.drafts[ctx.depth - 1u];
                        bonus_draft_items[bonus_count].row.sequence = slots[gi];
                        bonus_draft_items[bonus_count].row.owner = is_owner ? 1u : 0u;
                        bonus_ci[bonus_count] = ci;
                        bonus_selected[bonus_count] = selected;
                        ++bonus_count;
                    } else {
                        const uint64_t tail_start = owned_prefix(state, selected);
                        const uint64_t tail_end = owned_prefix(state, maximum);
                        for (uint32_t page = 0; page < ctx.slot->page_count && tail_start < tail_end; ++page) {
                            const uint32_t physical = ctx.slot->pages[page].physical;
                            if (physical == kInvalidIndex) {
                                continue;
                            }
                            const uint64_t page_start = static_cast<uint64_t>(page) * state.local_page_tokens;
                            const uint64_t page_end = page_start + state.local_page_tokens;
                            const uint64_t begin = std::max(tail_start, page_start);
                            const uint64_t end = std::min(tail_end, page_end);
                            if (begin < end) {
                                status = cuda_status(cudaMemsetAsync(physical_page(state, physical) +
                                    static_cast<size_t>(begin - page_start) * state.token_bytes, 0,
                                    static_cast<size_t>(end - begin) * state.token_bytes, state.stream));
                                if (status != FLASH422B_OK) {
                                    break;
                                }
                            }
                        }
                        if (status == FLASH422B_OK) {
                            status = restore_step_snapshot(state, *ctx.hot,
                                ctx.snap_base + static_cast<uint32_t>(accepted));
                        }
                        if (status != FLASH422B_OK) {
                            break;
                        }
                        const uint64_t selected_local = owned_prefix(state, selected);
                        const uint32_t keep_pages = static_cast<uint32_t>(flash422b_local_ordinal(
                            state, selected_local + state.local_page_tokens - 1u));
                        if (keep_pages > ctx.slot->page_count || keep_pages > state.max_pages_per_slot) {
                            status = FLASH422B_ERR_INVALID;
                            break;
                        }
                        const bool shrunk = keep_pages < ctx.slot->page_count;
                        for (uint32_t page = keep_pages; page < ctx.slot->page_count; ++page) {
                            if (ctx.slot->pages[page].physical != kInvalidIndex) {
                                status = release_physical(state, ctx.slot->pages[page].physical);
                                if (status != FLASH422B_OK) {
                                    break;
                                }
                                ctx.slot->pages[page].physical = kInvalidIndex;
                                ctx.slot->pages[page].tokens = 0u;
                            }
                        }
                        if (status != FLASH422B_OK) {
                            break;
                        }
                        for (uint32_t page = 0; page < keep_pages; ++page) {
                            ctx.slot->pages[page].tokens = page_prefix_tokens(state, selected_local, page);
                        }
                        ctx.slot->page_count = keep_pages;
                        if (shrunk) {
                            status = cuda_status(cudaMemsetAsync(ctx.hot->device_pages.ptr, 0,
                                ctx.hot->device_pages.bytes, state.stream));
                        }
                        if (status == FLASH422B_OK && ctx.slot->page_count != 0u) {
                            status = cuda_status(cudaMemcpyAsync(ctx.hot->device_pages.ptr,
                                ctx.slot->pages, ctx.slot->page_count * sizeof(PageRef),
                                cudaMemcpyHostToDevice, state.stream));
                        }
                    }
                    ctx.slot->position = selected;
                    ctx.slot->draft_position = selected;
                    ctx.slot->input_token = accepted == 0 ? ctx.prev_bonus : ctx.drafts[accepted - 1];
                    ctx.slot->pending_bonus = ctx.output[accepted];
                    ctx.slot->has_pending_bonus = true;
                    ctx.slot->predicted = ctx.output[accepted];
                    ctx.slot->predicted_emitted = 0u;
                    ctx.slot->logits_fresh = false;
                }
                if (status == FLASH422B_OK && bonus_count > 0) {
                    for (int b = 0; b < bonus_count; ++b) {
                        bonus_draft_items[b].slot->position = bonus_draft_items[b].row.position;
                    }
                    status = cuda_status(cudaMemcpyAsync(flat_drafts_dev, state.pinned_mtp_drafts,
                        static_cast<size_t>(bonus_count) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        status = forward_mtp_rows(state, bonus_draft_items, bonus_count,
                            draft_h_in, flat_drafts_dev, true, false);
                    }
                    for (int b = 0; b < bonus_count; ++b) {
                        SeqCtx &ctx = chunk[bonus_ci[b]];
                        ctx.slot->position = bonus_selected[b];
                        ctx.slot->draft_position = bonus_selected[b];
                    }
                }
            }
        } else {
            if (status == FLASH422B_OK) {
                if (sampling_mode != 0) {
                    H200DraftSampleDesc *host_descs = state.pinned_mtp_draft_descs;
                    H200DraftSampleDesc *dev_descs = draft_descs_dev;
                    for (size_t ci = 0; ci < chunk.size(); ++ci) {
                        const SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        H200DraftSampleDesc d = {};
                        d.logits = static_cast<const float *>(ctx.hot->draft_logits.ptr);
                        d.grammar_mask = nullptr;
                        d.mask_words = 0u;
                        d.temperature = s.temperature;
                        d.top_p = s.top_p;
                        d.min_p = s.min_p;
                        d.greedy = static_cast<int>(s.greedy);
                        d.seed = s.seed;
                        d.step = s.step;
                        d.out_token = all_drafts_dev + ctx.row_base;
                        d.out_probs = seq_probs_dev;
                        host_descs[ci] = d;
                    }
                    status = cuda_status(cudaMemcpyAsync(dev_descs, host_descs,
                        chunk.size() * sizeof(H200DraftSampleDesc),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        status = from_h200(h200_draft_sample_batch(
                            dev_descs, static_cast<int>(chunk.size()),
                            static_cast<int>(kVocab), sampling_mode, state.stream));
                    }
                } else {
                    for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                        const SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        const uint64_t *dev_mask = nullptr;
                        size_t mask_words = 0;
                        if (s.mask_words != 0u) {
                            uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                            status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                                s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                state.stream));
                            if (status != FLASH422B_OK) {
                                break;
                            }
                            dev_mask = mask_buf;
                            mask_words = s.mask_words;
                        }
                        float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        status = draft_sample_device(state,
                            static_cast<const float *>(ctx.hot->draft_logits.ptr),
                            &s, dev_mask, mask_words, 0ull,
                            all_drafts_dev + ctx.row_base, seq_probs_dev);
                    }
                }
            }
            const uint32_t draft_limit = state.mtp_batch_single_pass
                ? (max_chunk_depth > 0u ? static_cast<uint32_t>(max_chunk_depth - 1u) : 0u)
                : static_cast<uint32_t>(max_chunk_depth);
            for (uint32_t step = 1; step <= draft_limit && status == FLASH422B_OK; ++step) {
                BatchItem draft_items[kBatchRows];
                ScopedWipe wipe_draft_items(draft_items);
                size_t active_ci[kBatchRows];
                uint64_t saved_pos[kBatchRows];
                int active_count = 0;
                uint16_t *draft_h_in = batch<uint16_t>(state, BatchTargetHidden);
                for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                    SeqCtx &ctx = chunk[ci];
                    if (state.mtp_batch_single_pass ? (step >= ctx.depth) : (step > ctx.depth)) {
                        continue;
                    }
                    const size_t gi = ctx.global_idx;
                    const uint64_t position = ctx.initial + step - 1u;
                    const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                    const bool owner = state.config.mode != FLASH422B_DCP2 ||
                        position % 2u == static_cast<uint64_t>(state.config.rank);
                    uint32_t physical = kInvalidIndex;
                    bool is_owner = false;
                    uint32_t within = 0;
                    if (owner && ordinal >= page_counts[gi]) {
                        status = FLASH422B_ERR_INVALID;
                        break;
                    }
                    status = page_at(state, *ctx.slot, *ctx.hot, position,
                        owner ? pages[gi][ordinal] : 0u, &physical, &is_owner, &within);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    status = cuda_status(cudaMemcpyAsync(
                        draft_h_in + static_cast<size_t>(active_count) * kHidden,
                        ctx.hot->draft_hidden.ptr, kHidden * sizeof(uint16_t),
                        cudaMemcpyDeviceToDevice, state.stream));
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    state.pinned_mtp_gather_offsets[
                        static_cast<size_t>(step) * kBatchRows + active_count] =
                        ctx.row_base + (step - 1u);
                    saved_pos[active_count] = ctx.slot->position;
                    ctx.slot->position = ctx.slot->draft_position;
                    draft_items[active_count].slot = ctx.slot;
                    draft_items[active_count].hot = ctx.hot;
                    draft_items[active_count].row = BatchRow{};
                    draft_items[active_count].row.position = position;
                    draft_items[active_count].row.logical_page = owner ? pages[gi][ordinal] : 0u;
                    draft_items[active_count].row.physical = physical;
                    draft_items[active_count].row.within = within;
                    draft_items[active_count].row.token = 0u;
                    draft_items[active_count].row.sequence = slots[gi];
                    draft_items[active_count].row.time = step - 1u;
                    draft_items[active_count].row.owner = is_owner ? 1u : 0u;
                    active_ci[active_count] = ci;
                    ++active_count;
                }
                if (status == FLASH422B_OK && active_count > 0) {
                    uint32_t *gather_offsets_host = state.pinned_mtp_gather_offsets +
                        static_cast<size_t>(step) * kBatchRows;
                    uint32_t *gather_offsets_dev =
                        static_cast<uint32_t *>(state.mtp_batch_gather_offsets.ptr) +
                        static_cast<size_t>(step) * kBatchRows;
                    status = cuda_status(cudaMemcpyAsync(gather_offsets_dev,
                        gather_offsets_host,
                        static_cast<size_t>(active_count) * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        flash422b_gather_u32_kernel<<<1, static_cast<unsigned int>(active_count), 0, state.stream>>>(
                            all_drafts_dev, gather_offsets_dev, flat_drafts_dev,
                            static_cast<uint32_t>(active_count));
                        status = launch_status();
                    }
                    if (status == FLASH422B_OK) {
                        status = forward_mtp_rows(state, draft_items, active_count,
                            draft_h_in, flat_drafts_dev, false, false);
                    }
                    for (int a = 0; a < active_count; ++a) {
                        if (status == FLASH422B_OK) {
                            draft_items[a].slot->draft_position = draft_items[a].slot->position;
                        }
                        draft_items[a].slot->position = saved_pos[a];
                    }
                    if (status == FLASH422B_OK) {
                        float *batch_logits = batch<float>(state, BatchLogits);
                        if (sampling_mode != 0) {
                            int sample_count = 0;
                            H200DraftSampleDesc *host_descs = state.pinned_mtp_draft_descs +
                                static_cast<size_t>(step) * kBatchRows;
                            H200DraftSampleDesc *dev_descs = draft_descs_dev +
                                static_cast<size_t>(step) * kBatchRows;
                            for (int a = 0; a < active_count; ++a) {
                                const SeqCtx &ctx = chunk[active_ci[a]];
                                if (step >= ctx.depth) {
                                    continue;
                                }
                                const Flash422bSampling &s = samplings[ctx.global_idx];
                                float *seq_probs_dev = (!s.greedy && all_probs_dev)
                                    ? (all_probs_dev + static_cast<size_t>(ctx.prob_base + step) * kVocab)
                                    : nullptr;
                                H200DraftSampleDesc d = {};
                                d.logits = batch_logits + static_cast<size_t>(a) * kVocab;
                                d.grammar_mask = nullptr;
                                d.mask_words = 0u;
                                d.temperature = s.temperature;
                                d.top_p = s.top_p;
                                d.min_p = s.min_p;
                                d.greedy = static_cast<int>(s.greedy);
                                d.seed = s.seed;
                                d.step = s.step + static_cast<uint64_t>(step);
                                d.out_token = all_drafts_dev + ctx.row_base + step;
                                d.out_probs = seq_probs_dev;
                                host_descs[sample_count++] = d;
                            }
                            if (sample_count > 0) {
                                status = cuda_status(cudaMemcpyAsync(dev_descs, host_descs,
                                    static_cast<size_t>(sample_count) * sizeof(H200DraftSampleDesc),
                                    cudaMemcpyHostToDevice, state.stream));
                                if (status == FLASH422B_OK) {
                                    status = from_h200(h200_draft_sample_batch(
                                        dev_descs, sample_count, static_cast<int>(kVocab),
                                        sampling_mode, state.stream));
                                }
                            }
                        } else {
                            for (int a = 0; a < active_count && status == FLASH422B_OK; ++a) {
                                const SeqCtx &ctx = chunk[active_ci[a]];
                                if (step >= ctx.depth) {
                                    continue;
                                }
                                const Flash422bSampling &s = samplings[ctx.global_idx];
                                const uint64_t *dev_mask = nullptr;
                                size_t mask_words = 0;
                                if (s.mask_words != 0u) {
                                    uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                                    status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                                        s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                        state.stream));
                                    if (status != FLASH422B_OK) {
                                        break;
                                    }
                                    dev_mask = mask_buf;
                                    mask_words = s.mask_words;
                                }
                                float *seq_probs_dev = (!s.greedy && all_probs_dev)
                                    ? (all_probs_dev + static_cast<size_t>(ctx.prob_base + step) * kVocab)
                                    : nullptr;
                                status = draft_sample_device(state,
                                    batch_logits + static_cast<size_t>(a) * kVocab,
                                    &s, dev_mask, mask_words, static_cast<uint64_t>(step),
                                    all_drafts_dev + ctx.row_base + step, seq_probs_dev);
                            }
                        }
                    }
                }
            }
            for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                SeqCtx &ctx = chunk[ci];
                const size_t gi = ctx.global_idx;
                uint64_t prev_ordinal = UINT64_MAX;
                uint32_t pending_in_page = 0;
                for (uint32_t step = 0; step < ctx.depth && status == FLASH422B_OK; ++step) {
                    const uint64_t position = ctx.initial + step;
                    const uint64_t ordinal = flash422b_logical_ordinal(state, position);
                    const bool owner = state.config.mode != FLASH422B_DCP2 ||
                        position % 2u == static_cast<uint64_t>(state.config.rank);
                    uint32_t pending = 0;
                    if (owner) {
                        if (ordinal == prev_ordinal) {
                            ++pending_in_page;
                        } else {
                            prev_ordinal = ordinal;
                            pending_in_page = 0;
                        }
                        pending = pending_in_page;
                    }
                    uint32_t physical = kInvalidIndex;
                    bool is_owner = false;
                    uint32_t within = 0;
                    status = page_at(state, *ctx.slot, *ctx.hot, position,
                        owner ? pages[gi][ordinal] : 0u, &physical, &is_owner, &within, pending);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    const uint32_t r = ctx.row_base + step;
                    verify_items[r].slot = ctx.slot;
                    verify_items[r].hot = ctx.hot;
                    verify_items[r].row = BatchRow{};
                    verify_items[r].row.position = position;
                    verify_items[r].row.logical_page = owner ? pages[gi][ordinal] : 0u;
                    verify_items[r].row.physical = physical;
                    verify_items[r].row.within = within;
                    verify_items[r].row.token = 0u;
                    verify_items[r].row.sequence = slots[gi];
                    verify_items[r].row.time = step;
                    verify_items[r].row.owner = is_owner ? 1u : 0u;
                    if (step + 1u < ctx.depth) {
                        step_snaps[r] = static_cast<int32_t>(ctx.snap_base + step);
                    }
                }
            }
            if (status == FLASH422B_OK) {
                status = run_forward_rows_graphed(state, verify_items, static_cast<int>(total_rows),
                    1u, step_snaps, all_drafts_dev);
            }
            if (status == FLASH422B_OK) {
                float *batch_logits = batch<float>(state, BatchLogits);
                int *batch_acc = static_cast<int *>(state.mtp_batch_accepted.ptr);
                uint32_t *batch_out = static_cast<uint32_t *>(state.mtp_batch_output.ptr);
                float *batch_lp = static_cast<float *>(state.mtp_batch_logprobs.ptr);
                if (sampling_mode != 0) {
                    for (size_t ci = 0; ci < chunk.size(); ++ci) {
                        const SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        const float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        H200MtpVerifyDesc v = {};
                        v.drafts = all_drafts_dev + ctx.row_base;
                        v.row0_logits = static_cast<const float *>(ctx.hot->current_logits.ptr);
                        v.row1_logits = batch_logits + static_cast<size_t>(ctx.row_base) * kVocab;
                        v.draft_probs = seq_probs_dev;
                        v.grammar_mask = nullptr;
                        v.mask_words = 0u;
                        v.depth = static_cast<int>(ctx.depth);
                        v.temperature = s.temperature;
                        v.top_p = s.top_p;
                        v.min_p = s.min_p;
                        v.greedy = static_cast<int>(s.greedy);
                        v.seed = s.seed;
                        v.step = s.step;
                        v.accepted = batch_acc + ci;
                        v.output = batch_out + ci * 6u;
                        v.out_logprobs = batch_lp + ci * 6u;
                        state.pinned_mtp_verify_descs[ci] = v;
                    }
                    status = cuda_status(cudaMemcpyAsync(verify_descs_dev,
                        state.pinned_mtp_verify_descs,
                        chunk.size() * sizeof(H200MtpVerifyDesc),
                        cudaMemcpyHostToDevice, state.stream));
                    if (status == FLASH422B_OK) {
                        status = from_h200(h200_mtp_verify_leviathan_batch(
                            verify_descs_dev, static_cast<int>(chunk.size()),
                            static_cast<int>(max_chunk_depth), static_cast<int>(kVocab),
                            sampling_mode, state.stream));
                    }
                } else {
                    for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                        SeqCtx &ctx = chunk[ci];
                        const Flash422bSampling &s = samplings[ctx.global_idx];
                        status = stage_verify_logits(state, *ctx.hot, batch_logits,
                            ctx.row_base, ctx.depth);
                        if (status != FLASH422B_OK) {
                            break;
                        }
                        const uint64_t *dev_mask = nullptr;
                        size_t mask_words = 0;
                        if (s.mask_words != 0u) {
                            uint64_t *mask_buf = scratch<uint64_t>(state, ScratchGrammarMask);
                            status = cuda_status(cudaMemcpyAsync(mask_buf, s.mask,
                                s.mask_words * sizeof(uint64_t), cudaMemcpyHostToDevice,
                                state.stream));
                            if (status != FLASH422B_OK) {
                                break;
                            }
                            dev_mask = mask_buf;
                            mask_words = s.mask_words;
                        }
                        const float *seq_probs_dev = (!s.greedy && all_probs_dev)
                            ? (all_probs_dev + static_cast<size_t>(ctx.prob_base) * kVocab)
                            : nullptr;
                        status = from_h200(h200_mtp_verify_leviathan(
                            all_drafts_dev + ctx.row_base,
                            scratch<float>(state, ScratchVerifyLogits),
                            seq_probs_dev, dev_mask, mask_words, static_cast<int>(ctx.depth),
                            static_cast<int>(kVocab), s.temperature, s.top_p, s.min_p,
                            static_cast<int>(s.greedy), s.seed, s.step,
                            batch_acc + ci, batch_out + ci * 6u, batch_lp + ci * 6u, state.stream));
                    }
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_drafts, all_drafts_dev,
                        static_cast<size_t>(total_rows) * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_accepted, batch_acc,
                        chunk.size() * sizeof(int), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_output, batch_out,
                        chunk.size() * 6u * sizeof(uint32_t), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaMemcpyAsync(state.pinned_mtp_logprobs, batch_lp,
                        chunk.size() * 6u * sizeof(float), cudaMemcpyDeviceToHost, state.stream));
                }
                if (status == FLASH422B_OK) {
                    status = cuda_status(cudaStreamSynchronize(state.stream));
                }
                if (status == FLASH422B_OK) {
                    for (size_t ci = 0; ci < chunk.size(); ++ci) {
                        SeqCtx &ctx = chunk[ci];
                        ctx.accepted = state.pinned_mtp_accepted[ci];
                        std::memcpy(ctx.drafts, state.pinned_mtp_drafts + ctx.row_base,
                            ctx.depth * sizeof(uint32_t));
                        std::memcpy(ctx.output, state.pinned_mtp_output + ci * 6u,
                            (static_cast<size_t>(ctx.depth) + 1u) * sizeof(uint32_t));
                        std::memcpy(ctx.logprobs, state.pinned_mtp_logprobs + ci * 6u,
                            (static_cast<size_t>(ctx.depth) + 1u) * sizeof(float));
                        if (ctx.accepted < 0 || ctx.accepted > ctx.depth) {
                            status = FLASH422B_ERR_CUDA;
                            break;
                        }
                        for (int k = 0; k <= ctx.accepted; ++k) {
                            if (ctx.output[k] >= kVocab || !std::isfinite(ctx.logprobs[k])) {
                                status = FLASH422B_ERR_CUDA;
                                break;
                            }
                        }
                        if (status != FLASH422B_OK) {
                            break;
                        }
                    }
                }
            }
            if (status == FLASH422B_OK) {
                BatchItem bonus_items[kBatchRows];
                ScopedWipe wipe_bonus_items(bonus_items);
                for (size_t ci = 0; ci < chunk.size() && status == FLASH422B_OK; ++ci) {
                    SeqCtx &ctx = chunk[ci];
                    const size_t gi = ctx.global_idx;
                    status = commit_mtp_state_only(state, *ctx.slot, *ctx.hot, ctx.depth,
                        ctx.initial, ctx.accepted, ctx.snap_base, ci);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    if (state.mtp_batch_single_pass) {
                        ctx.slot->pending_bonus = ctx.output[ctx.accepted];
                        ctx.slot->has_pending_bonus = true;
                        ctx.slot->predicted = ctx.output[ctx.accepted];
                        ctx.slot->predicted_emitted = 0u;
                        ctx.slot->logits_fresh = false;
                        continue;
                    }
                    const uint64_t selected = ctx.initial + static_cast<uint64_t>(ctx.accepted);
                    const uint64_t ordinal = flash422b_logical_ordinal(state, selected);
                    const bool owner = state.config.mode != FLASH422B_DCP2 ||
                        selected % 2u == static_cast<uint64_t>(state.config.rank);
                    if (owner && ordinal >= page_counts[gi]) {
                        status = FLASH422B_ERR_INVALID;
                        break;
                    }
                    const uint64_t logical = owner ? pages[gi][ordinal] : 0u;
                    uint32_t physical = kInvalidIndex;
                    bool is_owner = false;
                    uint32_t within = 0;
                    status = current_page(state, *ctx.slot, *ctx.hot, logical,
                        &physical, &is_owner, &within);
                    if (status != FLASH422B_OK) {
                        break;
                    }
                    bonus_items[ci].slot = ctx.slot;
                    bonus_items[ci].hot = ctx.hot;
                    bonus_items[ci].row = BatchRow{};
                    bonus_items[ci].row.position = selected;
                    bonus_items[ci].row.logical_page = logical;
                    bonus_items[ci].row.physical = physical;
                    bonus_items[ci].row.within = within;
                    bonus_items[ci].row.token = ctx.output[ctx.accepted];
                    bonus_items[ci].row.sequence = slots[gi];
                    bonus_items[ci].row.owner = is_owner ? 1u : 0u;
                }
                if (status == FLASH422B_OK && !state.mtp_batch_single_pass) {
                    status = run_forward_rows_graphed(state, bonus_items,
                        static_cast<int>(chunk.size()), 2u);
                    if (status == FLASH422B_OK) {
                        status = draft_rows(state, bonus_items, static_cast<int>(chunk.size()));
                    }
                    if (status == FLASH422B_OK) {
                        for (size_t ci = 0; ci < chunk.size(); ++ci) {
                            SeqCtx &ctx = chunk[ci];
                            const uint64_t selected = ctx.initial + static_cast<uint64_t>(ctx.accepted);
                            ctx.slot->position = selected + 1u;
                            ctx.slot->draft_position = selected + 1u;
                            ctx.slot->input_token = ctx.output[ctx.accepted];
                            ctx.slot->predicted = ctx.output[ctx.accepted];
                            ctx.slot->predicted_emitted = 0u;
                            ctx.slot->logits_fresh = true;
                        }
                        status = cuda_status(cudaStreamSynchronize(state.stream));
                    }
                }
            }
        }
        if (status != FLASH422B_OK) {
            for (size_t ci = 0; ci < prepared; ++ci) {
                SeqCtx &ctx = chunk[ci];
                if (ctx.saved) {
                    const Flash422bStatus restored = rollback_mtp(state, *ctx.slot, *ctx.hot,
                        ctx.initial_slot, ctx.initial_pages, chunk_initial_free, ctx.initial, ctx.maximum, ci);
                    if (restored != FLASH422B_OK) status = restored;
                }
            }
            return status;
        }
        for (size_t ci = 0; ci < chunk.size(); ++ci) {
            SeqCtx &ctx = chunk[ci];
            const size_t gi = ctx.global_idx;
            const size_t emitted = static_cast<size_t>(ctx.accepted) + 1u;
            std::memcpy(out_tokens + gi * out_stride, ctx.output, emitted * sizeof(uint32_t));
            std::memcpy(out_logprobs + gi * out_stride, ctx.logprobs, emitted * sizeof(float));
            out_counts[gi] = emitted;
        }
    }
    return FLASH422B_OK;
}

extern "C" Flash422bStatus flash422b_vision_encode(Flash422bEngine *engine,
        const uint16_t *patches, const uint32_t *positions, size_t patch_count,
        uint16_t *output) {
    using namespace flash422b;
    if (!engine) {
        return FLASH422B_ERR_INVALID;
    }
    VisionScrubGuard vision_scrub{engine->state};
    if (!patches || !positions || !output || patch_count == 0 ||
        patch_count > kMaxPatches || patch_count % 4u != 0 || engine->state.vision.count == 0) {
        return FLASH422B_ERR_INVALID;
    }
    State &state = engine->state;
    state.vision_touched = true;
    uint32_t grid_width = 0;
    uint32_t grid_height = 0;
    for (size_t patch = 0; patch < patch_count; ++patch) {
        grid_width = std::max(grid_width, positions[patch * 2u + 1u] + 1u);
        grid_height = std::max(grid_height, positions[patch * 2u] + 1u);
    }
    if (grid_width == 0 || grid_height == 0 || (grid_width & 1u) || (grid_height & 1u) ||
        static_cast<size_t>(grid_width) * grid_height != patch_count) {
        return FLASH422B_ERR_INVALID;
    }
    for (size_t patch = 0; patch < patch_count; ++patch) {
        if (positions[patch * 2u] != patch / grid_width ||
            positions[patch * 2u + 1u] != patch % grid_width) {
            return FLASH422B_ERR_INVALID;
        }
    }
    FLASH422B_CHECK(set_device(state));
    FLASH422B_CHECK(allocate_vision_scratch(state));
    uint16_t *input = vision_scratch<uint16_t>(state, VisionInput);
    uint32_t *device_positions = vision_scratch<uint32_t>(state, VisionPositions);
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(input, patches,
        patch_count * 588u * sizeof(uint16_t), cudaMemcpyHostToDevice, state.stream)));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(device_positions, positions,
        patch_count * 2u * sizeof(uint32_t), cudaMemcpyHostToDevice, state.stream)));
    Flash422bTensorDesc *patch_conv = table_find(state.vision, "vision_encoder.patch_conv.weight");
    if (!patch_conv || patch_conv->shape_count != 4 || patch_conv->dtype != FLASH422B_BF16) {
        return FLASH422B_ERR_INCOMPLETE;
    }
    float *projected = vision_scratch<float>(state, VisionProj);
    float *projected2 = vision_scratch<float>(state, VisionProj2);
    tiled_gemm_kernel<<<dim3((kVisionHidden + 15) / 16,
        (static_cast<unsigned int>(patch_count) + 15u) / 16u), dim3(16, 16), 0, state.stream>>>(
        static_cast<const uint16_t *>(patch_conv->data), input, projected,
        static_cast<int>(patch_count), kVisionHidden, 588, 588, 0);
    FLASH422B_CHECK(launch_status());
    uint16_t *value = vision_scratch<uint16_t>(state, VisionHidden);
    uint16_t *normed = vision_scratch<uint16_t>(state, VisionNormed);
    FLASH422B_CHECK(to_bf16(state, projected, value, patch_count * kVisionHidden));
    FLASH422B_CHECK(rms_bf16(state, state.vision, value, normed, patch_count,
        kVisionHidden, kNormEps, "vision_encoder.ln_pre.weight"));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(value, normed,
        patch_count * kVisionHidden * sizeof(uint16_t), cudaMemcpyDeviceToDevice, state.stream)));
    uint16_t *query = vision_scratch<uint16_t>(state, VisionQuery);
    uint16_t *key = vision_scratch<uint16_t>(state, VisionKey);
    uint16_t *val = vision_scratch<uint16_t>(state, VisionValue);
    uint16_t *projected_bf16 = vision_scratch<uint16_t>(state, VisionProjBf16);
    for (uint32_t layer = 0; layer < kVisionLayers; ++layer) {
        FLASH422B_CHECK(rms_bf16(state, state.vision, value, normed, patch_count,
            kVisionHidden, kNormEps, "vision_encoder.transformer.layers.%u.attention_norm.weight", layer));
        FLASH422B_CHECK(linear(state, state.vision, normed, patch_count, projected,
            "vision_encoder.transformer.layers.%u.attention.wq.weight", layer));
        FLASH422B_CHECK(to_bf16(state, projected, query, patch_count * kVisionLocalHidden));
        FLASH422B_CHECK(linear(state, state.vision, normed, patch_count, projected,
            "vision_encoder.transformer.layers.%u.attention.wk.weight", layer));
        FLASH422B_CHECK(to_bf16(state, projected, key, patch_count * kVisionLocalHidden));
        FLASH422B_CHECK(linear(state, state.vision, normed, patch_count, projected,
            "vision_encoder.transformer.layers.%u.attention.wv.weight", layer));
        FLASH422B_CHECK(to_bf16(state, projected, val, patch_count * kVisionLocalHidden));
        const size_t pairs = patch_count * kVisionLocalHidden / 2u;
        rope_kernel<<<(pairs + 255u) / 256u, 256, 0, state.stream>>>(query,
            device_positions, patch_count, kVisionLocalHidden);
        FLASH422B_CHECK(launch_status());
        rope_kernel<<<(pairs + 255u) / 256u, 256, 0, state.stream>>>(key,
            device_positions, patch_count, kVisionLocalHidden);
        FLASH422B_CHECK(launch_status());
        float *attention = vision_scratch<float>(state, VisionAttention);
        const dim3 tiles((static_cast<unsigned int>(patch_count) + kVisionRows - 1) / kVisionRows,
                         kVisionHeads);
        vision_attention_tiled<<<tiles, kVisionRows * 32, 0, state.stream>>>(
            query, key, val, attention, patch_count);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(to_bf16(state, attention, projected_bf16, patch_count * kVisionLocalHidden));
        FLASH422B_CHECK(linear(state, state.vision, projected_bf16, patch_count, projected,
            "vision_encoder.transformer.layers.%u.attention.wo.weight", layer));
        FLASH422B_CHECK(allreduce_float(state, projected, projected2, patch_count * kVisionHidden));
        add_bf16_float_kernel<<<(patch_count * kVisionHidden + 255u) / 256u, 256, 0, state.stream>>>(
            value, projected2, value, patch_count * kVisionHidden);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(rms_bf16(state, state.vision, value, normed, patch_count,
            kVisionHidden, kNormEps, "vision_encoder.transformer.layers.%u.ffn_norm.weight", layer));
        FLASH422B_CHECK(linear(state, state.vision, normed, patch_count, projected,
            "vision_encoder.transformer.layers.%u.feed_forward.w1.weight", layer));
        FLASH422B_CHECK(linear(state, state.vision, normed, patch_count, projected2,
            "vision_encoder.transformer.layers.%u.feed_forward.w3.weight", layer));
        silu_mul_kernel<<<(patch_count * kVisionInter + 255u) / 256u, 256, 0, state.stream>>>(
            projected, projected2, projected_bf16, patch_count * kVisionInter);
        FLASH422B_CHECK(launch_status());
        FLASH422B_CHECK(linear(state, state.vision, projected_bf16, patch_count, projected,
            "vision_encoder.transformer.layers.%u.feed_forward.w2.weight", layer));
        FLASH422B_CHECK(allreduce_float(state, projected, projected2, patch_count * kVisionHidden));
        add_bf16_float_kernel<<<(patch_count * kVisionHidden + 255u) / 256u, 256, 0, state.stream>>>(
            value, projected2, value, patch_count * kVisionHidden);
        FLASH422B_CHECK(launch_status());
    }
    FLASH422B_CHECK(rms_bf16(state, state.vision, value, normed, patch_count,
        kVisionHidden, kNormEps, "pre_mm_projector_norm.weight"));
    const size_t merged = patch_count / 4u;
    uint16_t *merged_values = vision_scratch<uint16_t>(state, VisionMerged);
    patch_merge_kernel<<<(merged * 8192u + 255u) / 256u, 256, 0, state.stream>>>(
        normed, merged_values, merged, grid_width);
    FLASH422B_CHECK(launch_status());
    FLASH422B_CHECK(linear(state, state.vision, merged_values, merged, projected,
        "patch_merger.merging_layer.weight"));
    FLASH422B_CHECK(to_bf16(state, projected, projected_bf16, merged * kVisionHidden));
    FLASH422B_CHECK(linear(state, state.vision, projected_bf16, merged, projected,
        "vision_language_adapter.w_in.weight"));
    gelu_kernel<<<(merged * kHidden + 255u) / 256u, 256, 0, state.stream>>>(
        projected, merged * kHidden);
    FLASH422B_CHECK(launch_status());
    FLASH422B_CHECK(to_bf16(state, projected, projected_bf16, merged * kHidden));
    FLASH422B_CHECK(linear(state, state.vision, projected_bf16, merged, projected2,
        "vision_language_adapter.w_out.weight"));
    uint16_t *device_output = vision_scratch<uint16_t>(state, VisionOutput);
    FLASH422B_CHECK(to_bf16(state, projected2, device_output, merged * kHidden));
    FLASH422B_CHECK(cuda_status(cudaMemcpyAsync(output, device_output,
        merged * kHidden * sizeof(uint16_t), cudaMemcpyDeviceToHost, state.stream)));
    return cuda_status(cudaStreamSynchronize(state.stream));
}

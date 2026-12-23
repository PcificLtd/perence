#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace perence_a100_experts {

constexpr int hidden = 2048;
constexpr int width = 512;
constexpr int routes = 8;
constexpr int experts = 256;
constexpr unsigned full_warp = 0xffffffffu;

constexpr int cutoff = 3;
constexpr int compact_rows = 8;
constexpr int fused_limit = 127;
constexpr int all_routes = routes + 1;
constexpr int max_tokens = 65536;
constexpr int packed_words = hidden / 4 * 3;
static_assert(width * 127 * 128 < (1 << 23));

inline int tile_size(int m) {
    return m <= fused_limit ? 8 : m < 1024 ? 32 : 64;
}

inline int capacity(int m) {
    const int slots = m * routes;
    return slots <= experts ? slots : experts + (slots - experts) / tile_size(m);
}

struct Shared {
    const int8_t *gu;
    const float *gs;
    const int8_t *down;
    const float *ds;
    const float *gate;
};

struct Workspace {
    const int8_t *xq;
    int8_t *hq;
    float *tmp;
    const float *xs;
    float *hs;
    int *sorted;
    int4 *tiles;
    int m;
    Shared shared;
};

inline int temporary_width(int m) {
    return m <= fused_limit ? width + hidden : packed_words;
}

inline size_t panel_bytes(int m) {
    if (m <= cutoff) return size_t(m) * (all_routes * width + 1) * sizeof(float);
    size_t row = temporary_width(m) * sizeof(float);
    if (m > fused_limit) row += width + sizeof(float);
    return size_t(m) * all_routes * row + (m > compact_rows ? (1 + capacity(m)) * sizeof(int4) : 0);
}

inline size_t bytes(int m) {
    if (m <= 0 || m > max_tokens) return 0;
    size_t panel = panel_bytes(m);
    if (m > fused_limit && panel < panel_bytes(fused_limit)) panel = panel_bytes(fused_limit);
    return panel + (m > compact_rows ? size_t(m) * routes * sizeof(int) : 0);
}

inline Workspace layout(void *buffer, int m, const int8_t *xq, const float *xs, Shared shared) {
    auto *hq = static_cast<int8_t *>(buffer);
    auto *tmp = reinterpret_cast<float *>(hq + (m > fused_limit ? m * all_routes * width : 0));
    if (m <= cutoff) return {xq, nullptr, tmp, xs, nullptr, nullptr, nullptr, m, shared};
    auto *tiles = reinterpret_cast<int4 *>(tmp + m * all_routes * temporary_width(m));
    auto *sorted = reinterpret_cast<int *>(m <= compact_rows ? tiles : tiles + 1 + capacity(m));
    auto *hs = reinterpret_cast<float *>(m <= compact_rows ? sorted : sorted + m * routes);
    return {xq, hq, tmp, xs, hs, sorted, tiles, m, shared};
}

static __global__ void quantize(const float *__restrict__ x, int8_t *__restrict__ q,
                                float *__restrict__ scales) {
    constexpr int warps = width / 128;
    __shared__ int maxima[warps];
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int i = blockIdx.x * (width / 4) + t;
    const float4 v = reinterpret_cast<const float4 *>(x)[i];
    const float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    const int w = __reduce_max_sync(full_warp, __float_as_int(a));
    if (!lane) maxima[t >> 5] = w;
    __syncthreads();
    const float peak = __int_as_float(__reduce_max_sync(full_warp, lane < warps ? maxima[lane] : 0));
    const float s = peak == 0 ? 1.0f : __fdiv_rn(peak, 127.0f);
    if (!t) scales[blockIdx.x] = s;
    const float inv = __frcp_rn(s);
    const char4 r = make_char4(__float2int_rn(v.x * inv), __float2int_rn(v.y * inv), __float2int_rn(v.z * inv),
                               __float2int_rn(v.w * inv));
    reinterpret_cast<char4 *>(q)[i] = r;
}

__device__ __forceinline__ int dot16(int4 a, int4 b) {
    return __dp4a(a.w, b.w, __dp4a(a.z, b.z, __dp4a(a.y, b.y, __dp4a(a.x, b.x, 0))));
}

__device__ __forceinline__ float swiglu(float gate, float up) {
    return __fdiv_rn(gate, 1.0f + expf(-gate)) * up;
}

__device__ __forceinline__ float sigmoid(float x) {
    return __frcp_rn(1.0f + expf(-x));
}

static __global__ void gate_small(const int *__restrict__ ids, const int8_t *__restrict__ weights,
                                  const float *__restrict__ scales, Workspace ws) {
    const int t = threadIdx.x;
    const int slot = blockIdx.x / (width / 4);
    const bool shared = slot >= ws.m * routes;
    const int token = shared ? slot - ws.m * routes : slot / routes;
    const int row = (blockIdx.x % (width / 4)) * 4 + (t >> 5);
    const int lane = t & 31;
    const int index = (shared ? 0 : (ids[slot] & 255) * 1024) + row;
    const int4 *x = reinterpret_cast<const int4 *>(ws.xq + token * hidden) + lane;
    const int4 *w = reinterpret_cast<const int4 *>((shared ? ws.shared.gu : weights) + index * hidden) + lane;
    const float *sf = (shared ? ws.shared.gs : scales) + index;
    const float s = ws.xs[token], sg = sf[0], su = sf[width];
    int g = 0, u = 0;
#pragma unroll
    for (int k = 0; k < hidden / 16; k += 32) {
        int4 q = __ldg(x + k);
        g += dot16(q, __ldcs(w + k));
        u += dot16(q, __ldcs(w + k + width * (hidden / 16)));
    }
    g = __reduce_add_sync(full_warp, g);
    u = __reduce_add_sync(full_warp, u);
    if (!lane) {
        const int striped = row % 4 + (row / 16) * 4 + (row / 4 % 4) * 128;
        ws.tmp[slot * width + striped] = swiglu((float(g) * sg) * s, (float(u) * su) * s);
        if (shared && !row) ws.tmp[ws.m * all_routes * width + token] = sigmoid(ws.shared.gate[token]);
    }
}

__device__ __forceinline__ int pack(float4 v, float inv) {
    int a = __float2int_rn(v.x * inv), b = __float2int_rn(v.y * inv);
    int c = __float2int_rn(v.z * inv), d = __float2int_rn(v.w * inv);
    return __byte_perm(__byte_perm(a, b, 0x40), __byte_perm(c, d, 0x40), 0x5410);
}

__device__ __forceinline__ int4 quant_warp(const float *x, float &scale) {
    const auto *p = reinterpret_cast<const float4 *>(x) + (threadIdx.x & 31);
    float peak = 0;
    float4 values[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = p[i * 32];
        values[i] = v;
        peak = fmaxf(peak, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    peak = __int_as_float(__reduce_max_sync(full_warp, __float_as_int(peak)));
    scale = peak == 0 ? 1.0f : __fdiv_rn(peak, 127.0f);
    const float inv = __frcp_rn(scale);
    return make_int4(pack(values[0], inv), pack(values[1], inv), pack(values[2], inv), pack(values[3], inv));
}

static __global__ void down_small(const int *__restrict__ ids, const float *__restrict__ scores,
                                  const int8_t *__restrict__ weights, const float *__restrict__ scales,
                                  float *__restrict__ y, Workspace ws) {
    constexpr int rows = 16;
    __shared__ float terms[all_routes][rows];
    const int token = blockIdx.x / (hidden / rows);
    const int first = (blockIdx.x % (hidden / rows)) * rows;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int route = t >> 5;
    const bool shared = route == routes;
    const int slot = shared ? ws.m * routes + token : token * routes + route;
    const int index = (shared ? 0 : (ids[slot] & 255) * hidden) + first;
    const int4 *w = reinterpret_cast<const int4 *>((shared ? ws.shared.down : weights) + index * width) + lane;
    const float scale = (shared ? ws.shared.ds : scales)[index + lane % rows];
    float s;
    const int4 q = quant_warp(ws.tmp + slot * width, s);
    int value = 0;
#pragma unroll
    for (int i = 0; i < rows; ++i) {
        int sum = __reduce_add_sync(full_warp, dot16(q, __ldcs(w + i * (width / 16))));
        if (lane == i) value = sum;
    }
    if (lane < rows) terms[route][lane] = (float(value) * scale) * s;
    __syncthreads();
    if (t < rows) {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < routes; ++i)
            sum = fmaf(terms[i][t], scores[token * routes + i], sum);
        const float gate = ws.tmp[ws.m * all_routes * width + token];
        y[token * hidden + first + t] = fmaf(terms[routes][t], gate, sum);
    }
}

template <int Rows> constexpr int partitions = Rows == 8 ? 1 : Rows / 2;
template <int Rows> constexpr int workers = Rows == 8 ? experts : partitions<Rows> * 32;

template <int Rows>
static __global__ void plan(const int *__restrict__ ids, int *__restrict__ sorted, int4 *__restrict__ tiles,
                            int slots) {
    constexpr int parts = partitions<Rows>;
    constexpr int threads = workers<Rows>;
    __shared__ int hist[parts][experts];
    __shared__ int2 prefixes[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int part = parts == 1 ? 0 : blockIdx.x;
    int *counts = hist[parts == 1 ? 0 : warp];
    if constexpr (parts == 1) {
        counts[tid] = 0;
        __syncthreads();
    } else {
        for (int i = lane; i < experts; i += 32)
            counts[i] = 0;
        __syncwarp();
    }
#pragma unroll 4
    for (int i = tid; i < slots; i += threads)
        atomicAdd(&counts[ids[i] & 255], 1);
    __syncthreads();
    int count = 0, before = 0, n = 0, a = 0, b = 0;
    if (tid < experts) {
#pragma unroll
        for (int j = 0; j < parts; ++j) {
            int v = hist[j][tid];
            count += v;
            if (j < part) before += v;
        }
        n = (count + Rows - 1) / Rows;
        a = count;
        b = n;
#pragma unroll
        for (int step = 1; step < 32; step *= 2) {
            int l = __shfl_up_sync(full_warp, a, step);
            int r = __shfl_up_sync(full_warp, b, step);
            if (lane >= step) {
                a += l;
                b += r;
            }
        }
        if (lane == 31) prefixes[warp] = {a, b};
    }
    __syncthreads();
    if (tid < experts) {
#pragma unroll
        for (int j = 0; j < 7; ++j) {
            if (j < warp) {
                a += prefixes[j].x;
                b += prefixes[j].y;
            }
        }
        hist[0][tid] = a - count + before;
        if (!part) {
            if (tid == experts - 1) tiles[0] = make_int4(b, 0, 0, 0);
            for (int r = 0; r < n; ++r) {
                int rest = count - r * Rows;
                tiles[1 + b - n + r] = make_int4(tid, a - rest, rest < Rows ? rest : Rows, rest > Rows);
            }
        }
    }
    __syncthreads();
#pragma unroll 4
    for (int i = (warp * parts + part) * 32 + lane; i < slots; i += threads * parts)
        sorted[atomicAdd(&hist[0][ids[i] & 255], 1)] = i;
}

__device__ __forceinline__ int swizzle(int row, int col) {
    return row * 128 + (col ^ (row & 7)) * 16;
}

template <bool Gate, int Rows>
__host__ __device__ constexpr bool keep_weight(int m, bool reused) {
    if constexpr (Rows == 8) return m >= 96 || (m <= 48 && reused);
    if constexpr (Rows == 32) return m > (Gate ? 160 : 384);
    return true;
}

template <bool Gate, int Rows>
__device__ __forceinline__ unsigned long long weight_policy(int m, bool reused) {
    if constexpr (Rows == 64) return 0;
    unsigned long long first, normal;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(first));
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(normal));
    return keep_weight<Gate, Rows>(m, reused) ? normal : first;
}

__device__ __forceinline__ int4 load_a(unsigned p) {
    int4 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(p));
    return v;
}

__device__ __forceinline__ int2 load_b(unsigned p) {
    int2 v;
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(p));
    return v;
}

__device__ __forceinline__ void mma(int4 &c, int4 a, int2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w)
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

template <bool Gate, int Rows, int N, bool Compact>
__device__ __forceinline__ void issue(unsigned sm, const int8_t *weight, const int8_t *const *activation,
                                      int step, int count, unsigned long long policy) {
    constexpr int K = Gate ? hidden : width;
    constexpr int stride = N / 4;
    static_assert(N % 32 == 0 && K >= 128 && (K & (K - 1)) == 0);
    const unsigned row = threadIdx.x >> 3;
    const unsigned col = threadIdx.x & 7;
    step ^= (blockIdx.x + (Compact ? blockIdx.y * 3 : 0)) & (K / 128 - 1);
    const unsigned offset = col * 16 + step * 128;
    const unsigned dst = sm + swizzle(row, col);
    const unsigned weight_row = Gate ? row : (row & ~15u) | ((row & 6) << 1) | ((row & 8) >> 2) | (row & 1);
    const int8_t *src = weight + weight_row * K + offset;
#pragma unroll
    for (int r = 0; r < N; r += stride) {
        int line = r + (Gate && r >= N / 2 ? width - N / 2 : 0);
        if constexpr (Rows == 64)
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(dst + r * 128), "l"(src + line * K) : "memory");
        else
            asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;"
                         :: "r"(dst + r * 128), "l"(src + line * K), "l"(policy) : "memory");
    }
#pragma unroll
    for (int j = 0; j < Rows; j += stride)
        if (row + j < Rows) {
            const unsigned address = dst + (N + j) * 128;
            const int8_t *ptr = activation[j / stride] + offset;
            const int bytes = row + j < count ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                         :: "r"(address), "l"(ptr), "r"(bytes) : "memory");
        }
}

template <int Rows, bool Compact>
__device__ __forceinline__ bool group(const int *ids, const Workspace &ws, int4 &tile, const int *&sorted,
                                      int &start, bool &shared) {
    const int t = threadIdx.x;
    const int lane = t & 31;
    start = 0;
    if constexpr (Compact) {
        static_assert(Rows == compact_rows && compact_rows * routes == 64);
        __shared__ int packed[Rows];
        const int slots = ws.m * routes;
        const int owner = blockIdx.y;
        shared = owner == slots;
        sorted = packed;
        tile = make_int4(0, 0, ws.m, 0);
        if (!shared) {
            const int a = lane < slots ? ids[lane] & 255 : -1;
            const int b = lane + 32 < slots ? ids[lane + 32] & 255 : -1;
            const int id = __shfl_sync(full_warp, owner < 32 ? a : b, owner & 31);
            const unsigned lo = __ballot_sync(full_warp, a == id);
            const unsigned hi = __ballot_sync(full_warp, b == id);
            const int low = __popc(lo);
            const unsigned prev = (1u << (owner & 31)) - 1;
            const int first = owner < 32 ? __popc(lo & prev) : low + __popc(hi & prev);
            if (first % Rows) return false;
            const int count = low + __popc(hi) - first;
            tile = make_int4(id, 0, count < Rows ? count : Rows, 0);
            if (t < 64 && (t < 32 ? a : b) == id) {
                int rank = __popc((t < 32 ? lo : hi) & ((1u << lane) - 1)) + (t < 32 ? 0 : low) - first;
                if (unsigned(rank) < Rows) packed[rank] = t;
            }
            __syncthreads();
        }
    } else {
        const int routed_tiles = ws.tiles[0].x;
        shared = int(blockIdx.y) >= routed_tiles;
        start = (int(blockIdx.y) - routed_tiles) * Rows;
        if (shared && start >= ws.m) return false;
        tile = shared ? make_int4(0, 0, ws.m - start < Rows ? ws.m - start : Rows, 0) : ws.tiles[1 + blockIdx.y];
        sorted = ws.sorted + tile.y;
    }
    return true;
}

template <bool Compact>
static __global__ void down_fused(const int8_t *__restrict__ weights, const float *__restrict__ scales,
                                  Workspace ws, const int *__restrict__ ids) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int *sorted;
    int4 tile;
    int start;
    bool shared;
    if (!group<8, Compact>(ids, ws, tile, sorted, start, shared)) return;
    if (shared) {
        weights = ws.shared.down;
        scales = ws.shared.ds;
    }
    constexpr int vectors = width / 16;
    const int col = blockIdx.x * 128 + warp * 16 + (lane >> 2);
    const int index = tile.x * hidden + col;
    const int4 *w = reinterpret_cast<const int4 *>(weights) + index * vectors;
    constexpr int early = vectors / 8;
    int4 left[early], right[early];
#pragma unroll
    for (int j = 0; j < early; ++j) {
        const int k = j * 4 + (lane & 3);
        left[j] = __ldcs(w + k);
        right[j] = __ldcs(w + k + 8 * vectors);
    }
    __shared__ int4 activation[8][vectors];
    __shared__ float factors[8];
    if (warp < tile.z) {
        const int slot = shared ? ws.m * routes + start + warp : sorted[warp];
        float s;
        const int4 v = quant_warp(ws.tmp + slot * width, s);
        if (!lane) factors[warp] = s;
        int *p = reinterpret_cast<int *>(activation[warp]) + (lane ^ ((warp & 1) * 16));
        p[0] = v.x;
        p[32] = v.y;
        p[64] = v.z;
        p[96] = v.w;
    }
    __syncthreads();
    const int row = (lane >> 2) < tile.z ? lane >> 2 : 0;
    int4 sum = {};
#pragma unroll
    for (int j = 0; j < vectors / 4; ++j) {
        const int k = j * 4 + (lane & 3);
        const int4 x = activation[row][k ^ ((row & 1) * 4)];
        const int4 a = j < early ? left[j] : __ldcs(w + k);
        const int4 b = j < early ? right[j] : __ldcs(w + k + 8 * vectors);
        mma(sum, make_int4(a.x, b.x, a.y, b.y), make_int2(x.x, x.y));
        mma(sum, make_int4(a.z, b.z, a.w, b.w), make_int2(x.z, x.w));
    }
    const float sg = scales[index], su = scales[index + 8];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int token = (lane & 3) * 2 + k;
        if (token >= tile.z) continue;
        const int slot = shared ? ws.m * routes + start + token : sorted[token];
        const float s = factors[token];
        float *dst = ws.tmp + ws.m * all_routes * width + slot * hidden + col;
        dst[0] = (float(k ? sum.y : sum.x) * sg) * s;
        dst[8] = (float(k ? sum.w : sum.z) * su) * s;
    }
}

__device__ __forceinline__ int down_address(int row) {
    return (row / 32) * 96 + (row / 4 % 4) * 24 + (row % 4) * 2 + (row / 16 % 2);
}

__device__ __forceinline__ void pack_down(uint2 *dst, int4 a, int4 b) {
    dst[0] = make_uint2(__byte_perm(a.x, a.w, 0x4210), __byte_perm(b.x, b.w, 0x4210));
    dst[4] = make_uint2(__byte_perm(a.y, a.w, 0x5210), __byte_perm(b.y, b.w, 0x5210));
    dst[8] = make_uint2(__byte_perm(a.z, a.w, 0x6210), __byte_perm(b.z, b.w, 0x6210));
}

__device__ __forceinline__ int4 unpack_down(const float4 *terms, int slot, int row) {
    const auto *q = reinterpret_cast<const unsigned *>(terms) + slot * packed_words + down_address(row);
    const unsigned x = q[0], y = q[8], z = q[16];
    const int w = int(__byte_perm(__byte_perm(x, y, 0x0073), z, 0x7100)) >> 8;
    return make_int4(int(x << 8) >> 8, int(y << 8) >> 8, int(z << 8) >> 8, w);
}

template <bool Gate, int Rows, int N, bool Compact>
static __global__ void grouped(const int8_t *__restrict__ weights, const float *__restrict__ scales,
                               Workspace ws, const int *__restrict__ ids) {
    constexpr int K = Gate ? hidden : width;
    constexpr int stride = N / 4;
    constexpr int Stages = N == 64 ? 3 : 2;
    constexpr int bytes_per_stage = (N + Rows) * 128;
    __shared__ __align__(16) int8_t storage[Stages * bytes_per_stage];
    const int t = threadIdx.x;
    const int lane = t & 31;
    constexpr int pairs = Rows / 16;
    const int row = Rows == 8 ? (t >> 5) * 8 : ((t >> 5) % (N / Rows)) * (Rows / 2);
    const int tr = ((t >> 5) / (N / Rows)) * 16;
    const int *sorted;
    int4 tile;
    int start;
    bool shared;
    if (!group<Rows, Compact>(ids, ws, tile, sorted, start, shared)) return;
    if (shared) {
        weights = Gate ? ws.shared.gu : ws.shared.down;
        if constexpr (Gate) scales = ws.shared.gs;
    }
    const int base = tile.x * (Gate ? 1024 : hidden) + blockIdx.x * (Gate ? N / 2 : N);
    const int8_t *a = weights + base * K;
    const int8_t *b[(Rows + stride - 1) / stride];
#pragma unroll
    for (int j = 0; j < Rows; j += stride) {
        int idx = j + t / 8;
        int slot = idx < tile.z ? (shared ? ws.m * routes + start + idx : sorted[idx]) : 0;
        int token = shared ? (idx < tile.z ? start + idx : 0) : slot / routes;
        b[j / stride] = Gate ? ws.xq + token * K : ws.hq + slot * K;
    }
    const unsigned sm = __cvta_generic_to_shared(storage);
    const auto policy = weight_policy<Gate, Rows>(ws.m, shared ? start + Rows < ws.m : tile.w != 0);
    int4 acc[Rows / 8] = {};
#pragma unroll
    for (int p = 0; p < Stages - 1; ++p) {
        issue<Gate, Rows, N, Compact>(sm + p * bytes_per_stage, a, b, p, tile.z, policy);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    constexpr int Unroll = Rows == 8 ? K / 128 : 2;
#pragma unroll Unroll
    for (int step = 0; step < K / 128; ++step) {
        asm volatile("cp.async.wait_group %0;" ::"n"(Stages - 2) : "memory");
        __syncthreads();
        int next = step + Stages - 1;
        if (next < K / 128)
            issue<Gate, Rows, N, Compact>(sm + (next % Stages) * bytes_per_stage, a, b, next, tile.z, policy);
        asm volatile("cp.async.commit_group;" ::: "memory");
        const unsigned cur = sm + (step % Stages) * bytes_per_stage;
        if constexpr (Rows > 8)
            if (tr >= tile.z) continue;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = 2 * k + (lane >> 4);
            if constexpr (Rows == 8) {
                unsigned ar = cur + swizzle(row + (lane & 7) + (lane & 8 ? N / 2 : 0), col);
                unsigned br = cur + swizzle(N + (lane & 7), 2 * k + ((lane >> 3) & 1));
                mma(acc[0], load_a(ar), load_b(br));
            } else {
                const int4 av = load_a(cur + swizzle(N + tr + (lane & 15), col));
#pragma unroll
                for (int j = 0; j < pairs; ++j) {
                    const int wr = row + j * 8 + (lane & 7) + (lane & 8 ? N / 2 : 0);
                    const int4 bv = load_a(cur + swizzle(wr, col));
                    mma(acc[2 * j], av, make_int2(bv.x, bv.z));
                    mma(acc[2 * j + 1], av, make_int2(bv.y, bv.w));
                }
            }
        }
    }
    const int ch = row + (Rows == 8 ? lane >> 2 : (lane & 3) * 2);
#pragma unroll
    for (int k = 0; k < 2; ++k) {
        const int token = Rows == 8 ? (lane & 3) * 2 + k : tr + (lane >> 2) + k * 8;
        if (token >= tile.z) continue;
        const int i = shared ? ws.m * routes + start + token : sorted[token];
        if constexpr (!Gate) {
            static_assert(N == 128 && Rows % 32 == 0);
#pragma unroll
            for (int j = 0; j < pairs; j += 2) {
                const int4 u = acc[2 * j], v = acc[2 * j + 1];
                const int4 w = acc[2 * j + 2], z = acc[2 * j + 3];
                const int4 a = k ? make_int4(u.z, u.w, w.z, w.w) : make_int4(u.x, u.y, w.x, w.y);
                const int4 b = k ? make_int4(v.z, v.w, z.z, z.w) : make_int4(v.x, v.y, z.x, z.y);
                const int r = (blockIdx.x * N + row + j * 8) / 4 + (lane & 3);
                auto *target = reinterpret_cast<uint2 *>(ws.tmp + i * packed_words + down_address(r));
                pack_down(target, a, b);
            }
        } else {
            const float s = ws.xs[shared ? start + token : i / routes];
            const float *sf = scales + base + ch;
            float *dst = ws.tmp + i * width + blockIdx.x * (N / 2) + ch;
            if constexpr (Rows == 8) {
                const int4 v = acc[0];
                const float f0 = (float(k ? v.y : v.x) * sf[0]) * s;
                const float f1 = (float(k ? v.w : v.z) * sf[width]) * s;
                const float v0 = swiglu(f0, f1);
                if (!Compact && ws.m >= 96) {
                    unsigned long long policy;
                    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(policy));
                    asm volatile("st.global.L2::cache_hint.f32 [%0], %1, %2;"
                                 :: "l"(dst), "f"(v0), "l"(policy) : "memory");
                } else {
                    dst[0] = v0;
                }
            } else {
#pragma unroll
                for (int j = 0; j < pairs; ++j) {
                    const int4 v = acc[2 * j], u = acc[2 * j + 1];
                    const float *scale = sf + j * 8;
                    const float a0 = (float(k ? v.z : v.x) * scale[0]) * s;
                    const float a1 = (float(k ? v.w : v.y) * scale[1]) * s;
                    const float b0 = (float(k ? u.z : u.x) * scale[width]) * s;
                    const float b1 = (float(k ? u.w : u.y) * scale[width + 1]) * s;
                    auto *target = reinterpret_cast<float2 *>(dst + j * 8);
                    const float2 pair = make_float2(swiglu(a0, b0), swiglu(a1, b1));
                    unsigned long long policy;
                    asm("createpolicy.fractional.L2::evict_last.b64 %0;" : "=l"(policy));
                    asm volatile("st.global.L2::cache_hint.v2.f32 [%0], {%1,%2}, %3;"
                                 :: "l"(target), "f"(pair.x), "f"(pair.y), "l"(policy) : "memory");
                }
            }
        }
    }
}

struct Packed {
    const int *ids;
    const float *scales;
    const float *shared;
    const float *factors;
};

struct Reduction {
    const float4 *terms;
    const float *scores;
    const float *gate;
    Packed packed{};

    template <bool MayPack = true>
    __device__ __forceinline__ float4 sum_at(int token, int row, int m) const {
        float4 sum = {};
        if (MayPack && packed.ids) {
#pragma unroll
            for (int r = 0; r < all_routes; ++r) {
                const bool shared = r == routes;
                const int slot = shared ? m * routes + token : token * routes + r;
                const float s = shared ? sigmoid(gate[token]) : scores[slot];
                const float h = packed.factors[slot];
                const float *sf = (shared ? packed.shared : packed.scales + (packed.ids[slot] & 255) * hidden) + row * 4;
                const float4 f = (uintptr_t(sf) & 15) ? make_float4(sf[0], sf[1], sf[2], sf[3])
                                                     : *reinterpret_cast<const float4 *>(sf);
                const int4 v = unpack_down(terms, slot, row);
                sum.x = fmaf((float(v.x) * f.x) * h, s, sum.x);
                sum.y = fmaf((float(v.y) * f.y) * h, s, sum.y);
                sum.z = fmaf((float(v.z) * f.z) * h, s, sum.z);
                sum.w = fmaf((float(v.w) * f.w) * h, s, sum.w);
            }
            return sum;
        }
#pragma unroll
        for (int r = 0; r < routes; ++r) {
            const float s = scores[token * routes + r];
            const float4 v = terms[(token * routes + r) * (hidden / 4) + row];
            sum.x = fmaf(v.x, s, sum.x);
            sum.y = fmaf(v.y, s, sum.y);
            sum.z = fmaf(v.z, s, sum.z);
            sum.w = fmaf(v.w, s, sum.w);
        }
        const float s = sigmoid(gate[token]);
        const float4 v = terms[(m * routes + token) * (hidden / 4) + row];
        sum.x = fmaf(v.x, s, sum.x);
        sum.y = fmaf(v.y, s, sum.y);
        sum.z = fmaf(v.z, s, sum.z);
        sum.w = fmaf(v.w, s, sum.w);
        return sum;
    }
};

static __global__ void combine(const float *__restrict__ scores, const float4 *__restrict__ terms,
                               float4 *__restrict__ y, const float *gate, int m, Packed packed = {}) {
    const int i = blockIdx.x * 256 + threadIdx.x;
    y[i] = Reduction{terms, scores, gate, packed}.sum_at(i / (hidden / 4), i % (hidden / 4), m);
}

template <int Rows, int N, bool Compact = false>
inline void launch(cudaStream_t stream, const int *ids, const float *scores, const int8_t *gu, const float *gs,
                   const int8_t *down, const float *ds, float *y, int m, Workspace ws,
                   Reduction *pending = nullptr) {
    constexpr int threads = N * 2;
    const int total_tiles = capacity(m) + (m + Rows - 1) / Rows;
    const int slots = m * all_routes;
    if constexpr (!Compact)
        plan<Rows><<<partitions<Rows>, workers<Rows>, 0, stream>>>(ids, ws.sorted, ws.tiles, m * routes);
    grouped<true, Rows, N, Compact><<<dim3(1024 / N, total_tiles), threads, 0, stream>>>(gu, gs, ws, ids);
    float *terms = ws.tmp;
    if constexpr (Rows == 8) {
        down_fused<Compact><<<dim3(hidden / 128, total_tiles), 256, 0, stream>>>(down, ds, ws, ids);
        terms += slots * width;
    } else {
        quantize<<<slots, width / 4, 0, stream>>>(ws.tmp, ws.hq, ws.hs);
        grouped<false, Rows, N, Compact><<<dim3(2048 / N, total_tiles), threads, 0, stream>>>(down, ds, ws, ids);
    }
    Packed packed{};
    if constexpr (Rows > 8) packed = {ids, ds, ws.shared.ds, ws.hs};
    if (pending)
        *pending = {reinterpret_cast<float4 *>(terms), scores, ws.shared.gate, packed};
    else
        combine<<<m * 2, 256, 0, stream>>>(scores, reinterpret_cast<float4 *>(terms),
                                           reinterpret_cast<float4 *>(y), ws.shared.gate, m, packed);
}

inline void direct(cudaStream_t stream, const int *ids, const float *scores, const int8_t *gu, const float *gs,
                   const int8_t *down, const float *ds, float *y, int m, Workspace ws) {
    gate_small<<<m * all_routes *(width / 4), 128, 0, stream>>>(ids, gu, gs, ws);
    down_small<<<m * (hidden / 16), all_routes * 32, 0, stream>>>(ids, scores, down, ds, y, ws);
}

}

inline size_t a100_experts_bytes(int m) {
    return perence_a100_experts::bytes(m);
}

inline cudaError_t a100_experts_shared_q(cudaStream_t stream, const int8_t *xq, const float *xs, const int *ids,
                                         const float *scores, const int8_t *gu, const float *gs,
                                         const int8_t *down, const float *ds, float *y, int m, void *workspace,
                                         const int8_t *shared_gu, const float *shared_gs,
                                         const int8_t *shared_down, const float *shared_ds,
                                         const float *shared_gate,
                                         perence_a100_experts::Reduction *pending = nullptr) {
    namespace e = perence_a100_experts;
    if (!e::bytes(m) || !xq || !xs || !ids || !scores || !gu || !gs || !down || !ds || !y || !workspace ||
        !shared_gu || !shared_gs || !shared_down || !shared_ds || !shared_gate ||
        ((uintptr_t(xq) | uintptr_t(gu) | uintptr_t(down) | uintptr_t(y) | uintptr_t(workspace) |
          uintptr_t(shared_gu) | uintptr_t(shared_down)) &
         15))
        return cudaErrorInvalidValue;
    const e::Shared sh{shared_gu, shared_gs, shared_down, shared_ds, shared_gate};
    const auto ws = e::layout(workspace, m, xq, xs, sh);
    if (m <= e::cutoff) {
        if (pending) *pending = {};
        e::direct(stream, ids, scores, gu, gs, down, ds, y, m, ws);
    } else if (m <= e::compact_rows)
        e::launch<8, 64, true>(stream, ids, scores, gu, gs, down, ds, y, m, ws, pending);
    else
        switch (e::tile_size(m)) {
        case 8:
            e::launch<8, 64>(stream, ids, scores, gu, gs, down, ds, y, m, ws, pending);
            break;
        case 32:
            e::launch<32, 128>(stream, ids, scores, gu, gs, down, ds, y, m, ws, pending);
            break;
        default:
            e::launch<64, 128>(stream, ids, scores, gu, gs, down, ds, y, m, ws, pending);
        }
    return cudaGetLastError();
}

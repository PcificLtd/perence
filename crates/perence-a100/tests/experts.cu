#include "../kernels/experts.cuh"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <vector>

static void check(cudaError_t status, int line) {
    if (status != cudaSuccess) {
        fprintf(stderr, "line %d: %s\n", line, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CUDA(call) check((call), __LINE__)

template <typename T> struct Device {
    T *ptr;
    explicit Device(size_t n) { CUDA(cudaMalloc(&ptr, sizeof(T) * n)); }
    explicit Device(const std::vector<T> &v) : Device(v.size()) {
        CUDA(cudaMemcpy(ptr, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    ~Device() { CUDA(cudaFree(ptr)); }
};

static uint32_t hash32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}

struct Weights {
    int k;
    std::vector<int8_t> data;
    std::vector<float> scales;
    Weights(int rows, int width, uint32_t seed) : k(width), data(260 * rows * width), scales(260 * rows) {
        for (size_t i = 0; i < data.size(); ++i)
            data[i] = int(hash32(i + seed) % 255) - 127;
        for (size_t i = 0; i < scales.size(); ++i)
            scales[i] = (64 + (hash32(seed + i) % 64)) * (1.0f / (k == 2048 ? 524288 : 262144));
    }
    float dot(int row, const int8_t *x, float s) const {
        int sum = 0;
        const int8_t *w = data.data() + row * k;
        for (int i = 0; i < k; ++i)
            sum += w[i] * x[i];
        return (float(sum) * scales[row]) * s;
    }
};

static float quant(const float *x, int8_t *q, int k) {
    float a = 0;
    for (int i = 0; i < k; ++i)
        a = std::max(a, std::abs(x[i]));
    float scale = a == 0 ? 1.0f : a / 127.0f;
    float r = 1.0f / scale;
    for (int i = 0; i < k; ++i)
        q[i] = int8_t(std::nearbyint(x[i] * r));
    return scale;
}

static void reference(const Weights &gu, const Weights &down, const float *x, const int *ids,
                      const float *scores, float *out, int shared, float raw) {
    int8_t q[2048], hq[512];
    float h[512];
    float s = quant(x, q, 2048);
    std::fill_n(out, 2048, 0.0f);
    for (int route = 0; route < 9; ++route) {
        int expert = route == 8 ? shared : ids[route];
        float score = route == 8 ? 1.0f / (1.0f + std::exp(-raw)) : scores[route];
        for (int i = 0; i < 512; ++i) {
            float gate = gu.dot(expert * 1024 + i, q, s);
            float up = gu.dot(expert * 1024 + 512 + i, q, s);
            h[i] = (gate / (1.0f + std::exp(-gate))) * up;
        }
        float hs = quant(h, hq, 512);
        for (int i = 0; i < 2048; ++i)
            out[i] = std::fma(score, down.dot(expert * 2048 + i, hq, hs), out[i]);
    }
}

__global__ void striped(const float *x, int *q, float *scale) {
    float s;
    auto v = perence_a100_experts::quant_warp(x, s);
    const int lane = threadIdx.x;
    q[lane] = v.x;
    q[lane + 32] = v.y;
    q[lane + 64] = v.z;
    q[lane + 96] = v.w;
    if (!lane) *scale = s;
}

__global__ void unpack_rows(const float4 *terms, int4 *output) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    output[row] = perence_a100_experts::unpack_down(terms, row / 512, row % 512);
}

template <int rows> static bool endpoint_test() {
    namespace e = perence_a100_experts;
    constexpr int m = rows == 32 ? 128 : 1024;
    constexpr int signs[] = {-1, 1, 0};
    constexpr int values[] = {127, -127, -128, 0, 1, -1, 63, -65};
    std::vector<float> x(rows * e::width);
    std::vector<int8_t> w(e::hidden * e::width);
    std::vector<int> sorted(rows), result(rows * e::hidden);
    for (int i = 0; i < rows; ++i) {
        std::fill_n(x.data() + i * e::width, e::width, float(signs[i % 3]));
        sorted[i] = i;
    }
    for (int i = 0; i < e::hidden; ++i)
        std::fill_n(w.data() + i * e::width, e::width, values[(i + i / 8) % 8]);
    const int4 tiles[] = {make_int4(1, 0, 0, 0), make_int4(0, 0, rows, 0)};
    Device<uint8_t> tmp(a100_experts_bytes(m));
    auto ws = e::layout(tmp.ptr, m, nullptr, nullptr, {});
    Device<float> input(x);
    Device<int8_t> weights(w);
    Device<int4> unpacked(result.size() / 4);
    CUDA(cudaMemcpy(ws.sorted, sorted.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(ws.tiles, tiles, sizeof(tiles), cudaMemcpyHostToDevice));
    e::quantize<<<rows, e::width / 4>>>(input.ptr, ws.hq, ws.hs);
    e::grouped<false, rows, 128, false><<<dim3(e::hidden / 128, 1), 256>>>(weights.ptr, nullptr, ws, nullptr);
    unpack_rows<<<rows * 2, 256>>>(reinterpret_cast<const float4 *>(ws.tmp), unpacked.ptr);
    CUDA(cudaGetLastError());
    std::vector<int8_t> q(x.size());
    CUDA(cudaMemcpy(q.data(), ws.hq, q.size(), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(result.data(), unpacked.ptr, result.size() * sizeof(int), cudaMemcpyDeviceToHost));
    for (int i = 0; i < rows; ++i) {
        int expected = signs[i % 3] * 127;
        for (int j = 0; j < e::width; ++j)
            if (q[i * e::width + j] != expected) return false;
        for (int j = 0; j < e::hidden; ++j)
            if (result[i * e::hidden + j] != expected * values[(j + j / 8) % 8] * e::width) return false;
    }
    return true;
}

int main(int argc, char **argv) {
    namespace e = perence_a100_experts;
    static_assert(e::keep_weight<true, 8>(32, true) && !e::keep_weight<true, 8>(32, false));
    static_assert(e::keep_weight<true, 8>(127, false) && !e::keep_weight<true, 32>(128, false));
    static_assert(e::keep_weight<true, 32>(256, false) && !e::keep_weight<false, 32>(256, false));
    static_assert(e::keep_weight<false, 32>(512, false) && e::keep_weight<true, 64>(2048, false));
    if (!endpoint_test<32>() || !endpoint_test<64>()) {
        fprintf(stderr, "signed expert accumulator endpoint failed\n");
        return 26;
    }
    if (a100_experts_bytes(0) || a100_experts_bytes(-1) || a100_experts_bytes(65537)) return 2;
    for (int i = 1; i <= e::cutoff; ++i) {
        size_t expected = size_t(i) * (e::all_routes * e::width + 1) * sizeof(float);
        if (a100_experts_bytes(i) != expected) {
            fprintf(stderr, "m=%d expected %zu bytes for striped activations and shared gates\n", i, expected);
            return 24;
        }
    }
    for (int i = 1; i <= 65536; ++i) {
        if (a100_experts_bytes(i) <= a100_experts_bytes(i - 1)) return 2;
        if (i <= e::cutoff) continue;
        int bound = e::capacity(i), slots = i * e::routes;
        if (i >= 256) {
            size_t panel = size_t(i) * e::all_routes * (e::hidden * 3 + e::width + sizeof(float));
            size_t index = (1 + bound) * sizeof(int4) + slots * sizeof(int);
            if (a100_experts_bytes(i) != panel + index) return 27;
        }
        int first = std::min(slots, e::experts);
        int tight = first + (slots - first) / e::tile_size(i);
        if (bound != tight) {
            fprintf(stderr, "m=%d excess tiles, bound=%d tight=%d\n", i, bound, tight);
            return 8;
        }
    }
    std::vector<float> input(e::width);
    for (int j = 0; j < e::width; ++j)
        input[j] = (int(hash32(j + 129) % 254) - 126.5f) / 128;
    input.back() = -127.0f / 128;
    Device<float> src(input), scale(1);
    Device<int> packed(e::width / 4);
    striped<<<1, 32>>>(src.ptr, packed.ptr, scale.ptr);
    int8_t ref[e::width], actual[e::width];
    float value;
    CUDA(cudaMemcpy(actual, packed.ptr, sizeof(actual), cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(&value, scale.ptr, sizeof(value), cudaMemcpyDeviceToHost));
    if (value != quant(input.data(), ref, e::width) || std::memcmp(actual, ref, sizeof(ref))) return 20;
    std::vector<int> sizes;
    for (int i = 1; i < argc; ++i)
        sizes.push_back(std::atoi(argv[i]));
    using Counts = std::array<int, e::experts>;
    std::vector<Counts> profiles;
    if (const char *path = std::getenv("EXPERTS_COUNTS")) {
        if (!sizes.empty()) return 11;
        std::ifstream file(path);
        std::string line;
        while (std::getline(file, line)) {
            Counts counts;
            std::istringstream input(line);
            int total = 0;
            for (int &n : counts) {
                if (!(input >> n) || n < 0 || n > e::max_tokens) return 11;
                total += n;
            }
            int m = total / e::routes;
            if (!(input >> std::ws).eof() || total % e::routes || !m || m > e::max_tokens ||
                *std::max_element(counts.begin(), counts.end()) > m)
                return 11;
            sizes.push_back(m);
            profiles.push_back(counts);
        }
        if (!file.eof() || sizes.empty()) return 11;
    }
    if (sizes.empty())
        sizes = {1,   2,   3,   4,    7,    8,    9,    16,   32,   64,    96,   127, 128, 129,
                 160, 161, 256, 320,  321,  512,  1023, 1024, 1025, 2047,  2048, 2049, 8192,
                 -7, -17, -65, -128, -257, -1025, -2049};
    int pool = 256;
    if (const char *p = std::getenv("EXPERTS_POOL")) pool = std::atoi(p);
    if (pool < 8 || pool > 256 || (pool & (pool - 1))) return 10;
    cudaStream_t stream;
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t start, end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    Weights gu(1024, 2048, 283), down(2048, 512, 998873);
    Device<int8_t> dgu(gu.data), dd(down.data);
    Device<float> dgs(gu.scales), dds(down.scales);
    for (size_t line = 0; line < sizes.size(); ++line) {
        int size = sizes[line];
        bool hotspot = size < 0;
        int m = std::abs(size);
        if (m < 1 || m > 65536) return 3;
        std::vector<float> x(m * 2048), scores(m * 8), y(m * 2048), y2(m * 2048);
        std::vector<int> ids(m * 8);
        bool seen[256] = {};
        for (int i = 0; i < m * 2048; ++i)
            x[i] = (int(hash32(i + 913) % 65535) - 32767) * (1.0f / 32768.0f);
        if (hotspot) {
            std::fill_n(x.begin(), 2048, 0.0f);
            if (m > 1) {
                for (int i = 0; i < 2048; ++i)
                    x[2048 + i] = ((i % 254) - 126.5f) / 128;
                x[2048] = 127.0f / 128;
            }
        }
        if (!profiles.empty()) {
            int slot = 0;
            std::vector<int> perm(m);
            for (int i = 0; i < m; ++i) {
                perm[i] = i;
                std::swap(perm[i], perm[hash32(i + 431) % (i + 1)]);
            }
            for (int id = 0; id < e::experts; ++id) {
                for (int j = 0; j < profiles[line][id]; ++j, ++slot) {
                    int row = perm[slot % m], rank = slot / m;
                    ids[row * e::routes + ((rank + hash32(row)) % e::routes)] = id;
                }
            }
        }
        for (int i = 0; i < m; ++i) {
            int base = hash32(i + 4271) & 255;
            int stride = (hash32(i + 613) & 255) | 1;
            float sum = 0;
            for (int j = 0; j < 8; ++j) {
                int &id = ids[i * 8 + j];
                if (profiles.empty())
                    id = hotspot ? ((i + j) % 8 == 0 ? 255 : (i + j) % 8) : ((base + j * stride) & (pool - 1));
                seen[id] = true;
                scores[i * 8 + j] = float(hash32(i * 8 + j + 27) % 1024 + 1);
                sum += scores[i * 8 + j];
            }
            for (int j = 0; j < 8; ++j)
                scores[i * 8 + j] /= sum;
        }
        if (!profiles.empty()) {
            Counts observed = {};
            for (int id : ids)
                ++observed[id];
            if (observed != profiles[line]) return 12;
        }
        std::vector<float> logits(m);
        for (int i = 0; i < m; ++i)
            logits[i] = int(hash32(i + 861) % 257) / 32.0f - 4.0f;
        if (m > 2) {
            logits[0] = -100;
            logits[1] = 0;
            logits[2] = 100;
        }
        Device<float> ds(scores), dy(y.size()), raw(logits);
        std::vector<int> rotated(4 * ids.size());
        for (int layer = 0; layer < 4; ++layer)
            for (size_t j = 0; j < ids.size(); ++j)
                rotated[layer * ids.size() + j] = (ids[j] + layer * 64) & 255;
        Device<int> di(rotated);
        std::vector<int8_t> q(x.size());
        std::vector<float> xs(m);
        for (int row = 0; row < m; ++row)
            xs[row] = quant(x.data() + row * 2048, q.data() + row * 2048, 2048);
        Device<int8_t> dq(q);
        Device<float> dxs(xs);
        size_t bytes = a100_experts_bytes(m);
        Device<uint8_t> workspace(bytes + 256);
        auto invoke = [&](int layer, bool direct, e::Reduction *pending = nullptr) {
            int sid = 256 + layer;
            const int *idx = di.ptr + layer * ids.size();
            const int8_t *gu0 = dgu.ptr + sid * 1024 * 2048;
            const float *gs0 = dgs.ptr + sid * 1024;
            const int8_t *down0 = dd.ptr + sid * 2048 * 512;
            const float *ds0 = dds.ptr + sid * 2048;
            if (direct) {
                e::Shared sh{gu0, gs0, down0, ds0, raw.ptr};
                auto ws = e::layout(workspace.ptr, m, dq.ptr, dxs.ptr, sh);
                e::direct(stream, idx, ds.ptr, dgu.ptr, dgs.ptr, dd.ptr, dds.ptr, dy.ptr, m, ws);
                CUDA(cudaGetLastError());
            } else {
                CUDA(a100_experts_shared_q(stream, dq.ptr, dxs.ptr, idx, ds.ptr, dgu.ptr, dgs.ptr, dd.ptr,
                                           dds.ptr, dy.ptr, m, workspace.ptr, gu0, gs0, down0, ds0, raw.ptr, pending));
            }
        };
        CUDA(cudaMemsetAsync(workspace.ptr, 0xA5, bytes + 256, stream));
        invoke(0, false);
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(y.data(), dy.ptr, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
        if (m <= e::cutoff) {
            auto ws = e::layout(workspace.ptr, m, dq.ptr, dxs.ptr, {});
            std::vector<float> gates(m);
            CUDA(cudaMemcpy(gates.data(), ws.tmp + m * e::all_routes * e::width, m * sizeof(float),
                            cudaMemcpyDeviceToHost));
            for (int i = 0; i < m; ++i) {
                float expected = 1.0f / (1.0f + std::exp(-logits[i]));
                if (!std::isfinite(gates[i]) || std::abs(gates[i] - expected) > 1e-6f) return 25;
            }
        }
        if (m <= 2048) {
            e::Reduction pending{reinterpret_cast<const float4 *>(dy.ptr), ds.ptr, raw.ptr};
            CUDA(cudaMemsetAsync(dy.ptr, 0xff, y.size() * sizeof(float), stream));
            invoke(0, false, &pending);
            if (m <= e::cutoff) {
                if (pending.terms || pending.scores || pending.gate) return 16;
            } else {
                if (!pending.terms || pending.scores != ds.ptr || pending.gate != raw.ptr) return 17;
                if (m > e::fused_limit) {
                    if (pending.packed.ids != di.ptr || pending.packed.scales != dds.ptr ||
                        pending.packed.shared != dds.ptr + 256 * e::hidden || !pending.packed.factors)
                        return 28;
                } else if (pending.packed.ids) return 29;
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaMemcpy(y2.data(), dy.ptr, y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
                for (float v : y2)
                    if (!std::isnan(v)) return 18;
                e::combine<<<2 * m, 256, 0, stream>>>(pending.scores, pending.terms,
                                                     reinterpret_cast<float4 *>(dy.ptr), pending.gate, m, pending.packed);
            }
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaMemcpy(y2.data(), dy.ptr, y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(y.data(), y2.data(), y.size() * sizeof(float))) return 19;
            if (m == 129) {
                Device<float> shifted(down.scales.size() + 1);
                CUDA(cudaMemcpyAsync(shifted.ptr + 1, dds.ptr, down.scales.size() * sizeof(float),
                                     cudaMemcpyDeviceToDevice, stream));
                pending.packed.scales = shifted.ptr + 1;
                pending.packed.shared = shifted.ptr + 1 + 256 * e::hidden;
                e::combine<<<2 * m, 256, 0, stream>>>(pending.scores, pending.terms,
                                                      reinterpret_cast<float4 *>(dy.ptr), pending.gate, m,
                                                      pending.packed);
                CUDA(cudaStreamSynchronize(stream));
                CUDA(cudaMemcpy(y2.data(), dy.ptr, y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::memcmp(y.data(), y2.data(), y.size() * sizeof(float))) return 30;
            }
        }
        if (m <= 8192) {
            invoke(0, true);
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaMemcpy(y2.data(), dy.ptr, y.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(y.data(), y2.data(), y.size() * sizeof(float))) {
                fprintf(stderr, "direct disagrees with grouped m=%d\n", size);
                return 14;
            }
        }
        if (m > e::compact_rows) {
            auto ws = e::layout(workspace.ptr, m, dq.ptr, dxs.ptr, {});
            std::vector<int4> tiles(1 + e::capacity(m));
            std::vector<int> sorted(ids.size());
            CUDA(cudaMemcpy(tiles.data(), ws.tiles, tiles.size() * sizeof(int4), cudaMemcpyDeviceToHost));
            CUDA(cudaMemcpy(sorted.data(), ws.sorted, sorted.size() * sizeof(int), cudaMemcpyDeviceToHost));
            int count = tiles[0].x;
            if (count < 1 || count > e::capacity(m)) return 9;
            std::vector<bool> found(ids.size());
            int offset = 0;
            for (int t = 1; t <= count; ++t) {
                auto tile = tiles[t];
                if (tile.y != offset || tile.z < 1 || tile.z > e::tile_size(m)) return 9;
                bool reused = t < count && tile.x == tiles[t + 1].x;
                if (tile.w != int(reused)) {
                    fprintf(stderr, "m=%d wrong reuse flag for expert %d tile %d\n", m, tile.x, t);
                    return 23;
                }
                for (int j = 0; j < tile.z; ++j) {
                    if (offset >= m * e::routes) return 9;
                    int index = sorted[offset++];
                    if (index < 0 || index >= m * e::routes || found[index] || ids[index] != tile.x) return 9;
                    found[index] = true;
                }
            }
            if (offset != m * e::routes) return 9;
        }
        double err = 0, norm = 0;
        float peak = 0;
        for (float v : y)
            if (!std::isfinite(v)) return 4;
        std::vector<int> sample = {0, 1, 2, m / 2, m - 1};
        if (m == 8) sample = {0, 1, 2, 3, 4, 5, 6, 7};
        std::sort(sample.begin(), sample.end());
        sample.erase(std::unique(sample.begin(), sample.end()), sample.end());
        for (int row : sample) {
            if (row >= m) continue;
            float expected[2048];
            reference(gu, down, x.data() + row * 2048, ids.data() + row * 8, scores.data() + row * 8, expected,
                      256, logits[row]);
            for (int j = 0; j < 2048; ++j) {
                float diff = y[row * 2048 + j] - expected[j];
                peak = std::max(peak, std::abs(diff));
                err += double(diff) * diff;
                norm += double(expected[j]) * expected[j];
            }
        }
        double rel = std::sqrt(err / std::max(1e-30, norm));
        if (rel > 1e-5 || peak > 1e-5) {
            fprintf(stderr, "m=%d relative_l2=%g max_abs=%g\n", size, rel, peak);
            return 5;
        }
        auto time_graph = [&](bool direct) {
            cudaGraph_t graph;
            cudaGraphExec_t exec;
            CUDA(cudaMemsetAsync(workspace.ptr, 0, bytes, stream));
            CUDA(cudaMemsetAsync(dy.ptr, 0xFF, y.size() * sizeof(float), stream));
            CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (int j = 3; j >= 0; --j)
                invoke(j, direct);
            CUDA(cudaStreamEndCapture(stream, &graph));
            if (!direct) {
                size_t nodes;
                CUDA(cudaGraphGetNodes(graph, nullptr, &nodes));
                if (m >= 128) {
                    size_t roots = 1;
                    cudaGraphNode_t root;
                    cudaKernelNodeParams params{};
                    CUDA(cudaGraphGetRootNodes(graph, &root, &roots));
                    if (roots != 1) std::exit(21);
                    CUDA(cudaGraphKernelNodeGetParams(root, &params));
                    if (params.gridDim.x < (m >= 1024 ? 16u : 8u)) {
                        fprintf(stderr, "m=%d route sorting launched an insufficient block count of %u\n", m, params.gridDim.x);
                        std::exit(22);
                    }
                }
                size_t budget = m <= 3 ? 2 : m <= 8 ? 3 : m < 128 ? 4 : 5;
                if (nodes > 4 * budget) {
                    fprintf(stderr, "m=%d expected at most %zu launches per layer, got %zu nodes in four layers\n",
                            m, budget, nodes);
                    std::exit(13);
                }
            }
            CUDA(cudaGraphInstantiate(&exec, graph, 0));
            int loops = std::clamp(512 / m, 3, 128);
            for (int j = 0; j < 4; ++j)
                CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaEventRecord(start, stream));
            for (int j = 0; j < loops; ++j)
                CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaEventRecord(end, stream));
            CUDA(cudaEventSynchronize(end));
            float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed, start, end));
            CUDA(cudaGraphExecDestroy(exec));
            CUDA(cudaGraphDestroy(graph));
            CUDA(cudaMemcpy(y2.data(), dy.ptr, y2.size() * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(y.data(), y2.data(), y.size() * sizeof(float))) {
                fprintf(stderr, "graph disagrees with eager m=%d direct=%d\n", size, int(direct));
                std::exit(6);
            }
            uint8_t canary[256];
            CUDA(cudaMemcpy(canary, workspace.ptr + bytes, sizeof(canary), cudaMemcpyDeviceToHost));
            for (auto v : canary)
                if (v != 0xA5) std::exit(7);
            return elapsed * 1000.0 / (4 * loops);
        };
        double us = time_graph(false);
        int count = std::count(seen, seen + 256, true);
        double gbps = (count + 1) * (3.0 * 1024 * 1024 + 3072 * sizeof(float)) / us / 1000;
        printf("{\"m\":%d,\"hotspot\":%s,\"experts\":%d,\"workspace_bytes\":%zu,\"fused_q_us\":%.3f,"
               "\"unique_weights_GBps\":%.1f,\"useful_TOPS\":%.3f,\"relative_l2\":%.4g,\"max_abs\":%.4g",
               m, hotspot ? "true" : "false", count, bytes, us, gbps, 2.0 * 9 * m * 3 * 1024 * 1024 / us / 1e6,
               rel, peak);
        if (!profiles.empty()) printf(",\"counts_line\":%zu", line + 1);
        if (std::getenv("EXPERTS_AB")) printf(",\"direct_q_us\":%.3f", time_graph(true));
        puts("}");
        fflush(stdout);
    }
    for (auto kernel : {e::down_fused<true>, e::down_fused<false>}) {
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr, kernel));
        if (attr.sharedSizeBytes > 8192 || attr.localSizeBytes || attr.numRegs > 80) {
            fprintf(stderr, "eight-row down projection uses %zu shared, %zu local bytes and %d registers\n",
                    attr.sharedSizeBytes, attr.localSizeBytes, attr.numRegs);
            return 15;
        }
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(end));
    CUDA(cudaStreamDestroy(stream));
    return 0;
}

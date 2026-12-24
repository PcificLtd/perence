#include <stddef.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX512BF16__
#include <immintrin.h>
#endif

static inline float expand(uint16_t a) {
    uint32_t bits = (uint32_t)a << 16;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

static float score(const uint16_t *x, const uint16_t *w, size_t d) {
    float sum = 0;
    size_t i = 0;
#ifdef __AVX512BF16__
    __m512 values = _mm512_setzero_ps();
    for (; i + 32 <= d; i += 32) {
        __m512bh a = (__m512bh)_mm512_loadu_si512(x + i);
        __m512bh b = (__m512bh)_mm512_loadu_si512(w + i);
        values = _mm512_dpbf16_ps(values, a, b);
    }
    sum = _mm512_reduce_add_ps(values);
#endif
    for (; i < d; ++i)
        sum += expand(x[i]) * expand(w[i]);
    return sum;
}

int rank_bf16(const uint16_t *hidden, const uint16_t *table, const int32_t *ids,
              float *out, size_t batch, size_t count, size_t dim, size_t vocab) {
    enum { WIDTH = 8 };
    if (!batch || !count || !dim || !vocab)
        return 1;
    int invalid = 0;
    if (count % WIDTH != 0 || dim % 32 != 0) {
        for (size_t i = 0; i < batch * count; ++i) {
            size_t token = (size_t)ids[i];
            if (token >= vocab)
                return 1;
            out[i] = score(hidden + (i / count) * dim, table + token * dim, dim);
        }
        return 0;
    }
#ifdef _OPENMP
#pragma omp parallel for if(batch * count > 256) num_threads(16) reduction(|:invalid)
#endif
    for (size_t i = 0; i < batch * count; i += WIDTH) {
        const uint16_t *x = hidden + (i / count) * dim;
        const uint16_t *w[WIDTH];
        for (size_t r = 0; r < WIDTH; r++) {
            size_t token = (size_t)ids[i + r];
            if (token >= vocab) {
                invalid = 1;
                token = 0;
            }
            w[r] = table + token * dim;
        }
#ifdef __AVX512BF16__
        __m512 acc[WIDTH] = {0};
        for (size_t j = 0; j < dim; j += 32) {
            __m512bh a = (__m512bh)_mm512_loadu_si512(x + j);
            for (size_t r = 0; r < WIDTH; r++) {
                __m512bh b = (__m512bh)_mm512_loadu_si512(w[r] + j);
                acc[r] = _mm512_dpbf16_ps(acc[r], a, b);
            }
        }
        for (size_t r = 0; r < WIDTH; r++)
            out[i + r] = _mm512_reduce_add_ps(acc[r]);
#else
        for (size_t r = 0; r < WIDTH; r++)
            out[i + r] = score(x, w[r], dim);
#endif
    }
    return invalid;
}

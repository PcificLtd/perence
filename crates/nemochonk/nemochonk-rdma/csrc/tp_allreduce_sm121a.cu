// Graph-safe TP=2 collective kernels for Blackwell sm_121a.
//
// Exported kernels:
//   tp_allreduce_sm121a_kernel            (in-place bf16/f32 all-reduce)
//   tp_allreduce_f32_to_bf16_kernel       (fused f32 all-reduce + RNE cast -> bf16 dst, f32 wire)
//   tp_allreduce_f32_wire_bf16_kernel     (fused f32 all-reduce + RNE cast -> bf16 dst, bf16 wire)
//   tp_allreduce_bf16_rmsnorm_kernel      (fused bf16/f32-input all-reduce + RMSNorm -> bf16 dst, bf16 wire)
//   tp_allreduce_f32_wire_fp8_blk32_kernel (opt-in f32 all-reduce, fp8 e4m3 + fp16 scale/blk32 wire)
//   tp_allreduce_bf16_wire_fp8_blk32_kernel (opt-in bf16 all-reduce, fp8 e4m3 + fp16 scale/blk32 wire)
//   tp_allreduce_f32_to_bf16_wire_fp8_blk32_kernel (opt-in fused f32->bf16, fp8 e4m3 + fp16 scale/blk32 wire)
//   tp_allgather_bf16_kernel              (bf16 all-gather: rank0 then rank1 slices)
//   tp_allgather_bf16_rows_kernel         (row-interleaved bf16 all-gather)
//   tp_allgather_inline_bytes_kernel      (1-warp single-shot tiny inline all-gather, <= 1024 B)
//
// Control flags shared with the CPU proxy/NIC live in pinned mapped host memory:
// per slot, GPU-written flags (line A), rail-0 NIC/CPU flags (line B), and
// rail-1 NIC flags (line C) occupy separate 64-byte cache lines to eliminate
// C2C and cross-NIC false sharing.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define TP_BLOCK_THREADS 512
#define TP_RMSNORM_THREADS 256
#define TP_INLINE_MAX_BYTES 1024ULL
#define TP_PIPE_MIN_BYTES (512ULL * 1024ULL)

// Control block layout (must match src/control.rs).
#define GROUP_SLOTS_OFFSET 64ULL
#define SLOT_RECORD_BYTES 192ULL
#define SLOT_LOCAL_READY_OFF 0ULL
#define SLOT_CONSUMED_OFF 8ULL
#define SLOT_PEER_READY_OFF 64ULL
#define SLOT_PEER_DONE_OFF 72ULL
#define SLOT_LOCAL_SENT_OFF 80ULL
#define SLOT_PEER_READY_R1_OFF 128ULL

#define PEER_READY_DUAL_BIT 0x8000000000000000ULL
#define PEER_READY_SEQ_MASK 0x7fffffffffffffffULL

// Device-side scratch layout (per stream group, 512 bytes = 64 u64):
//   [0] seq_counter
//   [1] arrive_count
//   [2] publish_seq
//   [3] peer_go (monotonic)
//   [4] nslots (host-written)
//   [5] mode_flags (host-written: bit0=peer_done_barrier, bit1=write_flag_mode, bit2=imm_wait_local_sent, bit3=tail_flag_mode)
//   [6] pipe_min_bytes (host-written, 0 => TP_PIPE_MIN_BYTES)
//   [7] single_rail_max_bytes (host-written)
//   [8 + slot]  stage_count[slot]
//   [24 + slot] consumed_count[slot]
#define DC_SEQ_COUNTER 0
#define DC_ARRIVE_COUNT 1
#define DC_PUBLISH_SEQ 2
#define DC_PEER_GO 3
#define DC_NSLOTS 4
#define DC_MODE_FLAGS 5
#define DC_PIPE_MIN_BYTES 6
#define DC_SINGLE_RAIL_MAX_BYTES 7
#define DC_STAGE_COUNT_BASE 8
#define DC_CONSUMED_COUNT_BASE 24

#define DC_FLAG_PEER_DONE_BARRIER 1ULL
#define DC_FLAG_WRITE_FLAG_MODE 2ULL
#define DC_FLAG_IMM_WAIT_LOCAL_SENT 4ULL
#define DC_FLAG_TAIL_FLAG_MODE 8ULL

#define TAIL_FLAG_MAGIC_VAL 0x7FC5A30000000000ULL
#define TAIL_FLAG_SEQ_MASK 0x000000FFFFFFFFFFULL

__device__ __forceinline__ unsigned long long tp_tail_flag_pack(unsigned long long seq) {
    return TAIL_FLAG_MAGIC_VAL | (seq & TAIL_FLAG_SEQ_MASK);
}

__device__ __forceinline__ unsigned long long tp_tail_flag_offset(unsigned long long len) {
    return (len + 7ULL) & ~7ULL;
}

__device__ __forceinline__ bool tp_tail_flag_eligible(
    unsigned long long bytes,
    unsigned long long mode_flags,
    unsigned long long single_rail_max,
    unsigned long long slot_stride)
{
    return ((mode_flags & DC_FLAG_TAIL_FLAG_MODE) != 0ULL) &&
           (bytes > 0ULL) &&
           (bytes <= single_rail_max) &&
           (tp_tail_flag_offset(bytes) + 8ULL <= slot_stride);
}

__device__ __forceinline__ unsigned long long tp_ld_acq_sys(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void tp_st_rel_sys(unsigned long long* p, unsigned long long v) {
    asm volatile("st.global.release.sys.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ unsigned long long tp_ld_acq_gpu(const unsigned long long* p) {
    unsigned long long v;
    asm volatile("ld.global.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void tp_st_rel_gpu(unsigned long long* p, unsigned long long v) {
    asm volatile("st.global.release.gpu.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

__device__ __forceinline__ volatile unsigned long long* tp_vptr(unsigned long long addr) {
    return reinterpret_cast<volatile unsigned long long*>(addr);
}

__device__ __forceinline__ unsigned long long* tp_ptr(unsigned long long addr) {
    return reinterpret_cast<unsigned long long*>(addr);
}

__device__ __forceinline__ float tp_bf16_to_f32(uint16_t v) {
    return __uint_as_float(((uint32_t)v) << 16);
}

__device__ __forceinline__ uint16_t tp_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t tp_f32x2_to_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ uint32_t tp_add_bf16x2(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("add.rn.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint16_t tp_f32x2_to_e4m3x2(float lo, float hi) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ float2 tp_e4m3x2_to_f32x2(uint16_t bits) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(bits));
    const __half2* hp = reinterpret_cast<const __half2*>(&h2);
    return __half22float2(*hp);
}

__device__ __forceinline__ void tp_add_bf16_vec8(uint4& d, const uint4& r) {
    d.x = tp_add_bf16x2(d.x, r.x);
    d.y = tp_add_bf16x2(d.y, r.y);
    d.z = tp_add_bf16x2(d.z, r.z);
    d.w = tp_add_bf16x2(d.w, r.w);
}

__device__ __forceinline__ void tp_add_f32_vec4(uint4& d, const uint4& r) {
    float4 df, rf;
    df.x = __uint_as_float(d.x);
    df.y = __uint_as_float(d.y);
    df.z = __uint_as_float(d.z);
    df.w = __uint_as_float(d.w);
    rf.x = __uint_as_float(r.x);
    rf.y = __uint_as_float(r.y);
    rf.z = __uint_as_float(r.z);
    rf.w = __uint_as_float(r.w);
    d.x = __float_as_uint(df.x + rf.x);
    d.y = __float_as_uint(df.y + rf.y);
    d.z = __float_as_uint(df.z + rf.z);
    d.w = __float_as_uint(df.w + rf.w);
}

__device__ __forceinline__ unsigned long long tp_align_up(unsigned long long v, unsigned long long a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

__device__ __forceinline__ unsigned long long tp_acquire_seq_range(
    unsigned long long* dc,
    unsigned long long count,
    unsigned int nblocks)
{
    if (nblocks == 1) {
        unsigned long long base = dc[DC_SEQ_COUNTER] + 1ULL;
        dc[DC_SEQ_COUNTER] = base + count - 1ULL;
        return base;
    }
    volatile unsigned long long* dc_pub = tp_vptr(reinterpret_cast<unsigned long long>(dc) + (unsigned long long)DC_PUBLISH_SEQ * 8ULL);
    unsigned long long prev = *dc_pub;
    __threadfence();
    unsigned long long old = atomicAdd(&dc[DC_ARRIVE_COUNT], 1ULL);
    unsigned long long base;
    if (old + 1ULL == (unsigned long long)nblocks) {
        base = atomicAdd(&dc[DC_SEQ_COUNTER], count) + 1ULL;
        dc[DC_ARRIVE_COUNT] = 0ULL;
        __threadfence();
        *dc_pub = base;
        __threadfence();
    } else {
        while ((base = *dc_pub) == prev) {
        }
        __threadfence();
    }
    return base;
}

__device__ __forceinline__ void tp_publish_ready(
    unsigned long long* dc,
    unsigned long long ctrl_addr,
    unsigned long long send_slot,
    unsigned int slot,
    unsigned long long seq,
    unsigned long long bytes,
    unsigned long long mode_flags,
    unsigned long long single_rail_max,
    unsigned long long slot_stride,
    unsigned int nblocks)
{
    const unsigned long long slot_ctrl =
        ctrl_addr + GROUP_SLOTS_OFFSET + (unsigned long long)slot * SLOT_RECORD_BYTES;
    volatile unsigned long long* f_local_ready = tp_vptr(slot_ctrl + SLOT_LOCAL_READY_OFF);
    const bool use_tail = tp_tail_flag_eligible(bytes, mode_flags, single_rail_max, slot_stride);
    if (nblocks == 1) {
        if (use_tail) {
            *tp_ptr(send_slot + tp_tail_flag_offset(bytes)) = tp_tail_flag_pack(seq);
        }
        tp_st_rel_sys((unsigned long long*)f_local_ready,
                      (seq << 26) | (bytes & 0x3ffffffULL));
    } else {
        __threadfence_system();
        unsigned long long* p_stage_count = &dc[DC_STAGE_COUNT_BASE + slot];
        unsigned long long old = atomicAdd(p_stage_count, 1ULL);
        if (old + 1ULL == (unsigned long long)nblocks) {
            *p_stage_count = 0ULL;
            if (use_tail) {
                *tp_ptr(send_slot + tp_tail_flag_offset(bytes)) = tp_tail_flag_pack(seq);
            }
            tp_st_rel_sys((unsigned long long*)f_local_ready,
                          (seq << 26) | (bytes & 0x3ffffffULL));
        }
    }
}

__device__ __forceinline__ void tp_wait_peer(
    unsigned long long* dc,
    unsigned long long ctrl_addr,
    unsigned long long recv_slot,
    unsigned int slot,
    unsigned long long seq,
    unsigned long long bytes,
    unsigned long long mode_flags,
    unsigned long long single_rail_max,
    unsigned long long slot_stride,
    unsigned int nblocks)
{
    if (threadIdx.x == 0) {
        if (blockIdx.x == 0) {
            if (tp_tail_flag_eligible(bytes, mode_flags, single_rail_max, slot_stride)) {
                volatile unsigned long long* f_tail =
                    tp_vptr(recv_slot + tp_tail_flag_offset(bytes));
                const unsigned long long want = tp_tail_flag_pack(seq);
                while (tp_ld_acq_sys((const unsigned long long*)f_tail) != want) {
                }
            } else {
                const unsigned long long slot_ctrl =
                    ctrl_addr + GROUP_SLOTS_OFFSET + (unsigned long long)slot * SLOT_RECORD_BYTES;
                volatile unsigned long long* f_peer_ready = tp_vptr(slot_ctrl + SLOT_PEER_READY_OFF);
                if (mode_flags & DC_FLAG_WRITE_FLAG_MODE) {
                    unsigned long long w;
                    do {
                        w = tp_ld_acq_sys((const unsigned long long*)f_peer_ready);
                    } while ((w & PEER_READY_SEQ_MASK) != seq);
                    if (w & PEER_READY_DUAL_BIT) {
                        volatile unsigned long long* f_peer_ready_r1 =
                            tp_vptr(slot_ctrl + SLOT_PEER_READY_R1_OFF);
                        while (tp_ld_acq_sys((const unsigned long long*)f_peer_ready_r1) != seq) {
                        }
                    }
                } else {
                    while (tp_ld_acq_sys((const unsigned long long*)f_peer_ready) != seq) {
                    }
                    if (mode_flags & DC_FLAG_IMM_WAIT_LOCAL_SENT) {
                        volatile unsigned long long* f_local_sent =
                            tp_vptr(slot_ctrl + SLOT_LOCAL_SENT_OFF);
                        while (tp_ld_acq_sys((const unsigned long long*)f_local_sent) != seq) {
                        }
                    }
                }
            }
            if (nblocks > 1) {
                volatile unsigned long long* dc_peer_go =
                    tp_vptr(reinterpret_cast<unsigned long long>(dc) + (unsigned long long)DC_PEER_GO * 8ULL);
                tp_st_rel_gpu((unsigned long long*)dc_peer_go, seq);
            }
        } else {
            volatile unsigned long long* dc_peer_go =
                tp_vptr(reinterpret_cast<unsigned long long>(dc) + (unsigned long long)DC_PEER_GO * 8ULL);
            // Monotonic >= avoids missing an update if block 0 advances to a pipelined chunk.
            while (tp_ld_acq_gpu((const unsigned long long*)dc_peer_go) < seq) {
                __nanosleep(16);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void tp_finish_consumed(
    unsigned long long* dc,
    unsigned long long ctrl_addr,
    unsigned int slot,
    unsigned long long seq,
    unsigned long long mode_flags,
    unsigned int nblocks)
{
    if ((mode_flags & DC_FLAG_WRITE_FLAG_MODE) != 0ULL) {
        // Symmetric causality guarantees slot reuse safety in write_flag mode (nslots >= 2).
        return;
    }
    if (threadIdx.x == 0) {
        const unsigned long long slot_ctrl =
            ctrl_addr + GROUP_SLOTS_OFFSET + (unsigned long long)slot * SLOT_RECORD_BYTES;
        volatile unsigned long long* f_consumed = tp_vptr(slot_ctrl + SLOT_CONSUMED_OFF);
        if (nblocks == 1) {
            tp_st_rel_sys((unsigned long long*)f_consumed, seq);
        } else {
            unsigned long long* p_consumed_count = &dc[DC_CONSUMED_COUNT_BASE + slot];
            unsigned long long old = atomicAdd(p_consumed_count, 1ULL);
            if (old + 1ULL == (unsigned long long)nblocks) {
                *p_consumed_count = 0ULL;
                tp_st_rel_sys((unsigned long long*)f_consumed, seq);
            }
        }
        if ((mode_flags & DC_FLAG_PEER_DONE_BARRIER) != 0ULL && blockIdx.x == 0) {
            volatile unsigned long long* f_peer_done = tp_vptr(slot_ctrl + SLOT_PEER_DONE_OFF);
            while (tp_ld_acq_sys((const unsigned long long*)f_peer_done) != seq) {
            }
        }
    }
}

template <bool IS_F32>
__device__ __forceinline__ void tp_stage_copy(
    unsigned long long src_addr,
    unsigned long long dst_addr,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool aligned16)
{
    if (IS_F32) {
        if (aligned16) {
            const unsigned long long nvec = numel / 4ULL;
            const uint4* sv = reinterpret_cast<const uint4*>(src_addr);
            uint4* dv = reinterpret_cast<uint4*>(dst_addr);
            unsigned long long i = tid;
            const unsigned long long stride4 = (unsigned long long)stride * 4ULL;
            for (; i + (unsigned long long)stride * 3ULL < nvec; i += stride4) {
                uint4 a0 = sv[i];
                uint4 a1 = sv[i + stride];
                uint4 a2 = sv[i + (unsigned long long)stride * 2ULL];
                uint4 a3 = sv[i + (unsigned long long)stride * 3ULL];
                dv[i] = a0;
                dv[i + stride] = a1;
                dv[i + (unsigned long long)stride * 2ULL] = a2;
                dv[i + (unsigned long long)stride * 3ULL] = a3;
            }
            const unsigned long long stride2 = (unsigned long long)stride * 2ULL;
            for (; i + stride < nvec; i += stride2) {
                uint4 a0 = sv[i];
                uint4 a1 = sv[i + stride];
                dv[i] = a0;
                dv[i + stride] = a1;
            }
            for (; i < nvec; i += stride) {
                dv[i] = sv[i];
            }
            const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_addr);
            uint32_t* ds = reinterpret_cast<uint32_t*>(dst_addr);
            for (unsigned long long j = nvec * 4ULL + tid; j < numel; j += stride) {
                ds[j] = ss[j];
            }
        } else {
            const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_addr);
            uint32_t* ds = reinterpret_cast<uint32_t*>(dst_addr);
            for (unsigned long long j = tid; j < numel; j += stride) {
                ds[j] = ss[j];
            }
        }
    } else {
        if (aligned16) {
            const unsigned long long nvec = numel / 8ULL;
            const uint4* sv = reinterpret_cast<const uint4*>(src_addr);
            uint4* dv = reinterpret_cast<uint4*>(dst_addr);
            unsigned long long i = tid;
            const unsigned long long stride4 = (unsigned long long)stride * 4ULL;
            for (; i + (unsigned long long)stride * 3ULL < nvec; i += stride4) {
                uint4 a0 = sv[i];
                uint4 a1 = sv[i + stride];
                uint4 a2 = sv[i + (unsigned long long)stride * 2ULL];
                uint4 a3 = sv[i + (unsigned long long)stride * 3ULL];
                dv[i] = a0;
                dv[i + stride] = a1;
                dv[i + (unsigned long long)stride * 2ULL] = a2;
                dv[i + (unsigned long long)stride * 3ULL] = a3;
            }
            const unsigned long long stride2 = (unsigned long long)stride * 2ULL;
            for (; i + stride < nvec; i += stride2) {
                uint4 a0 = sv[i];
                uint4 a1 = sv[i + stride];
                dv[i] = a0;
                dv[i + stride] = a1;
            }
            for (; i < nvec; i += stride) {
                dv[i] = sv[i];
            }
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(src_addr);
            uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
            for (unsigned long long j = nvec * 8ULL + tid; j < numel; j += stride) {
                ds[j] = ss[j];
            }
        } else {
            const uint16_t* ss = reinterpret_cast<const uint16_t*>(src_addr);
            uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
            for (unsigned long long j = tid; j < numel; j += stride) {
                ds[j] = ss[j];
            }
        }
    }
}

__device__ __forceinline__ void tp_stage_f32_to_bf16(
    unsigned long long src_addr,
    unsigned long long send_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool aligned16)
{
    if (aligned16 && ((send_slot & 15ULL) == 0ULL)) {
        // 2x float4 ILP (8 regs live, STACK:0) doubles LPDDR5X load MLP over 1x uint4 pairs.
        const unsigned long long nvec4 = numel / 4ULL;
        const uint4* sv = reinterpret_cast<const uint4*>(src_addr);
        uint2* dv = reinterpret_cast<uint2*>(send_slot);
        unsigned long long i = tid;
        const unsigned long long stride2 = (unsigned long long)stride * 2ULL;
        for (; i + stride < nvec4; i += stride2) {
            uint4 a = sv[i];
            uint4 b = sv[i + stride];
            uint2 oa, ob;
            oa.x = tp_f32x2_to_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y));
            oa.y = tp_f32x2_to_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w));
            ob.x = tp_f32x2_to_bf16x2(__uint_as_float(b.x), __uint_as_float(b.y));
            ob.y = tp_f32x2_to_bf16x2(__uint_as_float(b.z), __uint_as_float(b.w));
            dv[i] = oa;
            dv[i + stride] = ob;
        }
        for (; i < nvec4; i += stride) {
            uint4 a = sv[i];
            uint2 oa;
            oa.x = tp_f32x2_to_bf16x2(__uint_as_float(a.x), __uint_as_float(a.y));
            oa.y = tp_f32x2_to_bf16x2(__uint_as_float(a.z), __uint_as_float(a.w));
            dv[i] = oa;
        }
        const float* ss = reinterpret_cast<const float*>(src_addr);
        uint16_t* ds = reinterpret_cast<uint16_t*>(send_slot);
        for (unsigned long long j = nvec4 * 4ULL + tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(ss[j]);
        }
    } else {
        const float* ss = reinterpret_cast<const float*>(src_addr);
        uint16_t* ds = reinterpret_cast<uint16_t*>(send_slot);
        for (unsigned long long j = tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(ss[j]);
        }
    }
}

template <bool IS_F32>
__device__ __forceinline__ void tp_add_inplace(
    unsigned long long data_addr,
    unsigned long long recv_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool aligned16)
{
    if (IS_F32) {
        if (aligned16) {
            const unsigned int nvec = (unsigned int)(numel / 4ULL);
            const uint4* rv = reinterpret_cast<const uint4*>(recv_slot);
            uint4* dv = reinterpret_cast<uint4*>(data_addr);
            unsigned int i = tid;
            const unsigned int stride2 = stride * 2u;
            for (; i + stride < nvec; i += stride2) {
                uint4 r0 = rv[i], r1 = rv[i + stride];
                uint4 d0 = dv[i], d1 = dv[i + stride];
                tp_add_f32_vec4(d0, r0);
                tp_add_f32_vec4(d1, r1);
                dv[i] = d0;
                dv[i + stride] = d1;
            }
            for (; i < nvec; i += stride) {
                uint4 d = dv[i];
                uint4 r = rv[i];
                tp_add_f32_vec4(d, r);
                dv[i] = d;
            }
            const float* rs = reinterpret_cast<const float*>(recv_slot);
            float* ds = reinterpret_cast<float*>(data_addr);
            for (unsigned long long j = (unsigned long long)nvec * 4ULL + tid; j < numel; j += stride) {
                ds[j] = ds[j] + rs[j];
            }
        } else {
            const float* rs = reinterpret_cast<const float*>(recv_slot);
            float* ds = reinterpret_cast<float*>(data_addr);
            for (unsigned long long j = tid; j < numel; j += stride) {
                ds[j] = ds[j] + rs[j];
            }
        }
    } else {
        if (aligned16) {
            const unsigned int nvec = (unsigned int)(numel / 8ULL);
            const uint4* rv = reinterpret_cast<const uint4*>(recv_slot);
            uint4* dv = reinterpret_cast<uint4*>(data_addr);
            unsigned int i = tid;
            const unsigned int stride2 = stride * 2u;
            for (; i + stride < nvec; i += stride2) {
                uint4 r0 = rv[i], r1 = rv[i + stride];
                uint4 d0 = dv[i], d1 = dv[i + stride];
                tp_add_bf16_vec8(d0, r0);
                tp_add_bf16_vec8(d1, r1);
                dv[i] = d0;
                dv[i + stride] = d1;
            }
            for (; i < nvec; i += stride) {
                uint4 d = dv[i];
                uint4 r = rv[i];
                tp_add_bf16_vec8(d, r);
                dv[i] = d;
            }
            const uint16_t* rs = reinterpret_cast<const uint16_t*>(recv_slot);
            uint16_t* ds = reinterpret_cast<uint16_t*>(data_addr);
            for (unsigned long long j = (unsigned long long)nvec * 8ULL + tid; j < numel; j += stride) {
                ds[j] = tp_f32_to_bf16(tp_bf16_to_f32(ds[j]) + tp_bf16_to_f32(rs[j]));
            }
        } else {
            const uint16_t* rs = reinterpret_cast<const uint16_t*>(recv_slot);
            uint16_t* ds = reinterpret_cast<uint16_t*>(data_addr);
            for (unsigned long long j = tid; j < numel; j += stride) {
                ds[j] = tp_f32_to_bf16(tp_bf16_to_f32(ds[j]) + tp_bf16_to_f32(rs[j]));
            }
        }
    }
}

__device__ __forceinline__ void tp_fused_add_cast(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long recv_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool aligned16)
{
    if (aligned16 && ((dst_addr & 15ULL) == 0ULL)) {
        const unsigned long long nvec = numel / 8ULL;
        const uint4* sv = reinterpret_cast<const uint4*>(src_addr);
        const uint4* rv = reinterpret_cast<const uint4*>(recv_slot);
        uint4* dv = reinterpret_cast<uint4*>(dst_addr);
        for (unsigned long long i = tid; i < nvec; i += stride) {
            uint4 out;
            {
                uint4 s0 = sv[2 * i];
                uint4 r0 = rv[2 * i];
                out.x = tp_f32x2_to_bf16x2(__uint_as_float(s0.x) + __uint_as_float(r0.x),
                                           __uint_as_float(s0.y) + __uint_as_float(r0.y));
                out.y = tp_f32x2_to_bf16x2(__uint_as_float(s0.z) + __uint_as_float(r0.z),
                                           __uint_as_float(s0.w) + __uint_as_float(r0.w));
            }
            {
                uint4 s1 = sv[2 * i + 1];
                uint4 r1 = rv[2 * i + 1];
                out.z = tp_f32x2_to_bf16x2(__uint_as_float(s1.x) + __uint_as_float(r1.x),
                                           __uint_as_float(s1.y) + __uint_as_float(r1.y));
                out.w = tp_f32x2_to_bf16x2(__uint_as_float(s1.z) + __uint_as_float(r1.z),
                                           __uint_as_float(s1.w) + __uint_as_float(r1.w));
            }
            dv[i] = out;
        }
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_addr);
        const float* rs = reinterpret_cast<const float*>(recv_slot);
        uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
        for (unsigned long long j = nvec * 8ULL + tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(__uint_as_float(ss[j]) + rs[j]);
        }
    } else {
        const uint32_t* ss = reinterpret_cast<const uint32_t*>(src_addr);
        const float* rs = reinterpret_cast<const float*>(recv_slot);
        uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
        for (unsigned long long j = tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(__uint_as_float(ss[j]) + rs[j]);
        }
    }
}

// MODE 5: BF16-wire sum using own staged BF16 (`send_slot`) + peer BF16 (`recv_slot`)
// for bit-identical outputs on both ranks.
__device__ __forceinline__ void tp_add_bf16_slots_to_dst(
    unsigned long long dst_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool aligned16)
{
    if (aligned16 && ((dst_addr & 15ULL) == 0ULL)) {
        const unsigned int nvec = (unsigned int)(numel / 8ULL);
        const uint4* ov = reinterpret_cast<const uint4*>(send_slot);
        const uint4* rv = reinterpret_cast<const uint4*>(recv_slot);
        uint4* dv = reinterpret_cast<uint4*>(dst_addr);
        unsigned int i = tid;
        const unsigned int stride2 = stride * 2u;
        for (; i + stride < nvec; i += stride2) {
            uint4 o0 = ov[i], o1 = ov[i + stride];
            uint4 r0 = rv[i], r1 = rv[i + stride];
            tp_add_bf16_vec8(o0, r0);
            tp_add_bf16_vec8(o1, r1);
            dv[i] = o0;
            dv[i + stride] = o1;
        }
        for (; i < nvec; i += stride) {
            uint4 o = ov[i];
            uint4 r = rv[i];
            tp_add_bf16_vec8(o, r);
            dv[i] = o;
        }
        const uint16_t* os = reinterpret_cast<const uint16_t*>(send_slot);
        const uint16_t* rs = reinterpret_cast<const uint16_t*>(recv_slot);
        uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
        for (unsigned long long j = (unsigned long long)nvec * 8ULL + tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(tp_bf16_to_f32(os[j]) + tp_bf16_to_f32(rs[j]));
        }
    } else {
        const uint16_t* os = reinterpret_cast<const uint16_t*>(send_slot);
        const uint16_t* rs = reinterpret_cast<const uint16_t*>(recv_slot);
        uint16_t* ds = reinterpret_cast<uint16_t*>(dst_addr);
        for (unsigned long long j = tid; j < numel; j += stride) {
            ds[j] = tp_f32_to_bf16(tp_bf16_to_f32(os[j]) + tp_bf16_to_f32(rs[j]));
        }
    }
}

__device__ __forceinline__ void tp_allgather_store_ptrs(
    unsigned long long own_dst,
    unsigned long long peer_dst,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long bytes,
    unsigned int tid,
    unsigned int stride,
    bool dst_aligned)
{
    if (dst_aligned) {
        const unsigned int nvec = (unsigned int)(bytes / 16ULL);
        const uint4* os = reinterpret_cast<const uint4*>(send_slot);
        const uint4* ps = reinterpret_cast<const uint4*>(recv_slot);
        uint4* od = reinterpret_cast<uint4*>(own_dst);
        uint4* pd = reinterpret_cast<uint4*>(peer_dst);
        unsigned int i = tid;
        const unsigned int stride2 = stride * 2u;
        for (; i + stride < nvec; i += stride2) {
            uint4 o0 = os[i], o1 = os[i + stride];
            uint4 p0 = ps[i], p1 = ps[i + stride];
            od[i] = o0;
            od[i + stride] = o1;
            pd[i] = p0;
            pd[i + stride] = p1;
        }
        for (; i < nvec; i += stride) {
            od[i] = os[i];
            pd[i] = ps[i];
        }
        const unsigned long long tail = (unsigned long long)nvec * 16ULL;
        const unsigned char* osb = reinterpret_cast<const unsigned char*>(send_slot);
        const unsigned char* psb = reinterpret_cast<const unsigned char*>(recv_slot);
        unsigned char* odb = reinterpret_cast<unsigned char*>(own_dst);
        unsigned char* pdb = reinterpret_cast<unsigned char*>(peer_dst);
        for (unsigned long long j = tail + tid; j < bytes; j += stride) {
            odb[j] = osb[j];
            pdb[j] = psb[j];
        }
    } else {
        const unsigned char* osb = reinterpret_cast<const unsigned char*>(send_slot);
        const unsigned char* psb = reinterpret_cast<const unsigned char*>(recv_slot);
        unsigned char* odb = reinterpret_cast<unsigned char*>(own_dst);
        unsigned char* pdb = reinterpret_cast<unsigned char*>(peer_dst);
        for (unsigned long long j = tid; j < bytes; j += stride) {
            odb[j] = osb[j];
            pdb[j] = psb[j];
        }
    }
}

__device__ __forceinline__ void tp_allgather_store(
    unsigned long long dst_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long bytes,
    int rank,
    unsigned int tid,
    unsigned int stride,
    bool dst_aligned)
{
    const unsigned long long own_off = (unsigned long long)(rank & 1) * bytes;
    const unsigned long long peer_off = (unsigned long long)((rank ^ 1) & 1) * bytes;
    tp_allgather_store_ptrs(
        dst_addr + own_off,
        dst_addr + peer_off,
        send_slot,
        recv_slot,
        bytes,
        tid,
        stride,
        dst_aligned);
}

__device__ __forceinline__ void tp_allgather_rows_store(
    unsigned long long dst_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long rows,
    unsigned long long local_cols,
    int rank,
    unsigned int tid,
    unsigned int stride,
    bool src_aligned16)
{
    const unsigned long long own_slice = (unsigned long long)(rank & 1) * local_cols;
    const unsigned long long peer_slice = (unsigned long long)((rank ^ 1) & 1) * local_cols;
    if ((local_cols % 8ULL) == 0ULL && src_aligned16 && ((dst_addr & 15ULL) == 0ULL)) {
        const unsigned long long vecs_per_row = local_cols / 8ULL;
        const unsigned long long own_vec = own_slice / 8ULL;
        const unsigned long long peer_vec = peer_slice / 8ULL;
        const uint4* os = reinterpret_cast<const uint4*>(send_slot);
        const uint4* ps = reinterpret_cast<const uint4*>(recv_slot);
        uint4* d = reinterpret_cast<uint4*>(dst_addr);
        const unsigned long long nblocks = gridDim.x;
        if (rows == 1ULL) {
            for (unsigned long long c = tid; c < vecs_per_row; c += stride) {
                d[own_vec + c] = os[c];
                d[peer_vec + c] = ps[c];
            }
        } else if (rows >= nblocks) {
            for (unsigned long long row = blockIdx.x; row < rows; row += nblocks) {
                const unsigned long long sbase = row * vecs_per_row;
                const unsigned long long dbase = row * (vecs_per_row * 2ULL);
                for (unsigned long long c = threadIdx.x; c < vecs_per_row; c += blockDim.x) {
                    d[dbase + own_vec + c] = os[sbase + c];
                    d[dbase + peer_vec + c] = ps[sbase + c];
                }
            }
        } else {
            const unsigned long long row = (unsigned long long)blockIdx.x % rows;
            const unsigned long long sub = (unsigned long long)blockIdx.x / rows;
            const unsigned long long nsub = (nblocks - row + rows - 1ULL) / rows;
            const unsigned long long sbase = row * vecs_per_row;
            const unsigned long long dbase = row * (vecs_per_row * 2ULL);
            const unsigned long long cstride = nsub * (unsigned long long)blockDim.x;
            for (unsigned long long c = sub * (unsigned long long)blockDim.x + threadIdx.x;
                 c < vecs_per_row;
                 c += cstride)
            {
                d[dbase + own_vec + c] = os[sbase + c];
                d[dbase + peer_vec + c] = ps[sbase + c];
            }
        }
    } else {
        const uint16_t* os = reinterpret_cast<const uint16_t*>(send_slot);
        const uint16_t* ps = reinterpret_cast<const uint16_t*>(recv_slot);
        uint16_t* d = reinterpret_cast<uint16_t*>(dst_addr);
        for (unsigned long long row = blockIdx.x; row < rows; row += gridDim.x) {
            const unsigned long long sbase = row * local_cols;
            const unsigned long long dbase = row * (2ULL * local_cols);
            for (unsigned long long col = threadIdx.x; col < local_cols; col += blockDim.x) {
                d[dbase + own_slice + col] = os[sbase + col];
                d[dbase + peer_slice + col] = ps[sbase + col];
            }
        }
    }
}

template <int MODE>
__device__ __forceinline__ void tp_stage_mode_chunk(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long send_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int stride,
    bool src_aligned16)
{
    if (MODE == 5) {
        tp_stage_f32_to_bf16(src_addr, send_slot, numel, tid, stride, src_aligned16);
    } else {
        const unsigned long long stage_src = (MODE == 0 || MODE == 1) ? dst_addr : src_addr;
        tp_stage_copy<MODE == 1 || MODE == 2>(
            stage_src, send_slot, numel, tid, stride, src_aligned16);
    }
}

template <int MODE>
__device__ __forceinline__ void tp_compute_mode_chunk(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long numel,
    unsigned long long bytes,
    int rank,
    unsigned int tid,
    unsigned int stride,
    bool src_aligned16,
    unsigned long long aux0,
    unsigned long long aux1)
{
    if (MODE == 0 || MODE == 1) {
        tp_add_inplace<MODE == 1>(dst_addr, recv_slot, numel, tid, stride, src_aligned16);
    } else if (MODE == 2) {
        tp_fused_add_cast(dst_addr, src_addr, recv_slot, numel, tid, stride, src_aligned16);
    } else if (MODE == 5) {
        tp_add_bf16_slots_to_dst(dst_addr, send_slot, recv_slot, numel, tid, stride, src_aligned16);
    } else if (MODE == 3) {
        tp_allgather_store(
            dst_addr,
            send_slot,
            recv_slot,
            bytes,
            rank,
            tid,
            stride,
            (dst_addr & 15ULL) == 0ULL);
    } else {
        tp_allgather_rows_store(
            dst_addr,
            send_slot,
            recv_slot,
            aux0,
            aux1,
            rank,
            tid,
            stride,
            src_aligned16);
    }
}

template <int MODE>
__device__ __forceinline__ void tp_collective_body(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    int rank,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride,
    unsigned long long aux0,
    unsigned long long aux1)
{
    __shared__ unsigned long long s_base_seq;
    __shared__ unsigned long long s_nslots;
    __shared__ unsigned long long s_mode_flags;
    __shared__ unsigned long long s_single_rail_max;
    __shared__ unsigned long long s_num_chunks;
    __shared__ unsigned long long s_chunk_elems;
    __shared__ unsigned int s_ag_no_alias;

    const unsigned int nblocks = gridDim.x;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = nblocks * blockDim.x;
    unsigned long long* dc = tp_ptr(devctrl_addr);

    const unsigned long long wire_elem_size = (MODE == 1 || MODE == 2) ? 4ULL : 2ULL;
    const unsigned long long src_elem_size = (MODE == 1 || MODE == 2 || MODE == 5) ? 4ULL : 2ULL;
    const unsigned long long dst_elem_size = (MODE == 1) ? 4ULL : 2ULL;
    const unsigned long long total_bytes = numel * wire_elem_size;
    const bool src_aligned16 = (((MODE == 0 || MODE == 1) ? dst_addr : src_addr) & 15ULL) == 0ULL;

    if (threadIdx.x == 0) {
        if (MODE == 3) {
            const unsigned long long own_off = (unsigned long long)(rank & 1) * total_bytes;
            const bool no_alias =
                (dst_addr + own_off + total_bytes <= src_addr) ||
                (src_addr + total_bytes <= dst_addr + own_off) ||
                (dst_addr == src_addr && rank == 0);
            s_ag_no_alias = no_alias ? 1u : 0u;
        } else {
            s_ag_no_alias = 0u;
        }
        unsigned long long nslots = dc[DC_NSLOTS];
        if (nslots == 0ULL || nslots > 16ULL) nslots = 16ULL;
        const unsigned long long mode_flags = dc[DC_MODE_FLAGS];
        const unsigned long long single_rail_max =
            (mode_flags & DC_FLAG_TAIL_FLAG_MODE) ? dc[DC_SINGLE_RAIL_MAX_BYTES] : 0ULL;
        unsigned long long num_chunks = 1ULL;
        unsigned long long chunk_elems = numel;
        if (nblocks > 1U) {
            unsigned long long pipe_min = dc[DC_PIPE_MIN_BYTES];
            if (pipe_min == 0ULL) pipe_min = TP_PIPE_MIN_BYTES;
            const bool can_pipe =
                (MODE == 0 || MODE == 1 || MODE == 2 || MODE == 3 || MODE == 5) &&
                total_bytes > pipe_min &&
                nslots >= 4ULL &&
                (mode_flags & DC_FLAG_PEER_DONE_BARRIER) == 0ULL &&
                src_aligned16 &&
                ((dst_addr & 15ULL) == 0ULL);
            if (can_pipe) {
                unsigned long long max_chunks = nslots;
                if (max_chunks > 16ULL) max_chunks = 16ULL;
                unsigned long long min_chunk_bytes = pipe_min;
                unsigned long long target_bytes = (total_bytes + max_chunks - 1ULL) / max_chunks;
                unsigned long long chunk_bytes = target_bytes > min_chunk_bytes ? target_bytes : min_chunk_bytes;
                chunk_bytes = tp_align_up(chunk_bytes, 256ULL);
                if (chunk_bytes < total_bytes) {
                    chunk_elems = tp_align_up(chunk_bytes / wire_elem_size, 64ULL);
                    num_chunks = (numel + chunk_elems - 1ULL) / chunk_elems;
                    if (num_chunks > max_chunks) {
                        num_chunks = 1ULL;
                        chunk_elems = numel;
                    }
                }
            }
        }
        s_nslots = nslots;
        s_mode_flags = mode_flags;
        s_single_rail_max = single_rail_max;
        s_num_chunks = num_chunks;
        s_chunk_elems = chunk_elems;
        s_base_seq = tp_acquire_seq_range(dc, num_chunks, nblocks);
    }
    __syncthreads();

    const unsigned long long base_seq = s_base_seq;
    const unsigned long long nslots = s_nslots;
    const unsigned long long num_chunks = s_num_chunks;
    const unsigned long long chunk_elems = s_chunk_elems;

    if (num_chunks == 1ULL) {
        const unsigned int slot = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        tp_stage_mode_chunk<MODE>(
            dst_addr, src_addr, send_slot, numel, tid, stride, src_aligned16);
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send_slot, slot, base_seq, total_bytes,
                s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        }
        if (MODE == 3 && s_ag_no_alias != 0u) {
            // Overlap copying our own slice into dst while waiting on the peer wire.
            const unsigned long long own_off = (unsigned long long)(rank & 1) * total_bytes;
            tp_stage_copy<false>(
                send_slot, dst_addr + own_off, numel, tid, stride, (dst_addr & 15ULL) == 0ULL);
        }
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, base_seq, total_bytes,
            s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        if (MODE == 3 && s_ag_no_alias != 0u) {
            const unsigned long long peer_off = (unsigned long long)((rank ^ 1) & 1) * total_bytes;
            tp_stage_copy<false>(
                recv_slot, dst_addr + peer_off, numel, tid, stride, (dst_addr & 15ULL) == 0ULL);
        } else {
            tp_compute_mode_chunk<MODE>(
                dst_addr, src_addr, send_slot, recv_slot, numel, total_bytes, rank,
                tid, stride, src_aligned16, aux0, aux1);
        }
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, base_seq, s_mode_flags, nblocks);
        return;
    }

    // Pipelined sub-chunk execution: overlaps staging/wire of chunk c+1 with
    // waiting/reducing chunk c inside a single graph-safe kernel launch.
    {
        const unsigned long long c0_n = chunk_elems < numel ? chunk_elems : numel;
        const unsigned int slot0 = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send0 = send_addr + (unsigned long long)slot0 * slot_stride;
        tp_stage_mode_chunk<MODE>(
            dst_addr, src_addr, send0, c0_n, tid, stride, true);
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send0, slot0, base_seq, c0_n * wire_elem_size,
                s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        }
    }

    for (unsigned long long c = 0ULL; c < num_chunks; ++c) {
        if (c + 1ULL < num_chunks) {
            const unsigned long long next_off = (c + 1ULL) * chunk_elems;
            const unsigned long long next_rem = numel - next_off;
            const unsigned long long next_n = chunk_elems < next_rem ? chunk_elems : next_rem;
            const unsigned long long next_seq = base_seq + c + 1ULL;
            const unsigned int next_slot = (unsigned int)((next_seq - 1ULL) % nslots);
            const unsigned long long next_send = send_addr + (unsigned long long)next_slot * slot_stride;
            tp_stage_mode_chunk<MODE>(
                dst_addr + next_off * dst_elem_size,
                src_addr + next_off * src_elem_size,
                next_send,
                next_n,
                tid,
                stride,
                true);
            __syncthreads();
            if (threadIdx.x == 0) {
                tp_publish_ready(
                    dc, ctrl_addr, next_send, next_slot, next_seq, next_n * wire_elem_size,
                    s_mode_flags, s_single_rail_max, slot_stride, nblocks);
            }
        }
        const unsigned long long off = c * chunk_elems;
        const unsigned long long rem = numel - off;
        const unsigned long long cur_n = chunk_elems < rem ? chunk_elems : rem;
        const unsigned long long cur_bytes = cur_n * wire_elem_size;
        const unsigned long long seq = base_seq + c;
        const unsigned int slot = (unsigned int)((seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        if (MODE == 3 && s_ag_no_alias != 0u) {
            const unsigned long long own_off = (unsigned long long)(rank & 1) * total_bytes;
            tp_stage_copy<false>(
                send_slot, dst_addr + own_off + off * 2ULL, cur_n, tid, stride, true);
        }
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, seq, cur_bytes,
            s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        if (MODE == 3) {
            // Keep [rank0 slice | rank1 slice] layout intact across pipelined chunks.
            const unsigned long long chunk_off = off * 2ULL;
            const unsigned long long peer_off = (unsigned long long)((rank ^ 1) & 1) * total_bytes;
            if (s_ag_no_alias != 0u) {
                tp_stage_copy<false>(
                    recv_slot, dst_addr + peer_off + chunk_off, cur_n, tid, stride, true);
            } else {
                const unsigned long long own_off = (unsigned long long)(rank & 1) * total_bytes;
                tp_allgather_store_ptrs(
                    dst_addr + own_off + chunk_off,
                    dst_addr + peer_off + chunk_off,
                    send_slot, recv_slot, cur_n * 2ULL, tid, stride, true);
            }
        } else {
            tp_compute_mode_chunk<MODE>(
                dst_addr + off * dst_elem_size,
                src_addr + off * src_elem_size,
                send_slot,
                recv_slot,
                cur_n,
                cur_bytes,
                rank,
                tid,
                stride,
                true,
                aux0,
                aux1);
        }
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, seq, s_mode_flags, nblocks);
    }
}

__device__ __forceinline__ float tp_block_reduce_sum_256(float val, float* s_red) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    if (lane == 0u) {
        s_red[warp] = val;
    }
    __syncthreads();
    if (warp == 0u) {
        float w = (lane < 8u) ? s_red[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            w += __shfl_xor_sync(0xffffffffu, w, off);
        }
        if (lane == 0u) {
            s_red[0] = w;
        }
    }
    __syncthreads();
    return s_red[0];
}

extern "C" __global__ void __launch_bounds__(TP_BLOCK_THREADS)
tp_allreduce_sm121a_kernel(
    unsigned long long data_addr,
    unsigned long long numel,
    int is_f32,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    if (is_f32) {
        tp_collective_body<1>(data_addr, 0ULL, numel, 0, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride, 0ULL, 0ULL);
    } else {
        tp_collective_body<0>(data_addr, 0ULL, numel, 0, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride, 0ULL, 0ULL);
    }
}

extern "C" __global__ void __launch_bounds__(TP_BLOCK_THREADS)
tp_allreduce_f32_to_bf16_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_collective_body<2>(dst_addr, src_addr, numel, 0, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride, 0ULL, 0ULL);
}

extern "C" __global__ void __launch_bounds__(TP_BLOCK_THREADS)
tp_allreduce_f32_wire_bf16_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_collective_body<5>(dst_addr, src_addr, numel, 0, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride, 0ULL, 0ULL);
}

// Fused BF16/F32-input all-reduce (BF16 wire, 2 B/elem) + per-row RMSNorm -> BF16 dst.
// Matches nc_f32_vec_to_rmsnorm_bf16 exact BF16-round-then-RMSNorm math and stays
// bit-identical across ranks by summing the staged BF16 send_slot with recv_slot.
// Pipelines across row sub-chunks when wire_bytes > 512 KiB and nslots >= 4.
__device__ __forceinline__ void tp_rmsnorm_compute_rows(
    unsigned long long dst_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    const float* norm_w,
    unsigned long long rows,
    unsigned long long dim,
    float inv_d,
    float eps,
    unsigned int nblocks,
    float* s_red,
    float nw0,
    float nw1,
    float nw2)
{
    const uint16_t* own_bf16 = reinterpret_cast<const uint16_t*>(send_slot);
    const uint16_t* peer_bf16 = reinterpret_cast<const uint16_t*>(recv_slot);
    uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(dst_addr);
    for (unsigned long long row = blockIdx.x; row < rows; row += nblocks) {
        const unsigned long long base = row * dim;
        if (dim == 768ULL) {
            const unsigned int c0 = threadIdx.x;
            const unsigned int c1 = threadIdx.x + 256u;
            const unsigned int c2 = threadIdx.x + 512u;
            const float v0 = tp_bf16_to_f32(tp_f32_to_bf16(
                tp_bf16_to_f32(own_bf16[base + c0]) + tp_bf16_to_f32(peer_bf16[base + c0])));
            const float v1 = tp_bf16_to_f32(tp_f32_to_bf16(
                tp_bf16_to_f32(own_bf16[base + c1]) + tp_bf16_to_f32(peer_bf16[base + c1])));
            const float v2 = tp_bf16_to_f32(tp_f32_to_bf16(
                tp_bf16_to_f32(own_bf16[base + c2]) + tp_bf16_to_f32(peer_bf16[base + c2])));
            const float ss = fmaf(v2, v2, fmaf(v1, v1, v0 * v0));
            const float inv = rsqrtf(tp_block_reduce_sum_256(ss, s_red) * inv_d + eps);
            dst_bf16[base + c0] = tp_f32_to_bf16(v0 * inv * nw0);
            dst_bf16[base + c1] = tp_f32_to_bf16(v1 * inv * nw1);
            dst_bf16[base + c2] = tp_f32_to_bf16(v2 * inv * nw2);
        } else {
            float ss = 0.0f;
            for (unsigned long long col = threadIdx.x; col < dim; col += blockDim.x) {
                const uint16_t sum_b = tp_f32_to_bf16(
                    tp_bf16_to_f32(own_bf16[base + col]) + tp_bf16_to_f32(peer_bf16[base + col]));
                const float vb = tp_bf16_to_f32(sum_b);
                ss = fmaf(vb, vb, ss);
            }
            const float inv = rsqrtf(tp_block_reduce_sum_256(ss, s_red) * inv_d + eps);
            for (unsigned long long col = threadIdx.x; col < dim; col += blockDim.x) {
                const uint16_t sum_b = tp_f32_to_bf16(
                    tp_bf16_to_f32(own_bf16[base + col]) + tp_bf16_to_f32(peer_bf16[base + col]));
                const float vb = tp_bf16_to_f32(sum_b);
                dst_bf16[base + col] = tp_f32_to_bf16(vb * inv * norm_w[col]);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(TP_RMSNORM_THREADS) void
tp_allreduce_bf16_rmsnorm_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long norm_w_addr,
    unsigned long long rows,
    unsigned long long dim,
    float eps,
    int is_src_f32,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    __shared__ unsigned long long s_base_seq;
    __shared__ unsigned long long s_nslots;
    __shared__ unsigned long long s_mode_flags;
    __shared__ unsigned long long s_single_rail_max;
    __shared__ unsigned long long s_num_chunks;
    __shared__ unsigned long long s_chunk_rows;
    __shared__ float s_red[8];

    const unsigned int nblocks = gridDim.x;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int stride = nblocks * blockDim.x;
    unsigned long long* dc = tp_ptr(devctrl_addr);
    const unsigned long long numel = rows * dim;
    const unsigned long long total_bytes = numel * 2ULL;
    const unsigned long long row_bytes = dim * 2ULL;
    const unsigned long long src_row_bytes = is_src_f32 ? dim * 4ULL : row_bytes;
    const bool src_aligned16 = (src_addr & 15ULL) == 0ULL && (src_row_bytes & 15ULL) == 0ULL;

    if (threadIdx.x == 0) {
        unsigned long long nslots = dc[DC_NSLOTS];
        if (nslots == 0ULL || nslots > 16ULL) nslots = 16ULL;
        const unsigned long long mode_flags = dc[DC_MODE_FLAGS];
        const unsigned long long single_rail_max =
            (mode_flags & DC_FLAG_TAIL_FLAG_MODE) ? dc[DC_SINGLE_RAIL_MAX_BYTES] : 0ULL;
        unsigned long long num_chunks = 1ULL;
        unsigned long long chunk_rows = rows;
        if (nblocks > 1U) {
            unsigned long long pipe_min = dc[DC_PIPE_MIN_BYTES];
            if (pipe_min == 0ULL) pipe_min = TP_PIPE_MIN_BYTES;
            if (total_bytes > pipe_min && nslots >= 4ULL &&
                (mode_flags & DC_FLAG_PEER_DONE_BARRIER) == 0ULL && row_bytes <= pipe_min)
            {
                unsigned long long max_chunks = nslots / 2ULL;
                if (max_chunks > 8ULL) max_chunks = 8ULL;
                unsigned long long min_rows = (pipe_min + row_bytes - 1ULL) / row_bytes;
                unsigned long long target_rows = (rows + max_chunks - 1ULL) / max_chunks;
                unsigned long long cr = target_rows > min_rows ? target_rows : min_rows;
                if (cr < rows) {
                    chunk_rows = cr;
                    num_chunks = (rows + cr - 1ULL) / cr;
                    if (num_chunks > max_chunks) {
                        num_chunks = 1ULL;
                        chunk_rows = rows;
                    }
                }
            }
        }
        s_nslots = nslots;
        s_mode_flags = mode_flags;
        s_single_rail_max = single_rail_max;
        s_num_chunks = num_chunks;
        s_chunk_rows = chunk_rows;
        s_base_seq = tp_acquire_seq_range(dc, num_chunks, nblocks);
    }
    __syncthreads();

    const unsigned long long base_seq = s_base_seq;
    const unsigned long long nslots = s_nslots;
    const unsigned long long mode_flags = s_mode_flags;
    const unsigned long long single_rail_max = s_single_rail_max;
    const unsigned long long num_chunks = s_num_chunks;
    const unsigned long long chunk_rows = s_chunk_rows;
    const float* norm_w = reinterpret_cast<const float*>(norm_w_addr);
    const float inv_d = 1.0f / (float)dim;
    float nw0 = 0.0f, nw1 = 0.0f, nw2 = 0.0f;

    if (num_chunks == 1ULL) {
        const unsigned int slot = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        if (is_src_f32) {
            tp_stage_f32_to_bf16(src_addr, send_slot, numel, tid, stride, src_aligned16);
        } else {
            tp_stage_copy<false>(src_addr, send_slot, numel, tid, stride, src_aligned16);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send_slot, slot, base_seq, total_bytes,
                mode_flags, single_rail_max, slot_stride, nblocks);
        }
        // Hide norm_w global loads behind the peer RDMA RTT.
        if (dim == 768ULL) {
            nw0 = norm_w[threadIdx.x];
            nw1 = norm_w[threadIdx.x + 256u];
            nw2 = norm_w[threadIdx.x + 512u];
        }
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, base_seq, total_bytes,
            mode_flags, single_rail_max, slot_stride, nblocks);
        tp_rmsnorm_compute_rows(
            dst_addr, send_slot, recv_slot, norm_w, rows, dim, inv_d, eps, nblocks, s_red,
            nw0, nw1, nw2);
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, base_seq, mode_flags, nblocks);
        return;
    }

    // Pipelined row sub-chunks: overlap staging/wire of chunk c+1 with norm of chunk c.
    {
        const unsigned long long r0 = chunk_rows < rows ? chunk_rows : rows;
        const unsigned int slot0 = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send0 = send_addr + (unsigned long long)slot0 * slot_stride;
        if (is_src_f32) {
            tp_stage_f32_to_bf16(src_addr, send0, r0 * dim, tid, stride, src_aligned16);
        } else {
            tp_stage_copy<false>(src_addr, send0, r0 * dim, tid, stride, src_aligned16);
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send0, slot0, base_seq, r0 * row_bytes,
                mode_flags, single_rail_max, slot_stride, nblocks);
        }
    }
    if (dim == 768ULL) {
        nw0 = norm_w[threadIdx.x];
        nw1 = norm_w[threadIdx.x + 256u];
        nw2 = norm_w[threadIdx.x + 512u];
    }
    for (unsigned long long c = 0ULL; c < num_chunks; ++c) {
        if (c + 1ULL < num_chunks) {
            const unsigned long long next_r0 = (c + 1ULL) * chunk_rows;
            const unsigned long long next_rem = rows - next_r0;
            const unsigned long long next_rn = chunk_rows < next_rem ? chunk_rows : next_rem;
            const unsigned long long next_seq = base_seq + c + 1ULL;
            const unsigned int next_slot = (unsigned int)((next_seq - 1ULL) % nslots);
            const unsigned long long next_send = send_addr + (unsigned long long)next_slot * slot_stride;
            if (is_src_f32) {
                tp_stage_f32_to_bf16(
                    src_addr + next_r0 * src_row_bytes, next_send, next_rn * dim, tid, stride, src_aligned16);
            } else {
                tp_stage_copy<false>(
                    src_addr + next_r0 * src_row_bytes, next_send, next_rn * dim, tid, stride, src_aligned16);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                tp_publish_ready(
                    dc, ctrl_addr, next_send, next_slot, next_seq, next_rn * row_bytes,
                    mode_flags, single_rail_max, slot_stride, nblocks);
            }
        }
        const unsigned long long r0 = c * chunk_rows;
        const unsigned long long rem = rows - r0;
        const unsigned long long cur_rn = chunk_rows < rem ? chunk_rows : rem;
        const unsigned long long seq = base_seq + c;
        const unsigned int slot = (unsigned int)((seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, seq, cur_rn * row_bytes,
            mode_flags, single_rail_max, slot_stride, nblocks);
        tp_rmsnorm_compute_rows(
            dst_addr + r0 * row_bytes, send_slot, recv_slot, norm_w, cur_rn, dim, inv_d, eps,
            nblocks, s_red, nw0, nw1, nw2);
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, seq, mode_flags, nblocks);
    }
}

// Opt-in FP8 E4M3 block-32 quantized wire all-reduce for large prefill payloads.
// Wire layout: [nblk * 32 bytes e4m3fn data | nblk * 2 bytes fp16 scale] = 34 B / 32 elems.
// 8 lanes/block vectorized (float4 for f32, uint2=4x bf16 for bf16), NaN-safe scale floor,
// and chunk pipelining matching tp_collective_body.
template <bool IS_F32>
__device__ __forceinline__ void tp_fp8_blk32_stage_chunk(
    unsigned long long src_addr,
    unsigned long long send_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int nthreads,
    bool aligned_vec)
{
    const unsigned long long nblk = (numel + 31ULL) / 32ULL;
    const unsigned long long data_bytes = nblk * 32ULL;
    uint8_t* send_q = reinterpret_cast<uint8_t*>(send_slot);
    uint16_t* send_sc = reinterpret_cast<uint16_t*>(send_slot + data_bytes);
    if (aligned_vec && ((numel & 31ULL) == 0ULL)) {
        const unsigned int warp = tid >> 5;
        const unsigned int nwarps = nthreads >> 5;
        const unsigned int lane = threadIdx.x & 31u;
        if (IS_F32) {
            const unsigned int sub_blk = lane >> 3;
            const unsigned int glane = lane & 7u;
            uint32_t* send_q32 = reinterpret_cast<uint32_t*>(send_q);
            for (unsigned long long base_b = (unsigned long long)warp * 4ULL;
                 base_b < nblk;
                 base_b += (unsigned long long)nwarps * 4ULL)
            {
                const unsigned long long b = base_b + sub_blk;
                const bool valid = b < nblk;
                float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f, f3 = 0.0f;
                if (valid) {
                    const unsigned long long idx = b * 32ULL + (unsigned long long)glane * 4ULL;
                    const float4 v = *reinterpret_cast<const float4*>(src_addr + idx * 4ULL);
                    f0 = v.x;
                    f1 = v.y;
                    f2 = v.z;
                    f3 = v.w;
                }
                float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, amax, off);
                    if (o > amax) amax = o;
                }
                if (valid) {
                    const float raw_scale = amax * (1.0f / 448.0f);
                    const __half h_scale = __float2half_rn(raw_scale > 6.0e-8f ? raw_scale : 0.0f);
                    const float scale = __half2float(h_scale);
                    float inv = 0.0f;
                    if (scale > 0.0f) {
                        asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(scale));
                    }
                    const uint16_t p01 = tp_f32x2_to_e4m3x2(f0 * inv, f1 * inv);
                    const uint16_t p23 = tp_f32x2_to_e4m3x2(f2 * inv, f3 * inv);
                    send_q32[b * 8ULL + glane] = (uint32_t)p01 | ((uint32_t)p23 << 16);
                    if (glane == 0u) {
                        send_sc[b] = *reinterpret_cast<const uint16_t*>(&h_scale);
                    }
                }
            }
        } else {
            // 4 lanes/block: 8 BF16s (uint4=16B) -> 8 e4m3 (uint2=8B), 2 shuffles/block.
            const unsigned int sub_blk = lane >> 2;
            const unsigned int glane = lane & 3u;
            uint2* send_q64 = reinterpret_cast<uint2*>(send_q);
            for (unsigned long long base_b = (unsigned long long)warp * 8ULL;
                 base_b < nblk;
                 base_b += (unsigned long long)nwarps * 8ULL)
            {
                const unsigned long long b = base_b + sub_blk;
                const bool valid = b < nblk;
                uint4 u = make_uint4(0u, 0u, 0u, 0u);
                float amax = 0.0f;
                if (valid) {
                    const unsigned long long idx = b * 32ULL + (unsigned long long)glane * 8ULL;
                    u = *reinterpret_cast<const uint4*>(src_addr + idx * 2ULL);
                    const float a0 = fmaxf(fabsf(tp_bf16_to_f32((uint16_t)(u.x & 0xffffu))),
                                           fabsf(tp_bf16_to_f32((uint16_t)(u.x >> 16))));
                    const float a1 = fmaxf(fabsf(tp_bf16_to_f32((uint16_t)(u.y & 0xffffu))),
                                           fabsf(tp_bf16_to_f32((uint16_t)(u.y >> 16))));
                    const float a2 = fmaxf(fabsf(tp_bf16_to_f32((uint16_t)(u.z & 0xffffu))),
                                           fabsf(tp_bf16_to_f32((uint16_t)(u.z >> 16))));
                    const float a3 = fmaxf(fabsf(tp_bf16_to_f32((uint16_t)(u.w & 0xffffu))),
                                           fabsf(tp_bf16_to_f32((uint16_t)(u.w >> 16))));
                    amax = fmaxf(fmaxf(a0, a1), fmaxf(a2, a3));
                }
#pragma unroll
                for (int off = 2; off > 0; off >>= 1) {
                    const float o = __shfl_xor_sync(0xffffffffu, amax, off);
                    if (o > amax) amax = o;
                }
                if (valid) {
                    const float raw_scale = amax * (1.0f / 448.0f);
                    const __half h_scale = __float2half_rn(raw_scale > 6.0e-8f ? raw_scale : 0.0f);
                    const float scale = __half2float(h_scale);
                    float inv = 0.0f;
                    if (scale > 0.0f) {
                        asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(scale));
                    }
                    const uint16_t p01 = tp_f32x2_to_e4m3x2(
                        tp_bf16_to_f32((uint16_t)(u.x & 0xffffu)) * inv,
                        tp_bf16_to_f32((uint16_t)(u.x >> 16)) * inv);
                    const uint16_t p23 = tp_f32x2_to_e4m3x2(
                        tp_bf16_to_f32((uint16_t)(u.y & 0xffffu)) * inv,
                        tp_bf16_to_f32((uint16_t)(u.y >> 16)) * inv);
                    const uint16_t p45 = tp_f32x2_to_e4m3x2(
                        tp_bf16_to_f32((uint16_t)(u.z & 0xffffu)) * inv,
                        tp_bf16_to_f32((uint16_t)(u.z >> 16)) * inv);
                    const uint16_t p67 = tp_f32x2_to_e4m3x2(
                        tp_bf16_to_f32((uint16_t)(u.w & 0xffffu)) * inv,
                        tp_bf16_to_f32((uint16_t)(u.w >> 16)) * inv);
                    uint2 q;
                    q.x = (uint32_t)p01 | ((uint32_t)p23 << 16);
                    q.y = (uint32_t)p45 | ((uint32_t)p67 << 16);
                    send_q64[b * 4ULL + glane] = q;
                    if (glane == 0u) {
                        send_sc[b] = *reinterpret_cast<const uint16_t*>(&h_scale);
                    }
                }
            }
        }
        return;
    }
    const unsigned int warp = tid >> 5;
    const unsigned int nwarps = nthreads >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    for (unsigned long long b = warp; b < nblk; b += nwarps) {
        const unsigned long long idx = b * 32ULL + lane;
        float v = 0.0f;
        if (idx < numel) {
            if (IS_F32) {
                v = reinterpret_cast<const float*>(src_addr)[idx];
            } else {
                v = tp_bf16_to_f32(reinterpret_cast<const uint16_t*>(src_addr)[idx]);
            }
        }
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, amax, off);
            if (o > amax) amax = o;
        }
        const float raw_scale = amax * (1.0f / 448.0f);
        const __half h_scale = __float2half_rn(raw_scale > 6.0e-8f ? raw_scale : 0.0f);
        const float scale = __half2float(h_scale);
        float inv = 0.0f;
        if (scale > 0.0f) {
            asm("rcp.approx.f32 %0, %1;" : "=f"(inv) : "f"(scale));
        }
        const float scaled = v * inv;
        const float partner = __shfl_xor_sync(0xffffffffu, scaled, 1);
        if ((lane & 1u) == 0u) {
            const uint16_t pair = tp_f32x2_to_e4m3x2(scaled, partner);
            reinterpret_cast<uint16_t*>(send_q + b * 32ULL)[lane >> 1] = pair;
        }
        if (lane == 0u) {
            send_sc[b] = *reinterpret_cast<const uint16_t*>(&h_scale);
        }
    }
}

template <bool SRC_F32, bool DST_F32>
__device__ __forceinline__ void tp_fp8_blk32_dequant_chunk(
    unsigned long long dst_addr,
    unsigned long long send_slot,
    unsigned long long recv_slot,
    unsigned long long numel,
    unsigned int tid,
    unsigned int nthreads,
    bool aligned_vec)
{
    const unsigned long long nblk = (numel + 31ULL) / 32ULL;
    const unsigned long long data_bytes = nblk * 32ULL;
    const uint8_t* send_q = reinterpret_cast<const uint8_t*>(send_slot);
    const uint16_t* send_sc = reinterpret_cast<const uint16_t*>(send_slot + data_bytes);
    const uint8_t* recv_q = reinterpret_cast<const uint8_t*>(recv_slot);
    const uint16_t* recv_sc = reinterpret_cast<const uint16_t*>(recv_slot + data_bytes);
    if (aligned_vec && ((numel & 31ULL) == 0ULL)) {
        if (SRC_F32) {
            const uint32_t* send_q32 = reinterpret_cast<const uint32_t*>(send_q);
            const uint32_t* recv_q32 = reinterpret_cast<const uint32_t*>(recv_q);
            const unsigned int nvec = (unsigned int)(nblk * 8ULL);
            for (unsigned int i = tid; i < nvec; i += nthreads) {
                const unsigned int b = i >> 3;
                const float s_own = __half2float(*reinterpret_cast<const __half*>(&send_sc[b]));
                const float s_peer = __half2float(*reinterpret_cast<const __half*>(&recv_sc[b]));
                const uint32_t op = send_q32[i];
                const uint32_t rp = recv_q32[i];
                if (DST_F32) {
                    const float2 o01 = tp_e4m3x2_to_f32x2((uint16_t)(op & 0xffffu));
                    const float2 r01 = tp_e4m3x2_to_f32x2((uint16_t)(rp & 0xffffu));
                    float4 out;
                    out.x = fmaf(o01.x, s_own, r01.x * s_peer);
                    out.y = fmaf(o01.y, s_own, r01.y * s_peer);
                    const float2 o23 = tp_e4m3x2_to_f32x2((uint16_t)(op >> 16));
                    const float2 r23 = tp_e4m3x2_to_f32x2((uint16_t)(rp >> 16));
                    out.z = fmaf(o23.x, s_own, r23.x * s_peer);
                    out.w = fmaf(o23.y, s_own, r23.y * s_peer);
                    reinterpret_cast<float4*>(dst_addr)[i] = out;
                } else {
                    const float2 o01 = tp_e4m3x2_to_f32x2((uint16_t)(op & 0xffffu));
                    const float2 r01 = tp_e4m3x2_to_f32x2((uint16_t)(rp & 0xffffu));
                    uint2 out;
                    out.x = tp_f32x2_to_bf16x2(
                        fmaf(o01.x, s_own, r01.x * s_peer),
                        fmaf(o01.y, s_own, r01.y * s_peer));
                    const float2 o23 = tp_e4m3x2_to_f32x2((uint16_t)(op >> 16));
                    const float2 r23 = tp_e4m3x2_to_f32x2((uint16_t)(rp >> 16));
                    out.y = tp_f32x2_to_bf16x2(
                        fmaf(o23.x, s_own, r23.x * s_peer),
                        fmaf(o23.y, s_own, r23.y * s_peer));
                    reinterpret_cast<uint2*>(dst_addr)[i] = out;
                }
            }
        } else {
            // 8 e4m3 (uint2=8B) -> 8 BF16s (uint4=16B) full-width store.
            const uint2* send_q64 = reinterpret_cast<const uint2*>(send_q);
            const uint2* recv_q64 = reinterpret_cast<const uint2*>(recv_q);
            const unsigned int nvec = (unsigned int)(nblk * 4ULL);
            for (unsigned int i = tid; i < nvec; i += nthreads) {
                const unsigned int b = i >> 2;
                const float s_own = __half2float(*reinterpret_cast<const __half*>(&send_sc[b]));
                const float s_peer = __half2float(*reinterpret_cast<const __half*>(&recv_sc[b]));
                const uint2 op = send_q64[i];
                const uint2 rp = recv_q64[i];
                uint4 out;
                {
                    const float2 o01 = tp_e4m3x2_to_f32x2((uint16_t)(op.x & 0xffffu));
                    const float2 r01 = tp_e4m3x2_to_f32x2((uint16_t)(rp.x & 0xffffu));
                    out.x = tp_f32x2_to_bf16x2(
                        fmaf(o01.x, s_own, r01.x * s_peer),
                        fmaf(o01.y, s_own, r01.y * s_peer));
                }
                {
                    const float2 o23 = tp_e4m3x2_to_f32x2((uint16_t)(op.x >> 16));
                    const float2 r23 = tp_e4m3x2_to_f32x2((uint16_t)(rp.x >> 16));
                    out.y = tp_f32x2_to_bf16x2(
                        fmaf(o23.x, s_own, r23.x * s_peer),
                        fmaf(o23.y, s_own, r23.y * s_peer));
                }
                {
                    const float2 o45 = tp_e4m3x2_to_f32x2((uint16_t)(op.y & 0xffffu));
                    const float2 r45 = tp_e4m3x2_to_f32x2((uint16_t)(rp.y & 0xffffu));
                    out.z = tp_f32x2_to_bf16x2(
                        fmaf(o45.x, s_own, r45.x * s_peer),
                        fmaf(o45.y, s_own, r45.y * s_peer));
                }
                {
                    const float2 o67 = tp_e4m3x2_to_f32x2((uint16_t)(op.y >> 16));
                    const float2 r67 = tp_e4m3x2_to_f32x2((uint16_t)(rp.y >> 16));
                    out.w = tp_f32x2_to_bf16x2(
                        fmaf(o67.x, s_own, r67.x * s_peer),
                        fmaf(o67.y, s_own, r67.y * s_peer));
                }
                reinterpret_cast<uint4*>(dst_addr)[i] = out;
            }
        }
        return;
    }
    const unsigned int warp = tid >> 5;
    const unsigned int nwarps = nthreads >> 5;
    const unsigned int lane = threadIdx.x & 31u;
    for (unsigned long long b = warp; b < nblk; b += nwarps) {
        const float s_own = __half2float(*reinterpret_cast<const __half*>(&send_sc[b]));
        const float s_peer = __half2float(*reinterpret_cast<const __half*>(&recv_sc[b]));
        const unsigned long long idx = b * 32ULL + lane;
        if (idx < numel) {
            const uint16_t op = reinterpret_cast<const uint16_t*>(send_q + b * 32ULL)[lane >> 1];
            const uint16_t rp = reinterpret_cast<const uint16_t*>(recv_q + b * 32ULL)[lane >> 1];
            const float2 of = tp_e4m3x2_to_f32x2(op);
            const float2 rf = tp_e4m3x2_to_f32x2(rp);
            const float ov = (lane & 1u) ? of.y : of.x;
            const float rv = (lane & 1u) ? rf.y : rf.x;
            const float y = fmaf(ov, s_own, rv * s_peer);
            if (DST_F32) {
                reinterpret_cast<float*>(dst_addr)[idx] = y;
            } else {
                reinterpret_cast<uint16_t*>(dst_addr)[idx] = tp_f32_to_bf16(y);
            }
        }
    }
}

template <bool SRC_F32, bool DST_F32>
__device__ __forceinline__ void tp_fp8_blk32_body(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    __shared__ unsigned long long s_base_seq;
    __shared__ unsigned long long s_nslots;
    __shared__ unsigned long long s_mode_flags;
    __shared__ unsigned long long s_single_rail_max;
    __shared__ unsigned long long s_num_chunks;
    __shared__ unsigned long long s_chunk_elems;

    const unsigned int nblocks = gridDim.x;
    const unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned int nthreads = nblocks * blockDim.x;
    unsigned long long* dc = tp_ptr(devctrl_addr);
    const unsigned long long src_elem_size = SRC_F32 ? 4ULL : 2ULL;
    const unsigned long long dst_elem_size = DST_F32 ? 4ULL : 2ULL;
    const unsigned long long total_nblk = (numel + 31ULL) / 32ULL;
    const unsigned long long total_wire_bytes = total_nblk * 34ULL;
    const bool aligned_vec = ((src_addr & 15ULL) == 0ULL) && ((dst_addr & 15ULL) == 0ULL);

    if (threadIdx.x == 0) {
        unsigned long long nslots = dc[DC_NSLOTS];
        if (nslots == 0ULL || nslots > 16ULL) nslots = 16ULL;
        const unsigned long long mode_flags = dc[DC_MODE_FLAGS];
        const unsigned long long single_rail_max =
            (mode_flags & DC_FLAG_TAIL_FLAG_MODE) ? dc[DC_SINGLE_RAIL_MAX_BYTES] : 0ULL;
        unsigned long long num_chunks = 1ULL;
        unsigned long long chunk_elems = numel;
        if (nblocks > 1U) {
            unsigned long long pipe_min = dc[DC_PIPE_MIN_BYTES];
            if (pipe_min == 0ULL) pipe_min = TP_PIPE_MIN_BYTES;
            if (total_wire_bytes > pipe_min &&
                nslots >= 4ULL &&
                (mode_flags & DC_FLAG_PEER_DONE_BARRIER) == 0ULL &&
                aligned_vec &&
                ((numel & 31ULL) == 0ULL))
            {
                unsigned long long max_chunks = nslots;
                if (max_chunks > 16ULL) max_chunks = 16ULL;
                unsigned long long target_wire = (total_wire_bytes + max_chunks - 1ULL) / max_chunks;
                unsigned long long chunk_wire = target_wire > pipe_min ? target_wire : pipe_min;
                unsigned long long chunk_blks = tp_align_up((chunk_wire + 33ULL) / 34ULL, 32ULL);
                unsigned long long ce = chunk_blks * 32ULL;
                if (ce < numel) {
                    chunk_elems = ce;
                    num_chunks = (numel + ce - 1ULL) / ce;
                    if (num_chunks > max_chunks) {
                        num_chunks = 1ULL;
                        chunk_elems = numel;
                    }
                }
            }
        }
        s_nslots = nslots;
        s_mode_flags = mode_flags;
        s_single_rail_max = single_rail_max;
        s_num_chunks = num_chunks;
        s_chunk_elems = chunk_elems;
        s_base_seq = tp_acquire_seq_range(dc, num_chunks, nblocks);
    }
    __syncthreads();

    const unsigned long long base_seq = s_base_seq;
    const unsigned long long nslots = s_nslots;
    const unsigned long long num_chunks = s_num_chunks;
    const unsigned long long chunk_elems = s_chunk_elems;

    if (num_chunks == 1ULL) {
        const unsigned int slot = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        tp_fp8_blk32_stage_chunk<SRC_F32>(src_addr, send_slot, numel, tid, nthreads, aligned_vec);
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send_slot, slot, base_seq, total_wire_bytes,
                s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        }
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, base_seq, total_wire_bytes,
            s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        tp_fp8_blk32_dequant_chunk<SRC_F32, DST_F32>(
            dst_addr, send_slot, recv_slot, numel, tid, nthreads, aligned_vec);
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, base_seq, s_mode_flags, nblocks);
        return;
    }

    {
        const unsigned long long c0_n = chunk_elems < numel ? chunk_elems : numel;
        const unsigned long long c0_wire = ((c0_n + 31ULL) / 32ULL) * 34ULL;
        const unsigned int slot0 = (unsigned int)((base_seq - 1ULL) % nslots);
        const unsigned long long send0 = send_addr + (unsigned long long)slot0 * slot_stride;
        tp_fp8_blk32_stage_chunk<SRC_F32>(src_addr, send0, c0_n, tid, nthreads, true);
        __syncthreads();
        if (threadIdx.x == 0) {
            tp_publish_ready(
                dc, ctrl_addr, send0, slot0, base_seq, c0_wire,
                s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        }
    }
    for (unsigned long long c = 0ULL; c < num_chunks; ++c) {
        if (c + 1ULL < num_chunks) {
            const unsigned long long next_off = (c + 1ULL) * chunk_elems;
            const unsigned long long next_rem = numel - next_off;
            const unsigned long long next_n = chunk_elems < next_rem ? chunk_elems : next_rem;
            const unsigned long long next_wire = ((next_n + 31ULL) / 32ULL) * 34ULL;
            const unsigned long long next_seq = base_seq + c + 1ULL;
            const unsigned int next_slot = (unsigned int)((next_seq - 1ULL) % nslots);
            const unsigned long long next_send = send_addr + (unsigned long long)next_slot * slot_stride;
            tp_fp8_blk32_stage_chunk<SRC_F32>(
                src_addr + next_off * src_elem_size, next_send, next_n, tid, nthreads, true);
            __syncthreads();
            if (threadIdx.x == 0) {
                tp_publish_ready(
                    dc, ctrl_addr, next_send, next_slot, next_seq, next_wire,
                    s_mode_flags, s_single_rail_max, slot_stride, nblocks);
            }
        }
        const unsigned long long off = c * chunk_elems;
        const unsigned long long rem = numel - off;
        const unsigned long long cur_n = chunk_elems < rem ? chunk_elems : rem;
        const unsigned long long cur_wire = ((cur_n + 31ULL) / 32ULL) * 34ULL;
        const unsigned long long seq = base_seq + c;
        const unsigned int slot = (unsigned int)((seq - 1ULL) % nslots);
        const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
        const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;
        tp_wait_peer(
            dc, ctrl_addr, recv_slot, slot, seq, cur_wire,
            s_mode_flags, s_single_rail_max, slot_stride, nblocks);
        tp_fp8_blk32_dequant_chunk<SRC_F32, DST_F32>(
            dst_addr + off * dst_elem_size, send_slot, recv_slot, cur_n, tid, nthreads, true);
        __syncthreads();
        tp_finish_consumed(dc, ctrl_addr, slot, seq, s_mode_flags, nblocks);
    }
}

extern "C" __global__ __launch_bounds__(TP_BLOCK_THREADS, 2) void
tp_allreduce_f32_wire_fp8_blk32_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_fp8_blk32_body<true, true>(
        dst_addr, src_addr, numel, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride);
}

extern "C" __global__ __launch_bounds__(TP_BLOCK_THREADS, 2) void
tp_allreduce_bf16_wire_fp8_blk32_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_fp8_blk32_body<false, false>(
        dst_addr, src_addr, numel, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride);
}

extern "C" __global__ __launch_bounds__(TP_BLOCK_THREADS, 2) void
tp_allreduce_f32_to_bf16_wire_fp8_blk32_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_fp8_blk32_body<true, false>(
        dst_addr, src_addr, numel, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride);
}

extern "C" __global__ void __launch_bounds__(TP_BLOCK_THREADS)
tp_allgather_bf16_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long numel,
    int rank,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    tp_collective_body<3>(dst_addr, src_addr, numel, rank, ctrl_addr, send_addr, recv_addr, devctrl_addr, slot_stride, 0ULL, 0ULL);
}

extern "C" __global__ void __launch_bounds__(TP_BLOCK_THREADS)
tp_allgather_bf16_rows_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long rows,
    unsigned long long local_cols,
    int rank,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    unsigned long long numel = rows * local_cols;
    tp_collective_body<4>(dst_addr, src_addr, numel, rank, ctrl_addr, send_addr,
                          recv_addr, devctrl_addr, slot_stride, rows, local_cols);
}

// Single-warp, single-CTA tiny inline all-gather (1..=1024 bytes per rank).
// dst = [rank0_bytes | rank1_bytes]; src may alias dst.
extern "C" __global__ void __launch_bounds__(32)
tp_allgather_inline_bytes_kernel(
    unsigned long long dst_addr,
    unsigned long long src_addr,
    unsigned long long bytes_per_rank,
    int rank,
    unsigned long long ctrl_addr,
    unsigned long long send_addr,
    unsigned long long recv_addr,
    unsigned long long devctrl_addr,
    unsigned long long slot_stride)
{
    const unsigned int lane = threadIdx.x;
    unsigned long long* dc = tp_ptr(devctrl_addr);
    unsigned long long nslots = dc[DC_NSLOTS];
    if (nslots == 0ULL || nslots > 16ULL) nslots = 16ULL;
    const unsigned long long mode_flags = dc[DC_MODE_FLAGS];
    unsigned long long seq = 0ULL;
    if (lane == 0u) {
        seq = dc[DC_SEQ_COUNTER] + 1ULL;
        dc[DC_SEQ_COUNTER] = seq;
    }
    seq = __shfl_sync(0xffffffffu, seq, 0);
    const unsigned int slot = (unsigned int)((seq - 1ULL) % nslots);
    const unsigned long long send_slot = send_addr + (unsigned long long)slot * slot_stride;
    const unsigned long long recv_slot = recv_addr + (unsigned long long)slot * slot_stride;

    const bool a16 = ((bytes_per_rank & 15ULL) == 0ULL) && ((src_addr & 15ULL) == 0ULL) && ((dst_addr & 15ULL) == 0ULL);
    const bool a8 = ((bytes_per_rank & 7ULL) == 0ULL) && ((src_addr & 7ULL) == 0ULL) && ((dst_addr & 7ULL) == 0ULL);
    if (a16) {
        const unsigned long long nvec = bytes_per_rank / 16ULL;
        const uint4* sv = reinterpret_cast<const uint4*>(src_addr);
        uint4* dv = reinterpret_cast<uint4*>(send_slot);
        for (unsigned long long i = lane; i < nvec; i += 32ULL) {
            dv[i] = sv[i];
        }
    } else if (a8) {
        const unsigned long long nvec = bytes_per_rank / 8ULL;
        const unsigned long long* sv = reinterpret_cast<const unsigned long long*>(src_addr);
        unsigned long long* dv = reinterpret_cast<unsigned long long*>(send_slot);
        for (unsigned long long i = lane; i < nvec; i += 32ULL) {
            dv[i] = sv[i];
        }
    } else {
        const unsigned char* sb = reinterpret_cast<const unsigned char*>(src_addr);
        unsigned char* db = reinterpret_cast<unsigned char*>(send_slot);
        for (unsigned long long i = lane; i < bytes_per_rank; i += 32ULL) {
            db[i] = sb[i];
        }
    }
    __syncwarp();
    const unsigned long long slot_ctrl =
        ctrl_addr + GROUP_SLOTS_OFFSET + (unsigned long long)slot * SLOT_RECORD_BYTES;
    if (lane == 0u) {
        const unsigned long long single_rail_max =
            (mode_flags & DC_FLAG_TAIL_FLAG_MODE) ? dc[DC_SINGLE_RAIL_MAX_BYTES] : 0ULL;
        const bool use_tail =
            tp_tail_flag_eligible(bytes_per_rank, mode_flags, single_rail_max, slot_stride);
        if (use_tail) {
            *tp_ptr(send_slot + tp_tail_flag_offset(bytes_per_rank)) = tp_tail_flag_pack(seq);
        }
        tp_st_rel_sys((unsigned long long*)tp_vptr(slot_ctrl + SLOT_LOCAL_READY_OFF),
                      (seq << 26) | (bytes_per_rank & 0x3ffffffULL));
        if (use_tail) {
            volatile unsigned long long* f_tail =
                tp_vptr(recv_slot + tp_tail_flag_offset(bytes_per_rank));
            const unsigned long long want = tp_tail_flag_pack(seq);
            while (tp_ld_acq_sys((const unsigned long long*)f_tail) != want) {
            }
        } else {
            volatile unsigned long long* f_peer_ready = tp_vptr(slot_ctrl + SLOT_PEER_READY_OFF);
            if (mode_flags & DC_FLAG_WRITE_FLAG_MODE) {
                unsigned long long w;
                do {
                    w = tp_ld_acq_sys((const unsigned long long*)f_peer_ready);
                } while ((w & PEER_READY_SEQ_MASK) != seq);
                if (w & PEER_READY_DUAL_BIT) {
                    volatile unsigned long long* f_peer_ready_r1 =
                        tp_vptr(slot_ctrl + SLOT_PEER_READY_R1_OFF);
                    while (tp_ld_acq_sys((const unsigned long long*)f_peer_ready_r1) != seq) {
                    }
                }
            } else {
                while (tp_ld_acq_sys((const unsigned long long*)f_peer_ready) != seq) {
                }
                if (mode_flags & DC_FLAG_IMM_WAIT_LOCAL_SENT) {
                    volatile unsigned long long* f_local_sent =
                        tp_vptr(slot_ctrl + SLOT_LOCAL_SENT_OFF);
                    while (tp_ld_acq_sys((const unsigned long long*)f_local_sent) != seq) {
                    }
                }
            }
        }
    }
    __syncwarp();

    const unsigned long long own_off = (unsigned long long)(rank & 1) * bytes_per_rank;
    const unsigned long long peer_off = (unsigned long long)((rank ^ 1) & 1) * bytes_per_rank;
    if (a16) {
        const unsigned long long nvec = bytes_per_rank / 16ULL;
        const uint4* os = reinterpret_cast<const uint4*>(send_slot);
        const uint4* ps = reinterpret_cast<const uint4*>(recv_slot);
        uint4* od = reinterpret_cast<uint4*>(dst_addr + own_off);
        uint4* pd = reinterpret_cast<uint4*>(dst_addr + peer_off);
        for (unsigned long long i = lane; i < nvec; i += 32ULL) {
            od[i] = os[i];
            pd[i] = ps[i];
        }
    } else if (a8) {
        const unsigned long long nvec = bytes_per_rank / 8ULL;
        const unsigned long long* os = reinterpret_cast<const unsigned long long*>(send_slot);
        const unsigned long long* ps = reinterpret_cast<const unsigned long long*>(recv_slot);
        unsigned long long* od = reinterpret_cast<unsigned long long*>(dst_addr + own_off);
        unsigned long long* pd = reinterpret_cast<unsigned long long*>(dst_addr + peer_off);
        for (unsigned long long i = lane; i < nvec; i += 32ULL) {
            od[i] = os[i];
            pd[i] = ps[i];
        }
    } else {
        const unsigned char* os = reinterpret_cast<const unsigned char*>(send_slot);
        const unsigned char* ps = reinterpret_cast<const unsigned char*>(recv_slot);
        unsigned char* od = reinterpret_cast<unsigned char*>(dst_addr + own_off);
        unsigned char* pd = reinterpret_cast<unsigned char*>(dst_addr + peer_off);
        for (unsigned long long i = lane; i < bytes_per_rank; i += 32ULL) {
            od[i] = os[i];
            pd[i] = ps[i];
        }
    }
    __syncwarp();
    if ((mode_flags & DC_FLAG_WRITE_FLAG_MODE) == 0ULL && lane == 0u) {
        tp_st_rel_sys((unsigned long long*)tp_vptr(slot_ctrl + SLOT_CONSUMED_OFF), seq);
        if ((mode_flags & DC_FLAG_PEER_DONE_BARRIER) != 0ULL) {
            volatile unsigned long long* f_peer_done = tp_vptr(slot_ctrl + SLOT_PEER_DONE_OFF);
            while (tp_ld_acq_sys((const unsigned long long*)f_peer_done) != seq) {
            }
        }
    }
}

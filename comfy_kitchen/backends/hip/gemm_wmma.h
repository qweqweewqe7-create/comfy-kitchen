// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Tiled WMMA GEMM core, shared by the fp8, int8, int4 and fp16 paths and the fp16
// conv3d on both gfx11 and gfx12.
//
// Computes C[M, N] = epilogue(A[M, K] @ B[N, K]^T). The B operand is the weight
// in its natural (N, K) row-major form, matching torch linear. C is written with
// row stride ldc, so a caller splitting N into column chunks can point at a slice
// of a wider output; ldc == N for a whole GEMM.
//
// The tile loop is byte-addressed: LDS holds raw rows, and how many bytes of a
// row one MMA consumes (Mma::kStepBytes) and how a lane reads its fragment out of
// them (Mma::load) belong to the policy, which is where the two architectures
// differ. See mma.h.
//
// The K loop is software-pipelined: the next tile's global loads are issued into
// registers before the current tile's math.
#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "device_arch.h"
#include "mma.h"

namespace comfy::hip_backend {

// LDS row padding, in bytes. 8 spreads the 16 lanes of a fragment read across
// distinct banks. 16 would preserve 128-bit LDS access but aliases rows
// 0/4/8/... onto the same bank.
constexpr int kLdsPad = 8;

// Staging for one ROWS x BKB byte tile. load() issues only the global reads, so
// the caller can place the tile's math between load() and store().
//
// kbytes is the source row length in bytes (K for 8-bit types, K/2 for int4) and
// is a multiple of 16, so a 16-byte chunk starting inside a row also ends inside
// it. Out-of-range rows and the K tail are zero-filled.
template <int ROWS, int BKB, int THREADS, bool COALESCED_STAGING = false>
struct TileStager {
    static constexpr int kChunksPerRow = BKB / 16;
    static constexpr int kChunks = ROWS * kChunksPerRow;
    static constexpr int kPerThread = kChunks / THREADS;
    static constexpr int kStride = BKB + kLdsPad;
    // Both divisions truncate, and either remainder would leave part of the tile
    // unwritten in LDS for the math to then read as stale.
    static_assert(BKB % 16 == 0, "BKB must be a whole number of 16-byte chunks");
    static_assert(kChunks % THREADS == 0, "THREADS must divide the tile's 16-byte chunks");

    uint4 regs[kPerThread];

    __forceinline__ __device__ void load(const uint8_t* __restrict__ src, int row0, int rows_total,
                                         int kbyte0, int kbytes) {
        const int tid = threadIdx.x;

        // Block-uniform fast path. Interior tiles need no per-chunk bounds
        // checks; only edge M/N tiles or a partial final K tile use the fallback.
        const bool full_tile =
            row0 + ROWS <= rows_total &&
            kbyte0 + BKB <= kbytes;

        if (full_tile) {
            #pragma unroll
            for (int i = 0; i < kPerThread; ++i) {
                const int c = COALESCED_STAGING ? tid + i * THREADS
                                                 : tid * kPerThread + i;
                const int grow = row0 + c / kChunksPerRow;
                const int gk = kbyte0 + (c % kChunksPerRow) * 16;

                regs[i] = *reinterpret_cast<const uint4*>(
                    src + static_cast<int64_t>(grow) * kbytes + gk);
            }
            return;
        }

        // Generic edge path.
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            // A thread-strided assignment makes every load instruction cover
            // consecutive 16-byte chunks across a wave. The thread-major
            // order stays the default; COALESCED_STAGING opts in.
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;

            regs[i] = (grow < rows_total && gk < kbytes)
                          ? *reinterpret_cast<const uint4*>(
                                src + static_cast<int64_t>(grow) * kbytes + gk)
                          : make_uint4(0, 0, 0, 0);
        }
    }

    // Load one physically contiguous [ROWS, BKB] activation tile. The caller
    // supplies A as [M_tile, K_tile, ROWS, BKB], so the wave-coalesced chunk
    // assignment becomes a dense global-memory span instead of touching four
    // K-strided rows per wave instruction.
    __forceinline__ __device__ void load_contiguous(
        const uint8_t* __restrict__ tile) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            const uint8_t* const p = tile + static_cast<int64_t>(c) * 16;
            regs[i] = *reinterpret_cast<const uint4*>(p);
        }
    }

    // Same, for an operand whose rows are gathered rather than stored contiguously:
    // Src::chunk(row, kbyte) returns those 16 bytes, and neither is out of range.
    template <typename Src>
    __forceinline__ __device__ void load(const Src& src, int row0, int rows_total, int kbyte0,
                                         int kbytes) {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid * kPerThread + i;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;

            regs[i] = (grow < rows_total && gk < kbytes) ? src.chunk(grow, gk)
                                                         : make_uint4(0, 0, 0, 0);
        }
    }

    __forceinline__ __device__ void store(uint8_t* __restrict__ lds) const {
        const int tid = threadIdx.x;
        #pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = COALESCED_STAGING ? tid + i * THREADS
                                             : tid * kPerThread + i;
            uint8_t* dst = lds + (c / kChunksPerRow) * kStride + (c % kChunksPerRow) * 16;
            // 8-byte stores: kLdsPad breaks 16-byte LDS alignment.
            *reinterpret_cast<uint2*>(dst) = make_uint2(regs[i].x, regs[i].y);
            *reinterpret_cast<uint2*>(dst + 8) = make_uint2(regs[i].z, regs[i].w);
        }
    }
};

// A is the raw operand rows, or a TileStager source that gathers them. Only the
// pointer form carries __restrict__.
template <typename T>
struct GemmOperandA {
    using type = T;
};
template <>
struct GemmOperandA<const uint8_t*> {
    using type = const uint8_t* __restrict__;
};

// Epi is a functor: float operator()(int row, int col, float acc) const.
template <typename Mma, typename Epi, typename OutT,
          int BM, int BN, int BKB, int WARPS_M, int WARPS_N, int TM, int TN,
          typename ASrc = const uint8_t*,
          bool COALESCED_STAGING = false, bool TILED_A = false, int GROUP_M = 4,
          bool DPP_STORE = false, bool DB_BF = true>
__global__ __launch_bounds__(WARPS_M* WARPS_N* kWave) void gemm_wmma_kernel(
    typename GemmOperandA<ASrc>::type A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {

    constexpr int kThreads = WARPS_M * WARPS_N * kWave;
    constexpr int kStride = BKB + kLdsPad;
    constexpr int kStepBytes = Mma::kStepBytes;
    constexpr int kSteps = BKB / kStepBytes;

    // The fragment reads below index As by wm * (TM * 16) + i * 16 + row, which
    // reaches WARPS_M * TM * 16 - 1, and Bs likewise. The warp grid has to tile the
    // block exactly: a smaller product leaves part of the tile unread, a larger one
    // walks off the end of the LDS array.
    static_assert(BM == WARPS_M * TM * 16, "the M warp grid must tile BM exactly");
    static_assert(BN == WARPS_N * TN * 16, "the N warp grid must tile BN exactly");
    // A partial K-step would read past the tile's bytes in LDS.
    static_assert(BKB % kStepBytes == 0, "BKB must be a whole number of MMA K-steps");

    // Byte arrays, but every access is a uint2/v2i/v4i reinterpret at a multiple
    // of 8 from the base, so the base itself has to be at least 8-byte aligned.
    // uint8_t alone only promises 1.
    __shared__ __align__(16) uint8_t As[BM * kStride];
    __shared__ __align__(16) uint8_t Bs[BN * kStride];

    const int tid = threadIdx.x;
    const int lane = tid % kWave;
    const int warp = tid / kWave;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // Grouped block ordering for L2 locality: consecutive blocks advance along M
    // within a group of kGroupM block-rows, so concurrently resident blocks share
    // the same B columns.
    constexpr int kGroupM = GROUP_M;
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kGroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kGroupM, blocks_m - group * kGroupM);
    const int bm = group * kGroupM + idx_in_group % group_rows;
    const int bn = idx_in_group / group_rows;

    const int m0 = bm * BM;
    const int n0 = bn * BN;

    typename Mma::Acc acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = Mma::zero();

    const int row = frag_row(lane);

    TileStager<BM, BKB, kThreads, COALESCED_STAGING> sa;
    TileStager<BN, BKB, kThreads, COALESCED_STAGING> sb;

    if constexpr (TILED_A) {
        const int64_t tile = static_cast<int64_t>(bm) * (kbytes / BKB);
        sa.load_contiguous(A + tile * BM * BKB);
    } else {
        sa.load(A, m0, M, 0, kbytes);
    }
    sb.load(B, n0, N, 0, kbytes);
    sa.store(As);
    sb.store(Bs);
    __barrier(__CLK_LOCAL_MEM_FENCE);

    for (int kb0 = 0; kb0 < kbytes; kb0 += BKB) {
        const int knext = kb0 + BKB;
        const bool has_next = knext < kbytes;

        // Prefetch the next tile's global reads ahead of the current tile's math.
        if (has_next) {
            if constexpr (TILED_A) {
                const int64_t tile =
                    static_cast<int64_t>(bm) * (kbytes / BKB) + knext / BKB;
                sa.load_contiguous(A + tile * BM * BKB);
            } else {
                sa.load(A, m0, M, knext, kbytes);
            }
            sb.load(B, n0, N, knext, kbytes);
        }

        // Register-level pipeline over K-steps: the LDS reads for step kk+1 are
        // issued before the MMAs of step kk. DB_BF=false saves TN*2 VGPRs to eliminate
        // scratch spills when TM=4, TN=4, BKB=128.
        typename Mma::Frag af[2][TM];
        typename Mma::Frag bf[DB_BF ? 2 : 1][TN];

        #pragma unroll
        for (int i = 0; i < TM; ++i)
            af[0][i] = Mma::load(As, wm * (TM * 16) + i * 16 + row, 0, kStride, lane);
        if constexpr (DB_BF) {
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                bf[0][j] = Mma::load(Bs, wn * (TN * 16) + j * 16 + row, 0, kStride, lane);
        }

        #pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1;
            const int nxt = cur ^ 1;

            if constexpr (!DB_BF) {
                const int kcur = kk * kStepBytes;
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[0][j] = Mma::load(Bs, wn * (TN * 16) + j * 16 + row, kcur, kStride, lane);
            }

            if (kk + 1 < kSteps) {
                const int kbyte = (kk + 1) * kStepBytes;
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] =
                        Mma::load(As, wm * (TM * 16) + i * 16 + row, kbyte, kStride, lane);
                if constexpr (DB_BF) {
                    #pragma unroll
                    for (int j = 0; j < TN; ++j)
                        bf[nxt][j] =
                            Mma::load(Bs, wn * (TN * 16) + j * 16 + row, kbyte, kStride, lane);
                }
            }

            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] = Mma::mma(af[cur][i], bf[DB_BF ? cur : 0][j], acc[i][j]);
        }

        if (has_next) {
            __barrier(__CLK_LOCAL_MEM_FENCE);  // all warps have finished reading the current tile
            sa.store(As);
            sb.store(Bs);
            __barrier(__CLK_LOCAL_MEM_FENCE);
        }
    }

    epi.init();

    // Row-major writeback.
    const int col_lane = acc_col(lane);

    if constexpr (requires {
        epi.row_scale(0);
        epi.col_scale(0);
        epi.bias_value(0);
        epi.apply_cached(0.0f, 0.0f, 0.0f, 0.0f);
    }) {
        // EpiRowwise: each thread reuses only TN distinct output columns
        // and TM*8 distinct output rows. Cache column scale/bias once and
        // row scale once per accumulator row instead of per output element.
        float col_scale[TN];
        float col_bias[TN];

        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
            if (col < N) {
                col_scale[j] = epi.col_scale(col);
                col_bias[j] = epi.bias_value(col);
            }
        }

        const bool full_output_tile =
            (m0 + BM <= M) &&
            (n0 + BN <= N);

        if (full_output_tile) {
#if defined(COMFY_MMA_GFX12)
            if constexpr (DPP_STORE && std::is_same_v<OutT, __bf16>) {
                if ((ldc & 1) == 0) {
                    const int odd = lane & 1;
                    const int row0 = m0 + wm * (TM * 16) + 8 * (lane / 16) + odd;
                    float row_scale[TM][8];
                    #pragma unroll
                    for (int i = 0; i < TM; ++i)
                        #pragma unroll
                        for (int e = 0; e < 8; ++e)
                            row_scale[i][e] = epi.row_scale(row0 - odd + i * 16 + e);
                    auto rne = [](float f) {
                        const uint32_t u = __float_as_uint(f);
                        return u + 0x7fffu + ((u >> 16) & 1u);
                    };
                    __bf16* cp = C + static_cast<int64_t>(row0) * ldc + n0 + wn * (TN * 16) + (lane & 14);
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            __bf16* rowp = cp + static_cast<int64_t>(i * 16 + 2 * p) * ldc;
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) {
                                const float f0 = epi.apply_cached(
                                    Mma::get(acc[i][j], 2 * p), row_scale[i][2 * p], col_scale[j], col_bias[j]);
                                const float f1 = epi.apply_cached(
                                    Mma::get(acc[i][j], 2 * p + 1), row_scale[i][2 * p + 1], col_scale[j], col_bias[j]);
                                const uint32_t v0 = rne(f0), v1 = rne(f1);
                                const uint32_t send = odd ? v0 : v1;
                                const uint32_t recv = static_cast<uint32_t>(
                                    __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
                                const uint32_t lo = odd ? recv : v0, hi = odd ? v1 : recv;
                                *reinterpret_cast<uint32_t*>(rowp + j * 16) = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
                            }
                        }
                    }
                    return;
                }
            }
#endif
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r =
                        m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);

                    const float sa = epi.row_scale(r);
                    OutT* crow =
                        C + static_cast<int64_t>(r) * ldc;

                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col =
                            n0 + wn * (TN * 16) + j * 16 + col_lane;

                        const float v = epi.apply_cached(
                            Mma::get(acc[i][j], e),
                            sa,
                            col_scale[j],
                            col_bias[j]
                        );

                        crow[col] = static_cast<OutT>(v);
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r =
                        m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);

                    if (r >= M) continue;

                    const float sa = epi.row_scale(r);
                    OutT* crow =
                        C + static_cast<int64_t>(r) * ldc;

                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col =
                            n0 + wn * (TN * 16) + j * 16 + col_lane;

                        if (col >= N) continue;

                        const float v = epi.apply_cached(
                            Mma::get(acc[i][j], e),
                            sa,
                            col_scale[j],
                            col_bias[j]
                        );

                        crow[col] = static_cast<OutT>(v);
                    }
                }
            }
        }
    } else if constexpr (requires {
        epi.bias_value(0);
        epi.apply_cached_alpha(0.0f, 0.0f);
    }) {
        float col_bias[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
            if (col < N) {
                col_bias[j] = epi.bias_value(col);
            }
        }

        const bool full_output_tile = (m0 + BM <= M) && (n0 + BN <= N);
        if (full_output_tile) {
#if defined(COMFY_MMA_GFX12)
            if constexpr (DPP_STORE && std::is_same_v<OutT, __bf16>) {
                if ((ldc & 1) == 0) {
                    const int odd = lane & 1;
                    const int row0 = m0 + wm * (TM * 16) + 8 * (lane / 16) + odd;
                    auto rne = [](float f) {
                        const uint32_t u = __float_as_uint(f);
                        return u + 0x7fffu + ((u >> 16) & 1u);
                    };
                    __bf16* cp = C + static_cast<int64_t>(row0) * ldc + n0 + wn * (TN * 16) + (lane & 14);
                    #pragma unroll
                    for (int i = 0; i < TM; ++i) {
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            __bf16* rowp = cp + static_cast<int64_t>(i * 16 + 2 * p) * ldc;
                            #pragma unroll
                            for (int j = 0; j < TN; ++j) {
                                const float f0 = epi.apply_cached_alpha(Mma::get(acc[i][j], 2 * p), col_bias[j]);
                                const float f1 = epi.apply_cached_alpha(Mma::get(acc[i][j], 2 * p + 1), col_bias[j]);
                                const uint32_t v0 = rne(f0), v1 = rne(f1);
                                const uint32_t send = odd ? v0 : v1;
                                const uint32_t recv = static_cast<uint32_t>(
                                    __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
                                const uint32_t lo = odd ? recv : v0, hi = odd ? v1 : recv;
                                *reinterpret_cast<uint32_t*>(rowp + j * 16) = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
                            }
                        }
                    }
                    return;
                }
            }
#endif
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                    OutT* crow = C + static_cast<int64_t>(r) * ldc;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                        crow[col] = static_cast<OutT>(
                            epi.apply_cached_alpha(Mma::get(acc[i][j], e), col_bias[j]));
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < TM; ++i) {
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                    if (r >= M) continue;
                    OutT* crow = C + static_cast<int64_t>(r) * ldc;
                    #pragma unroll
                    for (int j = 0; j < TN; ++j) {
                        const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                        if (col >= N) continue;
                        crow[col] = static_cast<OutT>(
                            epi.apply_cached_alpha(Mma::get(acc[i][j], e), col_bias[j]));
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                if (r >= M) continue;
                OutT* crow = C + static_cast<int64_t>(r) * ldc;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                    if (col >= N) continue;
                    crow[col] =
                        static_cast<OutT>(epi(r, col, Mma::get(acc[i][j], e)));
                }
            }
        }
    }
}

// Row-major 256x256x64 32-wave/WGP double-buffered XOR-swizzled WMMA kernel for gfx12
// (ported from gemm_int8_big_tiled_kernel to native row-major A & B, supporting both INT8 & FP8).
// Uses 64 KiB LDS, ~156 VGPRs (0 spills), 1 LDS barrier per 64-byte K-tile, 3-step fragment
// lookahead, and 100%-active DPP row-pair bf16 stores. Requires kbytes >= 128 and kbytes % 64 == 0.
template <typename Mma, typename Epi, typename OutT, int SP = 4, int RotMod = 4096>
__global__ __launch_bounds__(1024, 8) void gemm_wmma_big256_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C,
    int M, int N, int kbytes, int ldc, Epi epi) {
#if defined(COMFY_MMA_GFX12)
    constexpr int BM = 256, BN = 256, BK = 64;
    constexpr int TM = 2, TN = 4, steps = BK / Mma::kStepBytes;
    constexpr int WARPS_N = BN / (TN * 16);
    constexpr int kBufBytes = BM * BK, kBOff = 2 * kBufBytes;
    __shared__ __align__(16) uint8_t smem[4 * kBufBytes];
    auto As = [&](int buf) { return smem + buf * kBufBytes; };
    auto Bs = [&](int buf) { return smem + kBOff + buf * kBufBytes; };

    const int lane = threadIdx.x % kWave;
    const int warp = threadIdx.x / kWave;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    const int bid = blockIdx.y * gridDim.x + blockIdx.x;
    const int ntiles = gridDim.x, mtiles = gridDim.y;
    const int rows_full = SP * ntiles;
    const int srow = bid / rows_full;
    const int in_row = bid % rows_full;
    const int sp_rows = min(SP, mtiles - srow * SP);
    const int mt = srow * SP + in_row % sp_rows;
    const int n0 = (in_row / sp_rows) * BN;
    const int m0 = mt * BM;
    const bool live = m0 + wm * TM * 16 < M;

    typename Mma::Acc acc[TM][TN];
    #pragma unroll
    for (int i = 0; i < TM; ++i)
        #pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = Mma::zero();

    const int sr = threadIdx.x / 4, skc = threadIdx.x % 4;
    const uint8_t* a_src = A + static_cast<int64_t>(min(m0 + sr, M - 1)) * kbytes + skc * 16;
    const uint8_t* b_src = B + static_cast<int64_t>(min(n0 + sr, N - 1)) * kbytes + skc * 16;
    const int s_off = sr * BK + ((skc ^ ((sr >> 2) & 3)) << 4);
    const uint32_t lds_lo = (sr >> 1) & 1 ? 8u : 0u, lds_hi = 8u - lds_lo;
    using StageRegs = unsigned int __attribute__((ext_vector_type(4)));
    StageRegs ra, rb;
    auto gload = [](StageRegs& v, const uint8_t* p) { v = *reinterpret_cast<const StageRegs*>(p); };
    auto issue_a = [&](int kb) { gload(ra, a_src + kb); };
    auto issue_b = [&](int kb) { gload(rb, b_src + kb); };
    auto gstore = [lds_lo, lds_hi](uint8_t* dst, const StageRegs& v) {
        using HalfRegs = unsigned int __attribute__((ext_vector_type(2)));
        const uint32_t base = static_cast<uint32_t>(reinterpret_cast<size_t>(dst));
        const uint32_t a_lo = base + lds_lo, a_hi = base + lds_hi;
        const HalfRegs lo = v.xy, hi = v.zw;
        asm volatile("ds_store_b64 %0, %2\n\tds_store_b64 %1, %3"
                     :
                     : "v"(a_lo), "v"(a_hi), "v"(lo), "v"(hi)
                     : "memory");
    };
    auto store_a = [&](int buf) { gstore(As(buf) + s_off, ra); };
    auto store_b = [&](int buf) { gstore(Bs(buf) + s_off, rb); };
    auto lds_barrier = [] {
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
        __builtin_amdgcn_s_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
    };

    const int row = frag_row(lane);
    const int fsw = (row >> 2) & 3;
    const int fhalf = 8 * (((row >> 1) & 1) ^ (lane / 16));
    typename Mma::Frag af[steps][TM], bf[steps][TN];
    auto load_step = [&](auto bufc, auto kkc) {
        constexpr int buf = decltype(bufc)::value, kk = decltype(kkc)::value;
        const int k_off = ((kk ^ fsw) << 4) + fhalf;
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            af[kk][i] = load_frag_b64(As(buf), wm * TM * 16 + i * 16 + row, k_off, BK);
        #pragma unroll
        for (int j = 0; j < TN; ++j)
            bf[kk][j] = load_frag_b64(Bs(buf), wn * TN * 16 + j * 16 + row, k_off, BK);
    };
    auto mma_step = [&](int kk) {
        #pragma unroll
        for (int i = 0; i < TM; ++i)
            #pragma unroll
            for (int j = 0; j < TN; ++j)
                acc[i][j] = Mma::mma(af[kk][i], bf[kk][j], acc[i][j]);
    };

    const int nk = kbytes / BK;  // >= 2
    const int rot = (RotMod > 0 && (kbytes % RotMod == 0))
        ? ((bid % 16) * (256 / BK)) % nk : 0;
    auto kb_at = [&](int t) { const int s = t + rot; return (s < nk ? s : s - nk) * BK; };

    issue_a(kb_at(0)); issue_b(kb_at(0));
    store_a(0); store_b(0);
    issue_a(kb_at(1)); issue_b(kb_at(1));
    lds_barrier();
    if (live) {
        load_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        load_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
        load_step(std::integral_constant<int, 0>{}, std::integral_constant<int, 2>{});
    }

    auto kblock = [&](int t, auto bufc, auto livec) {
        constexpr int buf = decltype(bufc)::value;
        constexpr bool compute = decltype(livec)::value;
        constexpr auto nb = std::integral_constant<int, buf ^ 1>{};
        const int kb_issue = kb_at(min(t + 2, nk - 1));
        __builtin_amdgcn_sched_barrier(0);
        store_a(buf ^ 1);
        issue_a(kb_issue);
        store_b(buf ^ 1);
        issue_b(kb_issue);
        if constexpr (compute) { load_step(bufc, std::integral_constant<int, 3>{}); mma_step(0); }
        __builtin_amdgcn_sched_barrier(0);
        lds_barrier();
        if constexpr (compute) { load_step(nb, std::integral_constant<int, 0>{}); mma_step(1); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (compute) { load_step(nb, std::integral_constant<int, 1>{}); mma_step(2); }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (compute) { load_step(nb, std::integral_constant<int, 2>{}); mma_step(3); }
        __builtin_amdgcn_sched_barrier(0);
    };
    auto kloop = [&](auto livec) {
        for (int t = 0; t < nk; t += 2) {
            kblock(t, std::integral_constant<int, 0>{}, livec);
            if (t + 1 < nk) kblock(t + 1, std::integral_constant<int, 1>{}, livec);
        }
    };
    if (live) kloop(std::true_type{}); else kloop(std::false_type{});

    epi.init();
    const int col_lane = acc_col(lane);
    const bool full_output_tile = (m0 + BM <= M) && (n0 + BN <= N);

    if constexpr (requires {
        epi.row_scale(0);
        epi.col_scale(0);
        epi.bias_value(0);
        epi.apply_cached(0.0f, 0.0f, 0.0f, 0.0f);
    }) {
        float col_scale[TN], col_bias[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
            if (col < N) {
                col_scale[j] = epi.col_scale(col);
                col_bias[j] = epi.bias_value(col);
            }
        }
        if constexpr (std::is_same_v<OutT, __bf16>) {
            if (full_output_tile && (ldc & 1) == 0) {
                const int odd = lane & 1;
                const int row0 = m0 + wm * (TM * 16) + 8 * (lane / 16) + odd;
                float row_scale[TM][8];
                #pragma unroll
                for (int i = 0; i < TM; ++i)
                    #pragma unroll
                    for (int e = 0; e < 8; ++e)
                        row_scale[i][e] = epi.row_scale(row0 - odd + i * 16 + e);
                auto rne = [](float f) {
                    const uint32_t u = __float_as_uint(f);
                    return u + 0x7fffu + ((u >> 16) & 1u);
                };
                __bf16* cp = C + static_cast<int64_t>(row0) * ldc + n0 + wn * (TN * 16) + (lane & 14);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __bf16* rowp = cp + static_cast<int64_t>(i * 16 + 2 * p) * ldc;
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const float f0 = epi.apply_cached(
                                Mma::get(acc[i][j], 2 * p), row_scale[i][2 * p], col_scale[j], col_bias[j]);
                            const float f1 = epi.apply_cached(
                                Mma::get(acc[i][j], 2 * p + 1), row_scale[i][2 * p + 1], col_scale[j], col_bias[j]);
                            const uint32_t v0 = rne(f0), v1 = rne(f1);
                            const uint32_t send = odd ? v0 : v1;
                            const uint32_t recv = static_cast<uint32_t>(
                                __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
                            const uint32_t lo = odd ? recv : v0, hi = odd ? v1 : recv;
                            *reinterpret_cast<uint32_t*>(rowp + j * 16) = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
                        }
                    }
                }
                return;
            }
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                if (r >= M) continue;
                const float sa = epi.row_scale(r);
                OutT* crow = C + static_cast<int64_t>(r) * ldc;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                    if (col >= N) continue;
                    crow[col] = static_cast<OutT>(
                        epi.apply_cached(Mma::get(acc[i][j], e), sa, col_scale[j], col_bias[j]));
                }
            }
        }
    } else if constexpr (requires {
        epi.bias_value(0);
        epi.apply_cached_alpha(0.0f, 0.0f);
    }) {
        float col_bias[TN];
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
            if (col < N) col_bias[j] = epi.bias_value(col);
        }
        if constexpr (std::is_same_v<OutT, __bf16>) {
            if (full_output_tile && (ldc & 1) == 0) {
                const int odd = lane & 1;
                const int row0 = m0 + wm * (TM * 16) + 8 * (lane / 16) + odd;
                auto rne = [](float f) {
                    const uint32_t u = __float_as_uint(f);
                    return u + 0x7fffu + ((u >> 16) & 1u);
                };
                __bf16* cp = C + static_cast<int64_t>(row0) * ldc + n0 + wn * (TN * 16) + (lane & 14);
                #pragma unroll
                for (int i = 0; i < TM; ++i) {
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        __bf16* rowp = cp + static_cast<int64_t>(i * 16 + 2 * p) * ldc;
                        #pragma unroll
                        for (int j = 0; j < TN; ++j) {
                            const float f0 = epi.apply_cached_alpha(Mma::get(acc[i][j], 2 * p), col_bias[j]);
                            const float f1 = epi.apply_cached_alpha(Mma::get(acc[i][j], 2 * p + 1), col_bias[j]);
                            const uint32_t v0 = rne(f0), v1 = rne(f1);
                            const uint32_t send = odd ? v0 : v1;
                            const uint32_t recv = static_cast<uint32_t>(
                                __builtin_amdgcn_update_dpp(0, static_cast<int>(send), 0xB1, 0xF, 0xF, true));
                            const uint32_t lo = odd ? recv : v0, hi = odd ? v1 : recv;
                            *reinterpret_cast<uint32_t*>(rowp + j * 16) = __builtin_amdgcn_perm(hi, lo, 0x07060302u);
                        }
                    }
                }
                return;
            }
        }
        #pragma unroll
        for (int i = 0; i < TM; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
                if (r >= M) continue;
                OutT* crow = C + static_cast<int64_t>(r) * ldc;
                #pragma unroll
                for (int j = 0; j < TN; ++j) {
                    const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                    if (col >= N) continue;
                    crow[col] = static_cast<OutT>(
                        epi.apply_cached_alpha(Mma::get(acc[i][j], e), col_bias[j]));
                }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// ---------------------------------------------------------------------------
// Tile selection, shared by the fp8 and int8 launchers.
// ---------------------------------------------------------------------------

// hipDeviceAttributeMultiprocessorCount reports WGPs on RDNA, not CUs (32 on a
// 64-CU gfx1201), and a workgroup schedules onto a WGP, so WGPs are the unit the
// grid-coverage test needs. Cached per ordinal to keep the query off the launch
// path; the fallback only mis-sizes that test, never a result.
inline int device_wgp_count() {
    constexpr int kMaxDevices = 16;
    // A GEMM can be launched from several host threads at once. Racing threads
    // write the same value and nothing is published through the cache, so relaxed.
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return 16;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            n <= 0) {
            n = 16;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// Workgroups of Kernel at kThreads resident on one WGP, limited by its VGPR and
// LDS use. Cached per ordinal like device_wgp_count; the fallback of two keeps
// the default schedules.
template <auto Kernel, int kThreads>
inline int resident_blocks() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return 2;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(
                &n, reinterpret_cast<const void*>(Kernel), kThreads, 0) != hipSuccess ||
            n <= 0) {
            n = 2;
        }
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

// The __gfx*__ macros used by architecture_config.h exist only during device
// compilation, while tile selection runs on the host. Query the current device
// instead and cache the result per ordinal. A failed query conservatively keeps
// the existing cross-architecture tile policy.
inline bool device_is_gfx12() {
    constexpr int kMaxDevices = 16;
    // 0 = unknown, 1 = other/query failed, 2 = gfx12.
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return false;
    int state = cache[dev].load(std::memory_order_relaxed);
    if (state == 0) {
        hipDeviceProp_t props{};
        const bool is_gfx12 =
            hipGetDeviceProperties(&props, dev) == hipSuccess &&
            std::strncmp(props.gcnArchName, "gfx12", 5) == 0;
        state = is_gfx12 ? 2 : 1;
        cache[dev].store(state, std::memory_order_relaxed);
    }
    return state == 2;
}

// Pick and launch a tile for C[M, N] = A[M, K] @ B[N, K]^T, selecting on grid
// coverage, K depth and warp grid. 128x128 has the best arithmetic intensity but
// wastes the device when it yields fewer blocks than there are WGPs; BKB=128
// halves the LDS round trips per K element once K amortizes the coarser tail.
// The thresholds are tuned on RDNA4 and govern tile choice only, never
// correctness. kbytes is bytes of K, equal to K only for the 8-bit policies, so
// an int4 caller passing K/2 fires at twice the K these read as.
template <typename Mma, typename Epi, typename OutT, typename ASrc = const uint8_t*>
void launch_gemm_wmma(ASrc A, const uint8_t* B, OutT* C, int M, int N, int kbytes,
                      int ldc, Epi epi, hipStream_t stream) {
    const int blocks_128 = ((M + 127) / 128) * ((N + 127) / 128);

    const int wgps = device_wgp_count();

    // Zero padding the block count cannot see: at M <= 64 the 128-row tile is at
    // least half empty, and the finer 64x64 grid recovers the wasted MMAs.
    const bool skinny = (M <= 64 || N <= 64);

    if (!skinny && blocks_128 >= wgps) {
        if constexpr (std::is_same_v<Mma, MmaInt8> || std::is_same_v<Mma, MmaFp8>) {
            // RDNA4 8-bit WMMA (INT8 & FP8): the balanced 128x256 tile reduces operand LDS
            // traffic, GroupM=8 improves B-tile L2 locality, and BKB=128 halves the K-loop
            // barriers. Keep 128x128 for a single 128-row tile (M <= 128), narrow N <= 128,
            // or when the wider 128x256 grid would underfill the device WGPs.
            static const int wide_min_m = [] {
                const char* s = std::getenv("COMFY_KITCHEN_INT8_WIDE_MIN_M");
                return s ? std::atoi(s) : 129;
            }();
            static const bool fp8_wide = [] {
                const char* s = std::getenv("COMFY_KITCHEN_FP8_WIDE");
                return s ? (std::atoi(s) != 0) : true;
            }();
            static const int wmma_opt_override = [] {
                const char* s = std::getenv("COMFY_KITCHEN_WMMA_OPT");
                return s ? std::atoi(s) : -1;
            }();
            const int blocks_128x256 = ((M + 127) / 128) * ((N + 255) / 256);
            const bool allow_wide = std::is_same_v<Mma, MmaInt8> || fp8_wide;
            // On gfx12 INT8 with M < 1024: for K >= 4096, 128x128x128 beats 128x256x128 by 8-17%
            // (2-3 blocks/WGP vs 1 block/WGP with 20B spill); for K < 4096, 128x256x128 beats
            // 128x128x64 when blocks_128x256 >= 2*wgps (e.g. TE M=128, N=19456).
            const bool use_wide = std::is_same_v<Mma, MmaInt8> && wmma_opt_override < 0
                ? ((M >= 1024 && N > 128 && blocks_128x256 >= wgps) ||
                   (M >= 128 && M < 1024 && kbytes < 4096 && N > 128 && blocks_128x256 >= 2 * wgps))
                : (allow_wide && M >= wide_min_m && N > 128 && blocks_128x256 >= wgps);
            if (allow_wide && device_is_gfx12() && use_wide) {
                constexpr int BM = 128, BN = 256, BKB = 128;
                dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
                if constexpr (std::is_same_v<ASrc, const uint8_t*>) {
                    const int blocks_256 = ((M + 255) / 256) * ((N + 255) / 256);
                    const bool big256_eligible = (kbytes % 64) == 0 && kbytes >= 128 &&
                                                 M >= 1024 && blocks_256 >= 5 * wgps;
                    if (wmma_opt_override != 0 && wmma_opt_override != 2 && big256_eligible) {
                        if constexpr (std::is_same_v<Mma, MmaInt8>) {
                            dim3 grid256((N + 255) / 256, (M + 255) / 256);
                            // B > 64 MiB (MALL): SP=8 cuts DRAM B reloads; B <= 64 MiB: SP=4 wins.
                            const bool large_b = static_cast<int64_t>(N) * kbytes > 64ll * 1024 * 1024;
                            if (large_b) {
                                gemm_wmma_big256_kernel<Mma, Epi, OutT, 8, 4096>
                                    <<<grid256, 1024, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
                            } else {
                                gemm_wmma_big256_kernel<Mma, Epi, OutT, 4, 4096>
                                    <<<grid256, 1024, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
                            }
                            return;
                        }
                    }
                }
                if (wmma_opt_override == 0 || std::is_same_v<Mma, MmaFp8>) {
                    gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 4, 4, 4, ASrc, false, false, 8, false, true>
                        <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
                } else {
                    gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 4, 4, 4, ASrc, false, false, 8, true, true>
                        <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
                }
                return;
            }
        }
        if (kbytes >= 4096) {
            constexpr int BM = 128, BN = 128, BKB = 128;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            // With few blocks per WGP there is nothing to interleave across, so
            // the 16-wave grid hides latency within a block instead. The same
            // holds when the 8-wave kernel fits only once per WGP (gfx1170).
            constexpr auto kEightWave =
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>;
            if (blocks_128 <= 4 * wgps ||
                (use_nonduplicated_wmma_schedule() &&
                 resident_blocks<kEightWave, 256>() < 2)) {
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 4, 2, 2, ASrc>
                    <<<grid, 512, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            } else {
                gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>
                    <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
            }
        } else {
            constexpr int BM = 128, BN = 128, BKB = 64;
            dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
            gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 4, 2, 2, 4, ASrc>
                <<<grid, 256, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
        }
    } else if (kbytes >= 2048) {
        constexpr int BM = 64, BN = 64, BKB = 128;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
            <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    } else {
        constexpr int BM = 64, BN = 64, BKB = 64;
        dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_wmma_kernel<Mma, Epi, OutT, BM, BN, BKB, 2, 2, 2, 2, ASrc>
            <<<grid, 128, 0, stream>>>(A, B, C, M, N, kbytes, ldc, epi);
    }
}

}  // namespace comfy::hip_backend

// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// GEMM epilogues. Each holds device pointers only and is passed to the tile
// kernel by value. init() runs once per thread before the writeback loop, so
// scalar scales are loaded once rather than per output element.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <type_traits>

namespace comfy::hip_backend {

// dtype codes match comfy_kitchen.backends.eager.quantization.DTYPE_TO_CODE
constexpr int kF32 = 0;
constexpr int kF16 = 1;
constexpr int kBF16 = 2;

__forceinline__ __device__ float load_scalar(const void* p, int code, int64_t i) {
    if (code == kF32) return static_cast<const float*>(p)[i];
    if (code == kF16) return __half2float(static_cast<const __half*>(p)[i]);
    return static_cast<float>(static_cast<const __bf16*>(p)[i]);
}

__forceinline__ __device__ void store_scalar(void* p, int code, int64_t i, float v) {
    if (code == kF32) {
        static_cast<float*>(p)[i] = v;
    } else if (code == kF16) {
        static_cast<__half*>(p)[i] = __float2half(v);
    } else {
        static_cast<__bf16*>(p)[i] = static_cast<__bf16>(v);
    }
}

// out = acc * (scale_a * scale_b) + bias[col]
struct EpiTensorwise {
    const float* scale_a;
    const float* scale_b;
    const void* bias;
    int bias_code;
    float alpha;

    __forceinline__ __device__ void init() { alpha = scale_a[0] * scale_b[0]; }

    __forceinline__ __device__ float bias_value(int col) const {
        return bias ? load_scalar(bias, bias_code, col) : 0.0f;
    }

    __forceinline__ __device__ float apply_cached_alpha(float acc, float b) const {
        float v = acc * alpha;
        if (bias) v += b;
        return v;
    }

    __forceinline__ __device__ float operator()(int, int col, float acc) const {
        float v = acc * alpha;
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }
};

// out = acc * scale_a[row] * scale_b[col * scale_b_stride] + bias[col]
// scale_b_stride is 1 for a per-output-channel weight scale, 0 for a scalar.
struct EpiRowwise {
    const float* scale_a;
    const float* scale_b;
    int scale_b_stride;
    const void* bias;
    int bias_code;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float row_scale(int row) const {
        return scale_a[row];
    }

    __forceinline__ __device__ float col_scale(int col) const {
        return scale_b[col * scale_b_stride];
    }

    __forceinline__ __device__ float bias_value(int col) const {
        return bias ? load_scalar(bias, bias_code, col) : 0.0f;
    }

    __forceinline__ __device__ float apply_cached(
        float acc, float sa, float sb, float b
    ) const {
        // Fast-math would otherwise fold the cached scales into acc * (sa * sb),
        // which rounds differently from the reference (acc * sa) * sb.
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        float v = acc * sa;
        v *= sb;
        if (bias) v += b;
        return v;
    }

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc * scale_a[row] * scale_b[col * scale_b_stride];
        if (bias) v += load_scalar(bias, bias_code, col);
        return v;
    }
};

// Bias-free specialization for INT8 GEMM. It uses the
// same left-to-right scale expression as EpiRowwise without the runtime bias
// pointer/dtype branches in every unrolled output element.
struct EpiRowwiseNoBias {
    const float* scale_a;
    const float* scale_b;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float row_scale(int row) const {
        return scale_a[row];
    }

    __forceinline__ __device__ float col_scale(int col) const {
        return scale_b[col];
    }

    __forceinline__ __device__ float bias_value(int) const {
        return 0.0f;
    }

    __forceinline__ __device__ float apply_cached(
        float acc, float sa, float sb, float
    ) const {
        #pragma clang fp reassociate(off)
        #pragma clang fp contract(off)
        float v = acc * sa;
        v *= sb;
        return v;
    }

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        return acc * scale_a[row] * scale_b[col];
    }
};

// The fp16 INT8 epilogue (EpiRowwiseNoBias into __half) ends in a bare fmul that
// the backend folds with the f32->f16 conversion into v_fma_mix, rounding the
// exact product once: on an f16 tie that lands 1 ulp off (acc * sa) * sb rounded
// to fp32 first. contract(off) and -fno-fast-math do not stop the fold, so the
// value is pinned as an fp32 result. Other epilogues and bf16 are left alone.
template <typename OutT, typename Epi>
__forceinline__ __device__ float pin_narrow(float v) {
    if constexpr (std::is_same_v<OutT, __half> && std::is_same_v<Epi, EpiRowwiseNoBias>)
        asm("" : "+v"(v));
    return v;
}

__forceinline__ __device__ float to_float(__half v) { return __half2float(v); }
__forceinline__ __device__ float to_float(__bf16 v) { return static_cast<float>(v); }

// Unscaled fp16 or bf16 operands: out = acc + bias[col], or with resid set
// out = resid[row * resid_stride + col] + rscale[col] * (acc + bias[col]).
// resid_stride 0 broadcasts a single [N] residual row. All operands are T.
template <typename T>
struct Epi16 {
    const T* bias;
    const T* rscale;
    const T* resid;
    int resid_stride;

    __forceinline__ __device__ void init() {}

    __forceinline__ __device__ float operator()(int row, int col, float acc) const {
        float v = acc;
        if (bias) v += to_float(bias[col]);
        if (resid) {
            v = to_float(resid[static_cast<int64_t>(row) * resid_stride + col]) +
                (rscale ? to_float(rscale[col]) * v : v);
        }
        return v;
    }
};

using EpiFp16 = Epi16<__half>;

}  // namespace comfy::hip_backend

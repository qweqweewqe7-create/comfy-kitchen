# SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""ConvRot INT8 activations with a rank projection read in the same pass, and the INT8
GEMM on activations quantized ahead of it.

``quantize_int8_convrot_proj(x, proj)`` returns what ``int8_linear(convrot=True)``
quantizes ``x`` to (per-256-column regular Hadamard, per-row INT8, division in fp32)
together with ``x @ proj.T``: a LoRA's down projection, or several stacked, reads the
same rows the quantizer reads, so x crosses HBM once for both.
``int8_mm_quantized`` is the GEMM half of ``int8_linear`` (routes to HIP WMMA on ROCm
and CUTLASS/cuBLAS on CUDA)."""

from __future__ import annotations

import torch

__all__ = ["int8_mm_quantized", "quantize_int8_convrot_proj"]

GROUP = 256

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    _HAVE_TRITON = True
except ImportError:  # pragma: no cover
    _HAVE_TRITON = False


if _HAVE_TRITON:

    @triton.jit
    def _h256(x, bm: tl.constexpr):
        """(bm, 256) fp32 rows times the normalised regular Hadamard H4⊗H4⊗H4⊗H4, up to
        a reversal of the 256 columns, which the caller applies. Row k of H4 is
        s - 2·x[3 - k]: per base-4 digit that is 0.5·s - x, and the four digit
        reversals compose into one reversal of the group."""
        y = tl.reshape(x, (bm, 4, 4, 4, 4))
        y = 0.5 * tl.sum(y, axis=1, keep_dims=True) - y
        y = 0.5 * tl.sum(y, axis=2, keep_dims=True) - y
        y = 0.5 * tl.sum(y, axis=3, keep_dims=True) - y
        y = 0.5 * tl.sum(y, axis=4, keep_dims=True) - y
        return tl.reshape(y, (bm, 256))

    @triton.jit
    def _convrot_proj_kernel(
        x_ptr, p_ptr, q_ptr, s_ptr, h_ptr,
        m, k, r,
        bm: tl.constexpr, br: tl.constexpr, has_p: tl.constexpr,
        n_tiles: tl.constexpr = 1,
    ):
        # Two passes over each row block: the absmax needs the whole rotated row before
        # any of it is quantized. The grid is a few blocks per SM/WGP, so the second pass
        # reads the block back from L2/MALL.
        # On HIP/RDNA (64 KiB LDS), projections with 32 < r <= 128 tile along R in
        # br=32 chunks (n_tiles in {2, 3, 4}) so each p-tile takes only 16 KiB LDS and
        # accumulators stay in VGPRs without spilling while reading x once.
        cols = tl.arange(0, 256)
        for rb in range(tl.program_id(0), tl.cdiv(m, bm), tl.num_programs(0)):
            rows = rb * bm + tl.arange(0, bm)
            rmask = rows < m
            xrow = x_ptr + rows.to(tl.int64)[:, None] * k + cols[None, :]
            amax = tl.zeros((bm,), tl.float32)
            if has_p:
                rr0 = tl.arange(0, br)
                acc0 = tl.zeros((bm, br), tl.float32)
                p0row = p_ptr + rr0[None, :] * k + cols[:, None]
                if n_tiles >= 2:
                    rr1 = br + tl.arange(0, br)
                    acc1 = tl.zeros((bm, br), tl.float32)
                    p1row = p_ptr + rr1[None, :] * k + cols[:, None]
                if n_tiles >= 3:
                    rr2 = 2 * br + tl.arange(0, br)
                    acc2 = tl.zeros((bm, br), tl.float32)
                    p2row = p_ptr + rr2[None, :] * k + cols[:, None]
                if n_tiles >= 4:
                    rr3 = 3 * br + tl.arange(0, br)
                    acc3 = tl.zeros((bm, br), tl.float32)
                    p3row = p_ptr + rr3[None, :] * k + cols[:, None]
            for g in range(0, k // 256):
                x = tl.load(xrow + g * 256, mask=rmask[:, None], other=0.0,
                            eviction_policy="evict_last")
                if has_p:
                    xd = x.to(h_ptr.dtype.element_ty)
                    p0 = tl.load(p0row + g * 256, mask=(rr0 < r)[None, :], other=0.0)
                    acc0 = tl.dot(xd, p0.to(h_ptr.dtype.element_ty), acc0)
                    if n_tiles >= 2:
                        p1 = tl.load(p1row + g * 256, mask=(rr1 < r)[None, :], other=0.0)
                        acc1 = tl.dot(xd, p1.to(h_ptr.dtype.element_ty), acc1)
                    if n_tiles >= 3:
                        p2 = tl.load(p2row + g * 256, mask=(rr2 < r)[None, :], other=0.0)
                        acc2 = tl.dot(xd, p2.to(h_ptr.dtype.element_ty), acc2)
                    if n_tiles >= 4:
                        p3 = tl.load(p3row + g * 256, mask=(rr3 < r)[None, :], other=0.0)
                        acc3 = tl.dot(xd, p3.to(h_ptr.dtype.element_ty), acc3)
                y = _h256(x.to(tl.float32), bm)
                amax = tl.maximum(amax, tl.max(tl.abs(y), axis=1))
            scale = tl.maximum(amax * (1.0 / 127.0), 1e-30)
            tl.store(s_ptr + rows, scale, mask=rmask)
            if has_p:
                hrow = h_ptr + rows.to(tl.int64)[:, None] * r
                tl.store(
                    hrow + rr0[None, :],
                    acc0.to(h_ptr.dtype.element_ty),
                    mask=rmask[:, None] & (rr0 < r)[None, :],
                )
                if n_tiles >= 2:
                    tl.store(
                        hrow + rr1[None, :],
                        acc1.to(h_ptr.dtype.element_ty),
                        mask=rmask[:, None] & (rr1 < r)[None, :],
                    )
                if n_tiles >= 3:
                    tl.store(
                        hrow + rr2[None, :],
                        acc2.to(h_ptr.dtype.element_ty),
                        mask=rmask[:, None] & (rr2 < r)[None, :],
                    )
                if n_tiles >= 4:
                    tl.store(
                        hrow + rr3[None, :],
                        acc3.to(h_ptr.dtype.element_ty),
                        mask=rmask[:, None] & (rr3 < r)[None, :],
                    )
            inv = 1.0 / scale
            qrow = q_ptr + rows.to(tl.int64)[:, None] * k + cols[None, :]
            for g in range(0, k // 256):
                x = tl.load(xrow + g * 256, mask=rmask[:, None], other=0.0,
                            eviction_policy="evict_first")
                y = _h256(x.to(tl.float32), bm)
                v = libdevice.rint(y * inv[:, None])
                v = tl.minimum(tl.maximum(v, -128.0), 127.0).to(tl.int8)
                tl.store(qrow + g * 256, tl.flip(v, 1), mask=rmask[:, None])


_sm_count: dict[int, int] = {}

# RDNA/HIP workgroups have 64 KiB LDS (CUDA sm_86/89/120 have 99 KiB).
# On HIP, projections with 32 < r <= 128 (such as stacked QKV with r=96) tile in
# br=32 chunks (n_tiles=2..4), keeping each p-tile to 16 KiB LDS and avoiding VGPR spills.
_IS_HIP = bool(getattr(torch.version, "hip", None))
_SMEM_BUDGET = 48 * 1024 if _IS_HIP else 96 * 1024
# the widest projection held in registers; wider ones run as a separate F.linear
MAX_PROJ = 128


def _launch_config(k: int, r: int, x_bytes: int) -> tuple[int, int, int, int, int, int]:
    """(rows per block, tile br, warps, blocks per SM/WGP, num_stages, n_tiles).

    Rows per block shrink until one group of x and of the projection fit the
    shared memory / LDS the dot stages them in.
    """
    if r == 0:
        return 16, 16, 8, 2, (1 if _IS_HIP else 2), 1
    if _IS_HIP and r > 32:
        n_tiles = (r + 31) // 32
        # Benchmarked on gfx1201 (RX 9070 XT): 16-bit inputs peak at warps=4/per_sm=4
        # (-49.6% on MOSS QKV fp16), fp32 inputs peak at warps=8/per_sm=0 (-27% to -33%).
        warps, per_sm = (4, 4) if x_bytes <= 2 else (8, 0)
        return 32, 32, warps, per_sm, 1, n_tiles
    bm, warps, per_sm = (64, 8, 2) if r > 32 else (32, 4, 4 if k <= 4096 else 0)
    br = max(16, triton.next_power_of_2(r))
    num_stages = 1 if _IS_HIP else 2
    while bm > 16 and GROUP * (bm * x_bytes + br * 2) > _SMEM_BUDGET:
        bm //= 2
    return bm, br, warps, per_sm, num_stages, 1


def _eager(x, proj, out_dtype):
    from comfy_kitchen.backends.eager.quantization import quantize_and_rotate_rowwise
    from comfy_kitchen.tensor.int8_utils import _build_hadamard

    h = _build_hadamard(GROUP, device=x.device, dtype=torch.float32)
    q, s = quantize_and_rotate_rowwise(x.float(), h, GROUP)
    proj_out = None if proj is None else (x.to(out_dtype) @ proj.to(out_dtype).T)
    return q, s.float().reshape(-1, 1), proj_out


def quantize_int8_convrot_proj(
    x: torch.Tensor,
    proj: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """ConvRot INT8 quantization of ``x`` (M, K) with ``x @ proj.T`` from the same read.

    Args:
        x: (M, K) activations, bf16, fp16 or fp32; K a multiple of 256.
        proj: optional (R, K) projection, any float dtype; multiplied in ``out_dtype``
            with fp32 accumulation, as ``F.linear(x.to(out_dtype), proj.to(out_dtype))``.
            Past ``MAX_PROJ`` rows it is that F.linear, after the quantizer.
        out_dtype: dtype of the projection output, bf16 or fp16.

    Returns:
        ``(q, scale, h)``: int8 (M, K) rotated rows, fp32 (M, 1) row scales, and the
        (M, R) projection in ``out_dtype`` (None without ``proj``). ``q`` and ``scale``
        are what ``int8_linear(convrot=True, convrot_groupsize=256)`` multiplies.
    """
    if x.dim() != 2 or x.shape[-1] % GROUP:
        raise ValueError(f"quantize_int8_convrot_proj: x must be (M, K) with K % {GROUP} == 0")
    if proj is not None and (proj.dim() != 2 or proj.shape[1] != x.shape[1]):
        raise ValueError("quantize_int8_convrot_proj: proj must be (R, K)")
    if not (x.is_cuda and _HAVE_TRITON):
        return _eager(x, proj, out_dtype)
    x = x.contiguous()
    m, k = x.shape
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    r = 0 if proj is None else proj.shape[0]
    h = None if proj is None else torch.empty((m, r), dtype=out_dtype, device=x.device)
    if m == 0:
        return q, s, h
    if r > MAX_PROJ:
        if _IS_HIP:
            from comfy_kitchen.backends import hip as ckh
            from comfy_kitchen.registry import registry

            if registry.is_available("hip") and ckh._C is not None:
                x_q = x if (x.dtype == torch.float32 or ckh._convrot_fp32_row_enabled()) else x.float()
                q, s = ckh.quantize_int8_rowwise_convrot(x_q, GROUP)
                return q, s, torch.nn.functional.linear(x.to(out_dtype), proj.to(out_dtype))
        q, s, _ = quantize_int8_convrot_proj(x)
        return q, s, torch.nn.functional.linear(x.to(out_dtype), proj.to(out_dtype))
    if proj is not None:
        proj = proj.to(out_dtype).contiguous()
    bm, br, warps, per_sm, num_stages, n_tiles = _launch_config(k, r, x.element_size())
    blocks = triton.cdiv(m, bm)
    if per_sm:
        dev = x.device.index if x.device.index is not None else torch.cuda.current_device()
        if dev not in _sm_count:
            _sm_count[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
        blocks = min(blocks, _sm_count[dev] * per_sm)
    with torch.cuda.device(x.device):
        _convrot_proj_kernel[(blocks,)](
            x, x if proj is None else proj, q, s,
            torch.empty(0, dtype=out_dtype, device=x.device) if h is None else h,
            m, k, r,
            bm=bm, br=br, has_p=proj is not None, n_tiles=n_tiles,
            num_warps=warps, num_stages=num_stages,
        )
    return q, s, h


def _int8_mm_quantized_hip(
    x_qdata: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    out_dtype: torch.dtype,
) -> torch.Tensor | None:
    from comfy_kitchen.backends import hip as ckh
    from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE
    from comfy_kitchen.registry import registry

    if not registry.is_available("hip") or not ckh.has_wmma() or ckh._C is None:
        return None
    m, k = x_qdata.shape
    n = weight.shape[0]
    if k % 16 != 0:
        return None
    q = ckh._aligned(x_qdata.contiguous())
    w = ckh._aligned(weight.to(device=x_qdata.device).contiguous())
    xs = x_scale.to(device=x_qdata.device, dtype=torch.float32).reshape(-1).contiguous()
    ws = weight_scale.to(device=x_qdata.device, dtype=torch.float32).reshape(-1).contiguous()
    bias_arg = None if bias is None else ckh._bias_operand(bias, n, x_qdata.device)
    out = torch.empty((m, n), dtype=out_dtype, device=x_qdata.device)
    ckh._C.int8_gemm(
        ckh._dl(q), ckh._dl(w), ckh._dl(out), ckh._dl(xs), ckh._dl(ws),
        0 if ws.numel() == 1 else 1,
        None if bias_arg is None else ckh._dl(bias_arg),
        m, n, k, DTYPE_TO_CODE[out_dtype], ckh._stream(x_qdata),
    )
    return out


def int8_mm_quantized(
    x_qdata: torch.Tensor,
    x_scale: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """``(x_qdata · x_scale) @ (weight · weight_scale).T [+ bias]`` in ``out_dtype``:
    ``int8_linear``'s GEMM on activations quantized ahead of it.

    Args:
        x_qdata: int8 (M, K); x_scale: fp32 (M, 1) row scales.
        weight: int8 (N, K); weight_scale: fp32 per-row (N,) / (N, 1) or a scalar.
    """
    if x_qdata.is_cuda and _IS_HIP:
        hip_out = _int8_mm_quantized_hip(x_qdata, x_scale, weight, weight_scale, bias, out_dtype)
        if hip_out is not None:
            return hip_out

    from comfy_kitchen.backends import cuda as ckc
    from comfy_kitchen.backends.eager.quantization import DTYPE_TO_CODE

    m = x_qdata.shape[0]
    n = weight.shape[0]
    if not x_qdata.is_cuda or ckc._C is None:
        out = (x_qdata.float() @ weight.float().T) * x_scale.float().reshape(-1, 1)
        out = out * weight_scale.float().reshape(1, -1)
        if bias is not None:
            out = out + bias.float()
        return out.to(out_dtype)
    x_qdata = x_qdata.contiguous()
    x_scale = x_scale.float().contiguous()
    weight = weight.contiguous()
    stream = torch.cuda.current_stream(x_qdata.device).cuda_stream
    code = DTYPE_TO_CODE[out_dtype]
    out = torch.empty((m, n), dtype=out_dtype, device=x_qdata.device)
    ws = ckc._int8_weight_scale_arg(weight_scale, x_qdata.device)
    bias_arg = (ckc._gemm_vector_arg(bias, x_qdata.device, out_dtype) if bias is not None
                else ckc._empty_cuda_tensor(x_qdata.device, out_dtype))
    w = ckc._wrap_for_dlpack
    if (
        not ckc._DISABLE_CUTLASS_INT8
        and ckc._cuda_device_supports_cutlass_int8_dequant(x_qdata)
    ):
        ws_n = ws if ws.numel() == n else ws.reshape(-1).expand(n).contiguous()
        if ckc._C.cutlass_int8_dequant(
            w(x_qdata), w(weight), w(x_scale), w(ws_n), w(bias_arg), w(out), code, stream
        ):
            return out
    out_int32 = torch.empty((m, n), dtype=torch.int32, device=x_qdata.device)
    ckc._C.cublas_gemm_int8(w(x_qdata), w(weight), w(out_int32), w(ckc.get_cublas_workspace()), stream)
    ckc._C.dequantize_int8_linear(w(out_int32), w(x_scale), w(ws), w(bias_arg), w(out), code, stream)
    return out

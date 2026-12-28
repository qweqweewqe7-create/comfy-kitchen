"""quantize_int8_convrot_proj / int8_mm_quantized against int8_linear and F.linear."""

import os

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

import comfy_kitchen as ck
from comfy_kitchen.backends.eager.quantization import quantize_int8_convrot_weight

_IS_HIP = bool(getattr(torch.version, "hip", None))


def _rel(a, b):
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


def test_cpu_eager_quantize_proj_and_mm():
    torch.manual_seed(0)
    x = torch.randn(16, 256, dtype=torch.bfloat16)
    proj = torch.randn(8, 256) * (256 ** -0.5)
    weight, weight_scale = quantize_int8_convrot_weight(torch.randn(64, 256), 256)

    q, s, h = ck.quantize_int8_convrot_proj(x, proj, out_dtype=torch.bfloat16)
    assert q.shape == (16, 256) and q.dtype == torch.int8
    assert s.shape == (16, 1) and s.dtype == torch.float32
    assert h.shape == (16, 8) and h.dtype == torch.bfloat16
    assert _rel(h, F.linear(x.bfloat16(), proj.bfloat16())) < 1e-2

    y = ck.int8_mm_quantized(q, s, weight, weight_scale, out_dtype=torch.bfloat16)
    y_ref = ck.int8_linear(
        x.float(), weight, weight_scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    assert _rel(y, y_ref) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize(("m", "k", "r"), [(1, 256, 8), (333, 1024, 16), (512, 3072, 96), (64, 8192, 32), (40, 512, 192)])
def test_quantizer_matches_int8_linear_and_projection_matches_linear(dtype, m, k, r):
    torch.manual_seed(0)
    x = torch.randn(m, k, device="cuda")
    x[:, torch.randperm(k)[:8]] *= 30
    x = x.to(dtype)
    proj = torch.randn(r, k, device="cuda") * k**-0.5
    weight, weight_scale = quantize_int8_convrot_weight(torch.randn(320, k, device="cuda"), 256)

    q, s, h = ck.quantize_int8_convrot_proj(x, proj)
    q_ref, s_ref = ck.quantize_int8_convrot_proj(x)[:2]
    assert torch.equal(q, q_ref) and torch.equal(s, s_ref)
    assert _rel(h, F.linear(x.bfloat16(), proj.bfloat16())) < 1e-2

    y = ck.int8_mm_quantized(q, s, weight, weight_scale, out_dtype=torch.bfloat16)
    y_ref = ck.int8_linear(
        x.float() if (_IS_HIP and os.environ.get("COMFY_KITCHEN_CONVROT_FP32_ROW") != "1") else x,
        weight, weight_scale, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256
    )
    assert _rel(y, y_ref) < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs GPU")
def test_without_projection_and_empty_rows():
    x = torch.randn(0, 512, device="cuda", dtype=torch.bfloat16)
    q, s, h = ck.quantize_int8_convrot_proj(x, torch.randn(4, 512, device="cuda"))
    assert q.shape == (0, 512) and s.shape == (0, 1) and h.shape == (0, 4)
    _, _, h = ck.quantize_int8_convrot_proj(torch.randn(4, 512, device="cuda"))
    assert h is None


@pytest.mark.skipif(not torch.cuda.is_available() or not _IS_HIP, reason="needs ROCm GPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("k", [1024, 2048, 3072, 8192])
def test_hip_convrot_fp32_row_matches_fp32_input(monkeypatch, dtype, k):
    monkeypatch.setenv("COMFY_KITCHEN_CONVROT_FP32_ROW", "1")
    from comfy_kitchen.backends import hip as ckh

    torch.manual_seed(0)
    x = torch.randn(64, k, device="cuda").to(dtype)
    q_low, s_low = ckh.quantize_int8_rowwise_convrot(x, 256)
    q_fp32, s_fp32 = ckh.quantize_int8_rowwise_convrot(x.float(), 256)
    assert torch.equal(q_low, q_fp32) and torch.equal(s_low, s_fp32)

"""Int8 (per-output-channel) lm_head GEMM for the decode/verify widths.

logits[m, n] = scale[n] * sum_k x[m, k] * w_q[n, k]

The logits GEMM is weight-bandwidth-bound at decode widths (rows <= a few
dozen, full vocab): int8 weights halve the 508MB/rank shard read. The hidden
states stay bf16 -- only the weight is quantized, matching the offline
top-1 agreement measurement (~98%). Weights are quantized lazily on first
use (per-channel symmetric, round-to-nearest), cached on the module.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _lmhead_int8_kernel(
    x_ptr,
    w_ptr,  # int8 [N, K]
    scale_ptr,  # fp32 [N]
    out_ptr,
    M,
    N,
    K,
    stride_xm,
    stride_wn,
    stride_om,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    mask_m = offs_m < M
    mask_n = offs_n < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    x_ptrs = x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :]
    for _k in range(0, K, BK):
        x = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w = tl.load(w_ptrs, mask=mask_n[:, None], other=0)
        acc = tl.dot(x, tl.trans(w.to(tl.bfloat16)), acc)
        x_ptrs += BK
        w_ptrs += BK
    scale = tl.load(scale_ptr + offs_n, mask=mask_n, other=0.0)
    acc = acc * scale[None, :]
    tl.store(
        out_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_n[None, :],
    )


def lm_head_int8_quantize(weight: torch.Tensor):
    """Per-output-channel symmetric int8 quantization of [N, K] weights."""
    w = weight.detach()
    amax = w.float().abs().amax(dim=1).clamp(min=1e-8)
    scale = amax / 127.0
    w_q = torch.clamp(
        torch.round(w.float() / scale[:, None]), -127, 127
    ).to(torch.int8)
    return w_q.contiguous(), scale.contiguous()


def lm_head_int8_linear(
    x: torch.Tensor, w_q: torch.Tensor, scale: torch.Tensor, out_dtype=torch.bfloat16
) -> torch.Tensor:
    """logits = (x @ w_q.T) * scale, computed in int8-weight/bf16-activation."""
    M, K = x.shape
    N = w_q.shape[0]
    out = torch.empty((M, N), dtype=out_dtype, device=x.device)
    BM = 16 if M <= 16 else 64
    BN, BK = 128, 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    _lmhead_int8_kernel[grid](
        x,
        w_q,
        scale,
        out,
        M,
        N,
        K,
        x.stride(0),
        w_q.stride(0),
        out.stride(0),
        BM=BM,
        BN=BN,
        BK=BK,
        num_warps=8,
        num_stages=3,
    )
    return out
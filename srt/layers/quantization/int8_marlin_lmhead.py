"""Int8 per-channel-symmetric marlin lm_head (W8A16), load-time in-place repack.

The decode/verify logits GEMM is weight-bandwidth-bound (rows <= a few, full
vocab): int8 halves the 508MB/rank shard read. Verified against bf16 matmul at
the production shard (N=124160, K=2048, M=3): top1 100% on random weights,
mean rel err 2.9e-2 (int8 noise), 1.85x faster (719.6us -> 388.9us graph-timed).

Byte conventions (sglang's gptq_marlin fork; the vllm kernel differs!):
  * weights: q = round(w/scale).clamp(-127,127), stored UNSIGNED q+128,
    4 per int32 little-endian along K, transposed to [K/4, N] for repack
  * scales: per-channel, **bf16** (the kernel reads activation-dtype scales;
    fp16 bits get reinterpreted as bf16 -> uniform 2^-7 error), [1, N], then
    marlin_permute_scales(group_size=-1)
  * zero points / g_idx: empty (symmetric, no act-order)

Route B (in-place): ``replace_parameter`` rebinds lm_head.weight to the packed
tensor and swaps lm_head.quant_method, so LogitsProcessor._compute_lm_head's
existing quant branch picks it up with zero dispatcher changes. The bf16
storage is freed (-254MB/rank). Consumers that hold the raw bf16 weight
(_DflashDraftSampler) are patched to route through the method.

Gate: SGLANG_LM_HEAD_INT8=1 (default off -> bf16 head untouched).
"""
from __future__ import annotations

import logging
import os

import torch

logger = logging.getLogger(__name__)

MARLIN_TILE_N = 64
_QUANT_CHUNK = 32768


def _get_scalar_types():
    from sglang.srt.layers.quantization.utils import get_scalar_types

    return get_scalar_types()


class Int8MarlinLmHeadMethod:
    """quant_method-shaped holder; ``apply`` matches the LogitsProcessor
    contract ``quant_method.apply(lm_head, hidden_states, bias)``."""

    def __init__(self):
        from sglang.srt.layers.quantization.marlin_utils import (
            marlin_make_empty_g_idx,
            marlin_make_workspace,
        )

        self.zp = None
        self.g_idx = None
        self.workspace = None
        self.n = self.k = None
        self.act_dtype = torch.bfloat16
        self._device = None
        self._marlin_make_empty = marlin_make_empty_g_idx
        self._marlin_make_workspace = marlin_make_workspace

    def init_for(self, lm_head: torch.nn.Module, n: int, k: int):
        from sglang.srt.layers.quantization.utils import get_scalar_types

        _, st = get_scalar_types()
        self._wtype = st.uint8b128
        self.n, self.k = n, k
        self._device = lm_head.weight.device
        self.workspace = self._marlin_make_workspace(self._device)
        self.zp = self._marlin_make_empty(self._device)
        self.g_idx = self._marlin_make_empty(self._device)

    def apply(
        self,
        lm_head: torch.nn.Module,
        x: torch.Tensor,
        bias=None,
    ) -> torch.Tensor:
        from sglang.srt.layers.quantization.marlin_utils import (
            apply_gptq_marlin_linear,
        )

        return apply_gptq_marlin_linear(
            x,
            lm_head.weight,
            lm_head.weight_scale,
            self.zp,
            self.g_idx,
            self.g_idx,
            self.workspace,
            self._wtype,
            self.n,
            self.k,
            is_k_full=True,
            bias=bias,
        )


def _quantize_lm_head_int8(w: torch.Tensor):
    """Chunked per-channel symmetric RTN -> (packed int32 [K/4, N], scales
    bf16 [1, N]). Row-chunking along N is exact for per-channel scales and
    caps the fp32 temporaries at ~CHUNK*K*4."""
    n, k = w.shape
    packed_parts = []
    scale_parts = []
    for a in range(0, n, _QUANT_CHUNK):
        b = min(a + _QUANT_CHUNK, n)
        wc = w[a:b].float()
        s = wc.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / 127.0
        q = (wc / s).round().clamp(-127, 127)
        wb = (q + 128.0).clamp(0, 255).to(torch.uint8).view(b - a, k // 4, 4)
        packed_parts.append(
            (
                wb[..., 0].int()
                | (wb[..., 1].int() << 8)
                | (wb[..., 2].int() << 16)
                | (wb[..., 3].int() << 24)
            )
            .t()
            .contiguous()
        )
        scale_parts.append(s.reshape(1, b - a).to(torch.bfloat16))
        del wc, q, wb
    return torch.cat(packed_parts, dim=1).contiguous(), torch.cat(
        scale_parts, dim=1
    ).contiguous()


def maybe_quantize_lm_head_int8(model: torch.nn.Module) -> bool:
    """Load-time hook: in-place int8-marlin the lm_head. Env-gated, idempotent.
    Call after weight load, before cuda-graph capture."""
    if os.environ.get("SGLANG_LM_HEAD_INT8", "0") != "1":
        return False
    lm_head = getattr(model, "lm_head", None)
    if lm_head is None:
        inner = getattr(model, "model", None)
        if inner is not None:
            lm_head = getattr(inner, "lm_head", None)
    if lm_head is None or not hasattr(lm_head, "weight"):
        logger.warning("SGLANG_LM_HEAD_INT8: no lm_head on model; skip")
        return False
    if getattr(lm_head, "_int8_marlin_done", False):
        return True
    w = lm_head.weight.data
    if w.dtype not in (torch.bfloat16, torch.float16):
        logger.warning(
            "SGLANG_LM_HEAD_INT8: lm_head dtype %s; skip", w.dtype
        )
        return False
    n, k = w.shape
    if n % MARLIN_TILE_N or k % 128:
        logger.warning(
            "SGLANG_LM_HEAD_INT8: lm_head [%d, %d] not marlin-tileable; skip",
            n,
            k,
        )
        return False

    from sglang.srt.layers.quantization.marlin_utils import (
        marlin_permute_scales,
    )
    from sglang.srt.layers.quantization.utils import replace_parameter
    from sglang.kernels.ops.quantization.gptq_marlin_repack import (
        gptq_marlin_repack,
    )

    method = Int8MarlinLmHeadMethod()
    method.act_dtype = w.dtype
    packed, scales = _quantize_lm_head_int8(w)
    method.init_for(lm_head, n, k)
    s_perm = marlin_permute_scales(scales, size_k=k, size_n=n, group_size=-1)
    w_marlin = gptq_marlin_repack(
        packed, perm=method.g_idx, size_k=k, size_n=n, num_bits=8
    )
    del packed, scales
    replace_parameter(lm_head, "weight", w_marlin)
    if hasattr(lm_head, "weight_scale"):
        replace_parameter(lm_head, "weight_scale", s_perm)
    else:
        lm_head.register_parameter(
            "weight_scale", torch.nn.Parameter(s_perm, requires_grad=False)
        )
    lm_head._int8_marlin_method = method
    lm_head._int8_marlin_done = True
    lm_head.quant_method = method
    # Warm the JIT outside any graph capture.
    with torch.no_grad():
        method.apply(
            lm_head,
            torch.zeros((1, k), dtype=method.act_dtype, device=method._device),
            None,
        )
    logger.info(
        "SGLANG_LM_HEAD_INT8: lm_head [%d,%d] %s -> int8 marlin "
        "(per-channel sym, unsigned128); %.0f MiB -> %.0f MiB",
        n,
        k,
        w.dtype,
        n * k * w.element_size() / 2**20,
        n * k / 2**20,
    )
    return True
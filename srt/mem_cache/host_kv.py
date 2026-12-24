"""Host-resident KV pool support for QSA (HOST_KV_DESIGN.md).

Step 1 scope: flag plumbing helper + the device->pinned-host scatter-write
kernel used by MHATokenToKVPool._store_kv_layer when the pool is host-backed.

Triton host-access rules (audited on sm_86, 2026-12-18):
- READING host memory from a kernel requires the pointer-table pattern
  (raw address in a device int64 tensor, cast inside the kernel); passing a
  CPU tensor argument directly fails compilation.
- WRITING to a pinned host tensor passed directly as an argument works.
"""

from __future__ import annotations

from typing import Optional

import torch
import triton
import triton.language as tl


def qsa_host_kv_tokens() -> int:
    """Requested host-resident KV capacity in tokens (0 = disabled).

    Reads the runtime memory config; returns 0 outside a serving context
    (tests, tooling) or when the runtime context is not published yet.
    """
    try:
        from sglang.srt.runtime_context import get_memory

        return int(get_memory().qsa_host_kv or 0)
    except Exception:
        return 0


@triton.jit
def _scatter_kv_to_host_kernel(
    src_k_ptr,
    src_v_ptr,
    dst_k_ptr,
    dst_v_ptr,
    loc_ptr,
    row_bytes_k: tl.constexpr,
    row_bytes_v: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Copy one (k, v) row per program from device rows to pinned-host rows.

    src_k/src_v: device uint8 rows laid out [n_rows, row_bytes_*] (the store
    dtype view of the freshly projected K/V). dst_k/dst_v: pinned host pool
    rows, addressed by `loc` (slot id). Direct host-tensor stores from device
    kernels are legal (pinned/UVA); reads from host would need the
    pointer-table pattern instead.
    """
    pid = tl.program_id(0)
    loc = tl.load(loc_ptr + pid).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask_k = offs < row_bytes_k
    kv = tl.load(src_k_ptr + pid.to(tl.int64) * row_bytes_k + offs, mask=mask_k)
    tl.store(dst_k_ptr + loc * row_bytes_k + offs, kv, mask=mask_k)
    mask_v = offs < row_bytes_v
    vv = tl.load(src_v_ptr + pid.to(tl.int64) * row_bytes_v + offs, mask=mask_v)
    tl.store(dst_v_ptr + loc * row_bytes_v + offs, vv, mask=mask_v)


def scatter_kv_to_host(
    k: torch.Tensor,
    v: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    loc: torch.Tensor,
    row_dim: int,
    v_row_dim: Optional[int] = None,
) -> None:
    """Scatter-write device K/V rows into pinned-host pool rows.

    k/v: device tensors, one row per token, already cast+viewed to the pool
    store dtype (uint8 for fp8 KV). row_dim/v_row_dim = elements per row
    (head_num * head_dim[, v_head_dim]). loc: device int tensor of slot ids.
    Launched on the current stream; callers that need overlap wrap it in
    their own stream/event discipline.
    """
    n_rows = int(loc.numel())
    if n_rows == 0:
        return
    if v_row_dim is None:
        v_row_dim = row_dim
    itemsize = k.dtype.itemsize
    row_bytes_k = row_dim * itemsize
    row_bytes_v = v_row_dim * itemsize
    assert k_cache.device.type == "cpu" and bool(k_cache.is_pinned()), (
        "scatter_kv_to_host requires a pinned host destination"
    )
    assert k_cache.dtype == torch.uint8 and k.dtype == torch.uint8, (
        "scatter_kv_to_host operates on the uint8 store-dtype view"
    )
    _scatter_kv_to_host_kernel[(n_rows,)](
        k.view(-1),
        v.view(-1),
        k_cache.view(-1),
        v_cache.view(-1),
        loc,
        row_bytes_k=row_bytes_k,
        row_bytes_v=row_bytes_v,
        BLOCK=triton.next_power_of_2(max(row_bytes_k, row_bytes_v)),
        num_warps=1,
    )

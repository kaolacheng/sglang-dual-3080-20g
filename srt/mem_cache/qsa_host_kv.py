"""Host-resident QSA KV with per-request device resident slices
(HOST_KV_DESIGN.md step 2).

The full-KV pool lives in pinned host RAM (--qsa-host-kv). Every decode step
the indexer selects top-k token positions per row; instead of re-copying all
selections from host every step (stateless variant: O(bs*m*topk) PCIe per
step), each request owns a device resident slice of R rows per layer:

    hit  ⟺ mapping[req, tok] == row  AND  stamp[layer, row] == gen[row]
    miss → ring-allocate a row in the request's slice, evicting whatever token
           it held (mapping cleared via row_owner), copy host row -> slice row.

KV bytes are immutable once written, so stamps only need invalidation on row
reassignment (gen bump) — no per-step counters. Within-step duplicate claims
are tolerated by atomicCAS + harmless duplicate copies. Ring-order eviction
approximates recency; with working set (~m*topk) << R evictions are rare and
score-ordered eviction (design decision i) is a later upgrade.

Kernel dtype rule (hard-won): tensors handed to Triton consumers must carry
the pool's LOGICAL dtype view (e.g. float8_e5m2 over uint8 storage) — the
kernels infer load semantics from tensor dtype.
"""

from __future__ import annotations

import os
from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.mem_cache.hisparse_global_lru import (
    _copy_planned_misses_kv_u8_kernel,
    _host_ref_strides_bytes,
)

_DEBUG = True  # temporary diagnostic gate (env QSA_HOST_KV_DEBUG)

# QSA-into-BCG gate (2026-12-23): when set, the prefill host-KV paths take
# the CUDA-graph-capturable form (device-side lens, fixed grids, no host
# scalars / dynamic shapes / data-dependent indexing). Default off.
_QSA_GRAPH_CAPTURE = os.environ.get("SGLANG_QSA_GRAPH_CAPTURE", "0") == "1"


def qsa_host_kv_tokens() -> int:
    try:
        from sglang.srt.runtime_context import get_memory

        return int(get_memory().qsa_host_kv or 0)
    except Exception:
        return 0


def _qsa_resident_rows() -> int:
    try:
        from sglang.srt.runtime_context import get_memory

        return int(get_memory().qsa_kv_resident_rows or 0)
    except Exception:
        return 0


@triton.jit
def _resolve_resident_kernel(
    topk_ptr,          # [n_occ] int32 token positions
    reqs_ptr,          # [num_rows] int32/int64 req_pool_idx per row
    r2t_ptr,           # req_to_token [rows, width]
    r2t_stride,
    mapping_ptr,       # [rows, map_width] int32, token -> slice row (-1 none)
    map_width,
    owner_ptr,         # [rows, R] int32, slice row -> token (-1 none)
    ring_ptr,          # [rows] int64 ring allocator
    gen_ptr,           # [rows*R] int32 assignment generation
    stamp_ptr,         # [layers, rows*R] int32 last-copy generation per layer
    sel_ptr,           # [rows, map_width] int32 selection generation bitmap
    step_ptr,          # [1] int32 current generation id
    dst_ptr,           # out [n_occ] int32 staging row per occurrence
    miss_src_ptr,      # out scratch
    miss_dst_ptr,      # out scratch
    miss_count_ptr,    # out scalar (pre-zeroed)
    R: tl.constexpr,
    TOP_K: tl.constexpr,
    LAYER: tl.constexpr,
    STAMP_LAYER_STRIDE,
):
    """Resolve selections to staging rows with in-step copy dedup.

    The stamp doubles as the dedup token: for a stale-but-owned row the first
    program to CAS stamp s->g owns the copy; concurrent occurrences see
    stamp==g and ride the same dst row without queuing a duplicate copy.
    Same for fresh ring allocations (winner xchgs the stamp after claiming).
    Safe because the copy kernel is stream-ordered after this one.
    """
    pid = tl.program_id(0)
    r = pid // TOP_K
    tok = tl.load(topk_ptr + pid).to(tl.int64)
    if tok < 0:
        tl.store(dst_ptr + pid, 0)
        return
    req = tl.load(reqs_ptr + r).to(tl.int64)
    slot = tl.load(r2t_ptr + req * r2t_stride + tok).to(tl.int64)
    if slot < 0:
        tl.store(dst_ptr + pid, 0)
        return
    mkey = req * map_width + tok
    sptr = stamp_ptr + LAYER * STAMP_LAYER_STRIDE
    # mapping holds slice-local rows; gen/stamp/dst are GLOBAL (req*R + row)
    cur = tl.load(mapping_ptr + mkey)
    if cur >= 0:
        grow = req * R + cur
        g = tl.load(gen_ptr + grow)
        s = tl.load(sptr + grow)
        if s == g:
            tl.store(dst_ptr + pid, grow)  # resident hit for this layer
            return
        # row still owned by this token; first CAS winner copies for the layer
        old = tl.atomic_cas(sptr + grow, s, g)
        tl.store(dst_ptr + pid, grow)
        if old == s:
            idx = tl.atomic_add(miss_count_ptr, 1)
            tl.store(miss_src_ptr + idx, slot)
            tl.store(miss_dst_ptr + idx, grow)
        return
    # miss: claim a row. The row claim is an atomic owner CAS — safe even when
    # ring wraparound lets two programs propose the same row. Eviction skips
    # rows whose owner is selected in THIS launch (sel bitmap): a selected
    # token has a live reader in this launch, so evicting its row would race
    # the reader's mapping/stamp reads. Selected tokens (<= TOP_K) are a tiny
    # fraction of R rows, so an evictable row is found in ~1 draw.
    step = tl.load(step_ptr)
    row = -1
    old_owner = -1
    for _ in range(64):
        if row < 0:
            off = tl.atomic_add(ring_ptr + req, 1)
            cand = (off % R).to(tl.int32)
            ot = tl.load(owner_ptr + req * R + cand)
            if ot < 0 or tl.load(sel_ptr + req * map_width + tl.where(ot >= 0, ot, 0)) != step:
                won_row = tl.atomic_cas(
                    owner_ptr + req * R + cand, ot, tok.to(tl.int32)
                )
                if won_row == ot:
                    row = cand
                    old_owner = ot
    if row < 0:
        # degenerate fallback (astronomically rare): blind draw, still atomic
        for _ in range(8):
            if row < 0:
                off = tl.atomic_add(ring_ptr + req, 1)
                cand = (off % R).to(tl.int32)
                ot = tl.load(owner_ptr + req * R + cand)
                won_row = tl.atomic_cas(
                    owner_ptr + req * R + cand, ot, tok.to(tl.int32)
                )
                if won_row == ot:
                    row = cand
                    old_owner = ot
    if row < 0:
        tl.store(dst_ptr + pid, 0)
        return
    won = tl.atomic_cas(mapping_ptr + mkey, -1, row)
    if won == -1:
        grow = req * R + row
        if old_owner >= 0:
            tl.store(mapping_ptr + req * map_width + old_owner, -1)
        gen = tl.atomic_add(gen_ptr + grow.to(tl.int64), 1) + 1
        tl.atomic_xchg(sptr + grow.to(tl.int64), gen)
        tl.store(dst_ptr + pid, grow)
        idx = tl.atomic_add(miss_count_ptr, 1)
        tl.store(miss_src_ptr + idx, slot)
        tl.store(miss_dst_ptr + idx, grow)
    else:
        # rider: T is already resident on `won`; release the claimed row
        if old_owner >= 0:
            tl.store(mapping_ptr + req * map_width + old_owner, -1)
        tl.atomic_xchg(owner_ptr + req * R + row, -1)
        grow = req * R + won
        tl.store(dst_ptr + pid, grow)
        g = tl.load(gen_ptr + grow.to(tl.int64))
        s = tl.load(sptr + grow.to(tl.int64))
        if s != g:
            old = tl.atomic_cas(sptr + grow.to(tl.int64), s, g)
            if old == s:
                idx = tl.atomic_add(miss_count_ptr, 1)
                tl.store(miss_src_ptr + idx, slot)
                tl.store(miss_dst_ptr + idx, grow)


@triton.jit
def _mark_selected_kernel(
    topk_ptr,      # [num_reqs, TOP_K] int32 token positions (-1 = none)
    reqs_ptr,      # [num_reqs] int32/int64 req_pool_idx per row
    sel_ptr,       # [num_reqs, map_width] int32 generation bitmap (out)
    step_ptr,      # [1] int32 current generation id
    map_width,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Stamp this launch's selections with the current generation id.

    Gen-bitmap eviction guard: stale entries carry older ids and read as
    unselected, so no zero-fill is needed. Graph-capture safe: fixed grid,
    no dynamic shapes, no host sync.
    """
    r = tl.program_id(0)
    req = tl.load(reqs_ptr + r).to(tl.int64)
    step = tl.load(step_ptr)
    offs = tl.arange(0, BLOCK)
    toks = tl.load(topk_ptr + r * TOP_K + offs, mask=offs < TOP_K, other=-1)
    valid = toks >= 0
    tl.store(sel_ptr + req * map_width + toks.to(tl.int64), step, mask=valid)


class QsaHostKvStaging:
    """Per-request resident slices over a host-resident QSA KV pool."""

    def __init__(self, *, runner):
        pool = runner.token_to_kv_pool
        assert getattr(pool, "qsa_token_topk", None) is not None, (
            "QsaHostKvStaging requires a QSATokenToKVPool"
        )
        assert getattr(pool.full_kv_pool, "kv_on_host", False), (
            "--qsa-host-kv set but the full-KV pool is not host-resident"
        )
        self.pool = pool
        self.req_to_token = runner.req_to_token_pool.req_to_token
        self.req_to_token_pool = runner.req_to_token_pool
        self.req_stride = self.req_to_token.stride(0)
        self.page_size = pool.page_size
        self.width = int(pool.qsa_token_topk) + int(pool.qsa_compress_ratio) - 1
        self.max_rows = int(self.req_to_token.shape[0])
        self.map_width = int(self.req_to_token.shape[1])

        r_cfg = _qsa_resident_rows()
        self.R = r_cfg if r_cfg > 0 else 20480
        full = pool.full_kv_pool
        self.layer_num = len(pool.full_attention_layer_id_mapping)
        self.head_num = full.head_num
        self.head_dim = full.head_dim
        self.v_head_dim = full.v_head_dim
        self.dtype = full.k_buffer[0].dtype  # uint8 storage
        self.logical_dtype = full.dtype      # e.g. float8_e5m2
        device = runner.device

        row_bytes = (self.head_num * self.head_dim + self.head_num * self.v_head_dim) * 1
        slice_bytes = self.max_rows * self.R * self.layer_num * row_bytes
        if slice_bytes > 2_500_000_000:
            raise ValueError(
                f"QSA resident slices need {slice_bytes/2**30:.2f} GiB device "
                f"(rows={self.max_rows} x R={self.R} x {self.layer_num} layers). "
                "Lower --max-running-requests or --qsa-kv-resident-rows."
            )

        # resident slices (per layer): [max_rows*R, head, dim]
        self.k_stash = [
            torch.empty(
                (self.max_rows * self.R, self.head_num, self.head_dim),
                dtype=self.dtype, device=device,
            )
            for _ in range(self.layer_num)
        ]
        self.v_stash = [
            torch.empty(
                (self.max_rows * self.R, self.head_num, self.v_head_dim),
                dtype=self.dtype, device=device,
            )
            for _ in range(self.layer_num)
        ]
        # bookkeeping
        self.mapping = torch.full(
            (self.max_rows, self.map_width), -1, dtype=torch.int32, device=device
        )
        self.row_owner = torch.full(
            (self.max_rows, self.R), -1, dtype=torch.int32, device=device
        )
        self.ring = torch.zeros(self.max_rows, dtype=torch.int64, device=device)
        # generation bitmap: sel_bitmap[req, tok] == step_buf means "selected
        # in the current launch". Eviction must never touch a row whose owner
        # is being resolved by a concurrent program in this launch (that
        # reader would race the eviction's mapping/stamp writes). Stale
        # entries carry older step ids, so no zero-fill is needed and the
        # whole path stays CUDA-graph-capture safe (no dynamic indexing).
        self.sel_bitmap = torch.zeros(
            (self.max_rows, self.map_width), dtype=torch.int32, device=device
        )
        self.step_buf = torch.zeros(1, dtype=torch.int32, device=device)
        self.gen = torch.zeros(self.max_rows * self.R, dtype=torch.int32, device=device)
        self.stamp = torch.zeros(
            self.layer_num, self.max_rows * self.R, dtype=torch.int32, device=device
        )
        # per-call scratch (single stream, sequential layer calls)
        cap = self.max_rows * self.width * 4 + 4096
        self.dst = torch.zeros(cap, dtype=torch.int32, device=device)
        self.miss_src = torch.zeros(cap, dtype=torch.int64, device=device)
        self.miss_dst = torch.zeros(cap, dtype=torch.int64, device=device)
        self.miss_count = torch.zeros(1, dtype=torch.int32, device=device)
        self.k_item_bytes = self.head_num * self.head_dim * self.dtype.itemsize
        self.v_item_bytes = self.head_num * self.v_head_dim * self.dtype.itemsize

        # host pointer bindings per local layer
        k_bindings, v_bindings = [], []
        for layer_id in pool.full_attention_layer_id_mapping:
            local = pool._transfer_full_attention_id(layer_id)
            k_bindings.append(
                _host_ref_strides_bytes(
                    full.k_buffer[local],
                    page_size=self.page_size,
                    min_row_bytes=self.k_item_bytes,
                )
            )
            v_bindings.append(
                _host_ref_strides_bytes(
                    full.v_buffer[local],
                    page_size=self.page_size,
                    min_row_bytes=self.v_item_bytes,
                )
            )
        self.k_bindings = torch.tensor(k_bindings, dtype=torch.int64, device=device).contiguous()
        self.v_bindings = torch.tensor(v_bindings, dtype=torch.int64, device=device).contiguous()

        # clear a request row's bookkeeping when the pool reassigns it
        try:
            runner.req_to_token_pool.register_on_alloc_rows(self._on_rows_alloc)
        except Exception:
            pass

        self.device = device
        # Fixed prefill union-gather staging (HOST_KV_DESIGN decision k:
        # fixed-size, never dynamic). Row 0 is a permanent zero sentinel.
        # Sized to the MAX CONTEXT LENGTH (req_to_token row width = the hard
        # per-request seq_len bound), NOT the pool capacity: a prefill batch's
        # packed span is sum(seq_lens), which the scheduler admission rule
        # (decision k) bounds to this size. Sizing to the pool capacity would
        # waste (4M pool, 1M context -> 2GB instead of 512MB) and still need
        # the admission rule, since multi-request batches replicate prefixes.
        self.capacity_rows = self.map_width + int(self.page_size)
        self.prefill_gather = PrefillUnionGather(
            staging=self, max_batch=self.max_rows, seq_width=self.map_width
        )

    def _on_rows_alloc(self, rows: list) -> None:
        if not rows:
            return
        idx = torch.tensor(sorted(set(int(x) for x in rows)), dtype=torch.int64, device=self.mapping.device)
        self.mapping[idx] = -1
        self.row_owner[idx] = -1
        self.ring[idx] = 0

    # -- backend buffer API -------------------------------------------------
    def prepare_decode_rows(self, num_rows: int) -> None:
        pass

    def indexer_page_table(self, *, req_pool_indices, num_pages: int):
        full_page = self.page_size
        tokens = self.req_to_token[
            req_pool_indices.long(), : num_pages * full_page : full_page
        ]
        return (tokens.long() // full_page).clamp_min(0).to(torch.int32)

    def swap_in_selected_pages(
        self, req_pool_indices, compressed_seq_lens, top_k_result, layer_id
    ):
        del compressed_seq_lens
        num_reqs = int(req_pool_indices.shape[0])
        assert top_k_result.shape == (num_reqs, self.width)
        n_occ = num_reqs * self.width
        local = self.pool._transfer_full_attention_id(layer_id)

        capturing = torch.cuda.is_current_stream_capturing()
        # [DIAG-dump] capture-phase input dump for standalone repro
        if os.environ.get('QSA_DUMP') == '1' and num_reqs >= 12:
            try:
                os.makedirs('/tmp/qsa_dump', exist_ok=True)
                with open('/tmp/qsa_dump/log.txt', 'a') as _f:
                    _f.write('capturing=%s nr=%d n_occ=%d layer=%d rows=%d w=%d mw=%d R=%d\n' % (
                        capturing, num_reqs, n_occ, local, self.max_rows, self.width, self.map_width, self.R))
                if (not capturing) and local == 0 and not os.path.exists('/tmp/qsa_dump/inputs.pt'):
                    torch.save({
                        'topk': top_k_result.detach().cpu(),
                        'req_pool_indices': req_pool_indices.detach().cpu(),
                        'req_to_token': self.req_to_token.detach().cpu(),
                        'mapping': self.mapping.detach().cpu(),
                        'row_owner': self.row_owner.detach().cpu(),
                        'ring': self.ring.detach().cpu(),
                        'gen': self.gen.detach().cpu(),
                        'stamp': self.stamp.detach().cpu(),
                        'sel_bitmap': self.sel_bitmap.detach().cpu(),
                        'step_buf': self.step_buf.detach().cpu(),
                        'meta': {'max_rows': self.max_rows, 'width': self.width, 'map_width': self.map_width,
                                 'R': self.R, 'num_reqs': num_reqs, 'layer': local, 'r2t_stride': self.req_stride},
                    }, '/tmp/qsa_dump/inputs.pt')
            except Exception as _e:
                with open('/tmp/qsa_dump/log.txt', 'a') as _f:
                    _f.write('dump_err=%r\n' % (_e,))
        if os.environ.get("QSA_HOST_KV_BOUNDS_CHECK") == "1" and not capturing:
            tk_min, tk_max = int(top_k_result.min()), int(top_k_result.max())
            rq_min, rq_max = int(req_pool_indices.min()), int(req_pool_indices.max())
            if tk_min < -1 or tk_max >= self.map_width:
                raise RuntimeError(
                    f"[bounds] topk out of range [{tk_min},{tk_max}] "
                    f"map_width={self.map_width} layer={layer_id}"
                )
            if rq_min < 0 or rq_max >= self.max_rows:
                raise RuntimeError(
                    f"[bounds] req out of range [{rq_min},{rq_max}] "
                    f"max_rows={self.max_rows} layer={layer_id}"
                )

        self.miss_count.zero_()
        # stamp this launch's selections (gen-bitmap eviction guard)
        self.step_buf.add_(1)
        topk_flat = top_k_result.contiguous()
        _mark_selected_kernel[(num_reqs,)](
            topk_flat,
            req_pool_indices,
            self.sel_bitmap,
            self.step_buf,
            self.map_width,
            TOP_K=self.width,
            BLOCK=triton.next_power_of_2(self.width),
        )
        _resolve_resident_kernel[(n_occ,)](
            topk_flat.reshape(-1),
            req_pool_indices,
            self.req_to_token,
            self.req_stride,
            self.mapping,
            self.map_width,
            self.row_owner,
            self.ring,
            self.gen,
            self.stamp,
            self.sel_bitmap,
            self.step_buf,
            self.dst,
            self.miss_src,
            self.miss_dst,
            self.miss_count,
            R=self.R,
            TOP_K=self.width,
            LAYER=local,
            STAMP_LAYER_STRIDE=self.max_rows * self.R,
        )
        n_miss_cap = n_occ
        _copy_planned_misses_kv_u8_kernel[(n_miss_cap,)](
            self.miss_src,
            self.miss_dst,
            self.miss_count,
            self.k_bindings[local],
            self.v_bindings[local],
            self.k_stash[local].view(torch.uint8),
            int(self.k_stash[local].view(torch.uint8).stride(0)),
            self.v_stash[local].view(torch.uint8),
            int(self.v_stash[local].view(torch.uint8).stride(0)),
            self.k_stash[local].view(torch.uint8),
            int(self.k_stash[local].view(torch.uint8).stride(0)),
            self.v_stash[local].view(torch.uint8),
            int(self.v_stash[local].view(torch.uint8).stride(0)),
            PAGE_SIZE=self.page_size,
            k_item_bytes=self.k_item_bytes,
            v_item_bytes=self.v_item_bytes,
            BLOCK_BYTES=1024,
        )
        if os.environ.get("QSA_HOST_KV_BOUNDS_CHECK") == "1" and not capturing:
            torch.cuda.synchronize()
            mc = int(self.miss_count[0])
            if mc > n_occ:
                raise RuntimeError(f"[bounds] miss_count {mc} > n_occ {n_occ}")
            if mc > 0:
                ms = self.miss_src[:mc]
                md = self.miss_dst[:mc]
                ms_min, ms_max = int(ms.min()), int(ms.max())
                md_min, md_max = int(md.min()), int(md.max())
                if ms_min < 0 or ms_max >= self.pool.full_kv_pool.size + self.page_size:
                    raise RuntimeError(
                        f"[bounds] miss_src [{ms_min},{ms_max}] pool_cap="
                        f"{self.pool.full_kv_pool.size} layer={layer_id}"
                    )
                if md_min < 0 or md_max >= self.max_rows * self.R:
                    raise RuntimeError(
                        f"[bounds] miss_dst [{md_min},{md_max}] rows="
                        f"{self.max_rows * self.R} layer={layer_id}"
                    )
            dg = self.dst[:n_occ]
            dg_min, dg_max = int(dg.min()), int(dg.max())
            if dg_min < 0 or dg_max >= self.max_rows * self.R:
                raise RuntimeError(
                    f"[bounds] dst [{dg_min},{dg_max}] rows={self.max_rows * self.R} "
                    f"layer={layer_id}"
                )
        if _DEBUG and os.environ.get("QSA_HOST_KV_DEBUG") == "1":
            self._debug_stats(local, num_reqs)
        return self.dst[: n_occ].reshape(num_reqs, self.width)

    def _debug_stats(self, local, num_reqs):
        if getattr(self, "_dbg_n", 0) >= 3:
            return
        self._dbg_n = getattr(self, "_dbg_n", 0) + 1
        n_miss = int(self.miss_count[0])
        hits = num_reqs * self.width - n_miss
        print(
            f"[qsa_host_kv] layer={local} occ={num_reqs * self.width} "
            f"miss={n_miss} hit_rate={hits / max(1, num_reqs * self.width):.3f}",
            flush=True,
        )

    def decode_kv_buffers(self, layer_id: Optional[int] = None):
        local = self.pool._transfer_full_attention_id(layer_id)
        return (
            self.k_stash[local].view(self.logical_dtype),
            self.v_stash[local].view(self.logical_dtype),
        )

    def prefill_bindings(self, layer_id: int):
        """(k_bind, v_bind) device int64[3] pointer tables for host rows."""
        local = self.pool._transfer_full_attention_id(layer_id)
        return self.k_bindings[local], self.v_bindings[local]


def maybe_build_qsa_host_staging(runner):
    from sglang.srt.mem_cache.host_kv import qsa_host_kv_tokens

    if qsa_host_kv_tokens() <= 0:
        return None
    pool = getattr(runner, "token_to_kv_pool", None)
    if pool is None or getattr(pool, "qsa_token_topk", None) is None:
        return None
    if not getattr(getattr(pool, "full_kv_pool", None), "kv_on_host", False):
        return None
    return QsaHostKvStaging(runner=runner)


# ---------------------------------------------------------------------------
# Prefill union gather (HOST_KV_DESIGN.md step 3, fixed-staging variant)
#
# The device-pool pack kernel gathers EVERY row of every request's full
# sequence; with the pool in host RAM that is a PCIe storm. Instead, per
# prefill forward and per layer:
#   1. page-union bitmap from topk_indices (the only rows attention reads)
#   2. union gather kernel: host rows (pointer table) -> FIXED uint8 staging
#      (C+1 rows; row 0 = permanent zero sentinel), per-request segments
#   3. remap table [BS, seq_width] int32: token position -> staging row
#      (non-union positions -> sentinel 0)
#   4. the EXISTING pack_qsa_prefill_kv runs unmodified with
#      req_to_token:=remap and k/v:=staging dtype views — zero changes
#      downstream (cu_k / indices / attention kernel all untouched)
# ---------------------------------------------------------------------------


@triton.jit
def _union_gather_kernel(
    k_bind,           # device int64[3]: (base, page_stride, tok_stride), u8 rows
    v_bind,
    r2t_ptr,          # req_to_token [rows, width]
    r2t_stride,
    req_indices,      # [BS] batch row -> req_pool_idx
    stg_k,            # device uint8 [C+1, HEADS, DIM]
    stg_v,
    bitmap,           # int8 [BS, max_pages]
    seg_start,        # int32 [BS] staging row start per batch row
    page_off,         # int32 [BS, max_pages] exclusive per-request page cumsum
    max_pages,
    PAGE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    b = tl.program_id(0)
    page = tl.program_id(1)
    hit = tl.load(bitmap + b * max_pages + page)
    if hit == 0:
        return
    req = tl.load(req_indices + b).to(tl.int64)
    dst_row0 = tl.load(seg_start + b) + tl.load(page_off + b * max_pages + page) * PAGE
    kb = tl.load(k_bind + 0).to(tl.uint64)
    ks = tl.load(k_bind + 2).to(tl.int64)
    vb = tl.load(v_bind + 0).to(tl.uint64)
    vs = tl.load(v_bind + 2).to(tl.int64)
    offs = tl.arange(0, ROW_BYTES)
    rows = tl.arange(0, PAGE)
    # 2D block gather: load the whole page's slots, then K and V as [PAGE,
    # ROW_BYTES] blocks. Issues all PAGE row reads as one block op (memory-level
    # parallelism) instead of a serial per-row loop -- contiguous slots coalesce
    # into page-sized PCIe bursts; scattered slots still pipeline concurrently.
    pos = page * PAGE + rows
    slots = tl.load(r2t_ptr + req * r2t_stride + pos).to(tl.int64)
    valid = slots >= 0
    safe = tl.where(valid, slots, 0)
    ksrc = (kb + safe.to(tl.uint64) * ks).to(tl.pointer_type(tl.uint8))
    vsrc = (vb + safe.to(tl.uint64) * vs).to(tl.pointer_type(tl.uint8))
    kvals = tl.load(ksrc[:, None] + offs[None, :], mask=valid[:, None], other=0)
    vvals = tl.load(vsrc[:, None] + offs[None, :], mask=valid[:, None], other=0)
    dst_rows = (dst_row0 + rows).to(tl.int64)
    tl.store(
        stg_k + dst_rows[:, None] * ROW_BYTES + offs[None, :], kvals
    )
    tl.store(
        stg_v + dst_rows[:, None] * ROW_BYTES + offs[None, :], vvals
    )


@triton.jit
def _full_copy_kernel(
    k_bind,           # device int64[3]: (base, page_stride, tok_stride), u8 rows
    v_bind,
    r2t_ptr,          # req_to_token [rows, width]
    r2t_stride,
    req_indices,      # [BS] batch row -> req_pool_idx
    stg_k,            # device uint8 [C+1, ROW_BYTES]
    stg_v,
    seg_start,        # int32 [BS] staging row start per batch row
    lens,             # int32 [BS] token count per batch row
    PAGE: tl.constexpr,
    ROW_BYTES: tl.constexpr,
):
    # Sequential full-range copy: every token of every request lands in
    # staging at its identity offset (seg_start[b] + pos). No top-k input, so
    # the caller can issue it before the indexer runs. Reads follow logical
    # order, which coalesces into page-sized PCIe bursts when the pool slots
    # are page-allocated in order.
    b = tl.program_id(0)
    page = tl.program_id(1)
    req = tl.load(req_indices + b).to(tl.int64)
    dst_row0 = tl.load(seg_start + b) + page * PAGE
    n = tl.load(lens + b)
    kb = tl.load(k_bind + 0).to(tl.uint64)
    ks = tl.load(k_bind + 2).to(tl.int64)
    vb = tl.load(v_bind + 0).to(tl.uint64)
    vs = tl.load(v_bind + 2).to(tl.int64)
    offs = tl.arange(0, ROW_BYTES)
    rows = tl.arange(0, PAGE)
    pos = page * PAGE + rows
    # Mask the tail of the last partial page: those staging rows belong to
    # the next request's segment.
    in_range = pos < n
    slots = tl.load(r2t_ptr + req * r2t_stride + pos, mask=in_range, other=-1).to(tl.int64)
    valid = slots >= 0
    safe = tl.where(valid, slots, 0)
    ksrc = (kb + safe.to(tl.uint64) * ks).to(tl.pointer_type(tl.uint8))
    vsrc = (vb + safe.to(tl.uint64) * vs).to(tl.pointer_type(tl.uint8))
    kvals = tl.load(ksrc[:, None] + offs[None, :], mask=valid[:, None], other=0)
    vvals = tl.load(vsrc[:, None] + offs[None, :], mask=valid[:, None], other=0)
    dst_rows = (dst_row0 + rows).to(tl.int64)
    tl.store(
        stg_k + dst_rows[:, None] * ROW_BYTES + offs[None, :], kvals,
        mask=in_range[:, None],
    )
    tl.store(
        stg_v + dst_rows[:, None] * ROW_BYTES + offs[None, :], vvals,
        mask=in_range[:, None],
    )


@triton.jit
def _qsa_identity_remap_kernel(
    remap_ptr,      # int32 [max_batch, map_width]
    seg_start_ptr,  # int32 [bs]
    lens_ptr,       # int32 [bs]
    map_width,
    BLOCK: tl.constexpr,
):
    """Graph-safe identity remap fill for the full-copy prefetch: remap[b, c]
    = seg_start[b] + c for c < lens[b], else untouched (pre-zeroed). Fixed
    grid, device-side lens, no host scalars."""
    b = tl.program_id(0)
    cb = tl.program_id(1)
    n = tl.load(lens_ptr + b)
    seg = tl.load(seg_start_ptr + b).to(tl.int64)
    cols = cb * BLOCK + tl.arange(0, BLOCK)
    mask = cols < n
    tl.store(
        remap_ptr + b.to(tl.int64) * map_width + cols,
        (seg + cols).to(tl.int32),
        mask=mask,
    )


class PrefillUnionGather:
    """Fixed-staging page-union gather for host-resident QSA KV pools.

    Staging: [C+1, heads, dim] uint8 per K and V (C = pool size; row 0 is a
    permanent zero sentinel). Remap: [max_batch, seq_width] int32.
    Invariant: union rows per forward <= C (allocator bounds sum(seq_lens)
    <= C), so segments always fit.
    """

    def __init__(self, *, staging: "QsaHostKvStaging", max_batch: int, seq_width: int):
        self.st = staging
        capacity = staging.capacity_rows + 1
        row_bytes = staging.head_num * staging.head_dim
        assert staging.v_head_dim == staging.head_dim
        self.row_bytes = row_bytes
        self.stg_k = torch.zeros(
            (capacity, staging.head_num, staging.head_dim),
            dtype=torch.uint8, device=staging.device,
        )
        self.stg_v = torch.zeros(
            (capacity, staging.head_num, staging.v_head_dim),
            dtype=torch.uint8, device=staging.device,
        )
        self.remap = torch.zeros((max_batch, seq_width), dtype=torch.int32, device=staging.device)
        self._arange_page = None

    def gather(self, layer_id, topk_indices, cu_seqlens_q, sequence_lens, req_indices):
        """Returns (remap_table, staging_k_view, staging_v_view, cu-independent)."""
        st = self.st
        device = st.device
        bs = int(req_indices.numel())
        max_k = int(max(sequence_lens)) if len(sequence_lens) else 1
        page = st.page_size
        max_pages = max_k // page + 1

        rows = int(topk_indices.shape[0])
        row_batch = torch.searchsorted(
            cu_seqlens_q[1:], torch.arange(rows, device=device), right=True
        ).to(torch.int64)
        tok = topk_indices
        valid_t = tok >= 0
        pages = (tok // page).clamp(min=0).to(torch.int32)
        bitmap = torch.zeros((bs, max_pages), dtype=torch.int8, device=device)
        keys = row_batch[:, None] * max_pages + pages
        bitmap.view(-1)[keys[valid_t]] = 1

        bitmap_i = bitmap.to(torch.int32)
        page_off = torch.cumsum(bitmap_i, dim=1) - bitmap_i
        counts = bitmap_i.sum(dim=1) * page  # segment sizes in ROWS, not pages
        seg_start = (1 + torch.cumsum(counts, dim=0) - counts).to(torch.int32)

        # remap: sentinel 0 everywhere, then scatter union positions
        self.remap.fill_(0)
        bi, pi = torch.nonzero(bitmap, as_tuple=True)
        if bi.numel():
            o = torch.arange(page, device=device)
            dest = (
                seg_start[bi, None] + page_off[bi, pi, None] * page + o[None, :]
            ).reshape(-1).to(torch.int32)
            src_pos = (pi[:, None] * page + o[None, :]).reshape(-1)
            flat = bi.repeat_interleave(page).to(torch.int64) * self.remap.stride(0) + src_pos
            self.remap.view(-1)[flat] = dest

        k_bind, v_bind = st.prefill_bindings(layer_id)
        _union_gather_kernel[(bs, max_pages)](
            k_bind,
            v_bind,
            st.req_to_token,
            st.req_stride,
            req_indices,
            self.stg_k,
            self.stg_v,
            bitmap,
            seg_start,
            page_off,
            max_pages,
            PAGE=page,
            ROW_BYTES=self.row_bytes,
        )
        return (
            self.remap,
            self.stg_k.view(st.logical_dtype),
            self.stg_v.view(st.logical_dtype),
        )

    def prefetch_full(self, layer_id, sequence_lens, req_indices, stream):
        """Sequential full-range host->device copy on ``stream``, no top-k input.

        Request i's tokens [0, len_i) land in staging rows
        [seg_start_i, seg_start_i + len_i) with seg_start_i = 1 + cumsum(len)
        - len (row 0 stays the zero sentinel), so the remap is the identity
        offset and pack_qsa_prefill_kv consumes the staging views unchanged.
        Wide chunks select (nearly) every page anyway, so copying everything
        sequentially reads PCIe at the sequential rate and -- the point --
        can be issued before the indexer runs, overlapping it.
        """
        st = self.st
        device = st.device
        bs = int(req_indices.numel())
        if _QSA_GRAPH_CAPTURE:
            # Graph-safe form: device-side lens (no pageable H2D), fixed
            # grids, no host scalars / dynamic shapes. ``sequence_lens`` must
            # be a device tensor (the caller passes forward_batch.seq_lens).
            lens = sequence_lens.to(torch.int32)
            seg_start = (
                1 + torch.cumsum(lens.to(torch.int64), 0) - lens.to(torch.int64)
            ).to(torch.int32)
            self.remap.fill_(0)
            _qsa_identity_remap_kernel[(bs, triton.cdiv(st.map_width, 1024))](
                self.remap,
                seg_start,
                lens,
                st.map_width,
                BLOCK=1024,
            )
            k_bind, v_bind = st.prefill_bindings(layer_id)
            page = st.page_size
            max_pages = st.map_width // page + 2
            with torch.cuda.stream(stream):
                _full_copy_kernel[(bs, max_pages)](
                    k_bind,
                    v_bind,
                    st.req_to_token,
                    st.req_stride,
                    req_indices,
                    self.stg_k,
                    self.stg_v,
                    seg_start,
                    lens,
                    PAGE=page,
                    ROW_BYTES=self.row_bytes,
                )
            return (
                self.remap,
                self.stg_k.view(st.logical_dtype),
                self.stg_v.view(st.logical_dtype),
            )
        lens = torch.tensor(sequence_lens, dtype=torch.int32, device=device)
        seg_start = (
            1 + torch.cumsum(lens.to(torch.int64), 0) - lens.to(torch.int64)
        ).to(torch.int32)
        max_len = int(max(sequence_lens)) if len(sequence_lens) else 0
        self.remap.fill_(0)
        if bs and max_len:
            cols = torch.arange(max_len, device=device)
            self.remap[:bs, :max_len] = (
                seg_start[:bs].to(torch.int64)[:, None] + cols[None, :]
            ).to(torch.int32)
        k_bind, v_bind = st.prefill_bindings(layer_id)
        page = st.page_size
        max_pages = (max_len + page - 1) // page if max_len else 1
        with torch.cuda.stream(stream):
            _full_copy_kernel[(bs, max_pages)](
                k_bind,
                v_bind,
                st.req_to_token,
                st.req_stride,
                req_indices,
                self.stg_k,
                self.stg_v,
                seg_start,
                lens,
                PAGE=page,
                ROW_BYTES=self.row_bytes,
            )
        return (
            self.remap,
            self.stg_k.view(st.logical_dtype),
            self.stg_v.view(st.logical_dtype),
        )

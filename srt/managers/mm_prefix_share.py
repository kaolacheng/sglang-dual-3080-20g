"""Multimodal KV prefix sharing backport (upstream sglang PR #54426 semantics).

When every media span of a request carries the full four-sentinel cycle derived
from the item's 32-byte identity, the padded prompt tokens already tell the
radix tree the media apart, so the request can keep the caller's plain cache
salt and share its text prefix with requests carrying different media.
Anything else falls back to the 1.0.0 full-media namespace.

Gated by SGLANG_MM_PREFIX_SHARE=1 (default off = byte-identical 1.0.0 behavior).
Ported verbatim from upstream main srt/managers/req_types.py
(media_kv_namespace_identities / _padding_binds_item).
"""

from __future__ import annotations

import logging
import os
from array import array
from typing import Optional, Sequence, Tuple

import numpy as np

from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, _compute_pad_values

logger = logging.getLogger(__name__)


def mm_prefix_share_enabled() -> bool:
    return os.environ.get("SGLANG_MM_PREFIX_SHARE", "0") == "1"


def _padding_binds_item(*, ids: np.ndarray, item) -> bool:
    if not isinstance(item.identity, bytes) or len(item.identity) != 32:
        return False
    # Recomputed from the identity, so scalar or overridden padding never binds.
    cycle = np.asarray(_compute_pad_values(item.cache_key), dtype=np.int64)
    for start, end in item.offsets:
        length = end - start + 1
        # A shorter span holds less than the full 248-bit sentinel cycle.
        if length < cycle.size:
            return False
        tail_len = length % cycle.size
        tail = ids[end + 1 - tail_len : end + 1]
        cycles = ids[start : end + 1 - tail_len].reshape(-1, cycle.size)
        if not ((cycles == cycle).all() and (tail == cycle[:tail_len]).all()):
            return False
    return True


def media_kv_namespace_identities(
    *,
    input_ids: Optional[Sequence[int]],
    mm_items: Sequence,
) -> Optional[Tuple[bytes, ...]]:
    """Identities the KV namespace must name because the padded prompt does not.

    The longest run of trailing items is left out when each of their spans holds
    a full cycle of the sentinels derived from that item's identity, every span
    lies after all leading items, and no other sentinel id follows the leading
    items. Requests in one namespace then share their leading media, and tokens
    alone tell the trailing media apart. None means the prompt needs no
    namespace; () means it holds sentinel ids that belong to no item.
    """
    all_identities = tuple(item.cache_key for item in mm_items)
    if input_ids is None:
        return all_identities or None
    ids = (
        np.frombuffer(input_ids, dtype=np.int64)
        if isinstance(input_ids, array) and input_ids.typecode == "q"
        else np.asarray(input_ids, dtype=np.int64)
    )
    if not mm_items:
        has_sentinel = ids.size > 0 and int(ids.max()) >= MM_PAD_SHIFT_VALUE
        return () if has_sentinel else None

    # Reject malformed, overlapping and reordered spans before slicing the
    # actual prompt. Even two identical items must not own the same sentinel.
    cursor = 0
    unowned = ids >= MM_PAD_SHIFT_VALUE
    for item in mm_items:
        if not isinstance(item.offsets, (tuple, list)) or not item.offsets:
            return all_identities
        for offset in item.offsets:
            if not isinstance(offset, (tuple, list)) or len(offset) != 2:
                return all_identities
            start, end = offset
            if (
                type(start) is not int
                or type(end) is not int
                or not cursor <= start <= end < ids.size
            ):
                return all_identities
            unowned[start : end + 1] = False
            cursor = end + 1
    if unowned.any():
        return all_identities

    num_leading = len(mm_items)
    for item in reversed(mm_items):
        if not _padding_binds_item(ids=ids, item=item):
            break
        num_leading -= 1
    return all_identities[:num_leading] or None
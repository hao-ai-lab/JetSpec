"""Device-side outcome selection at the head of a chain round's first segment (draft_prelaunch_device).

The verifier pushes each outcome envelope into one of three fixed slots on the draft GPU
(wire/pair_transport.py, slot = command id mod 3). Without the setting, the draft host copies
that slot into the captured envelope and uploads the host-decoded control words before it
launches segment A. With it, the captured A and A_inc graphs start with one device op
instead: gather the slot named by a device word into the envelope (one index_select).

The host writes the slot index and the outcome-free control words before the outcome arrives.
Once it has chosen the branch, it stores the host-decoded L in a host-mapped pinned word (one per
slot) and launches A; A's second op reads that word through its device pointer into the control
L word (draft/prelaunch_device.py). The control L is never taken from the packet, so A's intake
still compares the host's L with the packet's and flags a mismatch before publication.
"""
from __future__ import annotations

import torch


def slot_table(slots, envelope_bytes: int):
    """The three pushed slots as one (3, words) view, or a decline reason."""
    if len(slots) != 3:
        return None, "slot_count"
    first = slots[0]
    if first.dtype != torch.uint8 or any(slot.dtype != torch.uint8 or slot.numel() != envelope_bytes
                                         or slot.device != first.device for slot in slots):
        return None, "slot_layout"
    base = first.data_ptr()
    storage = first.untyped_storage().data_ptr()
    if any(slot.data_ptr() != base + index * envelope_bytes
           or slot.untyped_storage().data_ptr() != storage for index, slot in enumerate(slots)):
        return None, "slots_not_contiguous"
    table = first.as_strided((3, envelope_bytes), (envelope_bytes, 1))
    if envelope_bytes % 8 == 0 and base % 8 == 0:
        table = table.view(torch.int64)  # 8x fewer gather elements, same bytes
    return table, None


def envelope_rows(envelope: torch.Tensor, table: torch.Tensor):
    """The envelope as one row of the table's dtype, or None if it cannot alias that way."""
    if envelope.dtype != torch.uint8 or not envelope.is_contiguous():
        return None
    if table.dtype == torch.int64:
        if envelope.data_ptr() % 8:
            return None
        envelope = envelope.view(torch.int64)
    if envelope.numel() != table.shape[1]:
        return None
    return envelope.view(1, -1)


def select_outcome(table: torch.Tensor, index: torch.Tensor, rows: torch.Tensor) -> None:
    """Copy slot ``index`` into the envelope rows."""
    torch.index_select(table, 0, index, out=rows)


def select_length(lengths: torch.Tensor, index: torch.Tensor, control_L: torch.Tensor) -> None:
    """Copy the host-decoded L of slot ``index`` from the host-mapped words into the control L word."""
    torch.index_select(lengths, 0, index, out=control_L)

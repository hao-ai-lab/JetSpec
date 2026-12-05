"""Draft host trim for the served chain (engine.engine_settings.draft_trim_host).

Every chain round prints its records (CHAIN_ROUND, CHAIN_HANDOFF_*, W320_DEADLINE,
the MAILBOX_ID traces) with one ``json.dumps`` and one flushed write each. Those
writes sit on the draft host's round path: before the next round's P launch, or
between the P publish and the next inbox poll. With the trim on, the lines are
held in memory and written after the request's last round, with the same text and
order. The launcher parses whole lines from a pipe that other ranks also write, so
the held lines are written in chunks of whole lines that each fit one atomic pipe
write. ``engine.engine_settings.draft_trim_host_profile`` adds host stamps
(DRAFT_HOST_STAMPS) that are always held to the request end.
"""

import json
import sys
import time
from typing import NamedTuple

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

# Linux PIPE_BUF: a pipe write of at most this many bytes is never interleaved.
PIPE_ATOMIC_BYTES = 4096


class StoreStamp(NamedTuple):
    perf_ns: int
    monotonic_ns: int


class StoreCompletion:
    """The send fills this slot only after its store call returns successfully."""

    __slots__ = ("_stamp",)

    def __init__(self):
        self._stamp = None

    def mark_stored(self, perf_ns: int) -> None:
        self._stamp = StoreStamp(perf_ns, time.monotonic_ns())

    def stamp(self, wait=None) -> StoreStamp | None:
        if self._stamp is None and wait is not None:
            wait()
        return self._stamp


class ChainRoundLines:
    """Print a chain round's lines now, or hold them until ``write``."""

    __slots__ = ("hold", "_held")

    def __init__(self, *, hold=False):
        self.hold = bool(hold)
        self._held = []

    def record(self, prefix, payload):
        """Encode a payload or a zero-argument payload factory, at ``write`` if held."""
        if self.hold:
            self._held.append((prefix, payload))
        else:
            if callable(payload):
                payload = payload()
            write_log_line(prefix + json.dumps(payload))

    def line(self, text):
        if self.hold:
            self._held.append((text, None))
        else:
            write_log_line(text)

    def __len__(self):
        return len(self._held)

    def render(self):
        """Return and clear the held lines as the text ``print`` would have written."""
        held, self._held = self._held, []
        return [(prefix if payload is None else
                 prefix + json.dumps(payload() if callable(payload) else payload)) + "\n"
                for prefix, payload in held]

    def write(self, stream=None):
        lines = self.render()
        if not lines:
            return
        stream = sys.stdout if stream is None else stream
        chunk, size = [], 0
        for text in lines:
            length = len(text.encode())
            if chunk and size + length > PIPE_ATOMIC_BYTES:
                stream.write("".join(chunk))
                stream.flush()
                chunk, size = [], 0
            chunk.append(text)
            size += length
        stream.write("".join(chunk))
        stream.flush()


def round_lines(owner, run_config, setting):
    """The rank's sink: one per rank, so a line held at a request's end is never lost."""
    hold = setting(run_config, 'engine.engine_settings.draft_trim_host', '0') == '1'
    lines = getattr(owner, "_chain_round_lines", None)
    if lines is None or lines.hold != hold:
        if lines is not None:
            lines.write()
        lines = owner._chain_round_lines = ChainRoundLines(hold=hold)
    return lines


def engaged_line(*, prewarmed, wait_lean, noev, cuda, wait_ring, miss_redraft, fence_free,
                 bucket_ahead=False):
    """The once-per-rank TRIM_ENGAGED record: engaged sites, and each decline with its reason.

    The trim is host-only, so it removes no launches (count=0). A declined site
    keeps its untrimmed path; nothing raises.
    """
    sites = ["round_lines", "publish_settings", "chain_key", "fixed_choice"]
    declined = []
    (sites.append("cover") if prewarmed else declined.append("cover:graph_not_prewarmed"))
    reason = (None if wait_lean and not noev and cuda and wait_ring else
              "chain_wait_lean_off" if not wait_lean else "draft_fuse_noev" if noev else
              "no_cuda" if not cuda else "graph_without_ring")
    (sites.append("wait_events") if reason is None else declined.append("wait_events:" + reason))
    (sites.append("key_snapshot") if miss_redraft
     else declined.append("key_snapshot:chain_miss_redraft_off"))
    (sites.append("early_key_check") if fence_free and wait_lean
     else declined.append("early_key_check:chain_fence_free_off"))
    # The next hit round's wait plan is bound in the replay hook (round 2).
    (sites.append("wait_plan_ahead") if wait_lean and bucket_ahead
     else declined.append("wait_plan_ahead:" + ("chain_wait_lean_off" if not wait_lean
                                                else "chain_bucket_ahead_off")))
    return (f"TRIM_ENGAGED setting=draft_trim_host sites={','.join(sites)} count=0 "
            f"host_sites={len(sites)}" + (f" declined={','.join(declined)}" if declined else ""))


def host_fast_engaged_line(*, prelaunched: bool, async_publish: bool, split_sync: bool,
                           defer_release: bool, tight_loop: bool,
                           overlap_publish: bool = False) -> str:
    """The TRIM_ENGAGED record for the current draft_host_fast sites."""
    sites = []
    declined = []
    (sites.append("immediate_launch") if prelaunched
     else declined.append("immediate_launch:preconditions_unmet"))
    (sites.append("async_publish") if async_publish
     else declined.append("async_publish:no_cloneable_store"))
    (sites.append("split_p_sync") if split_sync
     else declined.append("split_p_sync:preconditions_unmet"))
    (sites.append("defer_slot_release") if defer_release
     else declined.append("defer_slot_release:draft_prelaunch_device_off"))
    (sites.append("overlap_publish") if overlap_publish
     else declined.append("overlap_publish:preconditions_unmet"))
    if tight_loop:
        sites.extend(("fast_snapshot", "tight_loop"))
    return (f"TRIM_ENGAGED setting=draft_host_fast sites={','.join(sites)} count=0 "
            f"host_sites={len(sites)}" + (f" declined={','.join(declined)}" if declined else ""))

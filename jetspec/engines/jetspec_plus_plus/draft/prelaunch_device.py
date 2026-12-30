"""Launch a hit round's first chain segment before the host handles the outcome
(engine.engine_settings.draft_prelaunch_device, default off).

Without the setting, a prepared hit round does this on the host between the outcome's
arrival and segment A's launch: it stages the packet mirror, copies the pushed slot into the
captured envelope, records the copy event, and fills and uploads the control words
(round, control round, L, AFTER_MISS, J_round). Only L depends on the outcome.

With the setting, the captured A and A_inc graphs read the pushed slot from device memory
(kernels/chain/outcome_select.py): they gather the slot that a sixth control word names. The
outcome-free control words and the slot are uploaded when the hit plan is bound, before the
outcome arrives. After the outcome arrives, the host decodes it and chooses the branch as
before, stores its decoded L in a host-mapped pinned word, launches A, and only then stages
the mirror and records the copy event: no CUDA call sits between the outcome's arrival and
A's launch. The mirror copy runs on its own stream, so chain_post_lean's sync on it does not
wait for A; the copy event there also waits for A, and the round releases the slot
after its publish sync, when that event has run, instead of in the replay hook while A runs (a
round that raises before that sync releases it as it raises).
A's second op reads that word through its device pointer into the control L word,
so A's intake compares the host's L with the gathered packet's L, as without the setting, and
a mismatch sets the control-drift bit before the candidate is published.

The mapped words are one per pushed slot, read at the slot word's index. The host store is a
plain store that precedes the graph launch in program order; the launch's own doorbell orders
it, as it orders the launch's command words in host memory, and the device reads the word
when A runs. A slot's word is rewritten only after the A that read it has run: its event is
recorded after that A's launch, and the next bind (or unprepared round) of the slot waits on it
first, so the store itself never waits. If the rank cannot read pinned host memory through a
device pointer (checked once, with two sentinels), or torch places the mapped view on a device
other than the rank's slot table and control words (torch tags pinned memory with the
device that was current when it was allocated), a prepared round uploads its decoded L word with
one 8-byte copy before A instead, and the engaged line says length=copy:<reason>.

Rounds that the hit plan does not cover (round 0, EOS, a miss redraft, an unprepared round)
keep their host copy and upload, write the slot word in the same upload and, when they run A,
store their L in the mapped word too. The host also checks its decoded L against the packet
mirror after the launch and raises the same error after P.

Every precondition is checked once per rank when the chain graph is built. A decline prints
one TRIM_DECLINED line and leaves the untouched path; the setting never raises in a round.
"""
from __future__ import annotations

import contextlib
import os

import torch

from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line

SETTING = 'engine.engine_settings.draft_prelaunch_device'
# host_control words: expected round, control round, control L, AFTER_MISS, J_round, slot.
CONTROL_WORDS = 6
SLOT_WORD = 5
SITES = ("outcome_select", "control_preupload", "mirror_after_launch", "copy_done_after_launch")
SLOTS = 3  # the pushed outcome slots (wire/pair_transport.py)


def requested(run_config) -> bool:
    from jetspec.engines.jetspec_plus_plus.draft.config import setting
    return setting(run_config, SETTING, '0') == '1'


def control_words(run_config) -> int:
    """The host-lean control upload's width: the slot word rides in the same upload."""
    return CONTROL_WORDS if requested(run_config) else 5


def decline_line(reason: str) -> str:
    return f"TRIM_DECLINED setting=draft_prelaunch_device site=outcome_select reason={reason}"


def rank_decline(run_config, setting, *, graph, transport, hybrid: bool, cuda: bool):
    """The first unmet rank precondition, or None."""
    from jetspec.engines.jetspec_plus_plus.draft.graph import ChainGraph
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled, transport_enabled
    if not kernel_enabled('chain_host_lean', '1'):
        return "chain_host_lean_off"
    if setting(run_config, 'engine.engine_settings.chain_wait_lean', '0') != '1':
        return "chain_wait_lean_off"  # no prepared hit route to launch early
    if setting(run_config, 'engine.engine_settings.chain_prepost', '0') != '1':
        return "chain_prepost_off"  # the check that a command's round is the receiver's round
    if not transport_enabled('pair_outcome_push', run_config=run_config) or transport is None:
        return "pair_outcome_push_off"  # the outcome is not in draft device memory
    if setting(run_config, 'engine.engine_settings.pair_outcome_push_check', '0') == '1':
        return "pair_outcome_push_check"  # the shadow compares the outcome before A can launch
    if hybrid:
        return "hybrid_outcome"
    if getattr(graph, "check", False) or getattr(graph, "ctx_kv_check", False):
        return "chain_graph_check"
    if not cuda:
        return "no_cuda"
    if graph.capture is not ChainGraph._cuda_capture:
        return "chain_graph_not_captured"
    return None


class _MappedWords:
    """A pinned host tensor as a CUDA array interface: CUDA reads it through the same pointer.

    Memory from cudaHostAlloc (torch's pinned allocator) is mapped into every device's address
    space at its host address on a unified-address system; mapped_words checks that it reads.
    """

    def __init__(self, host: torch.Tensor):
        self.host = host  # keeps the pinned words alive as long as the device view
        self.__cuda_array_interface__ = dict(
            shape=tuple(host.shape), typestr='<i8', strides=None, data=(host.data_ptr(), False), version=2)


def mapped_words(host: torch.Tensor, device=None):
    """A CUDA tensor over the pinned int64 words ``host``, or None and the reason it cannot be read.

    torch gives the view the device that cudaPointerGetAttributes reports for the pointer, which for pinned
    memory is the device that was current when it was allocated, not the rank's. A view on another
    device than ``device`` (the rank's slot table) is declined before any read, so the sentinels never touch
    another GPU and the rank keeps the copy route."""
    allocator = os.environ.get('PYTORCH_CUDA_ALLOC_CONF', '').replace(' ', '').lower()
    if 'pinned_use_cuda_host_register:true' in allocator:
        return None, "host_register"  # the one torch pinned path that is not cudaHostAlloc
    if not host.is_pinned() or host.dtype != torch.int64 or not host.is_contiguous():
        return None, "unpinned"
    values = host.numpy()
    try:
        view = torch.as_tensor(_MappedWords(host))
        if view.device.type != 'cuda' or view.data_ptr() != host.data_ptr():
            return None, "mapped_pointer"
        if device is not None and view.device != device:
            return None, "mapped_device"
        index = torch.zeros(1, dtype=torch.int64, device=view.device)
        out = torch.empty(1, dtype=torch.int64, device=view.device)
        for sentinel in (0x5A5A5A5A5A, -0x3C3C3C3C3C):  # a live read, not a copy taken once
            values[0] = sentinel
            torch.index_select(view, 0, index, out=out)
            if int(out.item()) != sentinel:
                return None, "mapped_read"
    except Exception as error:  # noqa: BLE001  (any failure keeps the copy route)
        return None, f"mapped_{type(error).__name__}"
    finally:
        values[0] = 0
    return view, None


class PrelaunchDevice:
    """The rank's pushed-slot table, its pre-arrival control banks, its host-mapped L words and
    its engagement record."""

    def __init__(self, table, *, cuda: bool, event_factory):
        self.table = table
        self.cuda = cuda
        pinned = cuda and torch.cuda.is_available()
        # torch tags a fresh pinned block with the device current at its allocation. The mapped view gets that
        # tag. So the pinned words are allocated with the rank's device current.
        with (torch.cuda.device(table.device) if pinned and table is not None and table.is_cuda
              else contextlib.nullcontext()):
            hosts = [torch.zeros(CONTROL_WORDS, dtype=torch.int64, pin_memory=pinned) for _ in range(2)]
            # The host-decoded L of each slot's round, which A reads through a device pointer.
            self.lengths = torch.zeros(SLOTS, dtype=torch.int64, pin_memory=pinned)
        self.banks = tuple((host, host.numpy()) for host in hosts)
        self.events = [event_factory(), event_factory()]
        self.recorded = [False, False]
        self.length_values = self.lengths.numpy()
        if pinned:
            self.mapped, self.mapped_decline = mapped_words(
                self.lengths, device=table.device if table is not None else None)
        elif cuda:
            self.mapped, self.mapped_decline = None, "unpinned"
        else:
            self.mapped, self.mapped_decline = self.lengths, None  # a CPU body reads it directly
        self.slot_events = [event_factory() for _ in range(SLOTS)]
        self.slot_recorded = [False] * SLOTS
        # A prelaunched round's packet mirror goes on its own stream (stage_mirror).
        self.mirror_stream = (torch.cuda.Stream(device=table.device)
                              if pinned and table is not None and table.is_cuda else None)
        self.keys = 0
        self.declined = {}

    @classmethod
    def for_rank(cls, run_config, setting, *, graph, transport, hybrid, cuda, event_factory=None):
        """The installer when the setting is on and every rank precondition holds, else None."""
        if not requested(run_config):
            return None
        reason = rank_decline(run_config, setting, graph=graph, transport=transport,
                              hybrid=hybrid, cuda=cuda)
        table = None
        if reason is None:
            from jetspec.engines.jetspec_plus_plus.kernels.chain.outcome_select import slot_table
            table, reason = slot_table(tuple(transport.slot(slot) for slot in range(3)),
                                       transport.envelope_bytes)
        if reason is not None:
            write_log_line(decline_line(reason))
            return None
        return cls(table, cuda=cuda, event_factory=event_factory or torch.cuda.Event)

    def _entry_decline(self, buffers, bodies):
        from jetspec.engines.jetspec_plus_plus.kernels.chain.outcome_select import envelope_rows
        if "envelope" not in buffers or "hybrid_recurrent" in buffers:
            return "envelope_missing"
        if "A" not in bodies:
            return "no_first_segment"
        device = buffers.get("host_control_device")
        if device is None or device.numel() != CONTROL_WORDS:
            return "control_width"
        control_L = buffers.get("control_L")
        if control_L is not None and control_L.data_ptr() != device[2].data_ptr():
            return "control_L_unbound"
        if envelope_rows(buffers["envelope"], self.table) is None:
            return "envelope_layout"
        if self.mapped is not None and self.keys and self.mapped.device != device.device:
            return "length_device"  # an earlier key reads the mapped words on their own device
        return None

    def install(self, buffers, bodies):
        """Put the device outcome select at the head of the first segments, before the intake."""
        from jetspec.engines.jetspec_plus_plus.kernels.chain.outcome_select import (
            envelope_rows, select_length, select_outcome)
        reason = self._entry_decline(buffers, bodies)
        if reason is not None:
            self.declined[reason] = self.declined.get(reason, 0) + 1
            return bodies
        if self.mapped is not None and self.mapped.device != buffers["host_control_device"].device:
            # No key reads the mapped words yet: the rank takes the copy route and engages.
            self.mapped, self.mapped_decline = None, "mapped_device"
        table, cuda, lengths = self.table, self.cuda, self.mapped
        rows = envelope_rows(buffers["envelope"], table)
        index = buffers["host_control_device"][SLOT_WORD:SLOT_WORD + 1]
        control_L = buffers["host_control_device"][2:3]

        def select():
            # A CUDA body runs eagerly only for the capture warm-up, before any outcome
            # is pushed: there the select is recorded, not run. A CPU body always runs it.
            if not cuda or torch.cuda.is_current_stream_capturing():
                select_outcome(table, index, rows)
                if lengths is not None:
                    select_length(lengths, index, control_L)  # the host's L, before the intake

        wrapped = dict(bodies)
        for name in ("A", "A_inc"):
            if name in bodies:
                def with_select(first=bodies[name]):
                    select()
                    first()
                wrapped[name] = with_select
        buffers["_prelaunch_device"] = True
        self.keys += 1
        return wrapped

    def upload(self, buffers, *, round_id: int, J_round: int, slot: int) -> None:
        """The outcome-free control words of a prepared hit round, before its outcome arrives.

        A hit round has control round == round (the prepost check), AFTER_MISS == 0 (a
        miss redrafts and leaves the hit plan), and the plan's J_round; L follows the
        outcome (store_length). The two banks alternate by round, so a bank is rewritten
        only after its uploads two rounds earlier have run. The slot's mapped L word is
        made free here too, so the store after the outcome never waits.
        """
        bank = round_id % 2
        host, values = self.banks[bank]
        if self.recorded[bank] and not self.events[bank].query():
            self.events[bank].synchronize()
        self._free_slot(slot)
        values[:] = (round_id, round_id, 0, 0, J_round, slot)
        buffers["host_control_device"].copy_(host, non_blocking=True)
        self.events[bank].record()
        self.recorded[bank] = True

    def _free_slot(self, slot: int) -> None:
        """Wait until the A that last read this slot's mapped L word has run."""
        if self.mapped is not None and self.slot_recorded[slot] and not self.slot_events[slot].query():
            self.slot_events[slot].synchronize()

    def store_length_prepared(self, length: int, slot: int) -> bool:
        """Write L directly to the mapped slot word for a prepared hit round."""
        if self.mapped is None:
            return False
        self.length_values[slot] = length
        return True

    def store_length(self, buffers, *, round_id: int, length: int, slot: int, prepared: bool) -> None:
        """The host-decoded L of a round that runs A, after its outcome and before A's launch.

        A prepared round stores it in the slot's mapped word: a host store and no CUDA call,
        since its bind freed the word. An unprepared round frees the word first; its upload
        also carries L. Without the mapped words, a prepared round uploads the word instead
        (upload_length), and an unprepared round's upload is enough.
        """
        if self.mapped is None:
            if prepared:
                self.upload_length(buffers, round_id=round_id, length=length)
            return
        if not prepared:
            self._free_slot(slot)
        self.length_values[slot] = length

    def launched(self, slot: int) -> None:
        """After A's launch: the slot's mapped L word is free once this event has run."""
        if self.mapped is not None:
            self.slot_events[slot].record()
            self.slot_recorded[slot] = True

    def stage_mirror(self, mirror, round_id: int) -> None:
        """A prelaunched round's packet mirror, after A's launch, on the mirror stream.

        On the round's own stream the mirror copy and its event would queue behind A, and chain_post_lean's
        sync on that event (the replay hook's _finish_post) would hold the host until A has run. On the mirror
        stream the copy waits for nothing queued before it: the outcome was in the pushed slot when the host
        read the command, which A relies on too. Without a CUDA stream (a CPU body) it runs in program order."""
        if self.mirror_stream is None:
            mirror(round_id)
            return
        with torch.cuda.stream(self.mirror_stream):
            mirror(round_id)

    def copy_done(self, copy_done, round_id: int) -> None:
        """A prelaunched round's copy event, which releases the pushed slot: after both reads of the slot.

        It is recorded on the mirror stream once that stream also waits for the round's stream as it stands
        right after A's launch, so the event follows the mirror copy and A's gather. The mirror event stays
        ahead of that wait."""
        if self.mirror_stream is None:
            copy_done(round_id)
            return
        launched = torch.cuda.current_stream(self.mirror_stream.device)
        with torch.cuda.stream(self.mirror_stream):
            self.mirror_stream.wait_stream(launched)
            copy_done(round_id)

    def upload_length(self, buffers, *, round_id: int, length: int) -> None:
        """The host-decoded L of a prepared hit round, after its outcome and before A, when the
        rank cannot read the mapped words (the copy route).

        One word, from the round's bank to the control L word that A's intake compares with
        the packet's L. It follows the bank's bind-time upload on the same stream, so it
        lands last; the bank's event is recorded again after it.
        """
        bank = round_id % 2
        host, values = self.banks[bank]
        values[2] = length
        buffers["host_control_device"][2:3].copy_(host[2:3], non_blocking=True)
        self.events[bank].record()
        self.recorded[bank] = True

    def engaged_line(self) -> str:
        if not self.keys:
            reasons = ",".join(sorted(self.declined)) or "no_keys"
            return decline_line(reasons)
        length = "mapped" if self.mapped is not None else f"copy:{self.mapped_decline}"
        line = (f"TRIM_ENGAGED setting=draft_prelaunch_device sites={','.join(SITES)} "
                f"keys={self.keys} count=0 graph_ops_added={1 if self.mapped is None else 2} "
                f"length={length}")
        if self.declined:
            line += " declined=" + ",".join(f"{reason}:{count}" for reason, count in sorted(self.declined.items()))
        return line


class LengthCheck:
    """The host-decoded L of each round, compared with its packet mirror after the launch."""

    def __init__(self):
        self.expected = {}
        self.failure = None

    def expect(self, round_id: int, length: int) -> None:
        self.expected[round_id] = length

    def mirrored(self, round_id: int, length: int) -> None:
        expected = self.expected.pop(round_id, None)
        if expected is not None and expected != length and self.failure is None:
            from jetspec.engines.jetspec_plus_plus.draft.graph import ChainDriftError
            self.failure = ChainDriftError("chain ATTN3 host control round/L differs from device packet")

    def take_failure(self):
        failure, self.failure = self.failure, None
        return failure

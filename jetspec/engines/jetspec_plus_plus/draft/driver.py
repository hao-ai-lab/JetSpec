"""Host command and fixed-envelope dispatch for one served chain sequence."""
from __future__ import annotations

import json
import os
import struct
import time
import atexit
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import torch

from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled, kernel_value
from jetspec.engines.jetspec_plus_plus.runtime.round_timing import enabled as anatomy_enabled

from jetspec.engines.jetspec_plus_plus.wire.transport import ChainCommandInbox
from jetspec.engines.jetspec_plus_plus.draft.state import ChainLengthTracker
from jetspec.engines.jetspec_plus_plus.wire.transport import OutcomeReceiveRing
from jetspec.engines.jetspec_plus_plus.wire.transport import PushedOutcomeRing
from jetspec.engines.jetspec_plus_plus.wire.protocol import ChainKeySnapshot
from jetspec.engines.jetspec_plus_plus.wire.protocol import chain_after_miss
from jetspec.engines.jetspec_plus_plus.draft.graph import ChainPublishedError
from jetspec.engines.jetspec_plus_plus.draft.graph import hostpath_setting
from jetspec.engines.jetspec_plus_plus.draft.host_trim import PIPE_ATOMIC_BYTES, StoreCompletion
from jetspec.engines.jetspec_plus_plus.wire.contract import Offset
from jetspec.engines.jetspec_plus_plus.runtime.env import context_append_enabled
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line


RECORD_OUTPUTS = ("wire_rows", "wire_keys", "wire_p_top1", "wire_home",
                  "keys", "final_tokens", "final_p_top1", "passes_run",
                  "finished", "err", "published", "redraft_wire")
_PAIR_WORD = struct.Struct("<q")


def chain_ctx_append_needs_full(*, previous_key, key, previous_length, length,
                                block, prior_refresh, prior_miss, miss,
                                refresh_isolated=False):
    """Select the full context graph without reading a device scalar."""
    return (previous_key != key or previous_length is None or
            length < previous_length or length - previous_length > block or
            (prior_refresh and not refresh_isolated) or prior_miss or miss)


def configure_host_lean_entry(buffers, bodies, run_config=None):
    """Bind one graph-owned control upload before the first segment is captured."""
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    from jetspec.engines.jetspec_plus_plus.draft.prelaunch_device import control_words
    packet = buffers["packet"]
    # draft_prelaunch_device adds a sixth word: the pushed slot that segment A gathers.
    words = control_words(run_config)
    host = torch.empty(words, dtype=torch.int64, pin_memory=packet.is_cuda)
    device = torch.zeros(words, dtype=torch.int64, device=packet.device)
    if "control_L" in buffers:
        device[2].copy_(buffers["control_L"])
    buffers["host_control_cpu"] = host
    buffers["host_control_view"] = host.numpy()
    buffers["host_control_device"] = device
    if setting(run_config, 'engine.engine_settings.chain_fence_free', '0') == '1':
        banks = host, torch.empty_like(host, pin_memory=packet.is_cuda)
        buffers["host_control_banks"] = tuple((bank, bank.numpy()) for bank in banks)
        buffers["host_control_events"] = [None, None]
        names = ["keys", "published"]
        names.extend(name for name, value in buffers.items()
                     if name.startswith("eval_") and isinstance(value, torch.Tensor))
        buffers["fence_free_snapshots"] = tuple(
            {name: torch.empty_like(buffers["keys" if name == "early_keys" else name],
                                    device="cpu", pin_memory=packet.is_cuda)
             for name in ("early_keys", *names)}
            for _ in banks)
    buffers["expected_round"] = device[0]
    if (((setting(run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1") or (context_append_enabled(run_config=run_config)))):
        buffers["control_round"] = device[1]
        buffers["control_L"] = device[2]
    if setting(run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1":
        buffers["control_after_miss"] = device[3]
    first_names = ("A0",) if "A0" in bodies else ("A", "A_inc")
    wrapped = dict(bodies)
    for name in first_names:
        if name not in bodies:
            continue
        first = bodies[name]
        def with_round_choice(first=first):
            buffers["rp"][Offset.J_ROUND].copy_(device[4])
            first()
        wrapped[name] = with_round_choice
    return wrapped


def _host_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _host_copy(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_host_copy(item) for item in value]
    return value


def _note(error: BaseException, text: str) -> None:
    """Attach ``text`` to ``error.__notes__``, which the traceback prints on Python 3.11 and later.

    Python 3.10 has no add_note and prints no notes, so there the note is also printed."""
    add_note = getattr(error, "add_note", None)
    if add_note is not None:
        add_note(text)
        return
    notes = getattr(error, "__notes__", None)
    if not isinstance(notes, list):
        notes = []
        error.__notes__ = notes
    notes.append(text)
    write_log_line(text)


class ChainDraftRecorder:
    """Write a bounded, self-contained draft trace after each publish sync."""

    def __init__(self, root, *, limit=300, admission=None):
        if limit < 1:
            raise ValueError("chain record limit must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "manifest.json").exists():
            raise FileExistsError(f"chain fixture already exists: {self.root}")
        self.limit = limit
        self.rounds = []
        self.states = []
        self.admissions = []
        self.last_key = None
        self.closed = False
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="chain-record")
        self.pending = []
        self.mark_request(admission)
        atexit.register(self.close)

    def mark_request(self, admission):
        if self.closed:
            return
        index = len(self.admissions)
        name = f"admission-{index:02d}.pt"
        self.pending.append(self.writer.submit(torch.save, _host_copy(admission),
                                               self.root / name))
        self.admissions.append({"request": index, "at_round": len(self.rounds),
                                "file": name})
        self.last_key = None

    def write_state(self, round_id, key, values):
        if self.closed:
            return
        name = f"state-{round_id:04d}.pt"
        self.pending.append(self.writer.submit(torch.save, _host_copy(values),
                                               self.root / name))
        self.states.append({"round": round_id, "key": asdict(key), "file": name})
        self.last_key = key

    def write_round(self, round_id, record):
        if self.closed:
            return
        name = f"round-{round_id:04d}.pt"
        self.pending.append(self.writer.submit(torch.save, _host_copy(record),
                                               self.root / name))
        self.rounds.append({"round": round_id, "file": name})
        if len(self.rounds) >= self.limit:
            self.close()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.writer.shutdown(wait=True)
        for pending in self.pending:
            pending.result()
        manifest = {"schema": "jetspec.chain_draft_fixture/1", "limit": self.limit,
                    "rounds": self.rounds, "states": self.states,
                    "admissions": self.admissions}
        (self.root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        write_log_line(f"CHAIN_DRAFT_RECORD rounds={len(self.rounds)} root={self.root}")


class ChainRoundDriver:
    """Post the receive before acknowledgement, then replay and publish once."""

    def __init__(self, *, store, request_group, graph, receiver: OutcomeReceiveRing,
                 tracker: ChainLengthTracker, seq_id: int, key_for, select, publish,
                 event_factory=None, inbox=None, fallback=None, publish_redraft=None,
                 start_round=1, pre_stage=None, recorder=None, rows=None, run_config=None,
                 lines=None, wait_candidate_publish=None):
        from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
        from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
        self.run_config = as_run_config(run_config)
        self._hostpath_setting = hostpath_setting(self.run_config)
        from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
        self.store = store
        self.request_group = request_group
        self.graph = graph
        self._segment_events = (graph.segment_events if int(setting(
            self.run_config, 'engine.engine_settings.chain_segment_events', '0')) else None)
        self.receiver = receiver
        self.tracker = tracker
        self.seq_id = seq_id
        self.key_for = key_for
        self.select = select
        self.publish = publish
        self.publish_redraft = publish_redraft
        self._wait_candidate_publish = wait_candidate_publish
        self.fallback = fallback
        self.inbox = inbox or ChainCommandInbox(store, run_config=run_config)
        self.next_round = start_round
        self.event_factory = event_factory or (lambda: torch.cuda.Event())
        self.pre_stage = pre_stage
        self.recorder = recorder
        self.rows = rows
        self._eval_draft_delay_seconds = 0.0
        if current_engine().execution in ("pipelined", "critical-path", "on"):
            from jetspec.engines.jetspec_plus_plus.runtime.profile import draft_delay_seconds
            self._eval_draft_delay_seconds = draft_delay_seconds(run_config=run_config)
        self._staged = None
        self._timing = setting(self.run_config, 'engine.engine_settings.chain_handoff_timing', "0") == "1"
        self._prepost = setting(self.run_config, 'engine.engine_settings.chain_prepost', "0") == "1"
        self._prepost_timing = setting(self.run_config, 'engine.engine_settings.chain_prepost_timing', "0") == "1"
        self._tail_trace = setting(self.run_config, 'engine.engine_settings.chain_tail_trace', "0") == "1"
        self._anatomy_lite = anatomy_enabled(self.run_config)
        self._host_lean = kernel_enabled('chain_host_lean', '1')
        self._post_lean = kernel_enabled('chain_post_lean', '1')
        self._host_fast = setting(self.run_config, 'engine.engine_settings.draft_host_fast', '0') == '1'
        self._critical_path = current_engine().execution == "critical-path"
        self._ctx_append_enabled = context_append_enabled(run_config=self.run_config)
        self._miss_enabled = setting(self.run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1"
        self._has_fast_graph = (hasattr(graph, "launch_prepared_first")
                                and not getattr(graph, "check", False)
                                and not getattr(graph, "ctx_kv_check", False))
        self._fast_snapshots = [None, None, None]
        self._fast_unpack = None
        self._early_keys_unpack = None
        self._early_keys_events = [None, None]
        self._pending_publish = None
        self._freeze_tensor_names = None
        self._fence_free = setting(self.run_config, 'engine.engine_settings.chain_fence_free', '0') == '1'
        self._miss_finish_late = setting(self.run_config, 'engine.engine_settings.chain_miss_finish_late', '0') == '1'
        self._bucket_ahead = setting(self.run_config, 'engine.engine_settings.chain_bucket_ahead', '0') == '1'
        self._wait_lean = setting(self.run_config, 'engine.engine_settings.chain_wait_lean', '0') == '1'
        self._wait_last_key = None
        # draft_prelaunch_device: a prepared hit round launches A before it stages the
        # mirror, copies the slot or uploads control (draft/prelaunch_device.py).
        from jetspec.engines.jetspec_plus_plus.draft.prelaunch_device import LengthCheck
        self._prelaunch = getattr(graph, "prelaunch", None)
        self._length_check = LengthCheck() if self._prelaunch is not None else None
        # ... and releases its pushed slot after its publish sync, when A has run.
        self._held_release = None
        # draft_trim_host: hold the round lines to the request end (host_trim.py).
        from jetspec.engines.jetspec_plus_plus.draft.host_trim import ChainRoundLines
        self._trim = setting(self.run_config, 'engine.engine_settings.draft_trim_host', '0') == '1'
        self._lines = lines if lines is not None else ChainRoundLines(hold=self._trim)
        self._profile_lines = None
        if setting(self.run_config, 'engine.engine_settings.draft_trim_host_profile', '0') == '1':
            self._profile_lines = self._lines if self._lines.hold else ChainRoundLines(hold=True)
        self._pending_round = None
        # draft_trim_host: the next hit round's wait plan, bound in this round's replay hook
        # (the GPU is still running the round) instead of between the P publish and the poll.
        self._plan_ahead = self._trim and self._wait_lean and self._bucket_ahead
        self._ready_ahead = None
        self._preposted = None
        self._deferred = []
        self._last_p_sync_event = None
        self._release_events = ([self.event_factory() for _ in range(
            len(getattr(receiver, "buffers", (None, None))))]
                                if pre_stage is not None else None)
        # 5f: one host key snapshot per ring slot, tagged with its published round.
        self._key_snapshots = [None, None, None]
        self._home_views = {}
        self._ctx_last_key = None
        self._ctx_last_length = None
        self._ctx_prior_refresh = False
        self._ctx_prior_miss = False
        self._wire_recorder = None
        if setting(self.run_config, 'engine.engine_settings.chain_wire_record', "0") == "1" and seq_id >= 0:
            root = setting(self.run_config, 'engine.engine_settings.w280_record')
            if (not root or setting(self.run_config, 'engine.engine_settings.record_ptop1') != "1"
                    or setting(self.run_config, 'engine.engine_settings.record_qshadow') != "1"):
                raise ValueError("JETSPEC_CHAIN_WIRE_RECORD requires W280_RECORD and both E04 record flags")
            from jetspec.engines.jetspec_plus_plus.draft.records import ChainWireRecorder
            self._wire_recorder = ChainWireRecorder(root, seq_id=seq_id, run_config=self.run_config)
        self._prepared_prelaunch = (
            self._prepost and self._wait_lean and self._prelaunch is not None
            and isinstance(receiver, PushedOutcomeRing)
        )
        self._immediate_launch = (
            self._host_fast and self._has_fast_graph and self._prepared_prelaunch
            and not getattr(graph, "_noev_default", False)
            and self.recorder is None and self._wire_recorder is None
            and not self._timing and not self._tail_trace
            and not self._critical_path and not self._eval_draft_delay_seconds
        )
        self._split_p_sync = (
            self._host_fast and self._has_fast_graph and self._fence_free
            and self._ctx_append_enabled and self._prepost and self._wait_lean
        )
        # Once A's early keys reach the host, defer the previous P sync across
        # the next prepared hit's A and B1r launches.
        self._overlap_publish = self._immediate_launch and self._split_p_sync

    def _slot(self, round_id: int) -> int:
        slot_for_round = getattr(self.receiver, "slot_for_round", None)
        return slot_for_round(round_id) if slot_for_round is not None else round_id % 2

    def snapshot_published_keys(self, home, *, redraft=False, run_config=None) -> None:
        """Keep the keys of a set this rank just placed on the wire (5f).

        ``home`` is the pinned host wire the store publish just read, so its
        single D2H already completed at the publish sync; no copy is added. The
        tag is the wire's own round word, and the slot is that round mod 3.
        """
        views = self._home_views.get(id(home))
        if getattr(self, "_host_fast", False):
            if views is None:
                from jetspec.engines.jetspec_plus_plus.draft.live_rows import candidate_wire_views
                views = candidate_wire_views(home, 1, 1, 1, run_config=run_config if run_config is not None else getattr(self, 'run_config', None))
                if len(views) != 6:
                    raise RuntimeError("chain key snapshot requires the keyed candidate wire")
                views = tuple(view.numpy() for view in views)
                self._home_views[id(home)] = views
            published_round = int(views[1][0, 1])
            if int(views[0][0]):
                keys_arr = views[5][0]
                n_rows = keys_arr.shape[0]
                if self._fast_unpack is None or self._fast_unpack[0] != n_rows:
                    self._fast_unpack = (n_rows, struct.Struct(f"<{2 * n_rows}q").unpack_from)
                vals = self._fast_unpack[1](memoryview(keys_arr).cast("B"))
                live = {(vals[i], vals[i + 1]) for i in range(0, 2 * n_rows, 2)
                        if vals[i] >= 0 and vals[i + 1] >= 0}
            else:
                live = frozenset()
            self._fast_snapshots[published_round % 3] = (published_round, live, bool(redraft))
            return
        if views is None:
            from jetspec.engines.jetspec_plus_plus.draft.live_rows import candidate_wire_views
            views = candidate_wire_views(home, 1, 1, 1, run_config=run_config if run_config is not None else getattr(self, 'run_config', None))
            if len(views) != 6:
                raise RuntimeError("chain key snapshot requires the keyed candidate wire")
            if self._trim:
                # draft_trim_host: numpy views of the same pinned bytes index in ~0.1 us.
                views = tuple(view.numpy() for view in views)
            self._home_views[id(home)] = views
        published_round = int(views[1][0, 1])
        # An unpublished (EOS) set enters the ring with no live key (publish_masked).
        if self._trim:
            # The live-key rule of from_row_keys over Python ints from one tolist().
            keys = views[5][0].tolist() if int(views[0][0]) else ()
            self._key_snapshots[published_round % 3] = ChainKeySnapshot(
                published_round, frozenset([(k, a) for k, a in keys if k >= 0 and a >= 0]),
                None, bool(redraft))
            return
        keys = views[5][0] if int(views[0][0]) else ()
        self._key_snapshots[published_round % 3] = ChainKeySnapshot.from_row_keys(
            published_round, keys, redraft=redraft)

    def snapshot_blank_round(self, published_round: int) -> None:
        """A capacity-fallback round publishes an empty keyed set."""
        if getattr(self, "_host_fast", False):
            self._fast_snapshots[published_round % 3] = (int(published_round), frozenset(), False)
        self._key_snapshots[published_round % 3] = ChainKeySnapshot(
            int(published_round), frozenset())

    def _fast_after_miss(self, round_id: int, true_k: int, recovery: int, eos: bool) -> int:
        if round_id == 0 or eos:
            return 0
        if true_k < 0 or recovery < 0:
            return 1
        snap = self._fast_snapshots[round_id % 3]
        if snap is None or snap[0] != round_id:
            from jetspec.engines.jetspec_plus_plus.wire.protocol import ChainSnapshotError
            raise ChainSnapshotError(
                f"chain key snapshot round {None if snap is None else snap[0]} "
                f"differs from command round {round_id}")
        hit = (true_k, recovery) in snap[1]
        if snap[2] and not hit:
            raise RuntimeError("chain redraft delivery lacks its exact key")
        return int(not hit)

    @staticmethod
    def _copy_round_tensor(value, target=None):
        if target is None:
            target = torch.empty_like(value, device="cpu", pin_memory=value.is_cuda)
        target.copy_(value, non_blocking=True)
        return target

    def _freeze_round(self, buffers, snapshots):
        """Copy round-local inputs that the next replay may overwrite."""
        frozen = dict(buffers)
        if self._host_fast and self.recorder is None and self._wire_recorder is None:
            names = self._freeze_tensor_names
            if names is None:
                names = self._freeze_tensor_names = tuple(
                    name for name in snapshots if name != "early_keys")
            for name in names:
                value = buffers.get(name)
                if isinstance(value, torch.Tensor):
                    frozen[name] = self._copy_round_tensor(value, snapshots.get(name))
            frozen["host_control_view"] = buffers["host_control_view"].copy()
            return frozen
        names = set(snapshots) - {"early_keys"}
        if self.recorder is not None or self._wire_recorder is not None:
            names.update(RECORD_OUTPUTS)
            names.update(("packet", "taps", "rp", "dec_logits", "offers_ids", "offers_p64",
                          "prior_p_top1", "row_home", "requested"))
            names.update(name for name in buffers if name.startswith(
                ("prior_draft_", "wire_draft_", "capture_dec_")))
            if "tokens" in buffers:
                frozen["tokens"] = SimpleNamespace(
                    pending_draft_ids=buffers["tokens"].pending_draft_ids.clone())
            if "capture_dec_window" in buffers:
                frozen["tap_store"] = SimpleNamespace(
                    storage=self._copy_round_tensor(buffers["tap_store"].storage))
        for name in names:
            value = buffers.get(name)
            if isinstance(value, torch.Tensor):
                # Wire recording uses device softmax on these logits.
                frozen[name] = (value.clone() if name == "dec_logits"
                                else self._copy_round_tensor(value, snapshots.get(name)))
        frozen["host_control_view"] = buffers["host_control_view"].copy()
        return frozen

    def _snapshot_early_keys(self, published_round: int, early_keys: torch.Tensor) -> None:
        """Populate the fast live-key snapshot from A's early_keys D2H buffer."""
        arr = early_keys.numpy()
        if arr.ndim == 2 and arr.shape[1] == 2 and arr.dtype == "int64" and arr.flags.c_contiguous:
            n_rows = arr.shape[0]
            if self._early_keys_unpack is None or self._early_keys_unpack[0] != n_rows:
                self._early_keys_unpack = (n_rows, struct.Struct(f"<{2 * n_rows}q").unpack_from)
            vals = self._early_keys_unpack[1](memoryview(arr).cast("B"))
            live = {(vals[i], vals[i + 1]) for i in range(0, 2 * n_rows, 2)
                    if vals[i] >= 0 and vals[i + 1] >= 0}
        elif arr.ndim == 2 and arr.shape[1] == 2:
            live = {(int(k), int(a)) for k, a in arr.tolist() if k >= 0 and a >= 0}
        else:
            live = frozenset()
        self._fast_snapshots[published_round % 3] = (published_round, live, False)

    def _flush_pending_publish(self) -> None:
        pending, self._pending_publish = self._pending_publish, None
        if pending is not None:
            pending[0]()

    def _pushed_command_mailbox(self):
        if getattr(self.inbox, "pair_source", None) == "push":
            return getattr(getattr(self.inbox, "transport", None), "mailbox", None)
        return None

    def _pushed_command_ready(self, mailbox) -> bool:
        command_id = self.inbox.next_id
        offset = mailbox.sequence_offset(command_id % 3)
        return _PAIR_WORD.unpack_from(mailbox.buffer, offset)[0] >= command_id + 1

    def _poll_pending_publish(self, prof=None) -> bool:
        """Await A's early_keys, then poll for the next outcome while watching P's completion.

        On draft-bound rounds the next outcome arrives before P finishes, so we return
        with _pending_publish still deferred and launch A(r+1) + B1r(r+1) ahead of P(r)'s
        publish sync. On verify-bound rounds P finishes first, so we flush P's TCPStore
        publish immediately with zero added delay. Return whether the next pushed
        command was observed ready.
        """
        pending = self._pending_publish
        if pending is None:
            return False
        _flush_fn, prev_round, p_end, early_keys_tensor, early_keys_event, need_snap = pending
        if early_keys_event is not None:
            early_keys_event.synchronize()
        if need_snap:
            self._snapshot_early_keys(prev_round + 1, early_keys_tensor)
        if prof is not None:
            prof["ek_ready"] = time.monotonic_ns()
        if p_end is None or p_end.query():
            self._flush_pending_publish()
            return False
        mailbox = self._pushed_command_mailbox()
        if mailbox is None:
            self._flush_pending_publish()
            return False
        expected_id = self.inbox.next_id
        seq_offset = mailbox.sequence_offset(expected_id % 3)
        buf = mailbox.buffer
        unpack_word = _PAIR_WORD.unpack_from
        target_seq = expected_id + 1
        refresh = getattr(self.inbox, "retirement_refresh", None)
        refreshed = False
        deadline = time.monotonic() + mailbox.wait_s
        while True:
            if unpack_word(buf, seq_offset)[0] >= target_seq:
                if prof is not None:
                    prof["poll_overlap"] = time.monotonic_ns()
                return True
            if self._wait_candidate_publish is not None:
                self._wait_candidate_publish(wait=False)
            if p_end.query():
                self._flush_pending_publish()
                return False
            if refresh is not None and not refreshed:
                refresh()
                refreshed = True
            if time.monotonic() >= deadline:
                self._flush_pending_publish()
                return False

    def _finish_pending_round(self):
        if self._pending_publish is not None:
            self._flush_pending_publish()
        pending, self._pending_round = self._pending_round, None
        if pending is not None:
            pending()

    def _prepare_wait(self, run_config, setting, round_id=None):
        """Bind a hit route without touching the preposted receive buffer."""
        from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
        from jetspec.engines.jetspec_plus_plus.runtime.profile import critical_path

        round_id = self.next_round if round_id is None else round_id
        staged = self._staged if self._staged is not None and self._staged[0] == round_id else None
        key = staged[1] if staged is not None else self.key_for(self.tracker, round_id)
        if key is None or (key != self._wait_last_key and not self._bucket_ahead):
            return None
        entry = staged[2] if staged is not None else self.graph.prepare(key, run_config=run_config)
        choice = self.select(key)
        buffers = entry.buffers
        ctx = context_append_enabled(run_config=run_config)
        graph_plans = {append: self.graph.prepare_wait(
            key, J_round=choice[0], refresh=choice[1], ctx_append=append, run_config=run_config)
            for append in ((False, True) if ctx else (False,))}
        command_id = self._preposted[1]
        # The pushed receiver learns which round owns the slot in take().
        slot = (command_id % len(self.receiver.buffers)
                if isinstance(self.receiver, PushedOutcomeRing) else self._slot(round_id))
        prelaunch = self._prepared_prelaunch and buffers.get("_prelaunch_device", False)
        if prelaunch:
            self._prelaunch.upload(buffers, round_id=round_id, J_round=choice[0], slot=slot)
        return dict(key=key, entry=entry, choice=choice, ctx=ctx, graph_plans=graph_plans,
                    prelaunch=prelaunch, slot=slot,
                    publish_plan=self.publish.prepare_wait(buffers, round_id),
                    miss=setting(run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1",
                    critical=critical_path(), source=self.receiver.buffers[slot],
                    posted=self.receiver.is_posted(round_id, command_id),
                    take=self.receiver.take, mirror=self.receiver.stage_mirror,
                    copy_done=getattr(self.receiver, "mark_copy_done", None),
                    fill=buffers.get("after_swap_fill_prepare"),
                    refresh_isolated=(setting(run_config, 'method.method_settings.chain_fixed_config') in
                                      ("J1-R1", "J2-R1", "J3-R1", "J2-R2", "J3-R3")
                                      or (current_engine().execution in ("pipelined", "critical-path", "on")
                                          and bool(choice[1]))))

    def next(self, run_config=None) -> str:
        if not self._lines.hold and self._profile_lines is None:
            return self._next_round(run_config)
        # Held lines leave at the request's end, and also when a round raises.
        try:
            command = self._next_round(run_config)
        except BaseException:
            self._write_lines()
            raise
        if command != "outcome" or self.inbox.last_eos:
            self._write_lines(complete=True)
        return command

    def _write_lines(self, *, complete=False) -> None:
        try:
            if complete and self._wait_candidate_publish is not None:
                # Held records can resolve their store stamps at the request boundary.
                self._wait_candidate_publish()
        finally:
            if self._wait_candidate_publish is not None and self._lines.hold:
                self._flush_deferred()
            self._lines.write()
            if self._profile_lines is not None and self._profile_lines is not self._lines:
                self._profile_lines.write()

    @torch.inference_mode()
    def _next_round(self, run_config=None) -> str:
        try:
            return self._run_round(run_config)
        except Exception as error:
            self._pending_publish = None
            # draft_prelaunch_device: a prelaunched round holds its slot release from its replay hook to its
            # publish sync. A round that raises in between gives the slot back here, as the hook
            # did before, so the verifier's push into it does not wait and no later round releases it.
            if self._held_release is not None:
                self._release_held_after_raise(
                    error, run_config if run_config is not None else getattr(self, 'run_config', None))
            raise
        except BaseException:
            self._pending_publish = None
            self._held_release = None  # an interrupt or exit drops the hold and touches no device
            raise

    @torch.inference_mode()
    def run_until_boundary(self, run_config=None) -> str:
        """Run consecutive outcome rounds inside one inference_mode frame until EOS or control command."""
        run_config = run_config if run_config is not None else getattr(self, 'run_config', None)
        hold = self._lines.hold or self._profile_lines is not None
        try:
            while True:
                try:
                    command = self._run_round(run_config)
                except Exception as error:
                    self._pending_publish = None
                    if self._held_release is not None:
                        self._release_held_after_raise(error, run_config)
                    raise
                except BaseException:
                    self._pending_publish = None
                    self._held_release = None
                    raise
                if command != "outcome" or self.inbox.last_eos:
                    break
        except BaseException:
            if hold:
                # A failed request can leave the peer unable to consume more writes.
                self._write_lines()
            raise
        if hold:
            self._write_lines(complete=True)
        return command

    def _release_held_after_raise(self, error: BaseException, run_config) -> None:
        """The held release of a round that raised, without waiting on a copy event that may never complete.

        The release synchronizes on the slot's copy event, which follows segment A. The round may have raised
        because A hung. So the event is polled for as long as the verifier waits for the slot (pair_wait_s). If A
        has not run by then, the slot is kept. Either way the round's own error is the one raised.
        What happened to the slot is noted on it."""
        from jetspec.engines.jetspec_plus_plus.draft.config import as_run_config
        from jetspec.engines.jetspec_plus_plus.wire.pair_transport import pair_wait_s
        held, self._held_release = self._held_release, None  # never left stale for a later round
        round_id = held[0]
        try:
            slot_for_round = getattr(self.receiver, "slot_for_round", None)
            copied = (self.receiver.copy_events[slot_for_round(round_id)]
                      if slot_for_round is not None else None)
            if copied is not None:
                # pair_wait_s reads only a RunConfig, so a legacy mapping is converted first.
                wait_s = pair_wait_s(as_run_config(run_config) if isinstance(run_config, Mapping) else run_config)
                deadline = time.monotonic() + wait_s
                while not copied.query():
                    if time.monotonic() >= deadline:
                        _note(error, f"draft_prelaunch_device: round {round_id}'s slot was not released: its "
                                     f"copy event (after segment A) did not complete within {wait_s} s")
                        return
                    time.sleep(0.001)  # a poll, not a spin: this wait can last 60 s
            self.receiver.release(*held)
        except Exception as release_error:  # noqa: BLE001  the round's own error is the one to raise
            _note(error, f"draft_prelaunch_device: round {round_id}'s slot release raised {release_error!r}")

    def _run_round(self, run_config=None) -> str:
        if self._host_fast and (run_config is None or run_config is self.run_config):
            run_config = self.run_config
            setting_fn = self._hostpath_setting or setting
            host_fast = True
        else:
            run_config = run_config if run_config is not None else getattr(self, 'run_config', None)
            if self._host_fast and isinstance(run_config, Mapping):
                run_config = as_run_config(run_config)
            setting_fn = self._hostpath_setting or setting
            host_fast = False
        tail = {"enter": time.perf_counter_ns()} if self._tail_trace else None
        prof = {"enter": time.monotonic_ns()} if self._profile_lines is not None else None
        store_completion = None
        ahead_plan, self._ready_ahead = self._ready_ahead, None
        if (ahead_plan is not None and self._preposted is not None
                and ahead_plan[0] == self.next_round):
            ready = ahead_plan[1]
        else:
            ready = (self._prepare_wait(run_config, setting_fn)
                     if self._wait_lean and self._preposted is not None else None)
        if prof is not None:
            prof["prewait"] = time.monotonic_ns()
        if ready is not None:
            def wait_after_replay():
                nonlocal post_finished
                if prof is not None:
                    prof["replay"] = time.monotonic_ns()
                self.receiver.post(round_id + 1, group=self.request_group,
                                   store=self.store, command_id=command_id + 1)
                self._preposted = (round_id + 1, command_id + 1)
                if prof is not None:
                    prof["post_next"] = time.monotonic_ns()
                if self.pre_stage is not None:
                    self._stage_following(round_id, stamps)
                if prof is not None:
                    prof["staged"] = time.monotonic_ns()
                self._finish_post(round_id, hold_release=prelaunched)
                post_finished = True
                if prof is not None:
                    prof["released"] = time.monotonic_ns()
                if self._plan_ahead:
                    # The same plan the next call would bind before its poll: the next
                    # receive is posted, the next key staged and the mirrors polled.
                    self._ready_ahead = (round_id + 1, self._prepare_wait(
                        run_config, setting_fn, round_id=round_id + 1))
                    if prof is not None:
                        prof["planned"] = time.monotonic_ns()

            launch_event = (torch.cuda.Event(enable_timing=True) if self._prepost_timing
                            and ready["entry"].buffers["packet"].is_cuda else None)

            def wait_first_launch():
                nonlocal start_event
                if tail is not None:
                    tail["launch"] = time.perf_counter_ns()
                if stamps is not None:
                    stamps["launch"] = time.perf_counter_ns()
                if prof is not None:
                    prof["launch"] = time.monotonic_ns()
                if launch_event is not None:
                    start_event = launch_event
                    start_event.record()

            wait_options = dict(on_replay=wait_after_replay)
            if self._timing or self._prepost_timing or tail is not None or prof is not None:
                wait_options["on_first_launch"] = wait_first_launch
        pushed_ready = self._pending_publish is not None and self._poll_pending_publish(prof)
        if self._wait_candidate_publish is not None:
            mailbox = (None if getattr(self.inbox, "pair_check", False)
                       else self._pushed_command_mailbox())
            if mailbox is None:
                self._wait_candidate_publish()
            else:
                # A pushed hit can launch A/B1r once the command is ready, even
                # if the host writer is still draining. Check its error before
                # entering the inbox, including on the already-ready path.
                while not (pushed_ready or self._pushed_command_ready(mailbox)):
                    if self._wait_candidate_publish(wait=False):
                        break
                    time.sleep(0)  # Yield to the writer while both are pending.
                else:
                    self._wait_candidate_publish(wait=False)
        command_id, command = self.inbox.next()
        lite_command_ns = time.monotonic_ns() if self._anatomy_lite else None
        if tail is not None:
            tail["command"] = time.perf_counter_ns()
        if prof is not None:
            prof["command"] = time.monotonic_ns()
        if command != "outcome":
            if self._pending_publish is not None:
                self._flush_pending_publish()
            if host_fast:
                self._release_held()
            if self._fence_free:
                self._finish_pending_round()
            if self._preposted is not None:
                raise RuntimeError("non-outcome command followed a non-EOS prepost")
            self._flush_deferred()
            if self._segment_events is not None:
                self._flush_segment_events()
            return command
        round_id = self.next_round
        first_launched = None
        fast_hit = False
        if (host_fast and self._immediate_launch and ready is not None
                and not self.inbox.last_eos and round_id > 0
                and ready.get("prelaunch", False) and ready.get("fill") is None):
            control = self.inbox.last_outcome
            if control is not None and control[0] == round_id:
                if self._miss_enabled:
                    true_k, recovery = control[2], control[3]
                    if true_k >= 0 and recovery >= 0:
                        snap = self._fast_snapshots[round_id % 3]
                        if snap is not None and snap[0] == round_id:
                            if (true_k, recovery) in snap[1]:
                                fast_hit = True
                            elif snap[2]:
                                fast_hit = False
                else:
                    fast_hit = True
                if fast_hit and self._prelaunch.store_length_prepared(control[1], ready["slot"]):
                    key = ready["key"]
                    ctx_append_enabled = self._ctx_append_enabled
                    if ctx_append_enabled:
                        ctx_append = (
                            self._ctx_last_key == key
                            and self._ctx_last_length is not None
                            and control[1] >= self._ctx_last_length
                            and control[1] - self._ctx_last_length <= key.lanes
                            and (not self._ctx_prior_refresh or ready["refresh_isolated"])
                            and not self._ctx_prior_miss
                        )
                    else:
                        ctx_append = False
                    segment_sample = (
                        (self.seq_id, round_id)
                        if (self._segment_events is not None and round_id % self._segment_events.every == 0)
                        else None
                    )
                    prepared = ready["graph_plans"][ctx_append]
                    if prepared is not None:
                        stamps = None
                        start_event = None
                        launch_cb = wait_first_launch if (self._prepost_timing or prof is not None) else None
                        first_launched = self.graph.launch_prepared_first(
                            prepared, on_first_launch=launch_cb)
                    else:
                        fast_hit = False
                else:
                    fast_hit = False
        if fast_hit:
            miss_enabled = self._miss_enabled
            redraft = False
            after_miss = 0 if miss_enabled else None
            if self._length_check is not None:
                self._length_check.expect(round_id, control[1])
            if self._prepost and self.inbox.last_eos not in (0, 1):
                raise RuntimeError("prepost command omitted sequential round or EOS")
            branch_print = None
            if self._preposted != (round_id, command_id) or not ready["posted"]:
                raise RuntimeError("preposted receive differs from command counter")
            self._preposted = None
            packet, taps = ready["take"](round_id)
            if prof is not None:
                prof["receive"] = time.monotonic_ns()
            prelaunched = True
            mirror = ready["mirror"]
            staged = None
            self._staged = None
            failure = None
            post_finished = False
            entry = ready["entry"]
            if self._anatomy_lite:
                entry.buffers['_lite_command_ns'] = lite_command_ns
            copy_done = ready["copy_done"]
            gathers = True
            gather_slot = ready["slot"]
            J_round, refresh = ready["choice"]
            full_ahead = (self._bucket_ahead and self._ctx_last_key is not None
                          and (key != self._ctx_last_key or self._ctx_prior_miss))
            ahead = (self._fence_free and ctx_append_enabled and (ctx_append or full_ahead))
            late_miss = False
            if self._fence_free and not ahead:
                self._finish_pending_round()
            fill = ready["fill"]
            if fill is not None:
                fill(seq_id=self.seq_id, candidate_round=round_id + 1)
            recording = False
            record_index = None
            if prof is not None:
                prof["select"] = time.monotonic_ns()
            scored_passes = None
            command_eos = self.inbox.last_eos
            raw_command = getattr(self.inbox, "last_raw_command", None)
            command_outcome = self.inbox.last_outcome
            complete_graph = None
            late = {}
            publish_plan = ready["publish_plan"]
            sent = False
            finishing_previous = False
        else:
            if self._pending_publish is not None:
                self._flush_pending_publish()
            ctx_append_enabled = (ready["ctx"] if ready is not None else
                                  (self._ctx_append_enabled if host_fast else context_append_enabled(run_config=run_config)))
            miss_enabled = (ready["miss"] if ready is not None else
                            (self._miss_enabled if host_fast else setting_fn(run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1"))
            control = self.inbox.last_outcome if ctx_append_enabled or miss_enabled else None
            if miss_enabled and control is None:
                raise RuntimeError("ATTN3 outcome command omitted exact L")
            if self._length_check is not None and control is not None:
                self._length_check.expect(round_id, control[1])
            if self._prepost and (self.inbox.last_outcome is None or
                                  self.inbox.last_outcome[0] != round_id or
                                  self.inbox.last_eos not in (0, 1)):
                raise RuntimeError("prepost command omitted sequential round or EOS")
            redraft = False
            after_miss = None
            if miss_enabled:
                if self.inbox.last_outcome[0] != round_id:
                    raise RuntimeError("miss-redraft command round differs from receiver")
                # 5f: AFTER_MISS is the shared exact-key rule over this rank's own
                # snapshot of the set it published for this round (ring slot mod 3).
                # Snapshot storage belongs to the driver even when this call
                # uses a legacy config and takes the ordinary launch path.
                if self._host_fast:
                    after_miss = self._fast_after_miss(
                        round_id, control[2], control[3], bool(self.inbox.last_eos))
                else:
                    after_miss = chain_after_miss(
                        self._key_snapshots[round_id % 3], round_id=round_id,
                        true_k=control[2], recovery=control[3], eos=bool(self.inbox.last_eos))
                redraft = after_miss == 1
                redraft = redraft or ((ready["critical"] if ready is not None else self._critical_path)
                                      and round_id > 0 and not self.inbox.last_eos)
            if redraft or self.inbox.last_eos or round_id == 0:
                ready = None
            if redraft and self.publish_redraft is None:
                raise RuntimeError("miss-redraft has no second publisher")
            branch_print = None
            if self._tail_trace and ready is not None:
                def branch_print():
                    self._lines.line(f"MAILBOX_ID side=draft event=branch command_id={command_id} round={round_id} control={control} branch=hit")
            elif self._tail_trace:
                self._lines.line(f"MAILBOX_ID side=draft event=branch command_id={command_id} round={round_id} control={control} branch={'eos' if self.inbox.last_eos else 'redraft' if redraft else 'hit'}")
            stamps = {"command": time.perf_counter_ns()} if self._timing else None
            if self._preposted is None:
                self.receiver.post(round_id, group=self.request_group,
                                   store=self.store, command_id=command_id)
            else:
                if self._preposted != (round_id, command_id) or not (
                        ready["posted"] if ready is not None else self.receiver.is_posted(round_id, command_id)):
                    raise RuntimeError("preposted receive differs from command counter")
                self._preposted = None
            if stamps is not None:
                stamps["posted"] = time.perf_counter_ns()
            take = ready["take"] if ready is not None else self.receiver.take
            packet, taps = take(round_id)
            if self._wire_recorder is not None:
                # Resolve the ORIGINAL set before a miss recovery replaces its ring slot.
                if self._fence_free:
                    self._finish_pending_round()
                self._wire_recorder.resolve(packet)
            if stamps is not None:
                stamps["receive"] = time.perf_counter_ns()
            if tail is not None:
                tail["receive"] = time.perf_counter_ns()
            if prof is not None:
                prof["receive"] = time.monotonic_ns()
            # draft_prelaunch_device: A gathers the slot itself; mirror and copy event follow its launch.
            prelaunched = ready is not None and ready.get("prelaunch", False)
            mirror = ready["mirror"] if ready is not None else self.receiver.stage_mirror
            if not prelaunched:
                mirror(round_id)
            if stamps is not None and not prelaunched:  # a prelaunched round stamps its mirror after A's launch
                stamps["mirror"] = time.perf_counter_ns()
            staged = self._staged if (self._staged is not None and
                                      self._staged[0] == round_id) else None
            self._staged = None
            key = ready["key"] if ready is not None else (
                staged[1] if staged is not None else self.key_for(self.tracker, round_id))
            if stamps is not None:
                stamps["key"] = time.perf_counter_ns()
            failure = None
            post_finished = False
            if key is None:
                if self._fence_free:
                    self._finish_pending_round()
                if self._tail_trace:
                    self._lines.line(f"MAILBOX_ID side=draft event=branch command_id={command_id} round={round_id} branch=capacity_fallback")
                if self.fallback is None:
                    raise RuntimeError("chain capacity fallback requires a host publisher")
                key = self.fallback(packet, taps, round_id)
            if key is None:
                if hasattr(self.receiver, "mark_copy_done"):
                    self.receiver.mark_copy_done(round_id)
                if after_miss is not None:
                    self.snapshot_blank_round(round_id + 1)
            else:
                entry = ready["entry"] if ready is not None else (
                    staged[2] if staged is not None else self.graph.prepare(key))
                if self._anatomy_lite:
                    entry.buffers['_lite_command_ns'] = lite_command_ns
                if stamps is not None:
                    stamps["prepare"] = time.perf_counter_ns()
                if prelaunched:
                    pass  # draft_prelaunch_device: segment A gathers the pushed slot itself
                elif ready is not None:
                    entry.buffers["envelope"].copy_(ready["source"], non_blocking=True)
                elif self._host_lean and "envelope" in entry.buffers and hasattr(self.receiver, "buffers"):
                    entry.buffers["envelope"].copy_(
                        self.receiver.buffers[self._slot(round_id)],
                        non_blocking=True)
                else:
                    entry.buffers["packet"].copy_(packet, non_blocking=True)
                    entry.buffers["taps"].copy_(taps, non_blocking=True)
                    if "hybrid_recurrent" in entry.buffers:
                        source = self.receiver.hybrid_views[self._slot(round_id)]
                        for name, value in zip(("hybrid_recurrent", "hybrid_conv",
                                                "hybrid_keys", "hybrid_values"), source):
                            entry.buffers[name].copy_(value, non_blocking=True)
                if "hybrid_recurrent" in entry.buffers:
                    from jetspec.engines.jetspec_plus_plus.wire.hybrid import append_hybrid_kv
                    front = entry.buffers["front"]
                    front.hybrid_recurrent.copy_(entry.buffers["hybrid_recurrent"])
                    front.hybrid_conv.copy_(entry.buffers["hybrid_conv"])
                    if setting_fn(run_config, 'engine.engine_settings.hybrid_state_audit', "0") == "1" and self.seq_id >= 0:
                        from jetspec.engines.jetspec_plus_plus.wire.hybrid import state_digest
                        self._lines.line("HYBRID_STATE_DRAFT " +
                                         f"round={int(entry.buffers['packet'][4].item())} " +
                                         f"sha256={state_digest(front.hybrid_recurrent, front.hybrid_conv)}")
                    append_hybrid_kv(
                        front.hybrid_prefix_key, front.hybrid_prefix_value,
                        entry.buffers["hybrid_keys"], entry.buffers["hybrid_values"],
                        entry.buffers["packet"][8], entry.buffers["packet"][5])
                copy_done = (ready["copy_done"] if ready is not None else
                             getattr(self.receiver, "mark_copy_done", None))
                # draft_prelaunch_device: A and A_inc gather the slot, so a round that runs them
                # records its copy event after A, prepared or not (the redraft route runs A0).
                gathers = prelaunched or (self._prelaunch is not None and not redraft
                                          and entry.buffers.get("_prelaunch_device", False))
                # ... and reads its host-decoded L from the mapped word of the slot it gathers.
                gather_slot = None
                if gathers:
                    gather_slot = ready["slot"] if prelaunched else self._slot(round_id)
                if copy_done is not None and not gathers:
                    copy_done(round_id)
                if not self._host_lean:
                    if "expected_round" in entry.buffers:
                        entry.buffers["expected_round"].fill_(round_id)
                    if control is not None and "control_round" in entry.buffers:
                        entry.buffers["control_round"].fill_(control[0])
                        entry.buffers["control_L"].fill_(control[1])
                        if after_miss is not None and "control_after_miss" in entry.buffers:
                            entry.buffers["control_after_miss"].fill_(after_miss)
                if stamps is not None:
                    stamps["copy"] = time.perf_counter_ns()
                J_round, refresh = ready["choice"] if ready is not None else self.select(key)
                ctx_append = False
                if ctx_append_enabled:
                    if control is None:
                        raise RuntimeError("context KV append requires exact host L")
                    refresh_isolated = (ready["refresh_isolated"] if ready is not None else
                                        (setting_fn(run_config, 'method.method_settings.chain_fixed_config') in
                                         ("J1-R1", "J2-R1", "J3-R1", "J2-R2", "J3-R3")
                                         or (current_engine().execution in ("pipelined", "critical-path", "on")
                                             and bool(refresh))))
                    ctx_append = not chain_ctx_append_needs_full(
                        previous_key=self._ctx_last_key, key=key,
                        previous_length=self._ctx_last_length, length=control[1],
                        block=key.lanes, prior_refresh=self._ctx_prior_refresh,
                        prior_miss=self._ctx_prior_miss, miss=redraft,
                        refresh_isolated=refresh_isolated)
                # At a bucket transition and after a miss, full A rebuilds the
                # context but leaves the same early row-key snapshot as A_inc.
                full_ahead = (self._bucket_ahead and self._ctx_last_key is not None
                              and (key != self._ctx_last_key or self._ctx_prior_miss))
                ahead = (self._fence_free and ready is not None and ctx_append_enabled
                         and (ctx_append or full_ahead)
                         and not self.graph.check and not self.graph.ctx_kv_check)
                late_miss = (self._miss_finish_late and redraft and not self.inbox.last_eos
                             and self._pending_round is not None)
                if self._fence_free and not (ahead or late_miss):
                    self._finish_pending_round()
                if self._host_lean and not prelaunched:
                    slot = round_id % 2
                    host = entry.buffers["host_control_cpu"]
                    values = entry.buffers["host_control_view"]
                    if ahead:
                        host, values = entry.buffers["host_control_banks"][slot]
                        uploaded = entry.buffers["host_control_events"][slot]
                        if uploaded is not None and not uploaded.query():
                            uploaded.synchronize()
                    values[:5] = (round_id, control[0] if control is not None else 0,
                                  control[1] if control is not None else 0,
                                  after_miss if after_miss is not None else 0, J_round)
                    if values.shape[0] > 5:
                        values[5] = self._slot(round_id)  # draft_prelaunch_device: A's slot word
                    entry.buffers["host_control_device"].copy_(host, non_blocking=True)
                    if ahead:
                        uploaded = self.event_factory()
                        uploaded.record()
                        entry.buffers["host_control_events"][slot] = uploaded
                        entry.buffers["host_control_view"] = values
                        entry.buffers["host_control_cpu"] = host
                if gathers:
                    # draft_prelaunch_device: the outcome-free words went up at bind (or in the upload
                    # above); the host-decoded L goes to the slot's mapped word before A, which reads it,
                    # so A's intake still checks it against the packet's L. A prepared round's store
                    # is a host store, with no CUDA call before A's launch.
                    self._prelaunch.store_length(entry.buffers, round_id=round_id,
                                                 length=control[1] if control is not None else 0,
                                                 slot=gather_slot, prepared=prelaunched)
                fill = ready["fill"] if ready is not None else entry.buffers.get("after_swap_fill_prepare")
                if fill is not None:
                    fill(seq_id=self.seq_id, candidate_round=round_id + 1)
                recording = self.recorder is not None and not self.recorder.closed
                record_index = (len(self.recorder.rounds) + int(self._pending_round is not None)
                                if recording else None)
                if recording and self.recorder.last_key != key:
                    from jetspec.engines.jetspec_plus_plus.draft.segments import named_chain_state_tensors

                    self.recorder.write_state(record_index, key,
                                              named_chain_state_tensors(entry.buffers, self.rows))
                if stamps is not None:
                    stamps["select"] = time.perf_counter_ns()
                if prof is not None:
                    prof["select"] = time.monotonic_ns()
                scored_passes = None
                if self._wire_recorder is not None:
                    scored_passes = (1 if redraft else entry.buffers["row_ring"].select_pending(packet)[2])
                    if not ahead:
                        scored_passes = int(scored_passes)
                command_eos = self.inbox.last_eos
                segment_sample = None
                if (self._segment_events is not None and not command_eos and round_id > 0
                        and round_id % self._segment_events.every == 0):
                    segment_sample = self.seq_id, round_id
                raw_command = getattr(self.inbox, "last_raw_command", None)
                command_outcome = self.inbox.last_outcome
                complete_graph = None
                late = {}
                publish_plan = ready["publish_plan"] if ready is not None else None
                sent = False
                finishing_previous = False
        if key is not None:
            if self._lines.hold and command_eos:
                # draft_trim_host: nothing consumes the EOS round's publication, and its
                # replay takes a whole draft span. Write the request's lines before it,
                # as the untrimmed path has printed them by its replay hook; after it, the
                # last request's lines follow the measured phase's end.
                self._flush_deferred()
                self._write_lines(complete=True)
            try:
                redraft_done = None
                redraft_completion = None
                eval_started = time.perf_counter() if 'eval_audit' in entry.buffers else None
                capture_store = (self._wait_candidate_publish is not None
                                 and (tail is not None or eval_started is not None))
                if self._eval_draft_delay_seconds:
                    delay_started = time.perf_counter()
                    time.sleep(self._eval_draft_delay_seconds)
                    self._defer_print('EVAL_DRAFT_DELAY ', dict(
                        seq_id=self.seq_id, round=round_id,
                        requested_ms=self._eval_draft_delay_seconds * 1000,
                        elapsed_ms=(time.perf_counter() - delay_started) * 1000))
                if not fast_hit:
                    start_event = None
                prior_p_sync_event = self._last_p_sync_event
                if (((self.pre_stage is None) and (stamps is None) and (not redraft) and (not ctx_append_enabled) and (not self._prepost) and (not self._prepost_timing) and (not self._post_lean) and (tail is None) and (not gathers))):
                    self.graph.run(key, J_round=J_round, refresh=refresh, segment_sample=segment_sample)
                else:
                    options = wait_options if ready is not None else {}
                    if ready is not None:
                        options["prepared"] = ready["graph_plans"][ctx_append]
                        if first_launched is not None:
                            options["first_launched"] = first_launched
                    elif self.pre_stage is not None or self._prepost or self._post_lean:
                        def after_replay():
                            nonlocal post_finished
                            if self._prepost and not self.inbox.last_eos:
                                self.receiver.post(round_id + 1, group=self.request_group,
                                                   store=self.store, command_id=command_id + 1)
                                self._preposted = (round_id + 1, command_id + 1)
                            if self.pre_stage is not None:
                                self._stage_following(round_id, stamps)
                            if self._post_lean:
                                self._finish_post(round_id)
                                post_finished = True
                            self._flush_deferred()
                        options["on_replay"] = after_replay
                    if ready is None and (stamps is not None or self._prepost_timing or tail is not None
                                          or prof is not None):
                        # With ATTN3 the graph stamps launch at A1, after the exact-L plan.
                        def on_first_launch():
                            nonlocal start_event
                            if tail is not None:
                                tail["launch"] = time.perf_counter_ns()
                            if stamps is not None:
                                stamps["launch"] = time.perf_counter_ns()
                            if prof is not None:
                                prof["launch"] = time.monotonic_ns()
                            if self._prepost_timing and entry.buffers["packet"].is_cuda:
                                start_event = torch.cuda.Event(enable_timing=True)
                                start_event.record()
                        options["on_first_launch"] = on_first_launch
                    if stamps is not None:
                        stamps["run_call"] = time.perf_counter_ns()
                    if redraft:
                        def second_delivery(buffers, packet):
                            nonlocal redraft_done, redraft_completion
                            if tail is not None:
                                tail["redraft_sync"] = time.perf_counter_ns()
                            if capture_store:
                                redraft_completion = StoreCompletion()
                                self.publish_redraft(buffers, round_id, completion=redraft_completion)
                            else:
                                self.publish_redraft(buffers, round_id)
                            if "eval_redraft_audit" in buffers and not self.inbox.last_eos:
                                from jetspec.engines.jetspec_plus_plus.runtime.profile import round_audit
                                self._defer_print("EVAL_ROUND ", round_audit(
                                    buffers, seq_id=self.seq_id, round_id=round_id,
                                    j=J_round, r=int(refresh), rows=key.R, redraft=True, run_config=run_config))
                            if redraft_completion is None:
                                redraft_done = time.perf_counter()
                                if tail is not None:
                                    tail["redraft_published"] = time.perf_counter_ns()
                            if "redraft_home" in buffers:
                                self.snapshot_published_keys(buffers["redraft_home"],
                                                             redraft=True, run_config=run_config if run_config is not None else getattr(self, 'run_config', None))
                        options.update(miss=True, after_redraft=second_delivery)
                        if self._wait_candidate_publish is not None:
                            # A1_hyp can overlap the write. P may wait for peer retirement.
                            options["before_publish"] = self._wait_candidate_publish
                        if late_miss:
                            def finish_previous():
                                nonlocal finishing_previous
                                finishing_previous = True
                                self._finish_pending_round()
                                finishing_previous = False

                            # The previous store ID was advanced at P. Finish
                            # its host records after enqueue, before delivery.
                            options["after_redraft_launch"] = finish_previous
                    if ctx_append_enabled:
                        options["ctx_append"] = ctx_append
                    if ahead:
                        snapshots = entry.buffers["fence_free_snapshots"][round_id % 2]
                        want_early_event = (
                            self._overlap_publish and prelaunched and not command_eos and not redraft
                        )

                        def early_keys():
                            mstream = (self._prelaunch.mirror_stream
                                       if (want_early_event and copy_done is not None
                                           and self._prelaunch is not None)
                                       else None)
                            if mstream is not None:
                                with torch.cuda.stream(mstream):
                                    late["early_keys"] = self._copy_round_tensor(
                                        entry.buffers["keys"], snapshots["early_keys"])
                                    ek_idx = round_id % 2
                                    ek_ev = self._early_keys_events[ek_idx]
                                    if ek_ev is None:
                                        ek_ev = torch.cuda.Event(enable_timing=False)
                                        self._early_keys_events[ek_idx] = ek_ev
                                    ek_ev.record(mstream)
                                    late["early_keys_event"] = ek_ev
                                return
                            late["early_keys"] = self._copy_round_tensor(
                                entry.buffers["keys"], snapshots["early_keys"])
                            if want_early_event:
                                ek_idx = round_id % 2
                                ek_ev = self._early_keys_events[ek_idx]
                                if ek_ev is None:
                                    ek_ev = (torch.cuda.Event(enable_timing=False)
                                             if entry.buffers["packet"].is_cuda else self.event_factory())
                                    self._early_keys_events[ek_idx] = ek_ev
                                ek_ev.record()
                                late["early_keys_event"] = ek_ev

                        def freeze():
                            if prof is not None:
                                prof["enqueued"] = time.monotonic_ns()
                            late["buffers"] = self._freeze_round(entry.buffers, snapshots)
                            late["passes"] = (self._copy_round_tensor(scored_passes)
                                             if isinstance(scored_passes, torch.Tensor) else scored_passes)
                            if prof is not None:
                                prof["frozen"] = time.monotonic_ns()

                        before_publish = self._finish_pending_round
                        if prof is not None:
                            def before_publish():
                                prof["finish_prior"] = time.monotonic_ns()
                                self._finish_pending_round()
                                prof["finished_prior"] = time.monotonic_ns()

                        options.update(on_keys=early_keys, after_enqueue=freeze,
                                       before_publish=before_publish, defer_finish=True)
                    if gathers:
                        keys_hook = options.get("on_keys")

                        def after_first_launch():
                            self._prelaunch.launched(gather_slot)  # A has read the mapped L once this runs
                            if prelaunched:
                                if stamps is not None:
                                    stamps["mirror_start"] = time.perf_counter_ns()
                                # on the mirror stream: the post-lean sync on it does not wait for A
                                self._prelaunch.stage_mirror(mirror, round_id)
                                if stamps is not None:
                                    stamps["mirror"] = time.perf_counter_ns()
                            if copy_done is not None:
                                if prelaunched:
                                    self._prelaunch.copy_done(copy_done, round_id)  # after the mirror and A
                                else:
                                    copy_done(round_id)
                            if keys_hook is not None:
                                keys_hook()

                        options["on_keys"] = after_first_launch
                    if publish_plan is not None:
                        def publish_first():
                            nonlocal sent, store_completion
                            if self._anatomy_lite:
                                buffers = late["buffers"] if ahead else entry.buffers
                                buffers["_lite_chain_end_ns"] = time.monotonic_ns()
                            if tail is not None:
                                tail["sync"] = time.perf_counter_ns()
                            if prof is not None:
                                prof["sync"] = time.monotonic_ns()
                            store_completion = publish_plan[0]()
                            sent = True
                            if tail is not None and self._wait_candidate_publish is None:
                                tail["published"] = time.perf_counter_ns()
                            if prof is not None and store_completion is None:
                                prof["stored"] = time.monotonic_ns()

                        options["on_publish"] = publish_first
                    complete_graph = self.graph.run(key, J_round=J_round, refresh=refresh,
                                                    segment_sample=segment_sample, **options)
                    if ahead:
                        # A store consumer can be waiting for these bytes before
                        # sending its next outcome. The ordinary path sends the immutable
                        # P wire before the next inbox wait and defers accounting past A.
                        # draft_host_fast can defer P's host sync across the next hit's
                        # A/B1r launch once early_keys has settled on the host.
                        can_defer_publish = (
                            self._overlap_publish
                            and prelaunched
                            and not command_eos
                            and not redraft
                            and complete_graph is not None
                            and getattr(complete_graph, "fence_event", None) is not None
                            and late.get("early_keys") is not None
                            and late.get("early_keys_event") is not None
                            and getattr(self.inbox, "transport", None) is not None
                            and getattr(self.inbox, "pair_source", None) == "push"
                        )

                        def flush_publish(skip_snap=can_defer_publish):
                            complete_graph.publish_first()
                            if not sent:
                                try:
                                    complete_graph()
                                except ChainPublishedError:
                                    if can_defer_publish:
                                        # The original round has returned. Deliver its P wire
                                        # before raising in the next poll or replay.
                                        self._pending_round = None
                                        self._ctx_last_key = None
                                        publish_plan[0]()
                                        if self._wait_candidate_publish is not None:
                                            self._wait_candidate_publish()
                                    raise
                                raise RuntimeError("fence-free chain did not publish")
                            if not self._trim and not self._host_fast:
                                self._check_early_keys(late, command_eos)
                            if (after_miss is not None and "wire_home" in entry.buffers
                                    and not (skip_snap and self._fast_snapshots[(round_id + 1) % 3] is not None
                                             and self._fast_snapshots[(round_id + 1) % 3][0] == round_id + 1)):
                                self.snapshot_published_keys(entry.buffers["wire_home"], run_config=run_config)
                            if prof is not None:
                                prof["keyed"] = time.monotonic_ns()

                        if can_defer_publish:
                            self._pending_publish = (
                                flush_publish,
                                round_id,
                                complete_graph.fence_event,
                                late["early_keys"],
                                late["early_keys_event"],
                                after_miss is not None,
                            )
                        else:
                            flush_publish()
                if not ahead and not sent and self._anatomy_lite:
                    entry.buffers['_lite_chain_end_ns'] = time.monotonic_ns()
                if ctx_append_enabled:
                    self._ctx_last_key = key
                    self._ctx_last_length = control[1]
                    self._ctx_prior_refresh = refresh
                    self._ctx_prior_miss = redraft
                if not ahead and not sent and tail is not None:
                    tail["sync"] = time.perf_counter_ns()
                if ahead and self._prepost_timing:
                    self._last_p_sync_event = complete_graph.fence_event
                if not ahead and self._prepost_timing and entry.buffers["packet"].is_cuda:
                    if prior_p_sync_event is not None and start_event is not None:
                        self._lines.record("CHAIN_PREPOST_TIMING ", dict(
                            round=round_id, p_sync_to_next_a_ms=round(
                                prior_p_sync_event.elapsed_time(start_event), 3)))
                    self._last_p_sync_event = torch.cuda.Event(enable_timing=True)
                    self._last_p_sync_event.record()
            except ChainPublishedError as error:
                if finishing_previous or (ahead and complete_graph is None):
                    raise  # The previous round failed before this round's P.
                ahead = False
                # Graph errors are raised after Seg P, so its immutable wire still
                # has to reach the verifier before the draft rank stops.
                failure = error
                self._ctx_last_key = None
            def finish_round():
                nonlocal entry, packet, taps, scored_passes, store_completion
                record_device = entry.buffers["packet"].device
                if ahead:
                    complete_graph()
                    ek_ev = late.get("early_keys_event")
                    if ek_ev is not None and not ek_ev.query():
                        ek_ev.synchronize()
                    if self._trim or self._host_fast:
                        # draft_trim_host checks the snapshot after the P wire leaves.
                        # With split sync, only completion joins the frozen copies.
                        self._check_early_keys(late, command_eos)
                    entry = SimpleNamespace(buffers=late["buffers"])
                    packet = entry.buffers.get("packet", packet)
                    taps = entry.buffers.get("taps", taps)
                    scored_passes = int(late["passes"]) if late["passes"] is not None else None
                    if self._prepost_timing and prior_p_sync_event is not None and start_event is not None:
                        self._lines.record("CHAIN_PREPOST_TIMING ", dict(
                            round=round_id, p_sync_to_next_a_ms=round(
                                prior_p_sync_event.elapsed_time(start_event), 3)))
                if recording and not self.recorder.closed:
                    self.recorder.write_round(len(self.recorder.rounds) if ahead else record_index, dict(
                        round=round_id, key=asdict(key), J_round=J_round,
                        request=len(self.recorder.admissions) - 1,
                        command=raw_command,
                        control=control, redraft=redraft,
                        reserved_bytes=torch.cuda.memory_reserved(record_device),
                        captured_segments=sum(len(item.graphs)
                                              for item in self.graph.entries.values()),
                        refresh=refresh, packet=packet, taps=taps,
                        outputs={name: entry.buffers[name] for name in RECORD_OUTPUTS
                                 if name in entry.buffers}))
                if miss_enabled:
                    entry.buffers["host_redrafted"] = redraft
                if publish_plan is not None:
                    deferred_publish = publish_plan[1](entry.buffers)
                elif capture_store or (prof is not None and self._wait_candidate_publish is not None):
                    store_completion = StoreCompletion()
                    deferred_publish = self.publish(entry.buffers, round_id, completion=store_completion)
                else:
                    deferred_publish = self.publish(entry.buffers, round_id)
                if publish_plan is not None:
                    if branch_print is not None:
                        branch_print()
                    self._flush_deferred()
                if eval_started is not None and not command_eos:
                    if capture_store:
                        def eval_record():
                            stored = self._logged_store_stamp(store_completion)
                            redrafted = self._logged_store_stamp(redraft_completion)
                            started_ns = round(eval_started * 1e9)
                            return dict(
                                seq_id=self.seq_id, round=round_id,
                                total_ms=None if stored is None else (stored.perf_ns - started_ns) / 1e6,
                                redraft_ms=(None if redrafted is None else
                                            (redrafted.perf_ns - started_ns) / 1e6))

                        self._defer_print('EVAL_DRAFT_TIMING ', eval_record)
                    else:
                        eval_done = time.perf_counter()
                        self._defer_print('EVAL_DRAFT_TIMING ', dict(
                            seq_id=self.seq_id, round=round_id,
                            total_ms=(eval_done - eval_started) * 1000,
                            redraft_ms=(None if redraft_done is None else
                                        (redraft_done - eval_started) * 1000)))
                if "eval_audit" in entry.buffers and not command_eos:
                    from jetspec.engines.jetspec_plus_plus.runtime.profile import round_audit
                    self._defer_print("EVAL_ROUND ", round_audit(
                        entry.buffers, seq_id=self.seq_id, round_id=round_id + 1,
                        j=J_round, r=int(refresh), rows=key.R, run_config=run_config))
                if self._wire_recorder is not None:
                    if redraft:
                        self._wire_recorder.redraft(entry.buffers, round_id=round_id, run_config=run_config)
                    self._wire_recorder.capture(entry.buffers, round_id=round_id + 1,
                                                scored_passes=scored_passes, run_config=run_config if run_config is not None else getattr(self, 'run_config', None))
                if tail is not None:
                    if not sent and self._wait_candidate_publish is None:
                        tail["published"] = time.perf_counter_ns()
                    tail_record = dict(
                        seq_id=self.seq_id, round=round_id, key=getattr(key, "L_bucket", key),
                        L=(None if command_outcome is None else command_outcome[1]),
                        staged=staged is not None, redraft=redraft, stamps_ns=tail,
                        segments_ms=getattr(self.graph, "last_ms", {}).get(key, {}),
                        device_span_ms=getattr(self.graph, "last_span_ms", {}).get(key))
                    if self._wait_candidate_publish is None:
                        self._defer_print("CHAIN_TAIL_TRACE ", tail_record)
                    else:
                        def tail_with_store_stamps():
                            stamp = self._logged_store_stamp(store_completion)
                            if stamp is not None:
                                tail["published"] = stamp.perf_ns
                            stamp = self._logged_store_stamp(redraft_completion)
                            if stamp is not None:
                                tail["redraft_published"] = stamp.perf_ns
                            return tail_record

                        self._defer_print("CHAIN_TAIL_TRACE ", tail_with_store_stamps)
                if not ahead and after_miss is not None and "wire_home" in entry.buffers:
                    self.snapshot_published_keys(entry.buffers["wire_home"], run_config=run_config if run_config is not None else getattr(self, 'run_config', None))
                if (self._prepost or self._post_lean) and deferred_publish is not None:
                    self._deferred.append(deferred_publish)
                if stamps is not None:
                    stamps["published"] = time.perf_counter_ns()
                    us = lambda start, end: round((stamps[end] - stamps[start]) / 1000, 1)
                    # draft_prelaunch_device: a prelaunched round stages its mirror after A's launch, so
                    # mirror_us is that staging and key_us runs from the receive.
                    after_launch = "mirror_start" in stamps
                    self._defer_print("CHAIN_HANDOFF_DRAFT ", dict(
                        seq_id=self.seq_id, round=round_id, staged=staged is not None,
                        post_us=us("command", "posted"),
                        receive_wait_us=us("posted", "receive"),
                        mirror_us=us("mirror_start", "mirror") if after_launch else us("receive", "mirror"),
                        key_us=us("receive", "key") if after_launch else us("mirror", "key"),
                        prepare_us=us("key", "prepare"),
                        copy_us=us("prepare", "copy"),
                        select_us=us("copy", "select"),
                        run_preamble_us=us("run_call", "launch"),
                        receive_to_launch_us=us("receive", "launch"),
                        replay_stage_us=round(stamps.get("stage_us", 0), 1)))

            if ahead:
                self._pending_round = finish_round
            else:
                finish_round()
        if not host_fast or self.inbox.last_eos:
            self._release_held()  # after the publish sync, so A has run
        if not post_finished:
            self._finish_post(round_id)
        if self._wait_lean:
            self._wait_last_key = key
        self.next_round += 1
        if self._prepost and self.inbox.last_eos:
            self._flush_deferred()
        if self._segment_events is not None and self.inbox.last_eos:
            self._flush_segment_events()
        if prof is not None:
            prof["return"] = time.monotonic_ns()

            def profile_record():
                stamp = store_completion.stamp() if store_completion is not None else None
                if stamp is not None:
                    prof["stored"] = stamp.monotonic_ns
                return dict(seq_id=self.seq_id, round=round_id, stamps_ns=prof)
            self._profile_lines.record("DRAFT_HOST_STAMPS ", profile_record)
        if failure is None and self._length_check is not None:
            failure = self._length_check.take_failure()
        if failure is not None:
            if self._wait_candidate_publish is not None:
                self._wait_candidate_publish()
            raise failure
        return "outcome"

    @staticmethod
    def _check_early_keys(late, command_eos) -> None:
        frozen = late["buffers"]
        if (not torch.equal(late["early_keys"], frozen["keys"])
                or bool(frozen["published"]) != (not command_eos)):
            raise RuntimeError("chain early key/visibility snapshot differs from P")

    def _finish_post(self, round_id: int, *, hold_release: bool = False) -> None:
        self._release_held()
        slot = self._slot(round_id)
        event = (self._release_events[slot] if self._release_events is not None
                 else self.event_factory())
        event.record()
        if hold_release:
            # draft_prelaunch_device: the slot's copy event follows segment A, which gathers the slot, and the
            # transport's release waits on it. In the replay hook A is still running, so the round releases
            # the slot after its publish sync instead: the hook's host work, the next receive and
            # the next round's plan do not wait for A. The slot comes back three commands later.
            self._held_release = (round_id, event)
        else:
            self.receiver.release(round_id, event)
        if self._post_lean:
            mirror_event = self.receiver.mirror_events[slot]
            if mirror_event is not None and hasattr(mirror_event, "synchronize"):
                mirror_event.synchronize()
        for outcome in self.receiver.poll_mirrors():
            if outcome.seq_id != self.seq_id:
                raise RuntimeError("chain outcome changed sequence ID")
            self.tracker.mirror(round_id=outcome.round, L=outcome.L,
                                eos=bool(outcome.eos_flag))
            if self._length_check is not None:
                self._length_check.mirrored(outcome.round, outcome.L)
            if self._prepost and outcome.round == round_id and bool(outcome.eos_flag) != bool(
                    self.inbox.last_eos):
                raise RuntimeError("prepost host EOS differs from outcome mirror")

    def _release_held(self) -> None:
        held, self._held_release = self._held_release, None
        if held is not None:
            self.receiver.release(*held)

    def _stage_following(self, round_id: int, stamps=None) -> None:
        start = time.perf_counter_ns() if stamps is not None else None
        self._staged = self.pre_stage(self.tracker, round_id + 1)
        if stamps is not None:
            stamps["stage_us"] = (time.perf_counter_ns() - start) / 1000

    def _logged_store_stamp(self, completion):
        if completion is not None:
            return completion.stamp(None if self._lines.hold else self._wait_candidate_publish)

    def _defer_print(self, prefix: str, payload) -> None:
        def emit():
            self._lines.record(prefix, payload)
        if self._prepost or self._post_lean:
            self._deferred.append(emit)
        else:
            emit()

    def _flush_deferred(self) -> None:
        deferred, self._deferred = self._deferred, []
        for emit in deferred:
            emit()

    def _flush_segment_events(self) -> None:
        prefix = 'CHAIN_SEGMENT_EVENTS '
        overhead = len(prefix) + len('[]\n')
        chunk, size = [], overhead
        for row in self._segment_events.read_ready():
            # Compact JSON uses ASCII, so character counts are pipe byte counts.
            text = json.dumps(row, separators=(',', ':'))
            if overhead + len(text) > PIPE_ATOMIC_BYTES:
                raise ValueError('segment event sample exceeds the atomic log line size')
            if chunk and size + len(text) + 1 > PIPE_ATOMIC_BYTES:
                self._lines.line(prefix + '[' + ','.join(chunk) + ']')
                chunk, size = [], overhead
            size += len(text) + bool(chunk)
            chunk.append(text)
        if chunk:
            self._lines.line(prefix + '[' + ','.join(chunk) + ']')

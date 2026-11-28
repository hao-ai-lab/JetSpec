"""Round observation with delayed, query-only CUDA event collection.

Rows: seq, round, start, intake start/end, verify start/end, outcome publish
start/end, round end (CLOCK_MONOTONIC ns), replay-to-logits GPU milliseconds.
Version 2 appends named monotonic target-host stamps. Compression happens after
generation, outside the timed serving loop. No host stamp waits for device work.
Device verify payloads carry a sidecar aligned with the same round rows.
"""
import base64
import json
from time import monotonic_ns
import zlib


VERIFY_DEVICE_FIELDS = ('target_verify_device_ms', 'target_verify_commit_tail_ms',
                        'target_verify_replay_to_commit_ms')


def enabled(run_config=None, *, engine=None):
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    from jetspec.engines.jetspec_plus_plus.serving.settings import setting
    engine = current_engine() if engine is None else engine
    return (engine.record == 'anatomy'
            or setting(run_config, 'engine.engine_settings.anatomy_lite', '0') != '0')


def target_host_stamps(jetspec, run_config=None, *, engine=None):
    from jetspec.engines.jetspec_plus_plus.serving.settings import setting
    from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
    return jetspec and ((engine if engine is not None else current_engine()).kind == 'reference'
                       or setting(run_config, 'engine.engine_settings.device_host_stamps', '0') == '1')


def pack(rows):
    raw = json.dumps(rows, separators=(',', ':')).encode()
    schema = 'jetspec.anatomy_lite/2' if rows and len(rows[0]) == 12 else 'jetspec.anatomy_lite/1'
    return dict(schema=schema, clock='CLOCK_MONOTONIC',
                rounds=len(rows), rows_zlib=base64.b64encode(zlib.compress(raw)).decode())


class _DeviceVerifyTimes(list):
    """Observe the existing native metric without wrapping the verifier.

    perf_counter and monotonic_ns share CLOCK_MONOTONIC. The append clock is
    the end boundary; recover its start from the unchanged elapsed duration.
    The append-site clock lag shifts both boundaries equally, preserving the
    native interval and exposing entry/tail work in the surrounding call.
    """
    def __init__(self, values, timing):
        super().__init__(values)
        self.timing = timing

    def __deepcopy__(self, memo):
        # Request snapshots contain float durations, never the live CUDA observer.
        copied = list(self)
        memo[id(self)] = copied
        return copied

    def append(self, duration):
        timing = self.timing
        if timing.active is not None:
            ended = timing.clock()
            timing.active[11].update(device_verify_start=ended-round(duration*1e9),
                                     device_verify_end=ended)
        super().append(duration)


class RoundTiming:
    def __init__(self, event_factory=None, clock=monotonic_ns, stream=None, host_stamps=True):
        if event_factory is None:
            import torch
            event_factory = lambda: torch.cuda.Event(enable_timing=True)
            if stream is None:
                stream = torch.cuda.current_stream()
        # Target replay and logits use this rank's serving stream throughout.
        self.stream = stream
        self.pool = [(event_factory(), event_factory()) for _ in range(4)]
        self.event_factory = event_factory
        self.verify_pool = []
        self.clock = clock
        self.pending = []
        self.verify_pending = []
        self.prelaunched_rows = set()
        self.rows = []
        self.active = None
        self.events = None
        self.device_verify = False
        self.previous = None
        self.host_stamps = host_stamps
        self.observations = []
        self.round_observation = None

    def observe_device_verify(self, metrics):
        if self.host_stamps:
            metrics['target_verify_times'] = _DeviceVerifyTimes(metrics['target_verify_times'], self)

    def drain(self):
        remaining = []
        for row, events in self.pending:
            if events[1].query():
                row[10] = round(events[0].elapsed_time(events[1]), 6)
                self.pool.append(events)
            else:
                remaining.append((row, events))
        self.pending = remaining

    def begin(self, seq_id, round_id, start=None):
        self.drain()
        self.active = [seq_id, round_id, self.clock() if start is None else start,
                       0, 0, 0, 0, 0, 0, 0, None]
        if self.host_stamps:
            self.active.append({})
        if self.host_stamps and self.previous is not None and self.previous[0] == seq_id:
            self.previous[11]['next_start'] = self.active[2]
        self.rows.append(self.active)

    def mark(self, index):
        self.active[index] = self.clock()

    def stamp(self, name):
        if self.host_stamps and self.active is not None:
            self.active[11][name] = self.clock()

    def observe(self, name, value):
        """Store a measured duration on the active round."""
        if self.active is not None:
            if self.round_observation is None:
                self.round_observation = {}
            self.round_observation[name] = value

    def close_step(self):
        if self.host_stamps and self.previous is not None:
            self.previous[11]['step_return'] = self.clock()

    def close_native_step(self, started, duration):
        if (self.host_stamps and self.previous is not None
                and 'device_verify_end' in self.previous[11]):
            self.previous[11].update(native_step_start=round(started*1e9),
                                     native_step_end=round((started+duration)*1e9))

    def gpu_begin(self, *, device_verify=False, prelaunch=False):
        if self.active is None:
            return
        if device_verify:
            events = (self.verify_pool.pop() if self.verify_pool else
                      tuple(self.event_factory() for _ in range(5)))
        else:
            events = self.pool.pop() if self.pool else None
        if events is not None:
            events[0].record(self.stream)
        if not prelaunch:
            self.device_verify = device_verify
            self.events = events
            self.stamp('replay_start')
        return events

    def consume_prelaunch_gpu(self, events):
        self.stamp('replay_start')
        self.stamp('logits_end')
        self.events = events
        self.device_verify = events is not None
        if self.device_verify:
            self.prelaunched_rows.add(tuple(self.active[:2]))

    def gpu_end(self, *, prelaunch_events=None):
        if prelaunch_events is not None:
            prelaunch_events[1].record(self.stream)
            return
        self.stamp('logits_end')
        if self.active is not None and self.events is not None:
            self.events[1].record(self.stream)

    def verify_accept_begin(self):
        if self.device_verify:
            self.events[2].record(self.stream)

    def verify_accept_end(self):
        if self.device_verify:
            self.events[3].record(self.stream)

    def verify_commit(self):
        if self.device_verify:
            event = self.events[4]
            event.record(self.stream)
            return event

    def finish(self):
        self.mark(9)
        self.previous = self.active
        if self.events is not None:
            pending = self.verify_pending if self.device_verify else self.pending
            pending.append((self.active, self.events))
        if self.round_observation is not None:
            self.observations.append((*self.active[:2], self.round_observation))
            self.round_observation = None
        self.active = self.events = None
        self.device_verify = False

    def export_observations(self):
        result, self.observations = self.observations, []
        return result

    def export(self):
        self.drain()
        verify_rows = {}
        # The verifier already waited for the commit mirror event. Read back
        # timestamps after generation, outside all timed serving rounds.
        for row, events in self.verify_pending:
            start, logits, accept_start, accepted, commit = events
            if not commit.query():
                raise RuntimeError('verify commit event is incomplete at export')
            forward_ms = start.elapsed_time(logits)
            row[10] = round(forward_ms, 6)
            shared_ms = forward_ms + accept_start.elapsed_time(accepted)
            tail_ms = accepted.elapsed_time(commit)
            verify_rows[tuple(row[:2])] = [
                round(ms, 6) for ms in (shared_ms, tail_ms, shared_ms + tail_ms)]
            self.verify_pool.append(events)
        self.verify_pending.clear()
        payload = pack(self.rows)
        if verify_rows:
            payload['target_verify_device'] = [
                verify_rows.get(tuple(row[:2])) for row in self.rows]
        if self.prelaunched_rows:
            payload['target_verify_prelaunched'] = [
                tuple(row[:2]) in self.prelaunched_rows for row in self.rows]
            self.prelaunched_rows.clear()
        self.rows = []
        self.previous = None
        return payload

"""Compose the real U1, U2, and U3 bodies for one N=1 chain key."""
from __future__ import annotations

from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled, kernel_value

import os
import time

import torch

from jetspec.engines.jetspec_plus_plus.wire.contract import ChainKey
from jetspec.engines.jetspec_plus_plus.wire.contract import Offset
from jetspec.engines.jetspec_plus_plus.wire.contract import OUTCOME_WORDS
from jetspec.engines.jetspec_plus_plus.wire.contract import allocate_buffers
from jetspec.engines.jetspec_plus_plus.wire.contract import outcome_message_views
from jetspec.engines.jetspec_plus_plus.wire.contract import rng_words
from jetspec.engines.jetspec_plus_plus.draft.state import ChainRngTable
from jetspec.engines.jetspec_plus_plus.draft.publish import ChainPublisher
from jetspec.engines.jetspec_plus_plus.runtime.env import context_append_enabled
from jetspec.engines.jetspec_plus_plus.runtime.pass_labels import chain_labels
from jetspec.engines.jetspec_plus_plus.runtime.read_log import write_log_line


def seed_front_from_admission(front, sequence, decoder, thresholds, dataset, run_config=None):
    """Transfer the admission decoder frame and K/V into stable chain pointers."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    from jetspec.engines.jetspec_plus_plus.models.fast import dataset_entry

    staged = sequence.staged.predicted_hidden
    if staged is None or staged.shape != front.staged_hidden.shape:
        raise ValueError("admission lacks a full static C1 prediction block")
    prefix = decoder._prefixes.get(id(sequence))
    expected = sequence.taps.shape[0]
    if prefix is None or prefix.length != expected:
        raise ValueError("admission decoder prefix has the wrong committed length")
    front.staged_hidden.copy_(staged)
    for layer, (key, value) in front.decoder_prefix_kv.items():
        if layer not in prefix.kv:
            raise ValueError("admission decoder prefix is missing a layer")
        source_key, source_value = prefix.kv[layer]
        key[..., :expected, :].copy_(source_key[..., :expected, :])
        value[..., :expected, :].copy_(source_value[..., :expected, :])
    if getattr(front, "hybrid_recurrent", None) is not None:
        front.hybrid_recurrent.copy_(sequence.hybrid_recurrent)
        front.hybrid_conv.copy_(sequence.hybrid_conv)
        if sequence.hybrid_prefix_key.shape[0] > front.hybrid_prefix_key.shape[0]:
            raise ValueError("hybrid admission prefix exceeds static decoder capacity")
        front.hybrid_prefix_key.zero_()
        front.hybrid_prefix_value.zero_()
        front.hybrid_prefix_key[:sequence.hybrid_prefix_key.shape[0]].copy_(
            sequence.hybrid_prefix_key)
        front.hybrid_prefix_value[:sequence.hybrid_prefix_value.shape[0]].copy_(
            sequence.hybrid_prefix_value)
    coverage = setting(run_config, 'method.method_settings.anchor_coverage', '0.99')
    anchor = thresholds['anchor_predictor']
    if setting(run_config, 'method.method_settings.anchor_drej', '0') == '1':
        values = dataset_entry(anchor['drej_top1_grouped'], dataset)[coverage]
        cutoffs = (float(values['drej-top1']['value']),
                   float(values['not-drej-top1']['value']))
    else:
        value = float(dataset_entry(anchor['pooled'], dataset)[coverage]['value'])
        cutoffs = (value, value)
    front.selection_thresholds.copy_(front.selection_thresholds.new_tensor(cutoffs))


def seed_row_ring_from_admission(ring, candidate, blocks, pass_indices=None, run_config=None):
    """Snapshot exactly the round-zero rows sent to the verifier."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    if candidate.round_id != 0:
        raise ValueError("admission row ring requires a round-zero candidate")
    if candidate.blocks.ndim != 2 or candidate.row_keys.shape != (candidate.blocks.shape[0], 2):
        raise ValueError("admission candidate requires keyed rows")
    rows, lanes = ring.rows.shape[1:]
    if candidate.blocks.shape[1] != lanes or candidate.blocks.shape[0] < rows:
        raise ValueError("admission candidate does not fit the chain row ring")
    scores = getattr(blocks, "predictor_p_top1", None)
    if scores is None or scores.ndim != 2 or scores.shape[1] != lanes:
        raise ValueError("admission lacks frozen row top-1 scores")
    staged = torch.zeros(rows, lanes, dtype=torch.float32, device=ring.rows.device)
    count = min(rows, scores.shape[0])
    fast = setting(run_config, 'engine.engine_settings.chain_admit_graph', "0") == "1"

    def upload(tensor, dtype=None):
        # JETSPEC_CHAIN_ADMIT_GRAPH: a host tensor goes up through pinned memory, so the
        # snapshot does not wait for the admission work queued ahead of it.
        tensor = tensor if dtype is None else tensor.to(dtype=dtype)
        if fast and tensor.device.type == "cpu" and ring.rows.device.type == "cuda":
            return tensor.pin_memory().to(ring.rows.device, non_blocking=True)
        return tensor.to(ring.rows.device)

    if fast:
        staged[:count].copy_(upload(scores[:count], staged.dtype))
    else:
        staged[:count].copy_(scores[:count].to(staged.device, dtype=staged.dtype))
    passes = torch.zeros(rows, dtype=torch.int64, device=ring.rows.device)
    if pass_indices is not None:
        if pass_indices.ndim != 1 or pass_indices.numel() < rows:
            raise ValueError("admission pass labels must cover the row ring")
        passes.copy_(pass_indices[:rows].to(passes.device, dtype=passes.dtype) + 1)
    ring.publish(0, upload(candidate.blocks[:rows]),
                 upload(candidate.row_keys[:rows]), staged, passes)
    if hasattr(ring, 'draft_top16_ids'):
        top = blocks.eval_draft_top16
        staged_top = (torch.full_like(ring.draft_top16_ids[0], -1),
                      torch.zeros_like(ring.draft_top16_probabilities[0]),
                      torch.zeros_like(ring.draft_token_probabilities[0]),
                      torch.zeros_like(ring.draft_pinned[0]))
        for target, value in zip(staged_top, top+blocks.eval_draft_values):
            target[:count].copy_(upload(value[:count]))
        ring.publish_candidates(0, *staged_top)
        from jetspec.engines.jetspec_plus_plus.draft.records import candidate_snapshot
        from jetspec.engines.jetspec_plus_plus.draft.records import append_proposal_record
        from jetspec.engines.jetspec_plus_plus.draft.records import proposal_record
        from jetspec.engines.jetspec_plus_plus.runtime.pass_labels import completed_label
        record = proposal_record(seq_id=candidate.seq_id, candidate_round=0,
            pass_label=completed_label(passes[0]), predictor_probabilities=None, anchor_logits=None,
            rejected=None, after_miss=False, k_set=list(range(count)), rows_requested=count,
            rows_published=count, rows_truncated=0, fallback_anchor=int(candidate.row_keys[0, 1]),
            published_keys=candidate.row_keys[:count], run_config=run_config)
        record.update(schema='jetspec.eval_round_candidates/1', record_kind='admission',
                      p_top1=staged[0].cpu().tolist(), q_shadow=None, shadow_argmax=None,
                      published_blocks=candidate.blocks[:count].cpu().tolist(),
                      draft_top16=candidate_snapshot(staged_top[0][0], staged_top[1][0]),
                      published_draft_top16=candidate_snapshot(*staged_top[:2]),
                      draft_token_ids=candidate.blocks[0].cpu().tolist(),
                      draft_token_probabilities=staged_top[2][0].cpu().tolist(),
                      draft_pinned=staged_top[3][0].cpu().tolist(),
                      published_draft_token_probabilities=staged_top[2].cpu().tolist(),
                      published_draft_pinned=staged_top[3].cpu().tolist(),
                      published_pass_labels=[completed_label(value) for value in passes[:count]])
        append_proposal_record(required_setting(run_config, 'engine.engine_settings.w280_record'), record, run_config=run_config)


def reseed_served_graph(graph, *, initial_ids, initial_taps, candidate, blocks,
                        admission_hidden, admission_tau, rng_rows, fake_packet, run_config=None):
    """Reuse captured pointers for a new sequence without a request-time capture."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    if not graph._prewarmed or not graph.entries:
        raise RuntimeError("chain graph must be fully captured before sequence reseed")
    shared = next(iter(graph.entries.values())).buffers
    tokens, tap_store, ring = (shared[name] for name in
                               ("tokens", "tap_store", "row_ring"))
    batch = setting(run_config, 'engine.engine_settings.chain_admit_batch', "0") == "1"
    timing = setting(run_config, 'engine.engine_settings.chain_admit_timing', "0") == "1"
    start = time.perf_counter() if timing else None
    if not batch:
        tokens.committed_ids.zero_()
    tokens.seed_committed(initial_ids)
    tokens.pending_draft_ids.zero_()
    tap_store.storage.zero_()
    tap_store.seed(initial_taps)
    if batch:
        ring.rows.zero_()
        ring.p_top1.zero_()
        ring.passes_run.zero_()
        ring.keys.fill_(-1)
        ring.rounds.copy_(torch.arange(3, device=ring.rounds.device))
    else:
        for old_round in range(3):
            ring.empty(old_round)
    seed_row_ring_from_admission(ring, candidate, blocks, admission_tau, run_config=run_config)
    if batch:
        targets = getattr(graph, "_admit_reseed_targets", None)
        if targets is None:
            targets = tuple(tuple(entry.buffers[name] if name != "rng_table"
                                  else entry.buffers[name].rows
                                  for name in ("admission_hidden", "admission_tau", "rng_table",
                                               "packet", "taps", "rp", "expected_round"))
                            for entry in graph.entries.values())
            graph._admit_reseed_targets = targets
        for column, source in enumerate((admission_hidden, admission_tau, rng_rows, fake_packet)):
            torch._foreach_copy_([target[column] for target in targets],
                                 [source] * len(targets))
        torch._foreach_zero_([target[column] for target in targets for column in (4, 5, 6)])
    else:
        for entry in graph.entries.values():
            buffers = entry.buffers
            buffers["admission_hidden"].copy_(admission_hidden)
            buffers["admission_tau"].copy_(admission_tau)
            buffers["rng_table"].rows.copy_(rng_rows)
            buffers["packet"].copy_(fake_packet)
            buffers["taps"].zero_()
            buffers["rp"].zero_()
            buffers["expected_round"].zero_()
    graph.last_ms.clear()
    graph.last_pre_a0_gap_ms.clear()
    graph.last_a0_to_a1_gap_ms.clear()
    graph.mix = {name: 0 for name in graph.mix}
    if hasattr(graph, "cap_mix"):
        graph.cap_mix = {name: 0 for name in graph.cap_mix}
    graph.fallback_counts = {name: 0 for name in graph.fallback_counts}
    graph.round_syncs = 0
    if timing:
        if initial_ids.is_cuda:
            torch.cuda.synchronize(initial_ids.device)
        write_log_line(f"A29_ADMIT2 reseed_ms={(time.perf_counter() - start) * 1000:.3f}")


def stage_admission_rows(rows, state, blocks, candidate, *, row_cap, run_config=None):
    """Stage every row that prefill published before the first outcome exists."""

    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    if state.pending_block is not None or state.staged.predicted_hidden is not None:
        raise ValueError("chain admission expected an unstaged prefill sequence")
    if candidate.blocks.shape[0] != row_cap:
        raise ValueError("chain admission row bank must cover the full published wire")
    timing = setting(run_config, 'engine.engine_settings.chain_admit_timing', "0") == "1"
    if (setting(run_config, 'engine.engine_settings.chain_admit_graph', "0") == "1"
            and setting(run_config, 'engine.engine_settings.chain_admit_batch', "0") == "1"):
        live = [(index, blocks[index]) for index, key in enumerate(candidate.row_keys.tolist())
                if key[0] >= 0]
        if len(live) > 1:
            return _stage_admission_rows_fast(rows, state, live, row_cap=row_cap,
                                              timing=timing, run_config=run_config)
    start = time.perf_counter() if timing else None
    rows.decoder._prefix(state, state.taps.shape[0])
    if timing:
        if state.taps.is_cuda:
            torch.cuda.synchronize(state.taps.device)
        prefix_ms = (time.perf_counter() - start) * 1000
    start = time.perf_counter() if timing else None
    bank = None
    tau = torch.zeros(row_cap, dtype=torch.int64, device=state.taps.device)
    tau_labels = chain_labels(run_config=run_config)
    live = [(index, blocks[index]) for index, key in enumerate(candidate.row_keys.tolist())
            if key[0] >= 0]
    if setting(run_config, 'engine.engine_settings.chain_admit_batch', "0") == "1" and len(live) > 1:
        predicted = rows.stage_admission_batch(state, [block for _, block in live], run_config=run_config).detach()
        bank = predicted.new_zeros(row_cap, *predicted.shape[1:])
        bank.index_copy_(0, torch.tensor([index for index, _ in live], device=bank.device),
                         predicted)
        for index, block in live:
            if str(block.kpred_pass) not in tau_labels:
                raise ValueError("chain admission row has no calibrated pass label")
            tau[index] = tau_labels.index(str(block.kpred_pass))
        if timing:
            if bank.is_cuda:
                torch.cuda.synchronize(bank.device)
            write_log_line(
                f"A29_ADMIT2 decoder_prefix_ms={prefix_ms:.3f} "
                f"rows_stage_ms={(time.perf_counter() - start) * 1000:.3f}")
        return bank, tau
    for index, block in live:
        rows.stage([state], [block], run_config=run_config)
        if str(block.kpred_pass) not in tau_labels:
            raise ValueError("chain admission row has no calibrated pass label")
        tau[index] = tau_labels.index(str(block.kpred_pass))
        predicted = state.staged.predicted_hidden[0].detach()
        if bank is None:
            bank = predicted.new_zeros(row_cap, *predicted.shape)
        bank[index].copy_(predicted)
    if bank is None:
        raise RuntimeError("chain admission published no live rows")
    if timing:
        if bank.is_cuda:
            torch.cuda.synchronize(bank.device)
        write_log_line(
            f"A29_ADMIT2 decoder_prefix_ms={prefix_ms:.3f} "
            f"rows_stage_ms={(time.perf_counter() - start) * 1000:.3f}")
    return bank, tau


def _stage_admission_rows_fast(rows, state, live, *, row_cap, timing, run_config=None):
    """JETSPEC_CHAIN_ADMIT_GRAPH: the batched admission (two or more live rows) without a host wait.

    The same device computations as the batched path, each on its own state:
    the C1 row bank and the decoder prefix, whose host work
    runs while the device replays the bank. The row keys and pass labels are read
    before the first launch; the bank index and labels upload through pinned memory.
    """
    from jetspec.engines.jetspec_plus_plus.draft.rows import device_tensor

    tau_labels = chain_labels(run_config=run_config)
    labels = [0] * row_cap
    for index, block in live:
        if str(block.kpred_pass) not in tau_labels:
            raise ValueError("chain admission row has no calibrated pass label")
        labels[index] = tau_labels.index(str(block.kpred_pass))
    device = state.taps.device
    stamps = []

    def stamp():
        if timing:
            if state.taps.is_cuda:
                torch.cuda.synchronize(device)
            stamps.append(time.perf_counter())

    stamp()
    predicted = rows.stage_admission_batch(state, [block for _, block in live], run_config=run_config).detach()
    stamp()
    rows.decoder._prefix(state, state.taps.shape[0])
    stamp()
    bank = predicted.new_zeros(row_cap, *predicted.shape[1:])
    bank.index_copy_(0, device_tensor([index for index, _ in live], bank.device), predicted)
    tau = device_tensor(labels, device)
    if timing:
        stamp()
        rows_ms, prefix_ms, bank_ms = ((after - before) * 1000 for before, after
                                                in zip(stamps, stamps[1:]))
        write_log_line(
            f"A29_ADMIT2 decoder_prefix_ms={prefix_ms:.3f} "
            f"rows_stage_ms={rows_ms + bank_ms:.3f}")
    return bank, tau


def copy_front_state(source, target, *, prefix_length: int) -> None:
    """Carry the decoder window and exact prefix across a chain-key boundary."""
    if prefix_length < 0:
        raise ValueError("decoder prefix length must be nonnegative")
    target.staged_hidden.copy_(source.staged_hidden)
    for layer, (target_key, target_value) in target.decoder_prefix_kv.items():
        if layer not in source.decoder_prefix_kv:
            raise ValueError("source decoder prefix is missing a layer")
        source_key, source_value = source.decoder_prefix_kv[layer]
        if prefix_length > min(target_key.shape[-2], source_key.shape[-2]):
            raise ValueError("decoder prefix exceeds a chain key's storage")
        target_key[..., :prefix_length, :].copy_(source_key[..., :prefix_length, :])
        target_value[..., :prefix_length, :].copy_(source_value[..., :prefix_length, :])


def shadow_state_tensors(buffers, rows):
    """Mutable state read by the fused eager bodies and the captured chain.

    A T0 round saves these tensors, executes the eager bodies, restores them,
    then replays the graph. The snapshot includes the shared C1/decoder cache
    and row bucket, not just the public output bundle.
    """
    values = []
    seen = set()

    def add(value):
        if isinstance(value, torch.Tensor):
            if value.device.type == "cpu":
                return  # pinned D2H targets are ordered by E_pub, not shadow state
            if id(value) not in seen:
                seen.add(id(value))
                values.append(value)
        elif isinstance(value, (tuple, list)):
            for item in value:
                add(item)
        elif isinstance(value, dict):
            for item in value.values():
                add(item)

    for value in buffers.values():
        if isinstance(value, torch.Tensor) and value.device.type != "cpu":
            add(value)
    for name in ("tokens", "tap_store", "row_ring", "front", "publisher"):
        obj = buffers.get(name)
        if obj is not None:
            for value in vars(obj).values():
                add(value)
    captured_c1 = buffers.get("c1_capture_state")
    if captured_c1 is not None:
        for name in ("aligned", "u", "window", "q", "kv_sources", "outputs"):
            add(captured_c1.get(name))
    for bucket_name in ("bucket", "redraft_bucket"):
        bucket = buffers.get(bucket_name)
        if bucket is None:
            continue
        add(bucket.ids)
        add(getattr(bucket, "chain_lmhead_partials", None))
        for key, value in vars(bucket.head).items():
            if key != "head":  # trained weights are read-only
                add(value)
    head = rows.drafter.adapter.head
    for name in ("_c1_kv", "_c1_fast_key_cache", "_c1_fast_value_cache",
                 "_c1_dirty", "_c1_dirty_positions", "_c1_window_sets",
                 "_c1_qcos", "_c1_qsin", "_c1_mask", "_c1_output"):
        add(getattr(head, name, None))
    add(getattr(rows.decoder, "_window_graph_state", None))
    add(getattr(rows.decoder, "_window_graph_states", None))  # decoder key bucket: one state per bucket
    return tuple(values)


def named_chain_state_tensors(buffers, rows):
    """Name every graph-owned tensor and mutable model cache for draft replay."""
    named = {}

    def add(path, value):
        if isinstance(value, torch.Tensor):
            named[path] = value
        elif isinstance(value, dict):
            for key, item in value.items():
                add(f"{path}.{key}", item)
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                add(f"{path}.{index}", item)

    for name, value in buffers.items():
        add(f"buffers.{name}", value)
    for name in ("tokens", "tap_store", "row_ring", "front", "publisher",
                 "rng_table"):
        obj = buffers.get(name)
        if obj is not None:
            for field, value in vars(obj).items():
                add(f"{name}.{field}", value)
    for name in ("bucket", "redraft_bucket"):
        bucket = buffers.get(name)
        if bucket is not None:
            for field, value in vars(bucket).items():
                if field not in ("head", "drafter"):
                    add(f"{name}.{field}", value)
            for field, value in vars(bucket.head).items():
                if field != "head":  # immutable trained parameters
                    add(f"{name}.head.{field}", value)
    head = rows.drafter.adapter.head
    for name in ("_c1_kv", "_c1_fast_key_cache", "_c1_fast_value_cache",
                 "_c1_dirty", "_c1_dirty_positions", "_c1_window_sets",
                 "_c1_qcos", "_c1_qsin", "_c1_mask", "_c1_output"):
        add(f"adapter.{name}", getattr(head, name, None))
    add("decoder._window_graph_state", getattr(rows.decoder, "_window_graph_state", None))
    add("decoder._window_graph_states", getattr(rows.decoder, "_window_graph_states", None))
    return named




def refresh_swap_runs(run_config):
    """The served entry builds a RefreshSwap (B1r refreshes): the swap is on and the schedule is not a states-only R0."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting
    from jetspec.engines.jetspec_plus_plus.runtime.profile import FIXED_CONFIGS
    from jetspec.engines.jetspec_plus_plus.runtime.profile import states_only
    from jetspec.engines.jetspec_plus_plus.draft.chain.refresh_swap import refresh_swap_enabled
    fixed_config = setting(run_config, 'method.method_settings.chain_fixed_config')
    return refresh_swap_enabled(run_config=run_config) and not (
        states_only(run_config=run_config) and fixed_config in FIXED_CONFIGS and fixed_config.endswith('-R0'))


def qualify_select_bound(run_config, decoder, buffers, key):
    """draft_select_bound at the served entry: one qualification for both halves (refresh_swap.select_bound_reason,
    which the 60-row refresh binding calls too) on the served config, and the key's one TRIM line."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting
    if setting(run_config, 'engine.engine_settings.draft_select_bound', '0') != '1':
        return
    from jetspec.engines.jetspec_plus_plus.draft.chain.refresh_swap import select_bound_reason
    reason = select_bound_reason(decoder, buffers['dec_logits'], key.lanes, key.R,
                                 refresh_runs=refresh_swap_runs(run_config), run_config=run_config)
    if reason is None:
        if setting(run_config, 'engine.engine_settings.draft_select_bound_b1r_only', '0') == '1':
            write_log_line('TRIM_ENGAGED setting=draft_select_bound site=B1r')
        else:
            buffers['select_bound'] = True
            write_log_line('TRIM_ENGAGED setting=draft_select_bound site=A_inc,B1r')
    else:
        write_log_line(f'TRIM_DECLINED setting=draft_select_bound reason={reason}')


def build_served_entry(key: ChainKey, *, rows, tokens, tap_store, row_ring,
                       thresholds, dataset, tau_table, temperature,
                       hypotheses: int, wire_row_cap: int, admission=None,
                       admission_hidden=None, admission_tau=None, run_config=None):
    """Bind stable pointers once; returned bodies only read device round state.

    The caller copies the received envelope and uploaded RoundParams into the
    returned buffers before ChainGraph.run. A key carries its own pass bucket
    and wire; token/tap mirrors and the published-row ring belong to the sequence.
    """
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import kernel_enabled
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    from jetspec.engines.jetspec_plus_plus.draft.drafter import bind_front_inputs
    from jetspec.engines.jetspec_plus_plus.draft.live_rows import BucketPass
    from jetspec.engines.jetspec_plus_plus.draft.live_rows import passes_chain_segments
    from jetspec.engines.jetspec_plus_plus.draft.live_rows import rows_chain_body
    from jetspec.engines.jetspec_plus_plus.draft.live_rows import rows_chain_home_words

    if key.lanes not in (16, 32) or key.R not in (4, 8, 16):
        raise ValueError("served pair chain requires b16/b32 and r4/r8/r16")
    drafter = rows.drafter
    decoder = rows.decoder
    if decoder is None:
        raise ValueError("served chain requires the decoder anchor")
    front = bind_front_inputs(drafter, decoder, key.L_bucket, run_config=run_config)
    if key.decoder_key_bucket and front.decoder_bucket != key.decoder_key_bucket:
        raise ValueError("chain decoder key does not match its bound window graph")
    if admission is not None:
        seed_front_from_admission(front, admission, decoder, thresholds, dataset, run_config=run_config)
    prefix_bucket = ((key.L_bucket + 255) // 256) * 256
    bucket = BucketPass(drafter, N=1, H=key.R, prefix_bucket=prefix_bucket,
                        backend=rows.backend, row_capacity=key.R, flat=True,
                        graphs=False, refresh=True, anchor0=True, wide=True, run_config=run_config)
    hidden = front.staged_hidden.shape[-1]
    vocab = decoder.lm_head.weight.shape[0]
    buffers = allocate_buffers(device=drafter.device, R=key.R, lanes=key.lanes,
                               hidden=hidden, vocab=vocab,
                               row_home_words=rows_chain_home_words(key.R, key.lanes))
    if kernel_value('draft_fuse_t4', '0') == '2' or kernel_enabled('draft_fuse_t5', '1'):
        # Unit T4 level 2: the select's unfiltered statistics, read by the K3 hazard.
        buffers["select_stats"] = torch.empty((4, key.lanes), dtype=torch.float32,
                                              device=drafter.device)
        buffers["select_argmax"] = torch.empty((key.lanes,), dtype=torch.int32,
                                               device=drafter.device)
        if kernel_value('draft_fuse_sel', '0') in ('2', '3'):
            buffers["select_totals"] = torch.zeros((key.lanes, 256), dtype=torch.int32,
                                                   device=drafter.device)
    qualify_select_bound(run_config, decoder, buffers, key)
    tap_dtype = front.taps.dtype
    tap_bytes = front.taps.numel() * front.taps.element_size()
    if getattr(front, "hybrid_recurrent", None) is None:
        envelope = torch.empty(OUTCOME_WORDS * 8 + tap_bytes, dtype=torch.uint8,
                               device=drafter.device)
        packet, taps = outcome_message_views(
            envelope, lanes=key.lanes, hidden=front.taps.shape[-1], tap_dtype=tap_dtype)
        hybrid_views = None
    else:
        from jetspec.engines.jetspec_plus_plus.wire.hybrid import hybrid_outcome_views
        envelope = torch.empty(decoder.layout.outcome_bytes, dtype=torch.uint8,
                               device=drafter.device)
        packet, taps, *hybrid_views = hybrid_outcome_views(envelope, decoder.layout)
    publisher = ChainPublisher(device=drafter.device, hypotheses=hypotheses,
                               row_cap=wire_row_cap, rows=key.R, lanes=key.lanes, run_config=run_config)
    buffers.update(packet=packet, taps=taps, envelope=envelope, tokens=tokens,
                   tap_store=tap_store, row_ring=row_ring, front=front,
                   bucket=bucket, publisher=publisher,
                   staged_hidden=front.staged_hidden,
                   wire_rows=publisher.wire_rows, wire_keys=publisher.wire_keys,
                   wire_p_top1=publisher.scores, wire_home=publisher.home,
                   published=torch.empty((), dtype=torch.bool, device=drafter.device),
                   intake_err=torch.zeros(1, dtype=torch.int64, device=drafter.device))
    if hasattr(row_ring, 'draft_top16_ids'):
        buffers['prior_draft_top16_ids'] = torch.empty_like(row_ring.draft_top16_ids[0, 0])
        buffers['prior_draft_top16_probabilities'] = torch.empty_like(row_ring.draft_top16_probabilities[0, 0])
        buffers['wire_draft_top16_ids'] = torch.full_like(row_ring.draft_top16_ids[0], -1)
        buffers['wire_draft_top16_probabilities'] = torch.zeros_like(row_ring.draft_top16_probabilities[0])
        buffers['prior_draft_token_ids'] = torch.empty_like(row_ring.rows[0, 0])
        buffers['prior_draft_token_probabilities'] = torch.empty_like(row_ring.draft_token_probabilities[0, 0])
        buffers['prior_draft_pinned'] = torch.empty_like(row_ring.draft_pinned[0, 0])
        buffers['wire_draft_token_probabilities'] = torch.zeros_like(row_ring.draft_token_probabilities[0])
        buffers['wire_draft_pinned'] = torch.zeros_like(row_ring.draft_pinned[0])
    from jetspec.engines.jetspec_plus_plus.runtime.profile import capture_decoder_inputs
    if capture_decoder_inputs(run_config=run_config):
        # Eval-only: the decoder window input and its prefix extent, copied inside the graph.
        staged = front.staged_hidden
        hidden = front.decoder_prefix_taps.shape[-1]
        buffers['capture_dec_window'] = torch.empty(
            (staged.shape[1], hidden), dtype=staged.dtype, device=staged.device)
        buffers['capture_dec_lengths'] = torch.empty(2, dtype=torch.int64, device=staged.device)
    if hybrid_views is not None:
        buffers.update(zip(("hybrid_recurrent", "hybrid_conv",
                            "hybrid_keys", "hybrid_values"), hybrid_views))
    if admission_hidden is not None:
        if admission_hidden.shape != (row_ring.rows.shape[1], key.lanes, hidden):
            raise ValueError("admission C1 bank must match all published rows")
        buffers["admission_hidden"] = admission_hidden
        if admission_tau is None or admission_tau.shape != (row_ring.rows.shape[1],):
            raise ValueError("admission pass labels must cover all published rows")
        buffers["admission_tau"] = admission_tau
    if admission is not None:
        buffers["rng_table"] = ChainRngTable(
            capacity=tokens.committed_ids.numel(), lanes=key.lanes,
            seed=drafter.seed, prompt_index=admission.prompt_index,
            device=drafter.device, run_config=run_config)
    T_ref = ((key.R * rng_words(key.lanes) + 15) // 16) * 16
    swap = None
    fixed_config = setting(run_config, 'method.method_settings.chain_fixed_config')
    from jetspec.engines.jetspec_plus_plus.runtime.profile import enabled as profile_enabled
    from jetspec.engines.jetspec_plus_plus.runtime.profile import states_only
    # A states-only R0 schedule has no refresh and needs no swap/pin state.
    if refresh_swap_runs(run_config):
        # serving JETSPEC_REFRESH_SWAP: the decoder's refresh swap inside B1r (default off)
        from jetspec.engines.jetspec_plus_plus.draft.chain.refresh_swap import RefreshSwap
        from jetspec.engines.jetspec_plus_plus.draft.chain.refresh_swap import check_regime
        check_regime(run_config=run_config)
        swap = RefreshSwap(decoder, front, tap_store, rows=key.R, lanes=key.lanes, run_config=run_config)
        if getattr(swap, 'fill_mode', 'keep') == 'noise':
            from functools import partial
            buffers['after_swap_fill_prepare'] = partial(
                swap.prepare_noise, vocab=drafter.lm_head.weight.shape[0],
                mask_token=int(drafter.head.mask_token_id))
    from jetspec.engines.jetspec_plus_plus.draft.method.schedule import Schedule
    schedule = Schedule.parse(fixed_config) if fixed_config else Schedule(3, 1)
    # Historical R0 cells warm B1r; states-only R0 needs no swap/pin state.
    refresh_at = schedule.refresh_at if states_only(run_config=run_config) else schedule.refresh_at or (1,)
    trailing = tuple(index for index in schedule.refresh_at if index > schedule.j)
    passes = passes_chain_segments(
        buffers["rp"], tokens, buffers["keys"], buffers["active"],
        front.staged_hidden, bucket, J=max(3, schedule.j), refresh_at=refresh_at, T_ref=T_ref,
        outputs=buffers, **({"refresh_swap": swap} if swap is not None else {}),
        **({'standalone_refresh_at': trailing} if trailing else {}), run_config=run_config)
    if swap is not None:
        buffers.update(swap.tensors())

    head = drafter.adapter.head
    def first_finish():
        head.c1_chain_body(buffers["rp"], tokens, front, bucket)

    redraft = setting(run_config, 'engine.engine_settings.chain_miss_redraft', "0") == "1"
    if redraft:
        from jetspec.engines.jetspec_plus_plus.wire.contract import OutcomeOffset

        buffers["control_round"] = torch.zeros((), dtype=torch.int64, device=drafter.device)
        buffers["control_L"] = torch.zeros((), dtype=torch.int64, device=drafter.device)
        redraft_bucket = BucketPass(drafter, N=1, H=1,
                                     prefix_bucket=prefix_bucket,
                                     backend=rows.backend, row_capacity=1,
                                     flat=True, graphs=False, refresh=True,
                                     anchor0=True, wide=True, run_config=run_config)
        redraft_keys = torch.empty(1, 2, dtype=torch.int64, device=drafter.device)
        # The redraft row is anchored at L itself: its context is the committed
        # taps below L and no staged C1 lanes, so its row width is 0.
        redraft_width = torch.zeros(1, dtype=torch.int64, device=drafter.device)
        redraft_active = torch.ones(1, dtype=torch.bool, device=drafter.device)
        from jetspec.engines.jetspec_plus_plus.runtime.profile import enabled as profile_enabled
        eval_j = int(fixed_config[1]) if profile_enabled() else 0
        eval_r = int(fixed_config[-1]) if profile_enabled() else 0
        redraft_swap = (RefreshSwap(decoder, front, tap_store, rows=1, lanes=key.lanes, run_config=run_config)
                        if profile_enabled() and swap is not None else None)
        redraft_pass = passes_chain_segments(
            buffers["rp"], tokens, redraft_keys, redraft_active,
            front.staged_hidden, redraft_bucket, J=eval_j,
            refresh_at=tuple(range(1, eval_r + 1)),
            T_ref=((key.lanes - 1 + 15) // 16) * 16 if eval_r else 0,
            refresh_swap=redraft_swap,
            **({'exact_prefix': True} if profile_enabled() else {}), run_config=run_config)
        redraft_out = redraft_bucket.chain_outputs
        if profile_enabled():
            buffers['eval_redraft_audit'] = redraft_out['eval_audit']
            if 'eval_refresh_effects' in redraft_out:
                buffers['eval_redraft_refresh_effects'] = redraft_out['eval_refresh_effects']
            if 'final_draft_top16_ids' in redraft_out:
                buffers['redraft_draft_top16_ids'] = redraft_out['final_draft_top16_ids']
                buffers['redraft_draft_top16_probabilities'] = redraft_out['final_draft_top16_probabilities']
                buffers['redraft_draft_token_probabilities'] = redraft_out['final_draft_token_probabilities']
                buffers['redraft_draft_pinned'] = redraft_out['final_draft_pinned']
        redraft_publisher = ChainPublisher(
            device=drafter.device, hypotheses=hypotheses,
            row_cap=wire_row_cap, rows=1, lanes=key.lanes, run_config=run_config)
        buffers.update(redraft_bucket=redraft_bucket,
                       redraft_wire=redraft_publisher.wire,
                       redraft_home=redraft_publisher.home,
                       redraft_packet=torch.empty_like(buffers["packet"]),
                       redraft_published=torch.empty((), dtype=torch.bool,
                                                       device=drafter.device),
                       redraft_rows=torch.empty_like(row_ring.rows[0]),
                       redraft_keys=torch.empty_like(row_ring.keys[0]),
                       redraft_scores=torch.empty_like(row_ring.p_top1[0]),
                       redraft_passes=torch.empty_like(row_ring.passes_run[0]),
                       redraft_err=torch.empty(1, dtype=torch.int64,
                                               device=drafter.device),
                       redraft_err_host=torch.empty(1, dtype=torch.int64,
                                                    pin_memory=drafter.device.type == "cuda"))

    context_stream = None
    from jetspec.engines.jetspec_plus_plus.runtime.kernel_profiles import transport_enabled
    if (transport_enabled('draft_streams')
            and front.staged_hidden.dtype == torch.bfloat16):
        if not front.staged_hidden.is_cuda:
            raise ValueError("JETSPEC_DRAFT_STREAMS requires CUDA BF16")
        from jetspec.engines.jetspec_plus_plus.draft.chain.draft_streams import DraftStreams
        context_stream = DraftStreams(drafter.device)
        buffers["draft_stream_keys"] = torch.zeros(key.R, dtype=torch.int64,
                                                   device=drafter.device)
    fuse_geometry = setting(run_config, 'engine.engine_settings.draft_fuse_t11', '0') == '1'
    fuse_context = (setting(run_config, 'engine.engine_settings.draft_fuse_t9', '0') == '1'
                    and hasattr(bucket.head, '_chain_ctx_gather'))

    def first_rest(*, incremental=False):
        if context_stream is not None:
            def context_hidden():
                if kernel_value('draft_fuse_decoder_entry', '0') == '1':
                    from jetspec.engines.jetspec_plus_plus.kernels.nvfp4.entry import materialize_tail
                    materialize_tail(front.staged_hidden)
                return front.staged_hidden
            # Context rotary positions depend on L, not the decoder's row keys.
            # Temporary query geometry is overwritten after the fork joins.
            context_stream.start(lambda: bucket.head.update_chain(
                tap_store.prefix_padded(prefix_bucket), context_hidden(),
                buffers["rp"][Offset.L], buffers["draft_stream_keys"], mark=True,
                **({"incremental": True} if incremental else {}),
                **({"geometry": False} if fuse_context else {})))
        if "capture_dec_window" in buffers:
            hidden = buffers["capture_dec_window"].shape[-1]
            buffers["capture_dec_window"].copy_(front.staged_hidden[0, :, -hidden:])
            buffers["capture_dec_lengths"][0].copy_(buffers["rp"][Offset.DEC_LEN])
            buffers["capture_dec_lengths"][1].copy_(buffers["rp"][Offset.C1_COUNT])
        if kernel_value('draft_fuse_t4', '0') in ('1', '2') or kernel_enabled('draft_fuse_t5', '1'):
            # Unit T4: the select writes its outputs in place; copy only what it did not.
            from jetspec.engines.jetspec_plus_plus.draft.heads.topk_select import chain_outputs
            with chain_outputs(buffers) as handoff:
                logits, ids, p64, pack = decoder.decoder_chain_body(
                    buffers["rp"], tokens, front, bucket)
            for name, value in (("dec_logits", logits), ("offers_ids", ids),
                                ("offers_p64", p64), ("offers_pack", pack)):
                if name not in handoff.written:
                    buffers[name].copy_(value)
            if "select_stats" not in handoff.written:
                buffers.pop("select_stats", None)  # the hazard keeps its own scans
                buffers.pop("select_argmax", None)
        else:
            logits, ids, p64, pack = decoder.decoder_chain_body(
                buffers["rp"], tokens, front, bucket)
            for name, value in (("dec_logits", logits), ("offers_ids", ids),
                                ("offers_p64", p64), ("offers_pack", pack)):
                buffers[name].copy_(value)
        rows_chain_body(
            buffers["rp"], tokens, buffers["offers_ids"],
            buffers["offers_p64"], buffers["offers_pack"],
            buffers["dec_logits"], buffers["prior_p_top1"], key.R,
            thresholds=thresholds, dataset=dataset, tau_table=tau_table,
            temperature=temperature, out=buffers, run_config=run_config)
        if context_stream is None:
            bucket.head.update_chain(tap_store.prefix_padded(prefix_bucket),
                                     front.staged_hidden, buffers["rp"][Offset.L],
                                     buffers["keys"][:, 0] + 1, mark=True,
                                     **({"incremental": True} if incremental else {}))
        else:
            context_stream.finish()
            if fuse_geometry:
                bucket.head._prepare_geometry_keys(buffers["rp"][Offset.L], buffers["keys"])
            else:
                bucket.head._prepare_geometry(buffers["rp"][Offset.L].reshape(1),
                                               buffers["keys"][:, 0] + 1)
        passes["A"]()

    def first():
        first_finish()
        first_rest()

    def first_miss():
        rp = buffers["rp"]
        redraft_keys[:, 0].copy_(rp[Offset.TRUE_K])
        redraft_keys[:, 1].copy_(rp[Offset.CORRECTION])
        if profile_enabled():
            redraft_keys[:, 0].zero_()  # exact-prefix draft has no predicted context tail
        redraft_bucket.head.update_chain(
            tap_store.prefix_padded(prefix_bucket), front.staged_hidden,
            rp[Offset.L], redraft_width, mark=True)
        redraft_pass["A"]()
        if eval_j:
            redraft_pass['B1r' if eval_r else 'B1n']()
            if eval_j >= 2:
                redraft_pass['B2']()
            if eval_j == 3:
                redraft_pass['C']()
        if profile_enabled():
            redraft_keys[:, 0].copy_(rp[Offset.TRUE_K])
        result = redraft_out["final_tokens"]
        score = redraft_out["final_p_top1"]
        buffers["redraft_rows"].fill_(-1)
        buffers["redraft_keys"].fill_(-1)
        buffers["redraft_scores"].zero_()
        buffers["redraft_passes"].zero_()
        buffers["redraft_rows"][0].copy_(result[0])
        buffers["redraft_keys"][0].copy_(redraft_keys[0])
        buffers["redraft_scores"][0].copy_(score[0])
        if eval_j:
            buffers["redraft_passes"][0].copy_(redraft_out['passes_run'][0])
        else:
            buffers["redraft_passes"][0].fill_(1)
        row_ring.publish(buffers["packet"][OutcomeOffset.ROUND],
                         buffers["redraft_rows"], buffers["redraft_keys"],
                         buffers["redraft_scores"], buffers["redraft_passes"])
        tokens.pending_draft_ids.copy_(result[0, 1:])
        if kernel_value('draft_fuse_front_norm', '0') == '1':
            from jetspec.engines.jetspec_plus_plus.kernels.nvfp4.front_norm import update_pending
            update_pending(front, tokens.pending_draft_ids)
        buffers["prior_p_top1"].copy_(score[0])
        if 'redraft_draft_top16_ids' in buffers:
            staged_ids = torch.full_like(row_ring.draft_top16_ids[0], -1)
            staged_probabilities = torch.zeros_like(row_ring.draft_top16_probabilities[0])
            staged_ids[0].copy_(buffers['redraft_draft_top16_ids'][0])
            staged_probabilities[0].copy_(buffers['redraft_draft_top16_probabilities'][0])
            staged_token_probabilities = torch.zeros_like(row_ring.draft_token_probabilities[0])
            staged_pinned = torch.zeros_like(row_ring.draft_pinned[0])
            staged_token_probabilities[0].copy_(buffers['redraft_draft_token_probabilities'][0])
            staged_pinned[0].copy_(buffers['redraft_draft_pinned'][0])
            row_ring.publish_candidates(buffers['packet'][OutcomeOffset.ROUND], staged_ids, staged_probabilities,
                                        staged_token_probabilities, staged_pinned)
            buffers['prior_draft_top16_ids'].copy_(staged_ids[0])
            buffers['prior_draft_top16_probabilities'].copy_(staged_probabilities[0])
            buffers['prior_draft_token_ids'].copy_(result[0])
            buffers['prior_draft_token_probabilities'].copy_(staged_token_probabilities[0])
            buffers['prior_draft_pinned'].copy_(staged_pinned[0])
        rp[Offset.AFTER_MISS].zero_()
        rp[Offset.TAU_IDX].fill_(eval_j)
        buffers["redraft_packet"].copy_(buffers["packet"])
        buffers["redraft_packet"][OutcomeOffset.ROUND].sub_(1)
        redraft_publisher.body(buffers["redraft_packet"], result,
                               redraft_keys, score,
                               buffers["redraft_published"])
        torch.bitwise_or(buffers["intake_err"], redraft_out["err"],
                         out=buffers["redraft_err"])
        buffers["redraft_err_host"].copy_(buffers["redraft_err"], non_blocking=True)

    def publish():
        publisher.body(buffers["packet"], buffers["final_tokens"],
                       buffers["keys"], buffers["final_p_top1"],
                       buffers["published"])

    bodies = {**passes, "A": lambda: (first_finish(), first_rest()), "P": publish}
    if context_append_enabled(run_config=run_config):
        bodies["A_inc"] = lambda: (first_finish(), first_rest(incremental=True))
    if redraft:
        bodies.update(A0=lambda: buffers["redraft_packet"].copy_(buffers["packet"]),
                      A1_miss=first_miss, A1_hyp=first)
    return buffers, bodies


def retire_chain_runtime(holder, run_config=None):
    """Release the previous sequence while retaining its captured graph pools."""
    from jetspec.engines.jetspec_plus_plus.draft.config import setting, required_setting, as_run_config
    import gc

    previous = holder._chain_runtime
    if previous is None:
        return
    if not previous.receiver.can_retire(previous.next_round - 1):
        raise RuntimeError("previous chain sequence still has an outstanding envelope")
    holder._chain_runtime = None
    holder._chain_last_front = None
    holder._chain_last_key = None
    del previous
    if (setting(run_config, 'engine.engine_settings.chain_admit_gc', "1") == "0"
            and getattr(holder, "_chain_graph", None) is not None):
        # Capture-once keeps the graph set (and its pools) across requests; the retired
        # runtime holds only small host objects. A full collection here costs about
        # 160 ms per admission and frees nothing the next request would reuse.
        return
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

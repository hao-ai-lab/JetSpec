from abc import ABC, abstractmethod
from dataclasses import dataclass
import os
import torch
from time import perf_counter
from transformers import AutoTokenizer

from jetspec.engines.jetspec_plus_plus.serving.model_runner import ModelRunner
from jetspec.engines.jetspec_plus_plus.serving.sequence import Sequence
from jetspec.engines.jetspec_plus_plus.serving.scheduler import Scheduler
from jetspec.engines.jetspec_plus_plus.serving.speculate_types import SpeculatorBase
from jetspec.engines.jetspec_plus_plus.serving.speculate_types import VerifierBase
from jetspec.engines.jetspec_plus_plus.serving.speculate_types import VerifyResult
from jetspec.engines.jetspec_plus_plus.serving.token_text import decode_tokens


class InferenceStep(ABC):

    def __init__(self, scheduler: Scheduler):
        self.scheduler = scheduler

    @abstractmethod
    def decode(self, seqs: list[Sequence]) -> int:
        pass

    @abstractmethod
    def prefill(self, seqs: list[Sequence]) -> int:
        pass


class AutoRegressiveStep(InferenceStep):

    def __init__(self, scheduler: Scheduler, model_runner: ModelRunner, tokenizer: AutoTokenizer, verbose: bool = False):
        super().__init__(scheduler)
        self.model_runner = model_runner
        self.tokenizer = tokenizer
        self.verbose = verbose

    def step(self, seqs: list[Sequence], is_prefill: bool) -> int:
        if self.verbose:
            print(f'[auto_regressive_step] is_prefill={is_prefill}', flush=True)

        timing = getattr(self.model_runner, '_anatomy_lite', None)
        if timing is not None and not is_prefill:
            timing.mark(5)
        if (not is_prefill and getattr(self.model_runner, "_ar_verify_device", False)
                and len(seqs) == 1 and seqs[0].temperature == 0
                and len(seqs[0]) == seqs[0].num_cached_tokens + 1):
            token_ids = self.model_runner.call("run_ar_verify_device", seqs[0])
        else:
            token_ids = self.model_runner.call("run", seqs, is_prefill)
        if timing is not None and not is_prefill:
            timing.mark(6)

        if self.verbose:
            decoded_tokens = decode_tokens(token_ids, self.tokenizer)
            print(f"[auto_regressive_step] generated tokens: {decoded_tokens}", flush=True)

        self.scheduler.postprocess(seqs, token_ids, is_prefill)
        return len(seqs) if not is_prefill else sum(len(seq) for seq in seqs)

    def prefill(self, seqs: list[Sequence]) -> int:
        return self.step(seqs, is_prefill=True)

    def decode(self, seqs: list[Sequence]) -> int:
        return self.step(seqs, is_prefill=False)


class SpecDecodeStep(InferenceStep):

    def __init__(
        self,
        scheduler: Scheduler,
        speculator: SpeculatorBase,
        verifier: VerifierBase,
        eagle: bool,
        tokenizer: AutoTokenizer,
        async_spec: bool,
        verbose: bool = False,
    ):
        from jetspec.engines.jetspec_plus_plus.serving.settings import setting
        super().__init__(scheduler)
        self.speculator = speculator
        self.verifier = verifier
        self.run_config = getattr(verifier, 'run_config', None)
        self.verify_launch_ahead = setting(self, 'engine.engine_settings.verify_launch_ahead', '0') == '1'
        self.verify_round_lean = setting(self, 'engine.engine_settings.verify_round_lean', '0') == '1'
        if self.verify_round_lean:
            if not self.verify_launch_ahead:
                raise ValueError('JETSPEC_VERIFY_ROUND_LEAN=1 requires JETSPEC_VERIFY_LAUNCH_AHEAD=1')
            scheduler._verify_round_lean_enabled = True
        self.verify_plan_table = setting(self, 'engine.engine_settings.verify_plan_table', '0') == '1'
        if self.verify_plan_table:
            if not self.verify_launch_ahead:
                raise ValueError('JETSPEC_VERIFY_PLAN_TABLE=1 requires JETSPEC_VERIFY_LAUNCH_AHEAD=1')
            scheduler._verify_plan_table_enabled = True
        self.overlap_bookkeeping = setting(self, 'engine.engine_settings.verify_overlap_bookkeeping', '0') == '1'
        self.verify_n1_fastloop = setting(self, 'engine.engine_settings.verify_n1_fastloop', '0') == '1'
        if self.verify_n1_fastloop:
            if (not self.overlap_bookkeeping or not getattr(speculator, 'jetspec', False)
                    or scheduler.max_num_seqs != 1
                    or setting(self, 'engine.engine_settings.jetspec_verify_device', '0') != '1'):
                raise ValueError('JETSPEC_VERIFY_N1_FASTLOOP=1 requires overlapped N=1 pair device verify')
            self._n1_seqs = None
            self._n1_width = None
            self._n1_empty_verify_result = VerifyResult([], [])
            self._n1_profile = setting(self, 'engine.engine_settings.profile', '0') == '1'
            self._n1_observed = (getattr(verifier, '_jetspec_verify_sync_audit', False)
                                 or getattr(verifier, 'lossless_dumper', None) is not None)
        if self.overlap_bookkeeping:
            if not getattr(speculator, '_verify_publish_first', False):
                raise ValueError('JETSPEC_VERIFY_OVERLAP_BOOKKEEPING=1 requires publish-first')
            self._deferred_bookkeeping = []
            speculator._defer_bookkeeping_hook = self.defer_bookkeeping
        speculator._anatomy_lite = getattr(verifier.target_model_runner, '_anatomy_lite', None)
        if (speculator._anatomy_lite is not None
                and setting(self, 'engine.engine_settings.device_host_stamps', '0') == '1'):
            speculator._anatomy_lite.observe_device_verify(verifier.metrics)
        verifier.target_model_runner._reference_tap_prepare_hook = (
            speculator.prepare_reference_taps
            if getattr(speculator, "_reference_tap_prepare", False) else None)
        if getattr(speculator, "_outcome_pack_presync", False):
            verifier._jetspec_presync_pack_hook = speculator.pack_device_outcome_presync
        if getattr(speculator, "_verify_record_late", False):
            verifier._jetspec_late_record_hook = speculator.finish_jetspec_late_record
        if getattr(speculator, "_verify_publish_first", False):
            if not getattr(speculator, "_verify_record_late", False):
                raise ValueError("publish-first requires late record")
            def finish_record_and_metrics(seq):
                if self.overlap_bookkeeping:
                    self.flush_deferred_bookkeeping(include_verify_metrics=False)
                speculator.finish_jetspec_late_record(seq)
                verifier.flush_jetspec_deferred_metrics()
            verifier._jetspec_late_record_hook = finish_record_and_metrics
            verifier._jetspec_publish_first = True
        self.eagle = eagle
        self.tokenizer = tokenizer
        self.async_spec = async_spec
        self.verbose = verbose
        if (getattr(speculator, "jetspec", False)
                and getattr(verifier.target_model_runner, "jetspec_paged_flashinfer", False)):
            speculator._verify_prestage_runner = verifier.target_model_runner
        if self.verify_launch_ahead:
            from jetspec.engines.jetspec_plus_plus.kernels.verify_select_stage import SUPPORTED_WIDTHS
            from jetspec.engines.jetspec_plus_plus.models.state import has_state
            from jetspec.engines.jetspec_plus_plus.runtime.engine import current_engine
            from jetspec.engines.jetspec_plus_plus.verify.launch_ahead import VerifyLaunchAhead
            from jetspec.engines.jetspec_plus_plus.wire.protocol import anchor_mode
            runner = verifier.target_model_runner
            width = runner.config.speculate_k + 1
            required = ('verify_n1_fastloop', 'pair_outcome_push', 'chain_miss_redraft',
                        'rows', 'rows_fast')
            observed = ('verify_outcome_fused_check', 'outcome_pack_presync_check',
                        'pair_outcome_push_check', 'verify_plan_reuse_check', 'hybrid_verify_audit')
            if (not self.verify_n1_fastloop or width not in SUPPORTED_WIDTHS or scheduler.K + 1 != width
                    or not async_spec or eagle or verbose or has_state(runner)
                    or setting(self, 'benchmark.benchmark_settings.w240_warmup', '0') != '1'
                    or self._n1_profile or self._n1_observed or speculator.oracle_anchor
                    or any(setting(self, 'engine.engine_settings.' + k, '0') != '1' for k in required)
                    or any(setting(self, 'engine.engine_settings.' + k, '0') == '1' for k in observed)
                    or speculator.jetspec_wait_ms != float('inf')
                    or current_engine().budget.wait_ms(speculator.jetspec_wait_ms) != float('inf')
                    or getattr(speculator, '_chain_redraft_max_ms', None) != float('inf')
                    or anchor_mode(run_config=self.run_config) != 'decoder'):
                raise ValueError('JETSPEC_VERIFY_LAUNCH_AHEAD=1 requires the unobserved dense '
                                 'b16 JetSpec++ pair with decoder rows, pair outcome push and infinite waits')
            if runner.device.type != 'cuda' or (1, 1) not in runner._jetspec_mixed_graphs:
                raise ValueError('JETSPEC_VERIFY_LAUNCH_AHEAD=1 requires the N=1 CUDA verify graph')
            runner._guard_verify_plan_reuse(
                runner.get_flashinfer_graph_wrapper(1, width, causal_only=True))
            if getattr(runner, '_launch_ahead', None) is None:
                runner._launch_ahead = VerifyLaunchAhead(runner)
            runner._launch_ahead.round_lean = self.verify_round_lean
            self._launch_ahead_final_step = False
            self._launch_ahead_rows = int(setting(self, 'engine.engine_settings.rows_cap', '128'))
            verifier._jetspec_launch_ahead_hook = self.launch_ahead_presync

    def launch_ahead_presync(self, seq, width, outcome):
        from jetspec.engines.jetspec_plus_plus.verify.launch_ahead import launch_guard_reason
        launch = self.verifier.target_model_runner._launch_ahead
        reason = launch_guard_reason(seq, width, self.scheduler, launch.plan,
                                     steady=getattr(self, '_n1_fastloop_active', False),
                                     final_step=self._launch_ahead_final_step,
                                     reserve_pages=self.verify_plan_table)
        if reason is None:
            table = launch.prepare_plan_table(seq) if self.verify_plan_table else None
            launch.launch(seq, outcome, self.speculator._launch_ahead_slab,
                          first_id=seq._jetspec_candidate_id + 1, rows=self._launch_ahead_rows,
                          table=table)
        if self.verify_round_lean:
            retired = getattr(self.speculator, '_launch_ahead_retire_id', None)
            if retired is not None:
                self.speculator._launch_ahead_slab.release_through(retired)
                self.speculator._launch_ahead_retire_id = None
        counts = self.verifier.metrics.setdefault('jetspec_launch_ahead_counts', {})
        key = 'launched' if reason is None else reason
        counts[key] = counts.get(key, 0) + 1

    def defer_bookkeeping(self, callback):
        self._deferred_bookkeeping.append(callback)

    def flush_deferred_bookkeeping(self, *, include_verify_metrics=True):
        self.scheduler.flush_deferred_speculate_hashes()
        if include_verify_metrics:
            self.verifier.flush_jetspec_deferred_metrics()
        pending, self._deferred_bookkeeping = self._deferred_bookkeeping, []
        for callback in pending:
            callback()

    def prepare_schedule(self):
        # Drain before admission or preemption can reuse pages.
        width = self.scheduler.K + 1
        if self.verify_plan_table and self.scheduler.running:
            width = self.scheduler.plan_table_lookahead(self.scheduler.running[0])
        if not self.scheduler.running or any(
                not self.scheduler.bms_can_append(seq, width, width) for seq in self.scheduler.running):
            self.flush_deferred_bookkeeping()

    def steady_decode_seqs(self):
        """Reuse the scheduled row when no admission or preemption is needed."""
        seqs = self._n1_seqs
        scheduler = self.scheduler
        if (seqs is None or scheduler.waiting or len(scheduler.running) != 1
                or scheduler.running[0] is not seqs[0] or self.eagle or not self.async_spec
                or self.verbose or self._n1_profile or self._n1_observed
                or getattr(self.speculator, 'oracle_anchor', False)):
            return None
        seq = seqs[0]
        width = scheduler.K + 1
        if (seq.is_finished or seq.recovery_token_id is None
                or not getattr(seq, '_jetspec_device_outcome_published', False)
                or getattr(seq, '_jetspec_last_packet_eos', False)
                or (seq.recovery_token_id == scheduler.eos and not seq.ignore_eos)
                or seq.num_completion_tokens + width >= seq.max_new_tokens
                or seq.num_tokens + width >= scheduler.max_model_len
                or seq.temperature < 0 or seq.draft_temperature not in (None, 0)
                or (seq.temperature, seq.draft_temperature) != self._n1_temperatures):
            return None
        reserve = scheduler.plan_table_lookahead(seq) if self.verify_plan_table else width
        pages = (seq.num_tokens + reserve + scheduler.block_size - 1) // scheduler.block_size
        if len(seq.block_table) < pages or len(seq.draft_block_table) < pages:
            if not self.verify_plan_table or not scheduler.bms_can_append(seq, reserve, reserve):
                return None
            # Match schedule()'s reservation and keep the existing plan prefix.
            scheduler.block_manager.may_append(seq, reserve)
            scheduler.draft_block_manager.may_append(seq, reserve)
        return seqs

    def decode_n1(self, seqs):
        """Take the candidate once and use the regular round at an EOS or width boundary."""
        seq = seqs[0]
        length = len(seq.token_ids)
        saved = (seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens, seq.num_cached_tokens)
        timing = getattr(self.verifier.target_model_runner, '_anatomy_lite', None)
        if timing is not None:
            timing.stamp('speculate_start')
        result = self.speculator.speculate(seqs, self._n1_empty_verify_result)
        if timing is not None:
            timing.stamp('speculate_end')
        width = self.scheduler.K + 1 if result.jetspec_verify_mask[0] else 1
        steady = (width == self._n1_width and
                  (seq.ignore_eos or self.scheduler.eos not in seq.token_ids[length:]))
        if not steady:
            proposal = seq.token_ids[length:]
            proposal_state = (seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens)
            del seq.token_ids[length:]
            seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens, seq.num_cached_tokens = saved
            self.prepare_schedule()
            scheduled, prefill = self.scheduler.schedule()
            assert not prefill and scheduled == seqs
            seq.token_ids.extend(proposal)
            seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens = proposal_state
        self._n1_fastloop_active = steady
        try:
            if timing is not None:
                timing.mark(5)
            out = (self.verifier._verify_jetspec_device(seq, result) if steady else
                   self.verifier.verify(seqs, result, eagle=False))
            if timing is not None:
                timing.mark(6)
            if out.device_outcome is not None:
                if timing is not None:
                    timing.mark(7)
                self.speculator.publish_device_outcome(seqs, out.device_outcome)
                if timing is not None:
                    timing.mark(8)
                self.verifier.finish_jetspec_postpublish(seq)
        finally:
            self._n1_fastloop_active = False
            if timing is not None:
                timing.stamp('restore_start')
            del seq.token_ids[length:]
            seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens, seq.num_cached_tokens = saved
            if timing is not None:
                timing.stamp('restore_end')
        if steady:
            self.scheduler.postprocess_n1_steady(seq, out.new_suffixes[0], out.recovery_tokens[0])
        else:
            self.scheduler.postprocess_speculate(
                seqs, out.new_suffixes, out.recovery_tokens, defer_hashes=True)
        if timing is not None:
            timing.stamp('postprocess_end')
        self._n1_width = width
        if seq.is_finished:
            self._n1_seqs = None
            self.flush_deferred_bookkeeping()
        return len(out.new_suffixes[0])

    def prefill(self, seqs: list[Sequence]) -> int:
        if self.verify_n1_fastloop:
            self._n1_seqs = None
        # When doing async speculation and not Eagle, we can do draft and target prefills in parallel.
        if (
            not self.eagle
            and self.async_spec
            and not getattr(self.speculator, "jetspec", False)
        ):
            empty_verify_result = VerifyResult([], [], None)
            self.speculator.prefill(seqs, empty_verify_result)
            verify_result = self.verifier.prefill(seqs, eagle=False)
        else:
            verify_result = self.verifier.prefill(seqs, eagle=self.eagle)
            self.speculator.prefill(seqs, verify_result)

        for seq in seqs:
            assert seq.recovery_token_id is not None
            seq.num_cached_tokens = seq.num_prompt_tokens
            seq.num_draft_cached_tokens = seq.num_prompt_tokens

        return sum(len(seq) for seq in seqs)

    def decode(self, seqs: list[Sequence]) -> int:
        from jetspec.engines.jetspec_plus_plus.serving.settings import setting
        _prof = setting(self, 'engine.engine_settings.profile', '0') == "1"
        timing = getattr(getattr(self.verifier, 'target_model_runner', None), '_anatomy_lite', None)
        if self.overlap_bookkeeping and len(seqs) != 1:
            raise ValueError('JETSPEC_VERIFY_OVERLAP_BOOKKEEPING=1 requires N=1 device verify')
        if _prof:
            torch.cuda.synchronize()
            _t0 = perf_counter()

        # Save lightweight state instead of expensive clone_spec deep copy.
        # speculate() modifies: token_ids (append+extend), num_tokens, last_token, num_draft_cached_tokens
        # verify() modifies: num_cached_tokens (line 77 of verifier.py)
        # postprocess_speculate() needs the ORIGINAL state to apply new suffixes.
        saved = [(len(seq.token_ids), seq.num_tokens, seq.last_token, seq.num_draft_cached_tokens, seq.num_cached_tokens) for seq in seqs]

        eagle_sentinel = True if self.eagle else None
        in_verify_result = VerifyResult(
            new_suffixes=[],
            recovery_tokens=[],
            eagle_acts=eagle_sentinel,
        )
        #### STEP 1: SPECULATE ####
        if timing is not None:
            timing.stamp('speculate_start')
        speculate_result = self.speculator.speculate(seqs, in_verify_result)
        if self.verify_n1_fastloop:
            self._n1_seqs = seqs
            self._n1_width = self.scheduler.K + 1 if speculate_result.jetspec_verify_mask[0] else 1
            self._n1_temperatures = (seqs[0].temperature, seqs[0].draft_temperature)
        if timing is not None:
            timing.stamp('speculate_end')

        if _prof:
            torch.cuda.synchronize()
            _t1 = perf_counter()

        if self.verbose:
            speculations = speculate_result.speculations
            print(f"[SpecDecodeStep] speculations: {speculations}", flush=True)
            speculations_list = speculations.tolist()

            for i, speculation in enumerate(speculations_list):
                decoded_tokens = decode_tokens(speculation, self.tokenizer)
                print(f"[SpecDecodeStep] speculation {i}: {decoded_tokens}", flush=True)

        #### STEP 2: VERIFY ####
        if timing is not None:
            timing.mark(5)
        out_verify_result = self.verifier.verify(seqs, speculate_result, eagle=self.eagle)
        if timing is not None:
            timing.mark(6)
        device_outcome = getattr(out_verify_result, "device_outcome", None)
        if device_outcome is not None:
            if timing is not None:
                timing.mark(7)
            self.speculator.publish_device_outcome(seqs, device_outcome)
            if timing is not None:
                timing.mark(8)
            if getattr(self.verifier, "_jetspec_publish_first", False):
                self.verifier.finish_jetspec_postpublish(seqs[0])

        if _prof:
            torch.cuda.synchronize()
            _t2 = perf_counter()

        if self.verbose:
            recovery_tokens = out_verify_result.recovery_tokens
            new_suffixes = out_verify_result.new_suffixes
            for i, new_suffix in enumerate(new_suffixes):
                decoded_tokens = decode_tokens(new_suffix + [recovery_tokens[i]], self.tokenizer)
                print(f"[SpecDecodeStep] verification {i}: {decoded_tokens}", flush=True)

        # Restore original seq state before postprocess (undo speculate + verify modifications)
        if timing is not None:
            timing.stamp('restore_start')
        for seq, (orig_len, orig_nt, orig_lt, orig_ndc, orig_nct) in zip(seqs, saved):
            del seq.token_ids[orig_len:]
            seq.num_tokens = orig_nt
            seq.last_token = orig_lt
            seq.num_draft_cached_tokens = orig_ndc
            seq.num_cached_tokens = orig_nct
        if timing is not None:
            timing.stamp('restore_end')

        #### STEP 3: POSTPROCESS ####
        self.scheduler.postprocess_speculate(
            seqs,
            out_verify_result.new_suffixes,
            out_verify_result.recovery_tokens,
            eagle_acts=out_verify_result.eagle_acts if self.eagle else None,
            **({'defer_hashes': True} if self.overlap_bookkeeping else {}),
        )
        if timing is not None:
            timing.stamp('postprocess_end')
        if self.overlap_bookkeeping and seqs[0].is_finished:
            self.flush_deferred_bookkeeping()

        if _prof:
            torch.cuda.synchronize()
            _t3 = perf_counter()
            cache_hits = speculate_result.cache_hits
            hits_str = f"hits={cache_hits.sum().item()}/{len(cache_hits)}" if cache_hits is not None else ""
            toks = sum(len(s) for s in out_verify_result.new_suffixes)
            print(f"[PROFILE target] handshake={(_t1-_t0)*1000:.2f}ms verify={(_t2-_t1)*1000:.2f}ms postprocess={(_t3-_t2)*1000:.2f}ms total={(_t3-_t0)*1000:.2f}ms {hits_str} toks={toks}", flush=True)

        return sum(len(s) for s in out_verify_result.new_suffixes)

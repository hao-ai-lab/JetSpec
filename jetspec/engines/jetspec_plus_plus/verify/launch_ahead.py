"""Guard and queue the next round on the captured N=1 target graph."""
from copy import copy
import os
from time import perf_counter

import torch

from jetspec.engines.jetspec_plus_plus.kernels.verify_select_stage import SUPPORTED_WIDTHS


def _aligned_scratch(value):
    # Triton specializes pointers on 16-byte alignment. Some staging fields
    # are views into a packed buffer and begin at a nonzero offset.
    offset = (value.data_ptr() % 16) // value.element_size()
    storage = value.new_empty(value.numel() + offset)
    return storage[offset:].view(value.shape)


def launch_guard_reason(seq, width, scheduler, plan, *, steady, final_step, reserve_pages=False):
    if final_step:
        return 'final_step'
    if width != scheduler.K + 1 or width not in SUPPORTED_WIDTHS:
        return 'query_width'
    if seq.jetspec_round == 0:
        return 'first_round'
    if scheduler.waiting or len(scheduler.running) != 1 or scheduler.running[0] is not seq:
        return 'admission'
    if not steady:
        return 'nonsteady'
    prefix = seq.num_cached_tokens
    if prefix - seq.num_prompt_tokens + 2 * width >= seq.max_new_tokens:
        return 'token_cap'
    if prefix + 2 * width >= scheduler.max_model_len:
        return 'model_cap'
    if not seq.ignore_eos and scheduler.eos in seq.token_ids[prefix:]:
        return 'eos'
    block_size = scheduler.block_size
    pages = (prefix + width + block_size - 1) // block_size
    max_pages = (prefix + 2 * width + block_size - 1) // block_size
    min_committed_pages = (prefix + block_size) // block_size
    if not reserve_pages and max_pages != pages:
        return 'page_growth'
    if not reserve_pages and min_committed_pages < pages:
        return 'page_rollback'
    if len(seq.block_table) < max_pages or len(seq.draft_block_table) < max_pages:
        return 'pages_unreserved'
    if plan is None or plan[:2] != (pages, tuple(seq.block_table[:pages])):
        return 'plan_mismatch'
    return None


class VerifyLaunchAhead:
    def __init__(self, runner):
        from jetspec.engines.jetspec_plus_plus.kernels.verify_select_stage import VERDICT_WORDS
        self.runner = runner
        self.width = runner.config.speculate_k + 1
        self.pending = None
        self.plan = None
        self.plan_table = None
        self.plan_shadows = None
        self.round_lean = False
        self.verdict_stream = torch.cuda.Stream(device=runner.device)
        self.mirrors = [
            (torch.empty(VERDICT_WORDS, dtype=torch.int64, device=runner.device),
             torch.empty(VERDICT_WORDS, dtype=torch.int64, device='cpu', pin_memory=True))
            for _ in range(2)
        ]

    @torch.inference_mode()
    def prewarm(self, slab, *, rows, plan_table):
        """Compile the session's selector and plan copy on private staging buffers."""
        from jetspec.engines.jetspec_plus_plus.kernels.verify_select_stage import (
            VERDICT_WORDS, launch_select_stage)
        from jetspec.engines.jetspec_plus_plus.wire.contract import OUTCOME_WORDS

        runner = self.runner
        wrapper = runner.get_flashinfer_graph_wrapper(1, self.width, causal_only=True)
        buffers = {name: _aligned_scratch(runner._jetspec_mixed_vars[name][:length])
                   for name, length in (
                       ('block_tables', 1), ('input_ids', self.width), ('positions', self.width),
                       ('slot_mapping', self.width), ('cu_seqlens_q', 2), ('context_lens', 1))}
        buffers['block_tables'].zero_()
        shadow = copy(wrapper)
        for name in ('_paged_kv_last_page_len_buf', '_kv_lens_buffer'):
            setattr(shadow, name, _aligned_scratch(getattr(wrapper, name)))
        outcome = torch.zeros(OUTCOME_WORDS, dtype=torch.int64, device=runner.device)
        verdict = outcome.new_empty(VERDICT_WORDS)
        abort = _aligned_scratch(slab.abort_word).fill_(1)
        started = perf_counter()
        launch_select_stage(outcome, slab.wires, slab.versions, abort, buffers, shadow,
                            verdict, seq_id=0, round_id=0, first_id=0, rows=rows,
                            block_size=runner.block_size)
        if verdict[0].item() != -3:
            raise RuntimeError('VERIFY_LAUNCH_AHEAD selector warmup did not abort')
        selected = perf_counter()

        max_pages = runner.max_num_blocks if plan_table else 0
        if plan_table:
            from jetspec.engines.jetspec_plus_plus.kernels.verify_plan_table import (
                launch_stage_plan, plan_buffers)

            workspace, qo_indptr, kv_indptr, indices = (
                _aligned_scratch(buffer) for buffer in plan_buffers(wrapper, max_pages))
            fixed_bytes = workspace.numel() + qo_indptr.numel() + kv_indptr.numel()
            words = workspace.new_zeros(2 * (fixed_bytes + indices.numel()))
            # A boundary table holds the current plan and a second image with
            # one more page. Warm every such specialization up to capacity.
            for page_count in range(1, max_pages + 1):
                index_bytes = page_count * wrapper._paged_kv_indices_buf.element_size()
                size = fixed_bytes + index_bytes
                launch_stage_plan(outcome, words[:2 * size].view(2, size),
                                  (workspace, qo_indptr, kv_indptr, indices[:index_bytes]),
                                  pages=max(1, page_count - 1), block_size=runner.block_size)
            torch.cuda.current_stream(runner.device).synchronize()
        if os.environ.get('SERVE_READ_STARTUP_TIMING') == '1':
            print(f'VERIFY_LAUNCH_AHEAD_PREWARM selector_ms={(selected-started)*1000:.3f} '
                  f'plan_ms={(perf_counter()-selected)*1000:.3f} pages={max_pages}', flush=True)

    @torch.inference_mode()
    def prepare_plan_table(self, seq):
        from jetspec.engines.jetspec_plus_plus.kernels.verify_plan_table import plan_buffers
        from jetspec.engines.jetspec_plus_plus.verify.device_verify import stage_single_verify_pages
        runner = self.runner
        pages, _, wrapper = self.plan
        # The selector updates the lengths in place. Only a possible page
        # crossing needs a new image of the wrapper's static plan.
        if seq.num_cached_tokens + 2 * self.width <= pages * runner.block_size:
            return None
        page_ids = tuple(seq.block_table[:pages + 1])
        page_buffer = runner._jetspec_mixed_vars['block_tables'][0]
        stage_single_verify_pages(seq, page_buffer, len(page_ids))
        table = self.plan_table
        if table is not None and (table['pages'], table['page_ids']) == (pages, page_ids):
            return table
        buffers = plan_buffers(wrapper, len(page_ids))
        shadows, words = [], []
        heads, kv_heads = runner._flashinfer_attention_heads()
        cached = self.plan_shadows if self.round_lean else None
        if cached is not None and cached[0] is not wrapper:
            cached = None
        for index, count in enumerate((pages, min(pages + 1, len(page_ids)))):
            if cached is not None:
                shadow = cached[1][index]
            else:
                shadow = copy(wrapper)
                allocate = torch.empty_like if self.round_lean else torch.zeros_like
                for name in ('_int_workspace_buffer', '_qo_indptr_buf', '_paged_kv_indptr_buf',
                             '_paged_kv_indices_buf', '_paged_kv_last_page_len_buf', '_kv_lens_buffer'):
                    setattr(shadow, name, allocate(getattr(wrapper, name)))
                shadow._pin_memory_int_workspace_buffer = allocate(
                    wrapper._pin_memory_int_workspace_buffer, pin_memory=True)
            if self.round_lean:
                for buffer in plan_buffers(shadow, len(page_ids)):
                    buffer.zero_()
                shadow._pin_memory_int_workspace_buffer[:buffers[0].numel()].zero_()
            indices = (page_buffer[:count] if self.round_lean else
                       torch.tensor(page_ids[:count], dtype=torch.int32, device=runner.device))
            shadow.plan(torch.tensor([0, self.width], dtype=torch.int32),
                torch.tensor([0, count], dtype=torch.int32),
                indices,
                torch.tensor([runner.block_size], dtype=torch.int32),
                heads, kv_heads, runner.hf_config.head_dim, runner.block_size,
                causal=True, sm_scale=runner.hf_config.head_dim ** -0.5,
                q_data_type=runner.hf_config.torch_dtype, kv_data_type=runner.hf_config.torch_dtype)
            if tuple(shadow._plan_info) != runner._verify_plan_table_capture_info:
                raise RuntimeError('VERIFY_PLAN_TABLE plan metadata differs from the captured graph')
            words.append(torch.cat(plan_buffers(shadow, len(page_ids))))
            shadows.append(shadow)
        if self.round_lean:
            self.plan_shadows = (wrapper, shadows)
        self.plan_table = dict(pages=pages, page_ids=page_ids, buffers=buffers,
                               words=torch.stack(words), shadows=shadows)
        return self.plan_table

    @torch.inference_mode()
    def launch(self, seq, outcome, slab, *, first_id, rows, table=None):
        from jetspec.engines.jetspec_plus_plus.kernels.verify_select_stage import launch_select_stage
        if self.pending is not None:
            raise RuntimeError('previous launch-ahead replay was not consumed')
        runner = self.runner
        round_id = seq.jetspec_round + 1
        verdict, host = self.mirrors[round_id % 2]
        buffers = runner._jetspec_mixed_vars
        _, page_ids, wrapper = self.plan
        if table is not None:
            from jetspec.engines.jetspec_plus_plus.kernels.verify_plan_table import launch_stage_plan
            launch_stage_plan(outcome, table['words'], table['buffers'],
                              pages=table['pages'], block_size=runner.block_size)
            page_ids = table['page_ids']
        launch_select_stage(outcome, slab.wires, slab.versions, slab.abort_word,
            buffers, wrapper, verdict, seq_id=seq.seq_id, round_id=round_id,
            first_id=first_id, rows=rows, block_size=runner.block_size)
        selected = torch.cuda.Event(enable_timing=False)
        selected.record()
        slab.consumers[first_id] = slab.consumers[first_id + 1] = selected
        timing = getattr(runner, '_anatomy_lite', None)
        # Selection and plan staging are ahead of the next round's verify span.
        events = timing.gpu_begin(device_verify=True, prelaunch=True) if timing is not None else None
        runner._jetspec_mixed_graphs[(1, 1)].replay()
        logits = runner.model.compute_logits(buffers['outputs'][:self.width], last_only=False).reshape(self.width, -1)
        if events is not None:
            timing.gpu_end(prelaunch_events=events)
        # Copy the host verdict without putting the transfer ahead of the replay.
        with torch.cuda.stream(self.verdict_stream):
            self.verdict_stream.wait_event(selected)
            host.copy_(verdict, non_blocking=True)
            done = torch.cuda.Event(enable_timing=False)
            done.record()
        self.pending = dict(seq_id=seq.seq_id, round_id=round_id, host=host, done=done,
                            slab=slab, selected=False, first_id=first_id,
                            page_ids=page_ids, timing_events=events, table=table, logits=logits)

    def check_wait(self):
        pending = self.pending
        if pending is not None and pending['done'].query() and int(pending['host'][0]) < 0:
            raise RuntimeError(f"VERIFY_LAUNCH_AHEAD device wait failed status={int(pending['host'][0])}")

    def cancel(self):
        pending = self.pending
        if pending is not None:
            pending['slab'].abort()
            torch.cuda.current_stream(self.runner.device).synchronize()
            pending['done'].synchronize()
            self.pending = None

    def verify_selection(self, seq, candidate_id, host_ids):
        pending = self.pending
        if pending is None:
            return
        pending['done'].synchronize()
        words = pending['host'].tolist()
        if (pending['seq_id'] != seq.seq_id or pending['round_id'] != seq.jetspec_round
                or words[0] not in (1, 2) or words[self.width + 2] != candidate_id
                or candidate_id != pending['first_id'] + words[0] - 1 or words[2:self.width + 2] != host_ids):
            self.cancel()
            raise RuntimeError(f'VERIFY_LAUNCH_AHEAD selection mismatch seq={seq.seq_id} '
                               f'round={seq.jetspec_round} verdict={words}')
        pending['selected'] = True
        timing = getattr(self.runner, '_anatomy_lite', None)
        if timing is not None:
            timing.observe('selector_wait_ns', words[self.width + 4] - words[self.width + 3])

    def consume(self, seq, full):
        pending = self.pending
        runner = self.runner
        pages = (seq.num_cached_tokens + self.width + runner.block_size - 1) // runner.block_size
        if (not pending['selected'] or not full or pending['seq_id'] != seq.seq_id
                or pending['round_id'] != seq.jetspec_round
                or pending['page_ids'][:pages] != tuple(seq.block_table[:pages])):
            self.cancel()
            raise RuntimeError('VERIFY_LAUNCH_AHEAD replay differs from the host verify row')
        self.pending = None
        if pending['table'] is not None:
            self.plan = (pages, pending['page_ids'][:pages], self.plan[2])
        buffers = runner._jetspec_mixed_vars
        timing = getattr(runner, '_anatomy_lite', None)
        if timing is not None:
            timing.consume_prelaunch_gpu(pending['timing_events'])
        return pending['logits'], (buffers['taps'][:self.width] if 'taps' in buffers else None), {}

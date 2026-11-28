"""Bounded candidate wait and N=1 replay staging, with a CPU torch oracle."""
import torch

from jetspec.engines.jetspec_plus_plus.wire.contract import OutcomeOffset
from jetspec.engines.jetspec_plus_plus.wire.pair_transport import LAUNCH_AHEAD_WAIT_S

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


SUPPORTED_WIDTHS = (16,)
VERDICT_WORDS = 22  # status, row, 16 ids, candidate id, entry/seen/exit ns
WAIT_NS = int(LAUNCH_AHEAD_WAIT_S * 1_000_000_000)


def select_stage_reference(outcome, wire, table, *, seq_id, round_id, rows,
                           block_size, redraft=None, aborted=False, timed_out=False,
                           errors=(0, 0)):
    """Match the first-live-key host selector and the fast N=1 blob stager."""
    from jetspec.engines.jetspec_plus_plus.verify.device_verify import verify_stage_blob_views
    if rows < 1:
        raise ValueError("launch-ahead requires at least one candidate row")
    width, tail = divmod(wire.numel() - 6, rows)
    width -= 2  # Each candidate row carries two key words after its tokens.
    if tail or width not in SUPPORTED_WIDTHS:
        raise ValueError(f"unsupported launch-ahead packet shape: {rows} rows, {wire.numel()} words")
    k, anchor, length = (outcome[index] for index in
                         (OutcomeOffset.TRUE_K, OutcomeOffset.RECOVERY, OutcomeOffset.L))
    status, row, ids = 0, rows, torch.zeros(width, dtype=torch.int64)
    for phase, candidate in enumerate((wire, redraft)):
        if candidate is None:
            break
        if errors[phase]:
            status = -3
            break
        blocks = candidate[3:3 + rows * width].view(rows, width)
        keys = candidate[6 + rows * width:].view(rows, 2)
        valid = (candidate[0] == 1) & (candidate[1] == seq_id) & (candidate[2] == round_id)
        match = (keys[:, 0] == k) & (keys[:, 1] == anchor) & (blocks[:, 0] >= 0)
        row = torch.where(match, torch.arange(rows), rows).min()
        selected = blocks[row.clamp(max=rows - 1)]
        if not valid:
            status = -1
            break
        if row < rows and selected[0] == anchor:
            status = phase + 1
            ids = torch.cat((anchor.reshape(1), selected[1:]))
            break
        if phase == 1:
            status = -4
    if aborted or timed_out:
        status = -3 if aborted else -2
        ids.zero_()
    blob = torch.zeros(width * 12 + 20, dtype=torch.uint8)
    views = verify_stage_blob_views(blob, width)
    positions = length + torch.arange(width)
    slots = table[positions // block_size].to(torch.int64) * block_size + positions % block_size
    views['positions'].copy_(positions)
    views['slot_mapping'].copy_(slots if status > 0 else torch.full_like(slots, -1))
    views['cu_seqlens_q'].copy_(torch.tensor([0, width], dtype=torch.int32))
    views['context_lens'].fill_(length + width)
    views['kv_lens'].fill_(length + width)
    views['last_page_len'].fill_((length + width - 1) % block_size + 1)
    return dict(status=int(status), row=int(row), input_ids=ids, blob=blob)


if triton is not None:
    @triton.jit
    def _timer():
        return tl.inline_asm_elementwise('mov.u64 $0, %globaltimer;',
            constraints='=l', args=[], dtype=tl.uint64, is_pure=False, pack=1)

    @triton.jit(do_not_specialize=["SEQ", "ROUND", "FIRST"])
    def _select_stage(Outcome, Slab, Versions, Abort, Table, Input, Positions,
                      Slots, CuQ, Context, LastPage, KvLens, Verdict,
                      SEQ, ROUND, FIRST,
                      ROWS: tl.constexpr, WORDS: tl.constexpr, BS: tl.constexpr,
                      RK: tl.constexpr, REC: tl.constexpr, LENGTH: tl.constexpr,
                      WAIT: tl.constexpr, R: tl.constexpr, ERRORS: tl.constexpr):
        entry = _timer()
        seen = entry
        k = tl.load(Outcome + RK)
        anchor = tl.load(Outcome + REC)
        length = tl.load(Outcome + LENGTH)
        status = tl.full((), 0, tl.int32)
        selected_row = tl.full((), ROWS, tl.int32)
        selected_id = tl.full((), 0, tl.int64) + FIRST
        r = tl.arange(0, R)
        for phase in range(2):
            if status == 0:
                candidate_id = tl.full((), 0, tl.int64) + FIRST + phase
                slot = candidate_id % 4
                version = tl.load(Versions + slot, volatile=True)
                abort = tl.load(Abort, volatile=True)
                now = _timer()
                while (version < candidate_id + 1) & (abort == 0) & (now - entry < WAIT):
                    version = tl.load(Versions + slot, volatile=True)
                    abort = tl.load(Abort, volatile=True)
                    now = _timer()
                error = tl.full((), 0, tl.int64)
                if ERRORS:
                    error = tl.load(Versions + 4 + slot, mask=version == candidate_id + 1,
                                    other=0, volatile=True)
                if (abort != 0) | (error != 0):
                    status = -3
                elif now - entry >= WAIT:
                    status = -2
                elif version != candidate_id + 1:
                    status = -4
                else:
                    seen = _timer()
                    base = Slab + slot * WORDS
                    available = tl.load(base, volatile=True)
                    seq = tl.load(base + 1, volatile=True)
                    rnd = tl.load(base + 2, volatile=True)
                    key_k = tl.load(base + 6 + ROWS * 16 + 2 * r,
                                    mask=r < ROWS, other=-1, volatile=True)
                    key_a = tl.load(base + 7 + ROWS * 16 + 2 * r,
                                    mask=r < ROWS, other=-1, volatile=True)
                    pin = tl.load(base + 3 + 16 * r, mask=r < ROWS,
                                  other=-1, volatile=True)
                    row = tl.min(tl.where((r < ROWS) & (key_k == k) &
                        (key_a == anchor) & (pin >= 0), r, ROWS), 0)
                    selected_pin = tl.load(base + 3 + 16 * tl.minimum(row, ROWS - 1),
                                           volatile=True)
                    if (available != 1) | (seq != SEQ) | (rnd != ROUND):
                        status = -1
                    elif (row < ROWS) & (selected_pin == anchor):
                        status = phase + 1
                        selected_row = row
                        selected_id = candidate_id
                    elif phase == 1:
                        status = -4
        x = tl.arange(0, 16)
        base = Slab + (selected_id % 4) * WORDS
        ids = tl.load(base + 3 + selected_row * 16 + x,
                      mask=(status > 0) & (x > 0), other=0, volatile=True)
        ids = tl.where((x == 0) & (status > 0), anchor, ids)
        pos = length + x
        page = tl.load(Table + pos // BS)
        slots = tl.where(status > 0, page * BS + pos % BS, -1)
        tl.store(Input + x, ids)
        tl.store(Positions + x, pos)
        tl.store(Slots + x, slots)
        tl.store(CuQ, 0)
        tl.store(CuQ + 1, 16)
        tl.store(Context, length + 16)
        tl.store(KvLens, length + 16)
        tl.store(LastPage, (length + 15) % BS + 1)
        tl.store(Verdict, status)
        tl.store(Verdict + 1, selected_row)
        tl.store(Verdict + 2 + x, ids)
        tl.store(Verdict + 18, selected_id)
        tl.store(Verdict + 19, entry)
        tl.store(Verdict + 20, seen)
        tl.store(Verdict + 21, _timer())


def launch_select_stage(outcome, slab, versions, abort, buffers, wrapper, verdict, *,
                         seq_id, round_id, first_id, rows, block_size):
    """Enqueue on the verify stream; the independent upload stream feeds the wait."""
    if triton is None:
        raise RuntimeError('verify launch-ahead requires Triton on CUDA')
    _select_stage[(1,)](outcome, slab, versions, abort, buffers['block_tables'][0],
        buffers['input_ids'], buffers['positions'], buffers['slot_mapping'], buffers['cu_seqlens_q'],
        buffers['context_lens'], wrapper._paged_kv_last_page_len_buf, wrapper._kv_lens_buffer,
        verdict,
        seq_id, round_id, first_id, rows, slab.shape[1], block_size,
        int(OutcomeOffset.TRUE_K), int(OutcomeOffset.RECOVERY), int(OutcomeOffset.L),
        WAIT_NS, triton.next_power_of_2(rows), versions.numel() == 8, num_warps=4)

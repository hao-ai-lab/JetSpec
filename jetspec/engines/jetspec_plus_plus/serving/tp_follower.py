"""Shared-memory handoff for the two-rank DSpark target."""

from dataclasses import dataclass
import pickle


class TPFollowerSignal:
    """One pending command in shared memory, with an acknowledgment before reuse."""

    def __init__(self, context):
        self._ready = context.Semaphore(0)
        self._consumed = context.Semaphore(1)

    def wait_consumed(self, timeout):
        if not self._consumed.acquire(timeout=timeout):
            raise RuntimeError(f"a TP follower did not read the last call within {timeout:.0f} s")

    def set(self):
        self._ready.release()

    def wait(self):
        self._ready.acquire()

    def clear(self):
        self._consumed.release()


@dataclass
class TPFollowerVerify:
    """The host fields that the follower needs to populate its verify graph."""

    seq_id: int
    num_tokens: int
    num_cached_tokens: int
    token_ids: list[int]
    block_table: list[int]

    def __len__(self):
        return self.num_tokens


def pack_follower_verify(seq, full, width):
    # Rank 0 already mirrored the proposals in token_ids for the follower.
    return pickle.dumps((seq.seq_id, len(seq), seq.num_cached_tokens,
                         seq.token_ids[-width:], seq.block_table, full),
                        protocol=pickle.HIGHEST_PROTOCOL)

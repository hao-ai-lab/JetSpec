"""Framing for target and draft records on the serving child's shared stdout."""
import json
import re
import sys


PHASE_START = "SERVE_READ_PHASE_START "
PHASE_END = "SERVE_READ_PHASE_END "
# Phase names are lowercase. A record prefix can follow without any separator.
_PHASE_MARKER = re.compile(r"^SERVE_READ_PHASE_(?:START|END) [a-z][a-z0-9_-]*")
_DECODER = json.JSONDecoder()
MALFORMED_LATE_ROW = object()


def write_log_line(text):
    """Put the payload and its newline in one write on the unbuffered child pipe."""
    # If the line exceeds PIPE_BUF, a single write preserves the framing when
    # uncontended, but the kernel can still interleave its bytes with a peer.
    sys.stdout.write(text + "\n")
    sys.stdout.flush()


def log_lines(log):
    """Recover records attached to phase markers by older shared-pipe writers."""
    for line in log.splitlines():
        while match := _PHASE_MARKER.match(line):
            yield match[0]
            line = line[match.end():].lstrip()
        if line:
            yield line


def phase_lines(log):
    phased = PHASE_START in log
    active = None
    measured_ended = False
    for line in log_lines(log):
        if line.startswith(PHASE_START):
            active = line.removeprefix(PHASE_START)
        elif line.startswith(PHASE_END):
            measured_ended |= active == "measured"
            active = None
        yield line, active, not phased or active == "measured", measured_ended and active is None


def decode_record(payload, *, after_measured):
    """Read a complete JSON prefix and tolerate malformed rows after measurement."""
    try:
        return _DECODER.raw_decode(payload)[0]
    except ValueError:
        if not after_measured:
            raise
        return MALFORMED_LATE_ROW

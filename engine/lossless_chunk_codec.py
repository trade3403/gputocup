"""Bounded, byte-exact chunk codec for opaque FP32 tensor payloads.

Experimental wire format; not yet enabled in Channel or the SDXL executor.
Each chunk is independent, with a raw fallback and original-byte SHA-256.
The link/decoder rates are supplied estimates, not measured by this module.
"""
import hashlib
import hmac
import math
import struct
import time
import zlib

MAX_CHUNK = 1024 * 1024
HEADER = struct.Struct("!4sBI32s")
MAGIC = b"CPU1"
RAW, ZLIB = 0, 1


def encode_chunk(data, *, link_bps, decode_bps, clock=time.perf_counter):
    """Return (frame, metrics). Never choose a larger compressed payload.

    Compression cost is incurred even when the candidate is rejected;
    benchmark complete encode time, not just selected compressed chunks.
    """
    if not 0 < len(data) <= MAX_CHUNK:
        raise ValueError("invalid chunk size")
    if any(not math.isfinite(v) or v <= 0 for v in (link_bps, decode_bps)):
        raise ValueError("invalid rate")
    raw = bytes(data)
    t = clock()
    candidate = zlib.compress(raw, level=1)
    elapsed = max(0.0, clock() - t)
    saved = len(raw) - len(candidate)
    use = saved > 0 and saved / link_bps > elapsed + len(raw) / decode_bps
    flag, body = (ZLIB, candidate) if use else (RAW, raw)
    frame = HEADER.pack(MAGIC, flag, len(raw), hashlib.sha256(raw).digest()) + body
    return frame, dict(raw_bytes=len(raw), wire_bytes=len(frame),
                       compressed=use, trial_seconds=elapsed)


def decode_chunk(frame):
    """Reject malformed or oversized expansion, trailing data and bad hashes."""
    if not HEADER.size < len(frame) <= HEADER.size + MAX_CHUNK:
        raise ValueError("invalid frame size")
    magic, flag, size, digest = HEADER.unpack_from(frame)
    if magic != MAGIC or flag not in (RAW, ZLIB) or not 0 < size <= MAX_CHUNK:
        raise ValueError("invalid codec header")
    body = memoryview(frame)[HEADER.size:]
    if flag == RAW:
        raw = bytes(body)
    else:
        if len(body) >= size:
            raise ValueError("non-beneficial compressed chunk")
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(body, size + 1)
        except zlib.error as exc:
            raise ValueError("invalid compressed stream") from exc
        if not decoder.eof or decoder.unconsumed_tail or decoder.unused_data:
            raise ValueError("incomplete, oversized or trailing stream")
    if len(raw) != size or not hmac.compare_digest(hashlib.sha256(raw).digest(), digest):
        raise ValueError("chunk length or hash mismatch")
    return raw


def iter_encode(payload, **rates):
    """Yield one bounded frame and its metrics at a time; no full-frame join."""
    view = memoryview(payload).cast("B")
    for off in range(0, len(view), MAX_CHUNK):
        yield encode_chunk(view[off:off + MAX_CHUNK], **rates)

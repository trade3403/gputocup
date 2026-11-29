"""Cost-aware early rejection, compatible with V1 bounded chunk frames.
Independent implementation inspired by reducing unsuccessful match searches.
Sampling may miss compressible regions; it cannot alter decoded bytes.
Rates are bytes/second; decisions are estimates, not bandwidth measurements.
"""
import hashlib
import math
import time
import zlib
from engine.lossless_chunk_codec import MAX_CHUNK, HEADER, MAGIC, RAW, encode_chunk

SAMPLE_BYTES=4096
SAMPLE_COUNT=4

def raw_frame(data):
    return HEADER.pack(MAGIC, RAW, len(data), hashlib.sha256(data).digest()) + data

def encode_chunk_v2(data, *, link_bps, decode_bps, clock=time.perf_counter):
    if not 0<len(data)<=MAX_CHUNK:
        raise ValueError("invalid chunk size")
    if any(not math.isfinite(v) or v<=0 for v in (link_bps,decode_bps)):
        raise ValueError("invalid rate")
    raw=bytes(data)
    n=len(raw)
    sample_seconds=0.0
    sample_ratio=None
    def reject(reason):
        frame=raw_frame(raw)
        return frame,dict(raw_bytes=n,wire_bytes=len(frame),compressed=False,
                          full_trial=False,trial_seconds=0.0,sample_seconds=sample_seconds,
                          sample_ratio=sample_ratio,reason=reason)
    # Even perfect compression cannot pay its modeled decode cost.
    if link_bps>=decode_bps:
        return reject("decode_cost_bound")
    # Sampling tiny chunks would duplicate most of the full compression work.
    if n>=SAMPLE_COUNT*SAMPLE_BYTES*4:
        view=memoryview(raw)
        start=clock()
        sampled_wire=0
        for i in range(SAMPLE_COUNT):
            offset=i*(n-SAMPLE_BYTES)//(SAMPLE_COUNT-1)
            sampled_wire+=len(zlib.compress(view[offset:offset+SAMPLE_BYTES],level=1))
        sample_seconds=max(0.0,clock()-start)
        sample_ratio=sampled_wire/(SAMPLE_COUNT*SAMPLE_BYTES)
        # Local windows miss long-distance redundancy. A conservative policy
        # trades possible compression opportunities for avoiding futile trials.
        if sample_ratio>=0.98:
            return reject("sample_incompressible")
        estimated_saving=n*max(0.0,1-sample_ratio)/link_bps
        estimated_trial=sample_seconds*n/(SAMPLE_COUNT*SAMPLE_BYTES)
        if estimated_saving<=1.10*(estimated_trial+n/decode_bps):
            return reject("sample_cost")
    # V1 still measures full trial and rejects candidates that fail its cost test.
    frame,info=encode_chunk(raw,link_bps=link_bps,decode_bps=decode_bps,clock=clock)
    return frame,dict(info,full_trial=True,sample_seconds=sample_seconds,
                      sample_ratio=sample_ratio,reason="full_trial")

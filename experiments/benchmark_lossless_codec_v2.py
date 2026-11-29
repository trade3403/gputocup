"""Matched V1/V2/raw framing, synthetic payloads, modeled links only."""
import json
import random
import statistics
import struct
import time
from engine.lossless_chunk_codec import MAX_CHUNK,encode_chunk,decode_chunk
from engine.lossless_codec_v2 import encode_chunk_v2,raw_frame

REPEATS=5
def main():
    rng=random.Random(42)
    n=MAX_CHUNK//4
    gaussian=struct.pack("<"+"f"*n,*(rng.gauss(0,1) for _ in range(n)))
    sparse=struct.pack("<"+"f"*n,*(rng.gauss(0,1) if i%8==0 else 0 for i in range(n)))
    datasets={
        "zero_fp32":bytes(MAX_CHUNK),
        "gaussian_fp32":gaussian,
        "sparse_fp32":sparse,
        "random_bytes":rng.randbytes(MAX_CHUNK),
        "mixed_half":gaussian[:MAX_CHUNK//2]+bytes(MAX_CHUNK//2),
        "repeated_random_32k":rng.randbytes(32768)*32,
    }
    # Calibrate decode rate on known zlib-compressed zero, sparse, Gaussian.
    # Use minimum observed median, not a universally safe rate.
    import zlib
    rates=[]
    for data in (datasets["zero_fp32"],sparse,gaussian):
        compressed=zlib.compress(data,1)
        samples=[]
        for _ in range(7):
            t=time.perf_counter()
            out=zlib.decompress(compressed)
            elapsed=time.perf_counter()-t
            assert out==data
            samples.append(elapsed)
        rates.append(len(data)/statistics.median(samples))
    decoder_rate=min(rates)
    rows=[]
    for trial in (1,2):
        for name,data in datasets.items():
            for link in (12.5e6,125e6,1.25e9):
                modes=("raw","v1","v2") if trial==1 else ("v2","v1","raw")
                for mode in modes:
                    enc=dec=wire=selected=full=sample=0
                    reasons={}
                    for _ in range(REPEATS):
                        start=time.perf_counter()
                        if mode=="raw":
                            frame=raw_frame(data)
                            info={}
                        else:
                            fn=encode_chunk if mode=="v1" else encode_chunk_v2
                            frame,info=fn(data,link_bps=link,decode_bps=decoder_rate)
                        enc+=time.perf_counter()-start
                        start=time.perf_counter()
                        restored=decode_chunk(frame)
                        dec+=time.perf_counter()-start
                        assert restored==data
                        wire+=len(frame)
                        selected+=int(info.get("compressed",False))
                        full+=int(info.get("full_trial",mode=="v1"))
                        sample+=info.get("sample_seconds",0.0)
                        reason=info.get("reason",mode)
                        reasons[reason]=reasons.get(reason,0)+1
                    rows.append(dict(trial=trial,dataset=name,mode=mode,link_bytes_per_second_assumed=link,
                        repeats=REPEATS,raw_bytes=len(data)*REPEATS,wire_bytes=wire,
                        encode_seconds=enc,decode_seconds=dec,sample_seconds=sample,
                        selected_compressed=selected,full_trials=full,reasons=reasons,
                        codec_plus_network_seconds_estimated=enc+dec+wire/link,exact=True))
    print(json.dumps(dict(scope="synthetic 1 MiB chunks; measured local framing/codec, calibrated zlib decode estimate, assumed link; raw control includes same chunk SHA256/header; no real network or model activation",decoder_bytes_per_second_estimated=decoder_rate,rows=rows),indent=2))

if __name__=="__main__":
    main()

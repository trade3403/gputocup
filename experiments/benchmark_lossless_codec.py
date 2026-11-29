"""Synthetic byte-exact codec microbenchmark, not a real SDXL/LAN test."""
import json
import random
import struct
import time
from engine.lossless_chunk_codec import MAX_CHUNK, iter_encode, decode_chunk

def main():
    rng = random.Random(42)
    n = MAX_CHUNK // 4
    datasets = {
        "zero_fp32": bytes(MAX_CHUNK),
        "random_fp32": struct.pack("<" + "f"*n, *(rng.gauss(0, 1) for _ in range(n))),
        "sparse_fp32": struct.pack("<" + "f"*n, *(rng.gauss(0, 1) if i%8==0 else 0 for i in range(n))),
        "incompressible_bytes": rng.randbytes(MAX_CHUNK),
    }
    rows = []
    decoder_rate = 200 * 1024**2
    for name, data in datasets.items():
        for link in (12.5e6, 125e6, 1.25e9):
            enc = dec = wire = selected = 0
            repeats = 8
            for _ in range(repeats):
                start = time.perf_counter()
                frame, metrics = next(iter_encode(data, link_bps=link, decode_bps=decoder_rate))
                enc += time.perf_counter()-start
                start = time.perf_counter()
                restored = decode_chunk(frame)
                dec += time.perf_counter()-start
                assert restored == data
                wire += len(frame)
                selected += int(metrics["compressed"])
            raw = len(data)*repeats
            rows.append(dict(dataset=name, link_bytes_per_second_assumed=link,
                decoder_bytes_per_second_assumed=decoder_rate, raw_bytes=raw, wire_bytes=wire,
                wire_ratio=wire/raw, selected_compressed=selected, exact=True,
                encode_seconds=enc, decode_seconds=dec, raw_network_seconds_estimated=raw/link,
                codec_plus_network_seconds_estimated=enc+dec+wire/link))
    print(json.dumps(dict(scope="synthetic 1 MiB chunks; actual local encode/decode time, assumed link and decoder rates; no SDXL or LAN throughput claim", rows=rows), indent=2))

if __name__ == "__main__":
    main()

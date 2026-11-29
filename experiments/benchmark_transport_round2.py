"""Matched loopback RTT: Gloo uint8 P2P vs authenticated Channel bytes.

Not a physical LAN test or security-equivalent comparison. Connection setup
and data generation are excluded; TLS framing, allocation and SHA256 included.
Gloo preallocates receive buffers. Report these differences explicitly.
"""
import datetime
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import socket
import statistics
import sys
import tempfile
import time

os.environ["GLOO_SOCKET_IFNAME"] = "lo"
import torch
import torch.distributed as dist
from engine.tensor_transport import Channel, accept, connect
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from test_adaptive_engine import certificates, context

SIZES = (1024, 1024**2, 8*1024**2, 32*1024**2)
WARMUP, REPEATS = 2, 5

def tls_worker(root, ready, nodelay):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        ready.send(listener.getsockname()[1])
        with accept(listener, context(root, True), timeout=30) as conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, int(nodelay))
            ch = Channel(conn, timeout=30)
            for size in SIZES:
                for _ in range(WARMUP+REPEATS):
                    b = ch.receive()
                    assert len(b) == size
                    ch.send(b)

def init(rank, path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=Path(path).as_uri(),
                            rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=40))

def gloo_worker(path):
    init(1, path)
    try:
        for size in SIZES:
            data = torch.empty(size, dtype=torch.uint8)
            dist.barrier()
            for _ in range(WARMUP+REPEATS):
                dist.recv(data, src=0)
                dist.send(data, dst=0)
    finally:
        dist.destroy_process_group()

def row(mode, size, times):
    median = statistics.median(times)
    return dict(mode=mode, bytes_each_direction=size, repeats=len(times),
                median_rtt_seconds=median, min_rtt_seconds=min(times),
                max_rtt_seconds=max(times), roundtrip_payload_mib_per_second=2*size/1024**2/median,
                all_roundtrips_exact=True, raw_rtt_seconds=times)

def finish(p):
    p.join(10)
    if p.is_alive():
        p.terminate()
        p.join(5)
        raise RuntimeError("worker timeout")
    if p.exitcode != 0:
        raise RuntimeError("worker failed")

def cleanup(p):
    if p.is_alive():
        p.terminate()
        p.join(5)
    if p.is_alive():
        p.kill()
        p.join()

def run_tls(ctx, root, payloads, nodelay):
    root = str(Path(root, "nodelay" if nodelay else "control"))
    Path(root).mkdir(mode=0o700)
    certificates(root)
    recv_ready, send_ready = ctx.Pipe(False)
    p = ctx.Process(target=tls_worker, args=(root, send_ready, nodelay))
    p.start()
    send_ready.close()
    rows = []
    try:
        if not recv_ready.poll(30):
            raise TimeoutError("TLS listener")
        port = recv_ready.recv()
        with connect("127.0.0.1", port, context(root, False), "localhost") as conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, int(nodelay))
            ch = Channel(conn, timeout=30)
            for data in payloads:
                times = []
                for i in range(WARMUP+REPEATS):
                    t = time.perf_counter()
                    ch.send(data)
                    result = ch.receive()
                    elapsed = time.perf_counter()-t
                    assert result == data
                    if i >= WARMUP:
                        times.append(elapsed)
                rows.append(row("mTLS_NODELAY" if nodelay else "mTLS_control", len(data), times))
        finish(p)
        return rows
    finally:
        recv_ready.close()
        cleanup(p)

def run_gloo(ctx, path, payloads):
    p = ctx.Process(target=gloo_worker, args=(path,))
    p.start()
    rows = []
    try:
        init(0, path)
        try:
            for data in payloads:
                send = torch.frombuffer(bytearray(data), dtype=torch.uint8)
                recv = torch.empty_like(send)
                times = []
                dist.barrier()
                for i in range(WARMUP+REPEATS):
                    t = time.perf_counter()
                    dist.send(send, dst=1)
                    dist.recv(recv, src=1)
                    elapsed = time.perf_counter()-t
                    assert torch.equal(send, recv)
                    if i >= WARMUP:
                        times.append(elapsed)
                rows.append(row("Gloo_uint8", len(data), times))
        finally:
            dist.destroy_process_group()
        finish(p)
        return rows
    finally:
        cleanup(p)

def main():
    torch.set_num_threads(1)
    assert torch.version.cuda is None
    assert dist.is_gloo_available()
    ctx = mp.get_context("spawn")
    rng = random.Random(42)
    payloads = [rng.randbytes(n) for n in SIZES]
    with tempfile.TemporaryDirectory() as root:
        # Repeat with reverse protocol order to expose order effects.
        rows = []
        for i in range(2):
            sub = Path(root, str(i))
            sub.mkdir(mode=0o700)
            methods = [("tls_control", lambda: run_tls(ctx, str(sub), payloads, False)),
                       ("tls_nodelay", lambda: run_tls(ctx, str(sub), payloads, True)),
                       ("gloo", lambda: run_gloo(ctx, str(sub/"store"), payloads))]
            if i:
                methods.reverse()
            for _, fn in methods:
                rows.extend(dict(r, trial=i+1) for r in fn())
    print(json.dumps(dict(scope="two processes, loopback, no model; Gloo lacks equivalent TLS and frame SHA256 in this test; preallocated Gloo receive vs allocating Channel; no physical LAN or model speedup claim",
                          torch_version=torch.__version__, cpu_affinity=len(os.sched_getaffinity(0)),
                          warmup=WARMUP, rows=rows), indent=2))

if __name__ == "__main__":
    main()

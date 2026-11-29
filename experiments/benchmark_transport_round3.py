"""Same security and frames; isolate receive allocation and copy ownership.
Independent process pairs per mode/size/trial; no model, no kernel zero-copy.
"""
import json
import multiprocessing as mp
import random
import resource
import socket
import statistics
import sys
import tempfile
import time
from pathlib import Path
from engine.tensor_transport import Channel, accept, connect
from engine.tensor_transport_reuse import ReuseChannel
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from test_adaptive_engine import certificates, context

SIZES=(1024,1024**2,8*1024**2,32*1024**2,108115920)
WARMUP=2
REPEATS=5

def channel(conn, reuse):
    conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
    return (ReuseChannel if reuse else Channel)(conn,timeout=60)

def stats(start):
    return dict(cpu_seconds=time.process_time()-start,
                process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def worker(root, ready, result, size, reuse):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen(1)
        ready.send(listener.getsockname()[1])
        with accept(listener,context(root,True),timeout=60) as conn:
            ch=channel(conn,reuse)
            buf=bytearray(size) if reuse else None
            start=time.process_time()
            for _ in range(WARMUP+REPEATS):
                data=ch.receive_into(buf) if reuse else ch.receive()
                assert len(data)==size
                ch.send(data)
                del data
            result.send(stats(start))

def pair(root,size,reuse,report):
    ctx=mp.get_context("spawn")
    rd,wr=ctx.Pipe(False)
    rr,rw=ctx.Pipe(False)
    p=ctx.Process(target=worker,args=(root,wr,rw,size,reuse))
    p.start()
    wr.close();rw.close()
    try:
        # Fill a bounded chunk at a time to avoid a full-size temporary integer.
        rng=random.Random(42)
        payload=bytearray(size)
        for offset in range(0,size,1024**2):
            n=min(1024**2,size-offset)
            payload[offset:offset+n]=rng.randbytes(n)
        buf=bytearray(size) if reuse else None
        assert rd.poll(60)
        with connect("127.0.0.1",rd.recv(),context(root,False),"localhost",timeout=60) as conn:
            ch=channel(conn,reuse)
            times=[]
            start=time.process_time()
            for i in range(WARMUP+REPEATS):
                t=time.perf_counter()
                ch.send(payload)
                got=ch.receive_into(buf) if reuse else ch.receive()
                elapsed=time.perf_counter()-t
                assert got==payload
                del got
                if i>=WARMUP:
                    times.append(elapsed)
            local=stats(start)
        assert rr.poll(60)
        peer=rr.recv()
        p.join(10)
        assert p.exitcode==0
        median=statistics.median(times)
        report.send(dict(mode="reuse" if reuse else "allocate",bytes_each_direction=size,
                         median_rtt_seconds=median,raw_rtt_seconds=times,
                         roundtrip_payload_mib_per_second=2*size/1024**2/median,
                         all_roundtrips_exact=True,client=local,server=peer))
    finally:
        rd.close();rr.close()
        if p.is_alive():
            p.terminate();p.join(5)
        if p.is_alive():
            p.kill();p.join()

def main():
    ctx=mp.get_context("spawn")
    rows=[]
    with tempfile.TemporaryDirectory() as root:
        certificates(root)
        for trial in (1,2):
            for size in SIZES:
                for reuse in ((False,True) if trial==1 else (True,False)):
                    recv,send=ctx.Pipe(False)
                    p=ctx.Process(target=pair,args=(root,size,reuse,send))
                    p.start();send.close()
                    try:
                        assert recv.poll(120),"pair timed out"
                        row=recv.recv()
                        p.join(10)
                        assert p.exitcode==0
                        rows.append(dict(row,trial=trial))
                    finally:
                        recv.close()
                        if p.is_alive():
                            p.terminate();p.join(5)
                        if p.is_alive():
                            p.kill();p.join()
    print(json.dumps(dict(scope="loopback mTLS SHA256 both modes; NODELAY both; fresh process pairs; CPU includes warmup and validation; peak RSS includes setup and payload generation; no physical LAN or model speedup; caller-owned reuse is not kernel zero-copy",
                          warmup=WARMUP,repeats=REPEATS,rows=rows),indent=2))

if __name__=="__main__":
    main()

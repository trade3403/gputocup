"""Same ReuseChannel and exact validation; only scheduling differs.
SHAKE-256 produces deterministic independent synthetic payloads (not AI).
One I/O thread owns each TLS connection; no concurrent socket operations.
"""
import hashlib
import hmac
import json
import multiprocessing as mp
from pathlib import Path
import resource
import socket
import statistics
import sys
import tempfile
import time
from engine.tensor_transport import accept,connect
from engine.tensor_transport_reuse import ReuseChannel
from engine.transport_pipeline import run_pipeline,choose_depth
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from test_adaptive_engine import certificates,context

SIZES=(1024,8*1024**2,108115920)
COUNT=6
WARM=2

def worker(root,ready,size):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen(1)
        ready.send(listener.getsockname()[1])
        with accept(listener,context(root,True),timeout=60) as conn:
            ch=ReuseChannel(conn,timeout=60)
            buf=bytearray(size)
            for _ in range(COUNT+WARM):
                got=ch.receive_into(buf)
                if len(got)!=size:
                    raise ValueError("unexpected size")
                ch.send(got)

def pair(root,size,depth,report):
    ctx=mp.get_context("spawn")
    rd,wr=ctx.Pipe(False)
    p=ctx.Process(target=worker,args=(root,wr,size))
    p.start()
    wr.close()
    try:
        assert rd.poll(60)
        with connect("127.0.0.1",rd.recv(),context(root,False),"localhost",timeout=60) as conn:
            ch=ReuseChannel(conn,timeout=60)
            buf=bytearray(size)
            compute=[]
            exchanges=[]
            def produce(i):
                t=time.perf_counter()
                data=hashlib.shake_256(str(i).encode()).digest(size)
                compute.append(time.perf_counter()-t)
                return data
            def exchange(data):
                t=time.perf_counter()
                ch.send(data)
                got=ch.receive_into(buf)
                if not hmac.compare_digest(got,data):
                    raise ValueError("payload mismatch")
                exchanges.append(time.perf_counter()-t)
            budget=(depth+1)*size
            run_pipeline(WARM,size,budget,1,produce,exchange)
            compute.clear()
            exchanges.clear()
            cpu=time.process_time()
            start=time.perf_counter()
            run_pipeline(COUNT,size,budget,depth,produce,exchange)
            wall=time.perf_counter()-start
            cpu=time.process_time()-cpu
        p.join(10)
        assert p.exitcode==0
        report.send(dict(size=size,depth=depth,count=COUNT,wall_seconds=wall,
            compute_sum_seconds=sum(compute),exchange_sum_seconds=sum(exchanges),
            client_cpu_seconds=cpu,client_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            payload_budget_bytes=budget,all_exact=True,
            hypothetical_choice_with_three_buffers=choose_depth(size,3*size,statistics.median(compute),statistics.median(exchanges))))
    finally:
        rd.close()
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
                for depth in ((1,2) if trial==1 else (2,1)):
                    rd,wr=ctx.Pipe(False)
                    p=ctx.Process(target=pair,args=(root,size,depth,wr))
                    p.start();wr.close()
                    try:
                        assert rd.poll(120),"pair timeout"
                        row=rd.recv()
                        p.join(10)
                        assert p.exitcode==0
                        rows.append(dict(row,trial=trial))
                    finally:
                        rd.close()
                        if p.is_alive():
                            p.terminate();p.join(5)
                        if p.is_alive():
                            p.kill();p.join()
    print(json.dumps(dict(scope="local two processes; synthetic independent SHAKE compute plus TLS echo; same receive reuse and constant-time byte validation; no LAN, model speedup, true UCX rendezvous or multi-channel; budget covers payload buffers only",rows=rows),indent=2))

if __name__=="__main__":
    main()

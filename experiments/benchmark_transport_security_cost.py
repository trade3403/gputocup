"""Loopback-only factorial benchmark: TLS and application SHA256 costs.

NOT a production transport. Plain modes deliberately omit authentication and
confidentiality. Fixed-size synthetic payloads, identical framing, NODELAY,
recv_into buffer reuse and out-of-timing byte validation in every mode.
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

from engine.tensor_transport import HEADER, MAGIC, CHUNK, accept, connect
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tests"))
from test_adaptive_engine import certificates, context

SIZES=(1024,1024**2,8*1024**2,32*1024**2,108115920)
MODES=("TCP","TCP_SHA256","TLS","TLS_SHA256")
WARMUP=2
REPEATS=5

class LocalBenchChannel:
    def __init__(self,sock,size,use_hash):
        if sock.getpeername()[0]!="127.0.0.1" or sock.getsockname()[0]!="127.0.0.1":
            raise ValueError("benchmark requires IPv4 loopback")
        self.sock=sock
        self.sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.size=size
        self.use_hash=use_hash
        self.tx=self.rx=0
        self.header=bytearray(HEADER.size)
        self.buf=bytearray(size)

    def remaining(self,deadline):
        left=deadline-time.monotonic()
        if left<=0:
            raise TimeoutError("frame deadline")
        self.sock.settimeout(left)

    def read_into(self,buf,deadline):
        view=memoryview(buf)
        off=0
        while off<len(view):
            self.remaining(deadline)
            count=self.sock.recv_into(view[off:off+CHUNK])
            if not count:
                raise EOFError("truncated message")
            off+=count

    def write(self,data,deadline):
        view=memoryview(data)
        for off in range(0,len(view),CHUNK):
            self.remaining(deadline)
            self.sock.sendall(view[off:off+CHUNK])

    def send(self,data):
        if len(data)!=self.size or self.tx>=WARMUP+REPEATS:
            raise ValueError("invalid send size/count")
        deadline=time.monotonic()+60
        digest=hashlib.sha256(data).digest() if self.use_hash else bytes(32)
        self.write(HEADER.pack(MAGIC,self.tx,self.size,digest),deadline)
        self.write(data,deadline)
        self.tx+=1

    def receive(self):
        if self.rx>=WARMUP+REPEATS:
            raise ValueError("frame count")
        deadline=time.monotonic()+60
        self.read_into(self.header,deadline)
        magic,seq,n,digest=HEADER.unpack(self.header)
        if magic!=MAGIC or seq!=self.rx or n!=self.size:
            raise ValueError("invalid frame")
        self.read_into(self.buf,deadline)
        if self.use_hash and not hmac.compare_digest(hashlib.sha256(self.buf).digest(),digest):
            raise ValueError("digest mismatch")
        if not self.use_hash and digest!=bytes(32):
            raise ValueError("unexpected digest")
        self.rx+=1
        return self.buf

def worker(root,mode,size,ready,report):
    tls=mode.startswith("TLS")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1",0))
        listener.listen(1)
        listener.settimeout(60)
        ready.send(listener.getsockname()[1])
        conn=accept(listener,context(root,True),timeout=60) if tls else listener.accept()[0]
        with conn:
            ch=LocalBenchChannel(conn,size,mode.endswith("SHA256"))
            elapsed=cpu=0.
            for i in range(WARMUP+REPEATS):
                # CPU time excludes the final report; worker has no extra
                # byte equality scan outside the protocol, in every mode.
                t=time.perf_counter()
                c=time.process_time()
                ch.send(ch.receive())
                dt=time.perf_counter()-t
                dc=time.process_time()-c
                if i>=WARMUP:
                    elapsed+=dt
                    cpu+=dc
            report.send(dict(cpu_seconds=cpu,exchange_wall_seconds=elapsed,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                cipher=conn.cipher()[0] if tls else None))

def pair(root,mode,size,report):
    tls=mode.startswith("TLS")
    ctx=mp.get_context("spawn")
    rd,wr=ctx.Pipe(False)
    rr,rw=ctx.Pipe(False)
    p=ctx.Process(target=worker,args=(root,mode,size,wr,rw))
    p.start()
    wr.close();rw.close()
    try:
        # Same deterministic pseudorandom data in all modes, bounded scratch.
        payload=bytearray(size)
        for off in range(0,size,CHUNK):
            n=min(CHUNK,size-off)
            payload[off:off+n]=hashlib.shake_256(str(off).encode()).digest(n)
        assert rd.poll(60)
        port=rd.recv()
        conn=(connect("127.0.0.1",port,context(root,False),"localhost",timeout=60)
              if tls else socket.create_connection(("127.0.0.1",port),timeout=60))
        with conn:
            ch=LocalBenchChannel(conn,size,mode.endswith("SHA256"))
            times=[]
            cpu=validation_cpu=0.
            for i in range(WARMUP+REPEATS):
                c=time.process_time()
                t=time.perf_counter()
                ch.send(payload)
                got=ch.receive()
                dt=time.perf_counter()-t
                dc=time.process_time()-c
                c=time.process_time()
                assert got==payload
                vc=time.process_time()-c
                if i>=WARMUP:
                    times.append(dt)
                    cpu+=dc
                    validation_cpu+=vc
            local=dict(cpu_seconds=cpu,validation_cpu_seconds=validation_cpu,
                       peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        assert rr.poll(60)
        peer=rr.recv()
        p.join(10)
        assert p.exitcode==0
        median=statistics.median(times)
        report.send(dict(mode=mode,size=size,repeats=REPEATS,median_rtt_seconds=median,
            raw_rtt_seconds=times,roundtrip_payload_mib_per_second=2*size/1024**2/median,
            client=local,server=peer,all_exact=True))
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
                for mode in (MODES if trial==1 else reversed(MODES)):
                    rd,wr=ctx.Pipe(False)
                    p=ctx.Process(target=pair,args=(root,mode,size,wr))
                    p.start();wr.close()
                    try:
                        assert rd.poll(120),"benchmark pair timeout"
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
    print(json.dumps(dict(scope="loopback only, synthetic bytes, same framing/NODELAY/recv_into, TLS and SHA256 factorial; handshake excluded; no production plaintext backend, physical LAN or security equivalence claim",
                         warmup=WARMUP,repeats=REPEATS,rows=rows),indent=2))

if __name__=="__main__":
    main()

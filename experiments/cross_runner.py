"""Small cross-runner CI smoke test using artifact transport, not direct TCP."""
import argparse
import hashlib
import json
import os
import platform
import socket
import time
from pathlib import Path

import numpy as np

ROOT = Path("exchange")
SEED = 42
N = 1024


def identity():
    return dict(hostname=socket.gethostname(), machine_id_hash=hashlib.sha256(
        Path("/etc/machine-id").read_bytes()).hexdigest(),
        boot_id_hash=hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest(),
        job=os.environ.get("GITHUB_JOB"), run=os.environ.get("GITHUB_RUN_ID"),
        cpu_count=os.cpu_count(), architecture=platform.machine(),
        mem_total_kib=int(Path("/proc/meminfo").read_text().split("MemTotal:")[1].split()[0]))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, **tensors):
    np.savez(path, **tensors)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {key: f[key] for key in f.files}


def report(path, data):
    path.write_text(json.dumps(data, indent=2))
    print(json.dumps(data,indent=2),flush=True)


def weights():
    g=np.random.default_rng(SEED)
    x=g.standard_normal((128,N),dtype=np.float32)
    a=g.standard_normal((N,N),dtype=np.float32)/np.float32(N**.5)
    b=g.standard_normal((N,N),dtype=np.float32)/np.float32(N**.5)
    return x,a,b


def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["first","second","verify"])
    args=p.parse_args()
    ROOT.mkdir(exist_ok=True)
    if args.phase=="first":
        out=ROOT/"request"
        out.mkdir(exist_ok=True)
        x,a,_=weights()
        t=time.perf_counter()
        hidden=np.maximum(x@a,0)
        elapsed=time.perf_counter()-t
        save(out/"hidden.npz",hidden=hidden)
        report(out/"request.json",dict(identity=identity(),shape=list(hidden.shape),dtype=str(hidden.dtype),
            compute_seconds=elapsed,bytes=(out/"hidden.npz").stat().st_size,
            sha256=digest(out/"hidden.npz"),sent_at=time.time()))
    elif args.phase=="second":
        src=ROOT/"request"
        meta=json.loads((src/"request.json").read_text())
        assert meta["identity"]["run"]==os.environ.get("GITHUB_RUN_ID")
        assert meta["identity"]["boot_id_hash"]!=identity()["boot_id_hash"],"not distinct boot instances"
        assert digest(src/"hidden.npz")==meta["sha256"]
        hidden=load(src/"hidden.npz")["hidden"]
        assert hidden.shape==(128,N) and hidden.dtype==np.float32
        assert np.isfinite(hidden).all()
        _,_,b=weights()
        t=time.perf_counter()
        result=hidden@b
        elapsed=time.perf_counter()-t
        out=ROOT/"response"
        out.mkdir(exist_ok=True)
        save(out/"result.npz",result=result)
        report(out/"response.json",dict(identity=identity(),request_sha256=meta["sha256"],
            shape=list(result.shape),dtype=str(result.dtype),compute_seconds=elapsed,
            bytes=(out/"result.npz").stat().st_size,sha256=digest(out/"result.npz"),
            received_after_seconds=time.time()-meta["sent_at"]))
    else:
        src=ROOT/"request"
        dst=ROOT/"response"
        req=json.loads((src/"request.json").read_text())
        res=json.loads((dst/"response.json").read_text())
        assert req["identity"]["boot_id_hash"]==identity()["boot_id_hash"]
        assert res["identity"]["boot_id_hash"]!=identity()["boot_id_hash"]
        assert req["identity"]["run"]==res["identity"]["run"]==os.environ.get("GITHUB_RUN_ID")
        assert digest(dst/"result.npz")==res["sha256"]
        assert res["request_sha256"]==req["sha256"]
        x,a,b=weights()
        expected=np.maximum(x@a,0)@b
        actual=load(dst/"result.npz")["result"]
        assert np.isfinite(actual).all()
        np.testing.assert_allclose(actual,expected,rtol=1e-4,atol=1e-5)
        report(ROOT/"report.json",dict(status="passed",transport="GitHub Actions artifact service",
            separate_boot_instances=True,request=req,response=res,
            max_abs_error=float(np.max(np.abs(actual-expected))),
            mean_abs_error=float(np.mean(np.abs(actual-expected))),
            round_trip_seconds=time.time()-req["sent_at"],
            scope="two independent hosted runner VMs, synthetic two-layer FP32 model; no direct socket, no LAN latency or production performance claim"))

if __name__=="__main__":
    main()

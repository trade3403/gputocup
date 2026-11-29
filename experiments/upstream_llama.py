"""Upstream inference benchmark on a single host, not physical LAN.
Measure separate process memory and total wall time at fixed CPU budget.
"""
import json
import os
import re
import socket
import subprocess
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO = "b4rtaz/Qwen3-8B-Q40-Distributed-Llama"
OUT = Path("results/llama").resolve()
BIN = Path("upstream-llama/dllama").resolve()


def memory(pid):
    try:
        s = Path(f"/proc/{pid}/status").read_text()
        return {key: int(re.search(rf"^{key}:\s+(\d+)", s, re.M).group(1))
                for key in ("VmRSS", "VmHWM") if re.search(rf"^{key}:\s+(\d+)", s, re.M)}
    except (FileNotFoundError, ProcessLookupError):
        return {}


def benchmark(name, command, worker=None):
    start = time.monotonic()
    peak_root = peak_worker = combined = 0
    with (OUT/f"{name}.log").open("w") as log:
        root = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while root.poll() is None:
                a = memory(root.pid)
                b = memory(worker.pid) if worker else {}
                peak_root = max(peak_root, a.get("VmHWM",0))
                peak_worker = max(peak_worker,b.get("VmHWM",0))
                combined = max(combined,a.get("VmRSS",0)+b.get("VmRSS",0))
                if time.monotonic()-start > 1200:
                    raise TimeoutError(name)
                time.sleep(.1)
        finally:
            if root.poll() is None:
                root.kill()
                root.wait()
    result = dict(exit_code=root.returncode, seconds=time.monotonic()-start,
        sampled_root_peak_rss_kib=peak_root, sampled_worker_peak_rss_kib=peak_worker,
        sampled_combined_rss_kib=combined, command=command)
    print((OUT/f"{name}.log").read_text(),flush=True)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    rev = HfApi().model_info(REPO).sha
    model = hf_hub_download(REPO,"dllama_model_qwen3_8b_q40.m",revision=rev)
    tokenizer = hf_hub_download(REPO,"dllama_tokenizer_qwen3_8b.t",revision=rev)
    base = [str(BIN),"inference","--model",model,"--tokenizer",tokenizer,
        "--buffer-float-type","q80","--max-seq-len","512","--steps","64",
        "--prompt","Explain how an instant messaging app stores unread message counts."]
    report=dict(model=REPO,revision=rev,model_storage_bytes=os.stat(model).st_size,
        scope="Q40 weights and Q80 buffers, same 4 logical CPUs; loopback only; no training or quality parity claim")
    report["single"]=benchmark("single",base+["--nthreads","4"])
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port=sock.getsockname()[1]
    with (OUT/"worker.log").open("w") as log:
        worker=subprocess.Popen([str(BIN),"worker","--host","127.0.0.1",
            "--port",str(port),"--nthreads","2"],stdout=log,stderr=subprocess.STDOUT)
        try:
            for _ in range(100):
                if worker.poll() is not None:
                    raise RuntimeError("worker exited before inference")
                sockets=subprocess.check_output(["ss","-ltn"],text=True)
                if f"127.0.0.1:{port}" in sockets:
                    break
                time.sleep(.1)
            else:
                raise TimeoutError("worker not listening")
            report["split"]=benchmark("split",base+["--nthreads","2","--workers",
                f"127.0.0.1:{port}"],worker)
        finally:
            worker.terminate()
            try:
                worker.wait(timeout=10)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
    (OUT/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
    assert all(report[k]["exit_code"]==0 for k in ("single","split"))

if __name__=="__main__":
    main()

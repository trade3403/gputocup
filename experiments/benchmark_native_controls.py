"""Python harness only: same-runner historical plaintext and Gloo controls."""
import json
import multiprocessing as mp
from pathlib import Path
import random
import sys
import tempfile
from experiments.benchmark_transport_security_cost import pair,SIZES
from experiments.benchmark_transport_round2 import run_gloo, SIZES as GLOO_SIZES
def main():
    mode=sys.argv[1]
    trial=int(sys.argv[2])
    ctx=mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as root:
        if mode=="gloo":
            rng=random.Random(42)
            for row in run_gloo(ctx,str(Path(root,"store")),[rng.randbytes(n) for n in GLOO_SIZES]):
                print(json.dumps(dict(row,trial=trial)),flush=True)
        elif mode=="python":
            for n in SIZES:
                rd,wr=ctx.Pipe(False)
                p=ctx.Process(target=pair,args=(root,"TCP",n,wr))
                p.start();wr.close()
                try:
                    assert rd.poll(120)
                    row=rd.recv()
                    p.join(10)
                    assert p.exitcode==0
                    print(json.dumps(dict(row,mode="PY_TCP",trial=trial,bytes_each_direction=n)),flush=True)
                finally:
                    rd.close()
                    if p.is_alive():
                        p.terminate();p.join(5)
                    if p.is_alive():
                        p.kill();p.join()
        else:
            raise ValueError("mode")
if __name__=="__main__":
    main()

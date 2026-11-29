"""Bounded compute/transport overlap, independently implemented.

A single I/O owner serializes exchanges on one authenticated Channel.
Depth limits the count of in-flight/queued payloads, not all process RSS.
Producer must return immutable bytes of the declared size. No retry on
failure, because replaying partially sent frames could violate ordering.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import math

def choose_depth(size, budget, compute_seconds, exchange_seconds, overhead_seconds=0.0001):
    """Select 1 or 2 slots using estimated overlap benefit and byte budget.

    Budget includes one receive buffer plus 1 or 2 immutable send payloads.
    Excludes Python, TLS, producer scratch and other model memory. Caller must
    reserve those separately. Cost estimates must be measured on target host.
    """
    if type(size) is not int or type(budget) is not int or size <= 0 or budget < 2*size:
        raise ValueError("insufficient payload budget")
    if not all(math.isfinite(v) and v>=0 for v in (compute_seconds,exchange_seconds,overhead_seconds)):
        raise ValueError("invalid timing")
    return 2 if budget>=3*size and min(compute_seconds,exchange_seconds)>overhead_seconds else 1

def run_pipeline(count, size, budget, depth, produce, exchange):
    """Run ordered exchanges with at most depth outstanding payloads.

    exchange(payload) is called only by one thread and returns no retained
    payload. Producer errors stop new submissions; pending work is drained
    by executor shutdown. Channel's frame deadline must bound exchange.
    """
    if type(count) is not int or not 1<=count<=256:
        raise ValueError("invalid count")
    if type(size) is not int or size<=0 or type(depth) is not int or depth not in (1,2):
        raise ValueError("invalid pipeline geometry")
    if type(budget) is not int or budget < (depth+1)*size:
        raise ValueError("insufficient payload budget")
    def get(i):
        payload=produce(i)
        if not isinstance(payload,bytes) or len(payload)!=size:
            raise ValueError("producer must return exact immutable bytes")
        return payload
    if depth==1:
        for i in range(count):
            exchange(get(i))
        return
    pending=deque()
    failed=False
    def guarded_exchange(payload):
        nonlocal failed
        if failed:
            raise RuntimeError("previous exchange failed")
        try:
            exchange(payload)
        except BaseException:
            failed=True
            raise
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix="transport") as pool:
        try:
            for i in range(count):
                if len(pending)>=depth:
                    pending.popleft().result()
                pending.append(pool.submit(guarded_exchange,get(i)))
            while pending:
                pending.popleft().result()
        except BaseException:
            for f in pending:
                f.cancel()
            raise

"""Admission-only adapter for the measured Distributed Llama fixed topology.

Existing Q40/Q80 benchmark is not an FP32 reference or a memory guarantee.
No subprocess or network launch here; never reinterpret tensor-parallel roles
as contiguous stages of cpu_planner.plan.
"""
from dataclasses import dataclass
from itertools import permutations
import json

GIB = 1024**3

@dataclass(frozen=True)
class Capacity:
    name: str
    available_bytes: int
    reserve_bytes: int

    @property
    def budget(self):
        return self.available_bytes - self.reserve_bytes

# Actual sampled per-process high-water RSS, #8 CI 46235844684.
PROFILE = {
    "model_revision": "7b2f791eaf024e48e1289f38ffc5162672ffeb35",
    "model": "b4rtaz/Qwen3-8B-Q40-Distributed-Llama",
    "weights": "q40",
    "buffers": "q80",
    "max_seq_len": 512,
    "steps": 64,
    "single": {"root": 13236132 * 1024},
    "split": {"root": 11328648 * 1024, "worker": 2285016 * 1024},
}

def admit(nodes, topology, *, margin_percent=20):
    """Enumerate fixed role assignments on distinct nodes; rank by headroom.

    available_bytes must be current available capacity, not installed RAM.
    The margin is policy, not an experimentally established bound.
    A planned assignment still requires a matched runtime cap/quality test.
    """
    if topology not in ("single", "split"):
        raise ValueError("unsupported topology")
    if type(margin_percent) is not int or not 0 <= margin_percent <= 100:
        raise ValueError("invalid margin")
    if not 1 <= len(nodes) <= 6 or len({n.name for n in nodes}) != len(nodes):
        raise ValueError("invalid nodes")
    for n in nodes:
        if not n.name or type(n.available_bytes) is not int or type(n.reserve_bytes) is not int or not 0 <= n.reserve_bytes <= n.available_bytes:
            raise ValueError("invalid capacity")
    roles = PROFILE[topology]
    required = {k: (v*(100+margin_percent)+99)//100 for k,v in roles.items()}
    plans = []
    for order in permutations(nodes, len(roles)):
        assignment = dict(zip(roles, order))
        remaining = {k: n.budget-required[k] for k,n in assignment.items()}
        if min(remaining.values()) < 0:
            continue
        plans.append((min(remaining.values()), sum(remaining.values()),
                      tuple(n.name for n in order), assignment, remaining))
    result = dict(scope="historical sampled RSS admission estimate only; no execution, throughput or hard-cap guarantee",
                  topology=topology, required_bytes=required, margin_percent=margin_percent)
    if not plans:
        return dict(result, status="infeasible_estimate")
    _, _, _, assignment, remaining = sorted(plans, key=lambda p: (-p[0], -p[1], p[2]))[0]
    return dict(result, status="candidate", assignment={k:n.name for k,n in assignment.items()},
                remaining_bytes=remaining, candidate_count=len(plans))

def demo():
    # Hypothetical available memory, not discovered physical hosts.
    nodes = [Capacity(str(v)+"GiB",v*GIB,2*GIB) for v in (8,16,32)]
    return dict(profile=PROFILE, scope="hypothetical available capacities",
                two_8g=admit([Capacity("a",8*GIB,2*GIB), Capacity("b",8*GIB,2*GIB)],"split"),
                mixed=admit(nodes,"split"), single=admit(nodes,"single"))

if __name__ == "__main__":
    print(json.dumps(demo(), indent=2))

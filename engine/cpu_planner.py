"""Exact bounded contiguous DAG placement for heterogeneous CPU nodes.

All memory quantities are bytes; timings are measured or explicitly estimated.
A stage is an executable indivisible unit, not necessarily a single layer.
Placement only; no claim that a model executor supports arbitrary cuts yet.
"""
from dataclasses import dataclass, asdict
from itertools import combinations, permutations
import math
import json

@dataclass(frozen=True)
class Node:
    name: str
    memory: int
    reserve: int
    speed: float  # relative to reference profile

@dataclass(frozen=True)
class Stage:
    name: str
    weights: int
    scratch: int  # upper bound for temporary allocations excluding edge buffers
    seconds: float

@dataclass(frozen=True)
class Edge:
    src: int
    dst: int
    size: int

@dataclass(frozen=True)
class Link:
    bytes_per_second: float
    latency_seconds: float

def validate(stages, edges, nodes, links):
    if not 1 <= len(stages) <= 16 or not 1 <= len(nodes) <= 6:
        raise ValueError("bounded exact solver: 1..16 stages, 1..6 nodes")
    if len({n.name for n in nodes}) != len(nodes):
        raise ValueError("duplicate node")
    for n in nodes:
        if not 0 <= n.reserve < n.memory or not math.isfinite(n.speed) or n.speed <= 0:
            raise ValueError("invalid node")
    for s in stages:
        if min(s.weights,s.scratch,s.seconds)<0 or not math.isfinite(s.seconds):
            raise ValueError("invalid stage")
    for e in edges:
        if not 0 <= e.src < e.dst < len(stages) or e.size < 0:
            raise ValueError("invalid forward DAG edge")
    for (a,b),link in links.items():
        if a==b or not math.isfinite(link.bytes_per_second) or link.bytes_per_second<=0 or not math.isfinite(link.latency_seconds) or link.latency_seconds<0:
            raise ValueError("invalid link")

def plan(stages, edges, nodes, links, max_nodes=None):
    """Minimize serial latency, then modeled bottleneck service time.
    Each node used at most once, contiguous stage intervals, optional unused nodes.
    Conservative edge memory: reserve all incident tensors once per endpoint node.
    Edges with the same producer may represent separate buffers; overcounting is safe.
    No link means that placement is infeasible. Bandwidth is directional.
    Memory cap is an estimated budget, not a measured RSS guarantee.
    """
    validate(stages,edges,nodes,links)
    n=len(stages)
    kmax=min(n,len(nodes),len(nodes) if max_nodes is None else max_nodes)
    if kmax<1:
        raise ValueError("max_nodes must be positive")
    # Precompute interval bounds; weights resident, max stage scratch, all incident buffers.
    bounds={}
    for lo in range(n):
        for hi in range(lo+1,n+1):
            mem=sum(s.weights for s in stages[lo:hi])+max(s.scratch for s in stages[lo:hi])
            mem+=sum(e.size for e in edges if lo<=e.src<hi or lo<=e.dst<hi)
            bounds[lo,hi]=(mem,sum(s.seconds for s in stages[lo:hi]))
    best=None
    checked=0
    feasible=0
    for k in range(1,kmax+1):
        for cuts in combinations(range(1,n),k-1):
            intervals=list(zip((0,)+cuts,cuts+(n,)))
            candidates=[[node for node in nodes if bounds[lo,hi][0]<=node.memory-node.reserve] for lo,hi in intervals]
            if any(not c for c in candidates):
                continue
            for order in permutations(nodes,k):
                checked+=1
                if any(node not in c for node,c in zip(order,candidates)):
                    continue
                owner=[j for j,(lo,hi) in enumerate(intervals) for _ in range(lo,hi)]
                compute=[bounds[lo,hi][1]/node.speed for (lo,hi),node in zip(intervals,order)]
                tx=0.0
                size=0
                transfers=[]
                load=compute.copy()
                valid=True
                for e in edges:
                    a,b=owner[e.src],owner[e.dst]
                    if a==b or e.size==0:
                        continue
                    link=links.get((order[a].name,order[b].name))
                    if link is None:
                        valid=False
                        break
                    seconds=link.latency_seconds+e.size/link.bytes_per_second
                    size+=e.size
                    tx+=seconds
                    # Conservative half-duplex service model; not simulated pipeline throughput.
                    load[a]+=seconds
                    load[b]+=seconds
                    transfers.append(dict(src=stages[e.src].name,dst=stages[e.dst].name,
                        sender=order[a].name,receiver=order[b].name,bytes=e.size,seconds=seconds))
                if not valid:
                    continue
                feasible+=1
                latency=sum(compute)+tx
                score=(latency,max(load),size,k,tuple(x.name for x in order),cuts)
                if best is None or score<best[0]:
                    parts=[dict(node=node.name,stages=[s.name for s in stages[lo:hi]],
                        memory_bound=bounds[lo,hi][0],budget=node.memory-node.reserve,
                        compute_seconds=compute[j]) for j,((lo,hi),node) in enumerate(zip(intervals,order))]
                    best=(score,dict(parts=parts,transfers=transfers,serial_seconds=latency,
                        bottleneck_service_seconds=max(load),transfer_seconds=tx,transfer_bytes=size))
    if best is None:
        return dict(status="infeasible",checked=checked,feasible=feasible)
    return dict(status="planned",checked=checked,feasible=feasible,**best[1])

def demo():
    # Illustrative synthetic profile, not measured SDXL block timings.
    gib=1024**3
    mib=1024**2
    nodes=[Node("8GB",8*gib,2*gib,1.0),Node("16GB",16*gib,3*gib,1.5),Node("32GB",32*gib,4*gib,2.0)]
    stages=[Stage("encode",2*gib,1*gib,4),Stage("down",4*gib,2*gib,30),
        Stage("mid",5*gib,2*gib,40),Stage("up",4*gib,2*gib,32),Stage("decode",2*gib,2*gib,10)]
    edges=[Edge(0,1,8*mib),Edge(1,2,16*mib),Edge(2,3,16*mib),Edge(1,3,128*mib),Edge(3,4,8*mib)]
    links={(a.name,b.name):Link(110*mib,.001) for a in nodes for b in nodes if a!=b}
    return dict(scope="synthetic DAG; modeled values only",nodes=[asdict(n) for n in nodes],
        automatic=plan(stages,edges,nodes,links),single_8GB=plan(stages,edges,nodes[:1],links))

if __name__=="__main__":
    print(json.dumps(demo(),indent=2))

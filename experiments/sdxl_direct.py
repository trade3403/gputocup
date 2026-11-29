"""Fixed real SDXL cut with direct mTLS and overlapping CFG branches.
CI uses two processes on one host. Private LAN use requires authorized peers.
The adaptive planner is applied to measured stage profiles after inference,
not yet an arbitrary-cut model executor.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import statistics
import time

import torch
from safetensors.torch import save, load
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from sdxl_cross_shard import A_PREFIX, B_PREFIX, load_partition, down, up, boot
from sdxl_full_cross import conditioning
from sdxl_memory import REV, install_chunked_attention, rss
from manga_cpu import SDXL, release
from engine.tensor_transport import Channel, tls_context, connect, accept
from engine.cpu_planner import Node, Stage, Edge, Link, plan

STEPS=20
PRED=(1,4,128,128)
SKIPS=[(1,320,128,128)]*3+[(1,320,64,64)]+[(1,640,64,64)]*2+[(1,640,32,32)]+[(1,1280,32,32)]*2
BOUNDARY={"mid":(1,1280,32,32),"emb":(1,1280),"context":(1,77,2048),**{f"skip_{i}":s for i,s in enumerate(SKIPS)}}

def encode(tensors, schema):
    check(tensors,schema)
    return save({k:v.detach().contiguous().clone() for k,v in tensors.items()})

def check(tensors,schema):
    if set(tensors)!=set(schema):
        raise ValueError("unexpected tensor keys")
    for k,v in tensors.items():
        if v.dtype!=torch.float32 or tuple(v.shape)!=schema[k] or not torch.isfinite(v).all():
            raise ValueError("invalid tensor "+k)

def decode(blob,schema):
    t=load(bytes(blob))
    check(t,schema)
    return t

def send_json(ch,obj):
    ch.send(json.dumps(obj,separators=(",",":")).encode())

def recv_json(ch):
    blob=ch.receive()
    if len(blob)>65536:
        raise ValueError("metadata too large")
    return json.loads(blob)

def write(out,name,data):
    (out/name).write_text(json.dumps(data,indent=2))

def identity(role,threads):
    return dict(role=role,revision=REV,pid=os.getpid(),boot=boot(),threads=threads,
                cpus=len(os.sched_getaffinity(0)))

def handshake(ch,role,threads):
    local=identity(role,threads)
    send_json(ch,local)
    peer=recv_json(ch)
    assert peer["revision"]==REV and peer["role"]!=role
    if peer["boot"]==local["boot"]:
        assert peer["pid"]!=local["pid"]
    return local,peer

@torch.inference_mode()
def coordinator(ch,out,threads):
    start=time.perf_counter()
    ctx,pooled,opts=conditioning()
    text_seconds=time.perf_counter()-start
    scheduler=EulerDiscreteScheduler.from_pretrained(SDXL,subfolder="scheduler",revision=REV)
    scheduler.set_timesteps(STEPS)
    latents=torch.randn((1,4,128,128),generator=torch.Generator().manual_seed(42))*scheduler.init_noise_sigma
    time_ids=torch.tensor([[1024,1024,0,0,1024,1024]],dtype=torch.float32)
    install_chunked_attention(256)
    t0=time.perf_counter()
    net,resident,groups,handles=load_partition(A_PREFIX)
    load_seconds=time.perf_counter()-t0
    local,peer=handshake(ch,"coordinator",threads)
    rows=[]
    for i,t in enumerate(scheduler.timesteps,1):
        ts=time.perf_counter()
        x=scheduler.scale_model_input(latents,t)
        times=[]
        for j in range(2):
            a=time.perf_counter()
            boundary=down(net,dict(sample=x,timestep=t,context=ctx[j:j+1],pooled=pooled[j:j+1],time_ids=time_ids))
            compute=time.perf_counter()-a
            a=time.perf_counter()
            payload=encode(boundary,BOUNDARY)
            ser=time.perf_counter()-a
            del boundary
            # Worker computes negative branch while coordinator computes positive.
            # Read the first result before sending the second large request to
            # avoid circular socket backpressure.
            if j==1:
                a=time.perf_counter()
                neg=decode(ch.receive(),{"prediction":PRED})["prediction"]
                neg_wait=time.perf_counter()-a
            a=time.perf_counter()
            ch.send(payload)
            send_seconds=time.perf_counter()-a
            times.append(dict(branch=j,down_seconds=compute,serialize_seconds=ser,
                              send_seconds=send_seconds,bytes=len(payload)))
            del payload
        a=time.perf_counter()
        pos=decode(ch.receive(),{"prediction":PRED})["prediction"]
        pos_wait=time.perf_counter()-a
        noise=neg+7.0*(pos-neg)
        latents=scheduler.step(noise,t,latents).prev_sample
        rows.append(dict(step=i,branches=times,negative_wait=neg_wait,positive_wait=pos_wait,
                         wall_seconds=time.perf_counter()-ts,peak_rss_kib=rss()))
        print(json.dumps(rows[-1]),flush=True)
        del neg,pos,noise,x
    peer_report=recv_json(ch)
    assert len(peer_report["predictions"])==40 and peer_report["identity"]==peer
    for h in handles:
        h.remove()
    del net,groups,handles
    release()
    import numpy as np
    from PIL import Image
    np.save(out/"latents.npy",latents.numpy(),allow_pickle=False)
    t0=time.perf_counter()
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae",**opts).eval()
    vae.enable_tiling()
    decoded=vae.decode(latents/vae.config.scaling_factor).sample
    assert torch.isfinite(decoded).all()
    pixels=((decoded[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().to(torch.uint8).numpy()
    assert pixels.shape==(1024,1024,3)
    Image.fromarray(pixels).save(out/"sdxl-1024.png")
    report=dict(identity=local,peer=peer,steps=rows,weight_bytes=resident,
                text_seconds=text_seconds,load_seconds=load_seconds,decode_seconds=time.perf_counter()-t0,
                peak_rss_kib=rss(),total_seconds=time.perf_counter()-start,worker=peer_report,
                scope="direct mTLS two processes; fixed executable UNet cut; no physical LAN claim")
    write(out,"report.json",report)
    # Profile-based *illustrative* planning. RSS includes allocator/library and
    # other buffers; excess over resident weights is a conservative heuristic,
    # not a proven per-stage bound. Nodes and network are hypothetical.
    gib=1024**3
    mib=1024**2
    request=rows[0]["branches"][0]["bytes"]
    stages=[Stage("down_mid",resident,max(0,max(r["peak_rss_kib"] for r in rows)*1024-resident),
                  statistics.median(b["down_seconds"] for r in rows for b in r["branches"])),
            Stage("up_output",peer_report["weight_bytes"],max(0,peer_report["peak_rss_kib"]*1024-peer_report["weight_bytes"]),
                  statistics.median(p["up_seconds"] for p in peer_report["predictions"]))]
    nodes=[Node("8GiB",8*gib,2*gib,1),Node("16GiB",16*gib,3*gib,1),Node("32GiB",32*gib,4*gib,1)]
    links={(a.name,b.name):Link(100*mib,.001) for a in nodes for b in nodes if a!=b}
    write(out,"profile-plan.json",dict(scope="measured fixed UNet stage profiles; hypothetical node budgets and link; RSS heuristic; no automatic placement execution",
          measured_stages=[vars(s) for s in stages],plan=plan(stages,[Edge(0,1,request)],nodes,links)))
    print(json.dumps({k:v for k,v in report.items() if k not in ("steps","worker")},indent=2),flush=True)

@torch.inference_mode()
def worker(ch,out,threads):
    start=time.perf_counter()
    install_chunked_attention(256)
    net,resident,groups,handles=load_partition(B_PREFIX)
    load_seconds=time.perf_counter()-start
    local,peer=handshake(ch,"worker",threads)
    rows=[]
    for i in range(40):
        a=time.perf_counter()
        blob=ch.receive()
        wait=time.perf_counter()-a
        size=len(blob)
        boundary=decode(blob,BOUNDARY)
        del blob
        a=time.perf_counter()
        pred=up(net,boundary)
        compute=time.perf_counter()-a
        del boundary
        payload=encode({"prediction":pred},{"prediction":PRED})
        del pred
        a=time.perf_counter()
        ch.send(payload)
        rows.append(dict(prediction=i+1,up_seconds=compute,receive_wait=wait,send_seconds=time.perf_counter()-a,
                         request_bytes=size,response_bytes=len(payload),peak_rss_kib=rss()))
        del payload
        print(json.dumps(rows[-1]),flush=True)
    report=dict(identity=local,peer=peer,predictions=rows,weight_bytes=resident,load_seconds=load_seconds,
                peak_rss_kib=rss(),total_seconds=time.perf_counter()-start)
    write(out,"report.json",report)
    send_json(ch,report)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["coordinator","worker"])
    p.add_argument("--host",default="127.0.0.1")
    p.add_argument("--port",type=int,default=0)
    p.add_argument("--port-file",type=Path)
    p.add_argument("--server-name",default="localhost")
    p.add_argument("--cert-dir",type=Path,required=True)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    assert torch.version.cuda is None
    assert 1<=a.threads<=64
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    a.out.mkdir(parents=True,exist_ok=True)
    server=a.role=="worker"
    name="server" if server else "client"
    ctx=tls_context(server,str(a.cert_dir/"ca.crt"),str(a.cert_dir/(name+".crt")),str(a.cert_dir/(name+".key")))
    if server:
        with socket.socket() as listener:
            listener.bind((a.host,a.port))
            listener.listen(1)
            if a.port_file:
                a.port_file.write_text(str(listener.getsockname()[1]))
            with accept(listener,ctx,timeout=120) as conn:
                worker(Channel(conn,timeout=600),a.out,a.threads)
    else:
        with connect(a.host,a.port,ctx,a.server_name,timeout=120) as conn:
            coordinator(Channel(conn,timeout=600),a.out,a.threads)

if __name__=="__main__":
    main()

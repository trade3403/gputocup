"""Bounded cross-VM SDXL experiment. Local file handshake + Actions artifact relay.
Two resident UNet shards, 20 scheduler steps, two serial CFG predictions per step.
No direct TCP, no production service, no claim of exact parity until measured.
"""
import argparse
import json
import os
import shutil
import time
from pathlib import Path

import torch
from diffusers import AutoencoderKL, EulerDiscreteScheduler
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
from safetensors.torch import load_file
from manga_cpu import CHARACTER, NEG, SDXL, release
from sdxl_memory import REV, install_chunked_attention, rss
from sdxl_cross_shard import A_PREFIX, B_PREFIX, load_partition, down, up, save, boot, digest

ROOT=Path("exchange/full")
STEPS=20
WAIT=1200

def atomic_json(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)

def await_file(path):
    t=time.monotonic()
    while not path.exists():
        if time.monotonic()-t>WAIT:
            raise TimeoutError(str(path))
        time.sleep(.5)

def meta():
    return dict(run=os.environ["GITHUB_RUN_ID"],attempt=os.environ["GITHUB_RUN_ATTEMPT"],boot=boot(),revision=REV)

def validate(m,i):
    assert m["run"]==os.environ["GITHUB_RUN_ID"] and m["attempt"]==os.environ["GITHUB_RUN_ATTEMPT"]
    assert m["boot"]!=boot() and m["revision"]==REV and m["step"]==i

def conditioning():
    opts=dict(revision=REV,variant="fp16",torch_dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True)
    hidden=[]
    prompt=CHARACTER+", standing on a stone bridge at sunrise, river, mountain landscape"
    for suffix,cls in [("",CLIPTextModel),("_2",CLIPTextModelWithProjection)]:
        tokenizer=CLIPTokenizer.from_pretrained(SDXL,subfolder="tokenizer"+suffix,revision=REV)
        encoder=cls.from_pretrained(SDXL,subfolder="text_encoder"+suffix,**opts).eval()
        ids=tokenizer([NEG,prompt],padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids
        encoded=encoder(ids,output_hidden_states=True)
        hidden.append(encoded.hidden_states[-2].clone())
        if suffix:
            pooled=encoded.text_embeds.clone()
        del encoder,encoded,tokenizer,ids
        release()
    return torch.cat(hidden,dim=-1),pooled,opts

def req(i):
    return ROOT/f"request-{i:02d}"

def res(i):
    return ROOT/f"response-{i:02d}"

def report(role,**kwargs):
    out=ROOT/role
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/"report.json",dict(**meta(),role=role,peak_rss_kib=rss(),**kwargs))

@torch.inference_mode()
def coordinator():
    start=time.perf_counter()
    ctx,pooled,opts=conditioning()
    scheduler=EulerDiscreteScheduler.from_pretrained(SDXL,subfolder="scheduler",revision=REV)
    scheduler.set_timesteps(STEPS)
    latents=torch.randn((1,4,128,128),generator=torch.Generator().manual_seed(42))*scheduler.init_noise_sigma
    time_ids=torch.tensor([[1024,1024,0,0,1024,1024]],dtype=torch.float32)
    install_chunked_attention(256)
    net,resident,groups,handles=load_partition(A_PREFIX)
    steps=[]
    peer=None
    for i,t in enumerate(scheduler.timesteps,1):
        ts=time.perf_counter()
        folder=req(i)
        folder.mkdir()
        x=scheduler.scale_model_input(latents,t)
        hashes={}
        size=0
        for j in range(2):
            boundary=down(net,dict(sample=x,timestep=t,context=ctx[j:j+1],pooled=pooled[j:j+1],time_ids=time_ids))
            path=folder/f"cfg-{j}.safetensors"
            save(boundary,path)
            hashes[path.name]=digest(path)
            size+=path.stat().st_size
            del boundary
        compute=time.perf_counter()-ts
        atomic_json(folder/"manifest.json",dict(**meta(),step=i,hashes=hashes,bytes=size))
        (ROOT/f"request-{i:02d}.ready").touch()
        await_file(ROOT/f"response-{i:02d}.received")
        m=json.loads((res(i)/"manifest.json").read_text())
        validate(m,i)
        assert m["request_hashes"]==hashes
        if peer is None:
            peer=m["boot"]
        assert m["boot"]==peer
        path=res(i)/"predictions.safetensors"
        assert digest(path)==m["sha256"]
        preds=load_file(str(path))
        assert set(preds)=={"negative","positive"}
        assert all(p.dtype==torch.float32 and p.shape==latents.shape and torch.isfinite(p).all() for p in preds.values())
        noise=preds["negative"]+7.0*(preds["positive"]-preds["negative"])
        latents=scheduler.step(noise,t,latents).prev_sample
        steps.append(dict(step=i,request_bytes=size,response_bytes=path.stat().st_size,
                          down_seconds=compute,up_seconds=m["compute_seconds"],
                          round_seconds=time.perf_counter()-ts,latent_sha=__import__("hashlib").sha256(latents.numpy().tobytes()).hexdigest()))
        print(f"step {i}/{STEPS}: {steps[-1]}",flush=True)
        del preds,noise,x
        shutil.rmtree(folder)
        shutil.rmtree(res(i))
    for h in handles:
        h.remove()
    del net,groups,handles
    release()
    out=ROOT/"coordinator"
    out.mkdir(exist_ok=True)
    import numpy as np
    from PIL import Image
    np.save(out/"latents.npy",latents.numpy(),allow_pickle=False)
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae",**opts).eval()
    vae.enable_tiling()
    decoded=vae.decode(latents/vae.config.scaling_factor).sample
    assert torch.isfinite(decoded).all()
    pixels=((decoded[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().to(torch.uint8).numpy()
    assert pixels.shape==(1024,1024,3)
    Image.fromarray(pixels).save(out/"sdxl-1024.png")
    report("coordinator",status="generated",peer_boot=peer,steps=steps,weight_bytes=resident,
           total_seconds=time.perf_counter()-start,request_bytes=sum(s["request_bytes"] for s in steps),
           response_bytes=sum(s["response_bytes"] for s in steps),seed=42,guidance=7.0,precision="FP32",
           transport="GitHub Artifacts; not LAN or hard memory cap")

@torch.inference_mode()
def worker():
    start=time.perf_counter()
    install_chunked_attention(256)
    net,resident,groups,handles=load_partition(B_PREFIX)
    peer=None
    steps=[]
    for i in range(1,STEPS+1):
        await_file(ROOT/f"request-{i:02d}.received")
        folder=req(i)
        m=json.loads((folder/"manifest.json").read_text())
        validate(m,i)
        if peer is None:
            peer=m["boot"]
        assert m["boot"]==peer
        assert set(m["hashes"])=={"cfg-0.safetensors","cfg-1.safetensors"}
        ts=time.perf_counter()
        preds={}
        for j,key in enumerate(("negative","positive")):
            path=folder/f"cfg-{j}.safetensors"
            assert digest(path)==m["hashes"][path.name]
            boundary=load_file(str(path))
            preds[key]=up(net,boundary)
            del boundary
        out=res(i)
        out.mkdir()
        path=out/"predictions.safetensors"
        save(preds,path)
        elapsed=time.perf_counter()-ts
        atomic_json(out/"manifest.json",dict(**meta(),step=i,request_hashes=m["hashes"],
                    sha256=digest(path),compute_seconds=elapsed))
        steps.append(dict(step=i,compute_seconds=elapsed))
        print(f"worker step {i}/{STEPS}: {elapsed:.3f}s",flush=True)
        del preds
        shutil.rmtree(folder)
        (ROOT/f"response-{i:02d}.ready").touch()
    report("worker",status="completed",peer_boot=peer,steps=steps,weight_bytes=resident,total_seconds=time.perf_counter()-start)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("role",choices=["coordinator","worker"])
    role=p.parse_args().role
    assert torch.version.cuda is None
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    ROOT.mkdir(parents=True,exist_ok=True)
    if role=="coordinator":
        coordinator()
    else:
        worker()

if __name__=="__main__":
    main()

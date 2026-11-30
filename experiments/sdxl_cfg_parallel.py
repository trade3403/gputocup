"""Reference CFG parallel experiment; PyTorch CPU kernels, not native C++ yet."""
import os, time, json, resource
from pathlib import Path
import torch
import torch.distributed as dist
from diffusers import UNet2DConditionModel, EulerDiscreteScheduler, AutoencoderKL
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
from PIL import Image
MODEL="stabilityai/stable-diffusion-xl-base-1.0"
PROMPT="A mountain lake at sunrise, detailed natural landscape"
STEPS=int(os.environ.get("SDXL_STEPS","1"))
SIZE=int(os.environ.get("SDXL_SIZE","256"))
FULL=os.environ.get("SDXL_FULL","0")=="1"
def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
@torch.inference_mode()
def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.mkldnn.enabled = False
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    assert torch.version.cuda is None
    rank=int(os.environ["RANK"])
    world=int(os.environ["WORLD_SIZE"])
    assert world in (1,2)
    opts=dict(torch_dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True)
    out=Path("report");out.mkdir(exist_ok=True)
    ctx=torch.empty(2,77,2048)
    pooled=torch.empty(2,1280)
    start=time.monotonic()
    if rank==0:
        hidden=[]
        for suffix,cls in [("",CLIPTextModel),("_2",CLIPTextModelWithProjection)]:
            tok=CLIPTokenizer.from_pretrained(MODEL,subfolder="tokenizer"+suffix)
            enc=cls.from_pretrained(MODEL,subfolder="text_encoder"+suffix,**opts).eval()
            ids=tok(["",PROMPT],padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids
            e=enc(ids,output_hidden_states=True)
            hidden.append(e.hidden_states[-2].clone())
            if suffix: pooled.copy_(e.text_embeds)
            del enc,e,tok,ids
        ctx.copy_(torch.cat(hidden,dim=-1))
        del hidden
    net=UNet2DConditionModel.from_pretrained(MODEL,subfolder="unet",**opts).eval()
    scheduler=EulerDiscreteScheduler.from_pretrained(MODEL,subfolder="scheduler")
    scheduler.set_timesteps(STEPS)
    if world==2:
        import datetime
        dist.init_process_group("gloo",timeout=datetime.timedelta(minutes=30))
        dist.broadcast(ctx,0);dist.broadcast(pooled,0)
    latents=torch.randn((1,4,SIZE//8,SIZE//8),generator=torch.Generator().manual_seed(42))*scheduler.init_noise_sigma
    ids=torch.tensor([[SIZE,SIZE,0,0,SIZE,SIZE]],dtype=torch.float32)
    def predict(x,t,j):
        return net(x,t,encoder_hidden_states=ctx[j:j+1],added_cond_kwargs={"text_embeds":pooled[j:j+1],"time_ids":ids}).sample
    if world==2: dist.barrier()
    load=time.monotonic()-start
    start=time.monotonic(); records=[]
    trace=[]
    for i,t in enumerate(scheduler.timesteps):
        ts=time.monotonic()
        x=scheduler.scale_model_input(latents,t)
        if world==1:
            neg,pos=predict(x,t,0),predict(x,t,1)
            compute=time.monotonic()-ts
        else:
            pred=predict(x,t,rank)
            compute=time.monotonic()-ts
            other=[torch.empty_like(pred) for _ in range(2)]
            dist.all_gather(other,pred)
            neg,pos=other
        sync=time.monotonic()-ts-compute
        latents=scheduler.step(neg+5.0*(pos-neg),t,latents).prev_sample
        assert torch.isfinite(latents).all()
        if rank==0: trace.append(torch.stack((neg,pos,latents)).clone())
        records.append(dict(step=i+1,compute_seconds=compute,sync_seconds=sync,round_seconds=time.monotonic()-ts))
        print(rank,records[-1],flush=True)
    denoise=time.monotonic()-start
    del net
    if world==2: dist.destroy_process_group()
    if rank==0:
        import numpy as np
        np.save(out/"latents.npy",latents.numpy())
        np.save(out/"trace.npy",torch.stack(trace).numpy())
        if FULL:
            vae=AutoencoderKL.from_pretrained(MODEL,subfolder="vae",**opts).eval()
            vae.enable_tiling()
            ts=time.monotonic()
            decoded=vae.decode(latents/vae.config.scaling_factor).sample
            assert torch.isfinite(decoded).all()
            pixels=((decoded[0].permute(1,2,0)/2+.5).clamp(0,1)*255).round().to(torch.uint8).numpy()
            assert pixels.shape==(SIZE,SIZE,3)
            Image.fromarray(pixels).save(out/"sdxl-1024.png")
            decode=time.monotonic()-ts
        else: decode=0
    else: decode=0
    report=dict(rank=rank,world=world,load_seconds=load,denoise_seconds=denoise,decode_seconds=decode,peak_rss_kib=rss(),steps=records)
    (out/"report.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)
if __name__=="__main__": main()

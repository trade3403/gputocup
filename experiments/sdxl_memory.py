"""Compare full FP32 SDXL to memory-efficient execution without changing the checkpoint.
Staged weights are retained in their original FP16 storage on CPU, cast to FP32
before each active module runs. All UNet arithmetic stays FP32.
"""
import argparse
import json
import resource
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import AutoencoderKL, EulerDiscreteScheduler, UNet2DConditionModel
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
from manga_cpu import CHARACTER, NEG, SDXL, release, record

REV = "462165984030d82259a11f4367a4eed129e94a7b"


def install_chunked_attention(chunk):
    original = F.scaled_dot_product_attention
    stats = {"calls": 0, "chunked_calls": 0}
    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        stats["calls"] += 1
        if q.shape[-2] <= chunk or attn_mask is not None or is_causal or dropout_p:
            return original(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kwargs)
        stats["chunked_calls"] += 1
        # Full K/V for every query chunk. No attention approximation.
        out = torch.empty_like(q) if q.shape[-1] == v.shape[-1] else q.new_empty((*q.shape[:-1],v.shape[-1]))
        for start in range(0,q.shape[-2],chunk):
            end = min(start+chunk,q.shape[-2])
            out[...,start:end,:] = original(q[...,start:end,:],k,v,dropout_p=0.0,is_causal=False,**kwargs)
        return out
    g = torch.Generator().manual_seed(42)
    q,k,v = [torch.randn(1,4,513,64,generator=g) for _ in range(3)]
    torch.testing.assert_close(attention(q,k,v),original(q,k,v),rtol=1e-4,atol=1e-5)
    stats.update(calls=0,chunked_calls=0)
    F.scaled_dot_product_attention = attention
    return stats


def stage_weights(net):
    # Every parameter belongs to exactly one module. Preserve checkpoint storage,
    # including any non-FP16 parameter, with no round-trip quantization.
    groups = []
    handles = []
    for module in net.modules():
        params = list(module.parameters(recurse=False))
        if not params:
            continue
        if any(p.dtype != torch.float16 for p in params):
            raise RuntimeError("Unexpected checkpoint parameter dtype")
        saved = [p.detach() for p in params]
        groups.append((params,saved))
        def pre(mod, args, params=params, saved=saved):
            for p, value in zip(params,saved):
                p.data = value.float()
        def post(mod, args, output, params=params, saved=saved):
            for p, value in zip(params,saved):
                p.data = value
        handles.append(module.register_forward_pre_hook(pre))
        handles.append(module.register_forward_hook(post,always_call=True))
    # Non-parameter floating buffers may participate directly in computation.
    for module in net.modules():
        for name, buf in module.named_buffers(recurse=False):
            if buf.is_floating_point():
                setattr(module,name,buf.float())
    # Diffusers uses the first parameter dtype in its forward path. Supply the
    # actual compute dtype rather than the inactive weight storage dtype.
    class FP32UNet(type(net)):
        @property
        def dtype(self):
            return torch.float32
    net.__class__ = FP32UNet
    return groups, handles


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode",choices=["baseline","chunked","staged"],required=True)
    p.add_argument("--chunk",type=int,default=256)
    args=p.parse_args()
    assert torch.version.cuda is None
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    start=time.perf_counter()
    out=Path("results")/args.mode
    out.mkdir(parents=True,exist_ok=True)
    phases={}
    opts=dict(revision=REV,variant="fp16",torch_dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True)
    prompt=CHARACTER+", standing on a stone bridge at sunrise, river, mountain landscape"
    hidden=[]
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
    context=torch.cat(hidden,dim=-1)
    del hidden
    phases["text"]=rss()
    stats={}
    if args.mode!="baseline":
        stats=install_chunked_attention(args.chunk)
    unet_opts=dict(opts)
    if args.mode=="staged":
        unet_opts["torch_dtype"]=torch.float16
    unet=UNet2DConditionModel.from_pretrained(SDXL,subfolder="unet",**unet_opts).eval()
    if args.mode=="staged":
        groups,handles=stage_weights(unet)
    phases["load_unet"]=rss()
    scheduler=EulerDiscreteScheduler.from_pretrained(SDXL,subfolder="scheduler",revision=REV)
    scheduler.set_timesteps(20)
    latents=torch.randn((1,4,128,128),generator=torch.Generator().manual_seed(42))
    latents*=scheduler.init_noise_sigma
    time_ids=torch.tensor([[1024,1024,0,0,1024,1024]],dtype=torch.float32)
    t0=time.perf_counter()
    for n,t in enumerate(scheduler.timesteps):
        x=scheduler.scale_model_input(latents,t)
        predictions=[]
        for i in range(2):
            pred=unet(x,t,encoder_hidden_states=context[i:i+1],
                 added_cond_kwargs={"text_embeds":pooled[i:i+1],"time_ids":time_ids}).sample
            assert pred.dtype==torch.float32 and torch.isfinite(pred).all()
            predictions.append(pred)
        noise=predictions[0]+7.0*(predictions[1]-predictions[0])
        latents=scheduler.step(noise,t,latents).prev_sample
        print(f"step {n+1}/20 peak_rss_kib={rss()}",flush=True)
    denoise=time.perf_counter()-t0
    phases["denoise"]=rss()
    if args.mode=="staged":
        for h in handles:
            h.remove()
        del groups,handles
    del unet,pred,predictions,noise,x
    release()
    import numpy as np
    np.save(out/"latents.npy",latents.numpy(),allow_pickle=False)
    vae=AutoencoderKL.from_pretrained(SDXL,subfolder="vae",**opts).eval()
    vae.enable_tiling()
    decoded=vae.decode(latents/vae.config.scaling_factor).sample
    assert torch.isfinite(decoded).all()
    from PIL import Image
    pixels=((decoded[0].permute(1,2,0)/2+0.5).clamp(0,1)*255).round().to(torch.uint8).numpy()
    assert pixels.shape==(1024,1024,3)
    Image.fromarray(pixels).save(out/"sdxl-1024.png")
    phases["vae"]=rss()
    record(out,dict(mode=args.mode,model=SDXL,revision=REV,size=[1024,1024],steps=20,seed=42,
        compute_precision="float32",checkpoint_storage="official fp16",guidance=7.0,
        denoise_seconds=denoise,phase_peak_rss_kib=phases,attention=stats,
        scope="single process; no hard 8GB cap or physical LAN validation"),start)

if __name__=="__main__":
    main()

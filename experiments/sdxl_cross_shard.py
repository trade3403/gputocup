"""One real SDXL UNet forward, split across VMs with exact skip tensors.
No direct TCP, full diffusion loop, or 8GB cap claim. Safe tensor transport only.
"""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import UNet2DConditionModel, EulerDiscreteScheduler
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import save_file, load_file
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
from manga_cpu import CHARACTER, SDXL, release
from sdxl_memory import REV, install_chunked_attention, stage_weights, rss

A_PREFIX = ("conv_in.", "time_embedding.", "add_embedding.", "down_blocks.", "mid_block.")
B_PREFIX = ("up_blocks.", "conv_norm_out.", "conv_out.")
ROOT = Path("exchange")


def boot():
    return hashlib.sha256(Path("/proc/sys/kernel/random/boot_id").read_bytes()).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_report(dir, data):
    data.update(boot_id_hash=boot(),run_id=os.environ["GITHUB_RUN_ID"],peak_rss_kib=rss())
    (dir/"report.json").write_text(json.dumps(data,indent=2))
    print(json.dumps(data,indent=2),flush=True)


def load_partition(prefixes):
    config=UNet2DConditionModel.load_config(SDXL,subfolder="unet",revision=REV)
    with init_empty_weights():
        net=UNet2DConditionModel.from_config(config)
    net=net.to(dtype=torch.float16).eval()
    weight_path=hf_hub_download(SDXL,"unet/diffusion_pytorch_model.fp16.safetensors",revision=REV)
    loaded=set()
    with safe_open(weight_path,framework="pt",device="cpu") as source:
        for key in source.keys():
            if key.startswith(prefixes):
                weight=source.get_tensor(key)
                assert weight.dtype==torch.float16,key
                set_module_tensor_to_device(net,key,"cpu",value=weight)
                loaded.add(key)
    expected={k for k,_ in net.named_parameters() if k.startswith(prefixes)}
    assert expected.issubset(loaded), sorted(expected-loaded)[:10]
    assert all(k.startswith(prefixes) for k in loaded)
    resident=sum(p.numel()*p.element_size() for p in net.parameters() if not p.is_meta)
    # Stage only real local parameters, leaving unused meta placeholders alone.
    # stage_weights may register on meta modules; those are never called.
    groups,handles=stage_weights(net)
    assert all(p.is_meta == (not k.startswith(prefixes)) for k,p in net.named_parameters())
    return net,resident,groups,handles


def inputs():
    opts=dict(revision=REV,variant="fp16",torch_dtype=torch.float32,use_safetensors=True,low_cpu_mem_usage=True)
    hidden=[]
    prompt=CHARACTER+", standing on a stone bridge at sunrise, river, mountain landscape"
    for suffix,cls in [("",CLIPTextModel),("_2",CLIPTextModelWithProjection)]:
        tokenizer=CLIPTokenizer.from_pretrained(SDXL,subfolder="tokenizer"+suffix,revision=REV)
        encoder=cls.from_pretrained(SDXL,subfolder="text_encoder"+suffix,**opts).eval()
        ids=tokenizer([prompt],padding="max_length",max_length=77,truncation=True,return_tensors="pt").input_ids
        encoded=encoder(ids,output_hidden_states=True)
        hidden.append(encoded.hidden_states[-2].clone())
        if suffix:
            pooled=encoded.text_embeds.clone()
        del encoder,encoded,tokenizer,ids
        release()
    scheduler=EulerDiscreteScheduler.from_pretrained(SDXL,subfolder="scheduler",revision=REV)
    scheduler.set_timesteps(20)
    latents=torch.randn((1,4,128,128),generator=torch.Generator().manual_seed(42))*scheduler.init_noise_sigma
    timestep=scheduler.timesteps[0]
    sample=scheduler.scale_model_input(latents,timestep)
    return dict(sample=sample,timestep=timestep,context=torch.cat(hidden,dim=-1),pooled=pooled,
                time_ids=torch.tensor([[1024,1024,0,0,1024,1024]],dtype=torch.float32))


def down(net,data):
    x,ctx=data["sample"],data["context"]
    assert not net.config.center_input_sample
    t=net.get_time_embed(sample=x,timestep=data["timestep"])
    emb=net.time_embedding(t,None)
    aug=net.get_aug_embed(emb=emb,encoder_hidden_states=ctx,
                        added_cond_kwargs={"text_embeds":data["pooled"],"time_ids":data["time_ids"]})
    assert aug is not None
    emb=emb+aug
    if net.time_embed_act is not None:
        emb=net.time_embed_act(emb)
    ctx=net.process_encoder_hidden_states(encoder_hidden_states=ctx,
              added_cond_kwargs={"text_embeds":data["pooled"],"time_ids":data["time_ids"]})
    x=net.conv_in(x)
    skips=[x]
    for block in net.down_blocks:
        if getattr(block,"has_cross_attention",False):
            x,res=block(hidden_states=x,temb=emb,encoder_hidden_states=ctx)
        else:
            x,res=block(hidden_states=x,temb=emb)
        skips.extend(res)
    x=net.mid_block(x,emb,encoder_hidden_states=ctx)
    return dict(mid=x,emb=emb,context=ctx,**{f"skip_{i}":v for i,v in enumerate(skips)})


def up(net,data):
    x,emb,ctx=data["mid"],data["emb"],data["context"]
    skips=[data[f"skip_{i}"] for i in range(len(data)-3)]
    for block in net.up_blocks:
        count=len(block.resnets)
        res=tuple(skips[-count:])
        del skips[-count:]
        if getattr(block,"has_cross_attention",False):
            x=block(hidden_states=x,temb=emb,res_hidden_states_tuple=res,encoder_hidden_states=ctx)
        else:
            x=block(hidden_states=x,temb=emb,res_hidden_states_tuple=res)
    assert not skips
    if net.conv_norm_out:
        x=net.conv_act(net.conv_norm_out(x))
    return net.conv_out(x)


def save(tensors,path):
    # Cloning avoids shared storage in skip connections; lossless FP32 exchange.
    for k,v in tensors.items():
        assert v.dtype==torch.float32 and torch.isfinite(v).all(),k
    save_file({k:v.detach().contiguous().clone() for k,v in tensors.items()},str(path))


@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument("phase",choices=["down","up","reference","verify"])
    phase=p.parse_args().phase
    assert torch.version.cuda is None
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out=ROOT/phase
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    if phase=="down":
        data=inputs()
        save(data,out/"inputs.safetensors")
        install_chunked_attention(256)
        net,resident,groups,handles=load_partition(A_PREFIX)
        boundary=down(net,data)
        save(boundary,out/"boundary.safetensors")
        write_report(out,dict(phase=phase,revision=REV,weight_bytes=resident,
            boundary_bytes=(out/"boundary.safetensors").stat().st_size,
            boundary_sha256=digest(out/"boundary.safetensors"),inputs_sha256=digest(out/"inputs.safetensors"),
            skip_shapes=[list(boundary[k].shape) for k in boundary if k.startswith("skip_")],
            seconds=time.perf_counter()-start))
    elif phase in ("up","reference"):
        prev=ROOT/"down"
        meta=json.loads((prev/"report.json").read_text())
        assert meta["boot_id_hash"]!=boot() and meta["run_id"]==os.environ["GITHUB_RUN_ID"]
        assert meta["revision"]==REV
        install_chunked_attention(256)
        if phase=="up":
            path=prev/"boundary.safetensors"
            assert digest(path)==meta["boundary_sha256"]
            data=load_file(str(path))
            net,resident,groups,handles=load_partition(B_PREFIX)
            result=up(net,data)
        else:
            path=prev/"inputs.safetensors"
            assert digest(path)==meta["inputs_sha256"]
            data=load_file(str(path))
            net=UNet2DConditionModel.from_pretrained(SDXL,subfolder="unet",revision=REV,
                 variant="fp16",torch_dtype=torch.float16,use_safetensors=True,low_cpu_mem_usage=True).eval()
            resident=sum(p.numel()*p.element_size() for p in net.parameters())
            groups,handles=stage_weights(net)
            result=net(data["sample"],data["timestep"],encoder_hidden_states=data["context"],
                       added_cond_kwargs={"text_embeds":data["pooled"],"time_ids":data["time_ids"]}).sample
        assert result.shape==(1,4,128,128)
        save({"prediction":result},out/"prediction.safetensors")
        write_report(out,dict(phase=phase,weight_bytes=resident,revision=REV,
            prediction_sha256=digest(out/"prediction.safetensors"),seconds=time.perf_counter()-start))
    else:
        dirs=[ROOT/p for p in ("down","up","reference")]
        reports=[json.loads((d/"report.json").read_text()) for d in dirs]
        assert len({r["boot_id_hash"] for r in reports})==3
        assert all(r["run_id"]==os.environ["GITHUB_RUN_ID"] and r["revision"]==REV for r in reports)
        for d,r in zip(dirs[1:],reports[1:]):
            assert digest(d/"prediction.safetensors")==r["prediction_sha256"]
        a,b=[load_file(str(d/"prediction.safetensors"))["prediction"] for d in dirs[1:]]
        assert a.shape==b.shape==(1,4,128,128)
        err=(a-b).abs()
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
        write_report(out,dict(status="passed",exact=torch.equal(a,b),max_abs_error=err.max().item(),
           mean_abs_error=err.mean().item(),nodes=reports,transport="Artifacts store-and-forward",
           scope="one conditional UNet prediction, real 1024px SDXL checkpoint, disjoint down/mid and up weights, not complete image generation or LAN"))
if __name__=="__main__":
    main()

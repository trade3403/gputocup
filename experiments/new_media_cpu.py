"""Independent media benchmarks; Q8 image weights, BF16 LTX compute."""
import argparse
import json
import resource
import subprocess
import time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

PROMPT = "anime manga illustration, adult traveler, short silver hair, green eyes, navy blue cloak with gold clasp, brown leather satchel, clean detailed line art, standing on a stone bridge at sunrise, river, mountain landscape"
MODELS = {
    "flux-klein": [
        ("--diffusion-model","leejet/FLUX.2-klein-4B-GGUF","flux-2-klein-4b-Q8_0.gguf"),
        ("--llm","unsloth/Qwen3-4B-GGUF","Qwen3-4B-Q8_0.gguf"),
        ("--vae","black-forest-labs/FLUX.2-dev","ae.safetensors")],
    "z-image": [
        ("--diffusion-model","leejet/Z-Image-Turbo-GGUF","z_image_turbo-Q8_0.gguf"),
        ("--llm","unsloth/Qwen3-4B-Instruct-2507-GGUF","Qwen3-4B-Instruct-2507-Q8_0.gguf"),
        ("--vae","Comfy-Org/z_image_turbo","split_files/vae/ae.safetensors")],
}

def run_image(mode,out,report):
    opts=[]
    for flag,repo,name in MODELS[mode]:
        rev=HfApi().model_info(repo).sha
        report["weights"].append(dict(repo=repo,file=name,revision=rev))
        path=hf_hub_download(repo,name,revision=rev)
        opts += [flag,path]
    steps=4 if mode=="flux-klein" else 8
    cmd=["upstream-sd/build/bin/sd-cli",*opts,"-p",PROMPT,"-W","1024","-H","1024",
         "--steps",str(steps),"--cfg-scale","1.0","--seed","42",
         "--offload-to-cpu","--vae-tiling","-t","4","-o",str(out/"image.png")]
    report.update(steps=steps,size=[1024,1024],weight_format="Q8_0 diffusion and text encoder",command=cmd)
    t=time.perf_counter()
    with (out/"generation.log").open("w") as log:
        proc=subprocess.run(["/usr/bin/time","-v","-o",str(out/"time.txt"),*cmd],
                            stdout=log,stderr=subprocess.STDOUT)
    report["generation_seconds"]=time.perf_counter()-t
    print((out/"generation.log").read_text()[-12000:],flush=True)
    if (out/"time.txt").exists():
        print((out/"time.txt").read_text(),flush=True)
    proc.check_returncode()
    from PIL import Image
    with Image.open(out/"image.png") as im:
        assert im.size==(1024,1024)
        im.verify()

def run_ltx(out,report):
    import torch
    from diffusers import LTXPipeline
    from diffusers.utils import export_to_video
    from transformers import T5EncoderModel,T5Tokenizer
    from manga_cpu import release
    assert torch.version.cuda is None
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    repo="Lightricks/LTX-Video-0.9.5"
    rev=HfApi().model_info(repo).sha
    report["weights"].append(dict(repo=repo,revision=rev))
    opts=dict(revision=rev,torch_dtype=torch.bfloat16,low_cpu_mem_usage=True,use_safetensors=True)
    tokenizer=T5Tokenizer.from_pretrained(repo,subfolder="tokenizer",revision=rev)
    encoder=T5EncoderModel.from_pretrained(repo,subfolder="text_encoder",**opts).eval()
    positive=PROMPT+", gentle wind moves the cloak, slow camera pan"
    negative="blurry, distorted face, flickering, low quality"
    with torch.inference_mode():
        tokens=tokenizer([positive,negative],padding="max_length",max_length=128,truncation=True,return_tensors="pt")
        embeds=encoder(input_ids=tokens.input_ids,attention_mask=tokens.attention_mask).last_hidden_state
        pe,ne=embeds[0:1].clone(),embeds[1:2].clone()
        pm,nm=tokens.attention_mask[0:1].clone(),tokens.attention_mask[1:2].clone()
        del encoder,tokenizer,tokens,embeds
        release()
        pipe=LTXPipeline.from_pretrained(repo,text_encoder=None,tokenizer=None,**opts).to("cpu")
        if hasattr(pipe.vae,"enable_tiling"):
            pipe.vae.enable_tiling()
        report.update(steps=40,size=[512,320],frames=33,fps=24,compute_precision="bfloat16",
                      max_sequence_length=128,guidance_scale=3.0)
        t=time.perf_counter()
        def progress(p,i,t,kwargs):
            print(f"LTX step {i+1}/40",flush=True)
            return kwargs
        frames=pipe(prompt_embeds=pe,negative_prompt_embeds=ne,prompt_attention_mask=pm,
            negative_prompt_attention_mask=nm,width=512,height=320,num_frames=33,
            frame_rate=24,num_inference_steps=40,guidance_scale=3.0,
            generator=torch.Generator().manual_seed(42),
            callback_on_step_end=progress,output_type="pil").frames[0]
        report["generation_seconds"]=time.perf_counter()-t
        assert len(frames)==33 and all(f.size==(512,320) for f in frames)
        for label,index in [("first",0),("middle",16),("last",32)]:
            frames[index].save(out/f"{label}.png")
        export_to_video(frames,str(out/"video.mp4"),fps=24)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=["flux-klein","z-image","ltx-2b"])
    args=p.parse_args()
    out=Path("results")/args.model
    out.mkdir(parents=True,exist_ok=True)
    report=dict(model=args.model,weights=[],seed=42,scope="single CPU runner feasibility; different model precision and sampling; no quality parity claim")
    t=time.perf_counter()
    try:
        if args.model=="ltx-2b":
            run_ltx(out,report)
        else:
            run_image(args.model,out,report)
        report["status"]="success"
    except Exception as exc:
        report.update(status="failed",error=repr(exc))
        raise
    finally:
        report.update(total_seconds=time.perf_counter()-t,peak_python_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            peak_child_rss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
        (out/"report.json").write_text(json.dumps(report,indent=2))
        print(json.dumps(report,indent=2),flush=True)

if __name__=="__main__":
    main()

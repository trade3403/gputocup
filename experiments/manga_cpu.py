"""CPU-only image generation baselines; no claims of GPU parity."""
import argparse
import ctypes
import gc
import json
import resource
import time
from pathlib import Path

import torch
from diffusers import (AutoencoderKL, EulerDiscreteScheduler, DDIMScheduler,
                       StableDiffusionPipeline, UNet2DConditionModel)
from huggingface_hub import HfApi
from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection

CHARACTER = ("anime manga illustration, adult traveler, short silver hair, green eyes, "
             "navy blue cloak with gold clasp, brown leather satchel, clean detailed line art")
NEG = "blurry, distorted, low quality, extra fingers"
SDXL = "stabilityai/stable-diffusion-xl-base-1.0"
SD15 = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def release():
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)


def record(out, data, start):
    data.update(elapsed_seconds=time.perf_counter()-start,
                peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                torch=torch.__version__, threads=torch.get_num_threads())
    (out / "report.json").write_text(json.dumps(data, indent=2))
    print(json.dumps(data, indent=2), flush=True)


@torch.inference_mode()
def sdxl(out, steps):
    start = time.perf_counter()
    revision = HfApi().model_info(SDXL).sha
    opts = dict(revision=revision, variant="fp16", torch_dtype=torch.float32,
                use_safetensors=True, low_cpu_mem_usage=True)
    prompt = CHARACTER + ", standing on a stone bridge at sunrise, river, mountain landscape"
    hidden = []
    for suffix, cls in [("", CLIPTextModel), ("_2", CLIPTextModelWithProjection)]:
        tokenizer = CLIPTokenizer.from_pretrained(SDXL, subfolder="tokenizer"+suffix, revision=revision)
        encoder = cls.from_pretrained(SDXL, subfolder="text_encoder"+suffix, **opts).eval()
        ids = tokenizer([NEG, prompt], padding="max_length", max_length=77,
                        truncation=True, return_tensors="pt").input_ids
        encoded = encoder(ids, output_hidden_states=True)
        hidden.append(encoded.hidden_states[-2].clone())
        if suffix:
            pooled = encoded.text_embeds.clone()
        del encoder, encoded, tokenizer, ids
        release()
    context = torch.cat(hidden, dim=-1)
    del hidden
    print("Text encoders released", flush=True)
    unet = UNet2DConditionModel.from_pretrained(SDXL, subfolder="unet", **opts).eval()
    # Use serial classifier-free guidance to avoid doubling the activation memory.
    scheduler = EulerDiscreteScheduler.from_pretrained(SDXL, subfolder="scheduler", revision=revision)
    scheduler.set_timesteps(steps)
    latents = torch.randn((1, 4, 128, 128), generator=torch.Generator().manual_seed(42))
    latents *= scheduler.init_noise_sigma
    time_ids = torch.tensor([[1024, 1024, 0, 0, 1024, 1024]], dtype=torch.float32)
    denoise_start = time.perf_counter()
    for n, t in enumerate(scheduler.timesteps):
        x = scheduler.scale_model_input(latents, t)
        predictions = []
        for i in range(2):
            predictions.append(unet(x, t, encoder_hidden_states=context[i:i+1],
                added_cond_kwargs={"text_embeds":pooled[i:i+1], "time_ids":time_ids}).sample)
        noise = predictions[0] + 7.0 * (predictions[1] - predictions[0])
        latents = scheduler.step(noise, t, latents).prev_sample
        print(f"SDXL denoise {n+1}/{steps}", flush=True)
    denoise_seconds = time.perf_counter()-denoise_start
    del unet, predictions, noise, x
    release()
    vae = AutoencoderKL.from_pretrained(SDXL, subfolder="vae", **opts).eval()
    vae.enable_tiling()
    decoded = vae.decode(latents / vae.config.scaling_factor).sample
    if not torch.isfinite(decoded).all():
        raise RuntimeError("nonfinite decoded image")
    from PIL import Image
    pixels = ((decoded[0].permute(1,2,0)/2+0.5).clamp(0,1)*255).round().to(torch.uint8).numpy()
    assert pixels.shape == (1024,1024,3)
    Image.fromarray(pixels).save(out/"sdxl-1024.png")
    record(out, dict(model=SDXL, revision=revision, size=[1024,1024],
        seed=42, steps=steps, guidance=7.0, prompt=prompt, negative_prompt=NEG,
        storage_precision="official fp16 variant", compute_precision="float32",
        serial_cfg=True, tiled_vae=True, denoise_seconds=denoise_seconds,
        scope="single CPU process, base only, no refiner; not distributed or GPU parity"),start)


@torch.inference_mode()
def character(out, steps):
    start = time.perf_counter()
    revision = "fb697c44d4494e00642757c3964716b72be85bb9"
    pipe = StableDiffusionPipeline.from_pretrained(SD15, revision=revision,
        torch_dtype=torch.float32, use_safetensors=True, safety_checker=None,
        requires_safety_checker=False).to("cpu")
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    base = CHARACTER + ", portrait, simple forest background"
    scene = CHARACTER + ", walking through a market street, waist up, colorful stalls"
    def generate(prompt, seed, filename, **kwargs):
        image = pipe(prompt=prompt, negative_prompt=NEG, height=512, width=512,
                     num_inference_steps=steps, guidance_scale=7.0,
                     generator=torch.Generator().manual_seed(seed), **kwargs).images[0]
        image.save(out/filename)
        return image
    ref = generate(base, 42, "01-reference.png")
    generate(scene, 123, "02-no-reference.png")
    adapter = "h94/IP-Adapter"
    adapter_revision = HfApi().model_info(adapter).sha
    pipe.load_ip_adapter(adapter, subfolder="models", weight_name="ip-adapter-plus_sd15.safetensors",
                         revision=adapter_revision)
    pipe.set_ip_adapter_scale(0.65)
    generate(scene, 123, "03-reference-guided.png", ip_adapter_image=ref)
    record(out, dict(model=SD15, revision=revision, adapter=adapter,
        adapter_revision=adapter_revision, scale=0.65, steps=steps,
        reference_prompt=base, scene_prompt=scene, negative_prompt=NEG,
        reference_seed=42, comparison_seed=123, size=[512,512],
        scope="visual comparison of same prompt/seed with and without reference; no identity guarantee"),start)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["sdxl","character"])
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()
    if not 1 <= args.steps <= 50:
        p.error("invalid steps")
    if torch.version.cuda is not None:
        raise RuntimeError("CPU-only PyTorch required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    out = Path("results")/args.mode
    out.mkdir(parents=True,exist_ok=True)
    (sdxl if args.mode=="sdxl" else character)(out,args.steps)

"""Real SD1.5 FP32 CPU inference: split components across two Gloo ranks."""
import argparse
import datetime
import gc
import json
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
from PIL import Image
from transformers import CLIPTextModel, CLIPTokenizer

MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"
REVISION = "fb697c44d4494e00642757c3964716b72be85bb9"
PROMPT = ("anime manga illustration, a young adult traveler with a blue cloak "
          "standing on a stone bridge above a peaceful river, mountains, sunrise, "
          "clean line art, detailed landscape, cinematic composition")
NEGATIVE = "blurry, low quality, distorted anatomy"


def load(cls, subfolder, **kwargs):
    return cls.from_pretrained(MODEL, subfolder=subfolder, revision=REVISION, **kwargs)


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


@torch.inference_mode()
def run(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    distributed = args.mode == "split"
    if distributed:
        dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=25))
        if dist.get_world_size() != 2:
            raise ValueError("exactly two ranks required")
    rank = dist.get_rank() if distributed else 0
    start = time.perf_counter()
    payload = 0
    stages = {}
    size = args.size // 8
    model_options = dict(torch_dtype=torch.float32, use_safetensors=True,
                         low_cpu_mem_usage=True)
    try:
        if rank == 0:
            t = time.perf_counter()
            tokenizer = load(CLIPTokenizer, "tokenizer")
            text = load(CLIPTextModel, "text_encoder", **model_options).eval()
            tokens = tokenizer([NEGATIVE, PROMPT], padding="max_length",
                               max_length=tokenizer.model_max_length,
                               truncation=True, return_tensors="pt").input_ids
            embeddings = text(tokens)[0].contiguous()
            del text, tokenizer, tokens
            gc.collect()
            stages["text_load_encode_seconds"] = time.perf_counter() - t
            scheduler = load(DDIMScheduler, "scheduler")
            scheduler.set_timesteps(args.steps)
            latents = torch.randn((1, 4, size, size),
                                  generator=torch.Generator().manual_seed(args.seed))
            latents *= scheduler.init_noise_sigma
        if rank == 1 or not distributed:
            t = time.perf_counter()
            unet = load(UNet2DConditionModel, "unet", **model_options).eval()
            stages["unet_load_seconds"] = time.perf_counter() - t

        if distributed:
            dist.barrier()
            if rank == 1:
                embeddings = torch.empty(2, 77, 768, dtype=torch.float32)
            dist.broadcast(embeddings, src=0)
            payload += embeddings.numel() * embeddings.element_size()
        t = time.perf_counter()
        if rank == 0:
            for step, timestep in enumerate(scheduler.timesteps):
                model_input = scheduler.scale_model_input(
                    torch.cat([latents, latents]), timestep).contiguous()
                if distributed:
                    step_tensor = timestep.reshape(1).to(torch.int64).contiguous()
                    dist.send(step_tensor, dst=1)
                    dist.send(model_input, dst=1)
                    noise = torch.empty_like(model_input)
                    dist.recv(noise, src=1)
                    payload += (step_tensor.numel() * step_tensor.element_size()
                                + 2 * model_input.numel() * model_input.element_size())
                else:
                    noise = unet(model_input, timestep, encoder_hidden_states=embeddings).sample
                uncond, cond = noise.chunk(2)
                guided = uncond + args.guidance * (cond - uncond)
                latents = scheduler.step(guided, timestep, latents, eta=0).prev_sample
                print(f"{args.mode} step {step + 1}/{args.steps}", flush=True)
            if not distributed:
                del unet
                gc.collect()
            stages["denoise_seconds"] = time.perf_counter() - t
            t = time.perf_counter()
            vae = load(AutoencoderKL, "vae", **model_options).eval()
            decoded = vae.decode(latents / vae.config.scaling_factor).sample
            pixels = (decoded / 2 + 0.5).clamp(0, 1)
            pixels = (pixels[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            if not torch.isfinite(latents).all() or not torch.isfinite(decoded).all():
                raise ValueError("non-finite generation output")
            out = Path(args.output)
            out.mkdir(parents=True, exist_ok=True)
            Image.fromarray(pixels).save(out / f"{args.mode}.png")
            np.save(out / f"{args.mode}-latents.npy", latents.numpy(), allow_pickle=False)
            stages["vae_load_decode_seconds"] = time.perf_counter() - t
        else:
            for _ in range(args.steps):
                timestep = torch.empty(1, dtype=torch.int64)
                model_input = torch.empty(2, 4, size, size, dtype=torch.float32)
                dist.recv(timestep, src=0)
                dist.recv(model_input, src=0)
                noise = unet(model_input, timestep[0],
                             encoder_hidden_states=embeddings).sample.contiguous()
                dist.send(noise, dst=0)
            stages["denoise_seconds"] = time.perf_counter() - t
            del unet
            gc.collect()
        local = {"rank": rank, "peak_rss_kib": rss(), "stages": stages,
                 "elapsed_seconds": time.perf_counter() - start}
        if distributed:
            records = [None, None]
            # Exchange numeric metadata only, no pickled objects over the network.
            metrics = torch.tensor([local["peak_rss_kib"], local["elapsed_seconds"]],
                                   dtype=torch.float64)
            gathered = [torch.empty_like(metrics) for _ in range(2)]
            dist.all_gather(gathered, metrics)
            records = [{"rank": i, "peak_rss_kib": int(x[0]),
                        "elapsed_seconds": float(x[1])} for i, x in enumerate(gathered)]
        else:
            records = [local]
        if rank == 0:
            report = {"mode": args.mode, "model": MODEL, "revision": REVISION,
                      "precision": "float32", "scheduler": "DDIM", "seed": args.seed,
                      "prompt": PROMPT, "negative_prompt": NEGATIVE, "steps": args.steps,
                      "size": args.size, "guidance": args.guidance,
                      "threads_per_rank": args.threads, "torch": torch.__version__,
                      "rank0_stages": stages, "ranks": records,
                      "logical_tensor_payload_bytes": payload,
                      "environment": "same runner, not physical LAN" if distributed else "single CPU process"}
            (out / f"{args.mode}.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)
    finally:
        if distributed:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "split"], required=True)
    parser.add_argument("--size", type=int, default=512, choices=[256, 512])
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--guidance", type=float, default=7.5)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", default="sd15-results")
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or not 1 <= args.threads <= 16:
        parser.error("invalid steps or threads")
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("use CPU-only PyTorch for this benchmark")
    run(args)

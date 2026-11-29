"""Quality-first Wan 2.1 CPU experiment, staged encoder and exact chunked attention."""
import argparse
import ctypes
import gc
import json
import resource
import tempfile
import time
from pathlib import Path

import torch
from accelerate import init_empty_weights
from accelerate.utils import set_module_tensor_to_device
from diffusers import AutoencoderKLWan, WanPipeline, WanTransformer3DModel
from diffusers import UniPCMultistepScheduler
from diffusers.utils import export_to_video
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, UMT5EncoderModel

MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REV = "0fad780a534b6463e45facd96134c9f345acfa5b"
PROMPT = ("Anime illustration of a silver-haired adult traveler wearing a navy blue cloak "
          "on a stone bridge, gentle wind moves the cloak, slow camera pan, morning sunlight.")
NEGATIVE = "blurry, low quality, deformed face, distorted hands, flicker, jerky motion, static frame, compression artifacts"
WIDTH, HEIGHT, STEPS, FPS, GUIDANCE, SHIFT = 832, 480, 50, 16, 6.0, 8.0

# Chunk query rows, preserving full key/value context and non-causal attention.
# This avoids allocating a full quadratic attention matrix in a CPU fallback.
def install_chunked_attention(chunk=256):
    import torch.nn.functional as F
    original = F.scaled_dot_product_attention
    def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, **kwargs):
        q, k, v = query, key, value
        if q.shape[-2] <= chunk or is_causal or dropout_p != 0 or attn_mask is not None:
            return original(q,k,v,attn_mask=attn_mask,dropout_p=dropout_p,is_causal=is_causal,**kwargs)
        return torch.cat([original(part,k,v,dropout_p=0.0,is_causal=False,**kwargs)
                          for part in q.split(chunk, dim=-2)],dim=-2)
    # Validate numerical behavior before enabling on the real model.
    gen=torch.Generator().manual_seed(1)
    q,k,v=[torch.randn(1,2,513,32,generator=gen) for _ in range(3)]
    torch.testing.assert_close(attention(q,k,v),original(q,k,v),rtol=1e-4,atol=1e-5)
    torch.testing.assert_close(attention(query=q,key=k,value=v),original(q,k,v),rtol=1e-4,atol=1e-5)
    F.scaled_dot_product_attention=attention

def release():
    gc.collect()
    ctypes.CDLL("libc.so.6").malloc_trim(0)

@torch.inference_mode()
def encode():
    tokenizer = AutoTokenizer.from_pretrained(MODEL, subfolder="tokenizer", revision=REV)
    config = AutoConfig.from_pretrained(MODEL, subfolder="text_encoder", revision=REV)
    with init_empty_weights():
        encoder = UMT5EncoderModel(config)
    expected = set(encoder.state_dict())
    index_path = hf_hub_download(MODEL, "text_encoder/model.safetensors.index.json", revision=REV)
    mapping = json.loads(Path(index_path).read_text())["weight_map"]
    loaded = set()
    for shard in sorted(set(mapping.values())):
        with tempfile.TemporaryDirectory() as tmp:
            path = hf_hub_download(MODEL, "text_encoder/"+shard, revision=REV, local_dir=tmp)
            with safe_open(path, framework="pt", device="cpu") as f:
                for name in f.keys():
                    if name not in expected:
                        continue
                    value = f.get_tensor(name)
                    dtype = torch.bfloat16 if value.is_floating_point() else value.dtype
                    set_module_tensor_to_device(encoder, name, "cpu", value=value, dtype=dtype)
                    loaded.add(name)
                    del value
            print("Loaded and released shard:", shard, flush=True)
        release()
    encoder.tie_weights()
    missing = [name for name, p in encoder.named_parameters() if p.is_meta]
    if missing:
        raise RuntimeError(f"Missing encoder parameters: {missing[:10]}")
    # Nonpersistent buffers initialized normally, no random or missing weights allowed.
    for name, buf in encoder.named_buffers():
        if buf.is_meta:
            raise RuntimeError(f"Unexpected meta buffer: {name}")
    encoder.eval()
    results = []
    for prompt in (PROMPT, NEGATIVE):
        tokens = tokenizer(prompt, padding="max_length", max_length=512, truncation=True,
                           return_attention_mask=True, return_tensors="pt")
        embeddings = encoder(**tokens).last_hidden_state
        length = int(tokens.attention_mask.sum())
        embeddings[:, length:] = 0
        if not torch.isfinite(embeddings).all():
            raise RuntimeError("Nonfinite text embeddings")
        results.append(embeddings.clone())
    return tuple(results)

@torch.inference_mode()
def main():
    if torch.version.cuda is not None:
        raise RuntimeError("CPU-only PyTorch required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, choices=[17, 81], required=True)
    args = parser.parse_args()
    frames_count = args.frames
    install_chunked_attention()
    start = time.perf_counter()
    out = Path("results") / f"wan-quality-{frames_count}"
    out.mkdir(parents=True, exist_ok=True)
    embeddings, negative = encode()
    release()
    print("Text encoder released", flush=True)
    transformer = WanTransformer3DModel.from_pretrained(MODEL, subfolder="transformer",
        revision=REV, torch_dtype=torch.bfloat16, use_safetensors=True, low_cpu_mem_usage=True)
    vae = AutoencoderKLWan.from_pretrained(MODEL, subfolder="vae",
        revision=REV, torch_dtype=torch.float32, use_safetensors=True, low_cpu_mem_usage=True)
    scheduler = UniPCMultistepScheduler.from_pretrained(MODEL, subfolder="scheduler",
        revision=REV, flow_shift=SHIFT)
    vae.enable_tiling()
    pipe = WanPipeline(tokenizer=None, text_encoder=None, transformer=transformer,
                       vae=vae, scheduler=scheduler).to("cpu")
    def progress(p, i, t, kwargs):
        print(f"Wan denoise {i+1}/{STEPS}", flush=True)
        return kwargs
    frames = pipe(prompt_embeds=embeddings, negative_prompt_embeds=negative, height=HEIGHT, width=WIDTH,
                  num_frames=frames_count, num_inference_steps=STEPS, guidance_scale=GUIDANCE,
                  max_sequence_length=512, generator=torch.Generator().manual_seed(42),
                  callback_on_step_end=progress, output_type="pil").frames[0]
    assert len(frames) == frames_count
    assert all(frame.size == (WIDTH,HEIGHT) for frame in frames)
    frames[0].save(out/"first-frame.png")
    frames[len(frames)//2].save(out/"middle-frame.png")
    frames[-1].save(out/"last-frame.png")
    export_to_video(frames, str(out/"wan-quality.mp4"), fps=FPS)
    report = dict(model=MODEL, revision=REV, size=[WIDTH,HEIGHT], frames=frames_count, fps=FPS,
                  steps=STEPS, seed=42, prompt=PROMPT, negative_prompt=NEGATIVE, guidance=GUIDANCE, flow_shift=SHIFT,
                  text_max_length=512, query_chunk=256, text_and_denoise_precision="bfloat16",
                  vae_precision="float32", elapsed_seconds=time.perf_counter()-start,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                  scope="single CPU quality experiment; no GPU parity or production quality guarantee")
    (out/"report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report,indent=2),flush=True)

if __name__ == "__main__":
    main()

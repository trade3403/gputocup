import pathlib, json, sys, subprocess
import torch
from huggingface_hub import hf_hub_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer, AutoModelForCausalLM
name="Qwen/Qwen2.5-14B-Instruct"
p=pathlib.Path("results/qwen14"); p.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
rank=int(sys.argv[1]); ends=list(map(int,sys.argv[2:]))
c=AutoConfig.from_pretrained(name)
assert (c.hidden_size,c.num_attention_heads,c.num_key_value_heads,c.num_hidden_layers,c.intermediate_size,c.vocab_size,c.tie_word_embeddings)==(5120,40,8,48,13824,152064,False)
def save(n,t): t.detach().float().contiguous().numpy().tofile(p/(n+".bin"))
idx=json.load(open(hf_hub_download(name,"model.safetensors.index.json")))["weight_map"]
def wanted(n):
    if n.startswith("model.layers."):
        i=int(n.split(".")[2]); return (ends[rank-1] if rank else 0)<=i<ends[rank]
    return rank==0 and n in ("model.embed_tokens.weight","model.norm.weight","lm_head.weight")
for shard in sorted(set(idx[n] for n in idx if wanted(n))):
    with safe_open(hf_hub_download(name,shard),framework="pt",device="cpu") as f:
        for n in f.keys():
            if wanted(n): save(n,f.get_tensor(n))
    pathlib.Path(hf_hub_download(name,shard)).resolve().unlink()
(p/"config.txt").write_text(f"{c.vocab_size} {c.rope_theta} {c.rms_norm_eps}\n")
if rank==0:
    ids=AutoTokenizer.from_pretrained(name).encode("The capital of France is",add_special_tokens=False)
    m=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager",device_map="auto",max_memory={"cpu":"7GiB"},offload_folder="results/offload",offload_state_dict=True).eval()
    with torch.inference_mode():
        for i in range(5):
            y=m(torch.tensor([ids]),use_cache=False).logits[0,-1]
            save("ref"+str(i),y); ids.append(int(y.argmax()))
    (p/"tokens.txt").write_text(" ".join(map(str,ids)))

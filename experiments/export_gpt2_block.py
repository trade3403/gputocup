import pathlib
import torch
from transformers import GPT2Model
torch.set_num_threads(1)
model=GPT2Model.from_pretrained("openai-community/gpt2",revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",use_safetensors=True,attn_implementation="eager").eval()
out=pathlib.Path("results/block");out.mkdir(parents=True,exist_ok=True)
def save(name,t):
    t.detach().float().contiguous().numpy().astype("<f4").tofile(out/(name+".bin"))
with torch.no_grad():
    for length in (1,4,16):
        ids=torch.arange(length).reshape(1,-1)+100
        x=model.wte(ids)+model.wpe(torch.arange(length))
        save("x"+str(length),x)
        save("ref"+str(length),model.h[0](x,use_cache=False)[0])
    b=model.h[0]
    for name,l in [("qkv",b.attn.c_attn),("proj",b.attn.c_proj),("fc",b.mlp.c_fc),("out",b.mlp.c_proj)]:
        save(name+"w",l.weight.T);save(name+"b",l.bias)
    for name,l in [("ln1",b.ln_1),("ln2",b.ln_2)]:
        save(name+"w",l.weight);save(name+"b",l.bias)

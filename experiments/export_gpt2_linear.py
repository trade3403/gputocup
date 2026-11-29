# Validation fixture only; inference kernel is native C++.
import pathlib
import torch
from transformers import GPT2Model
torch.set_num_threads(1)
torch.manual_seed(42)
model=GPT2Model.from_pretrained("openai-community/gpt2",revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",use_safetensors=True).eval()
out=pathlib.Path("results/model");out.mkdir(parents=True,exist_ok=True)
with torch.no_grad():
    x=model.wte(torch.tensor([[15496,11,995,0]]))+model.wpe(torch.arange(4))
    a=model.h[0].ln_1(x).reshape(4,768).contiguous()
    layer=model.h[0].attn.c_attn
    w=layer.weight.T.contiguous()
    y=layer(a)-layer.bias
    for name,t in [("a",a),("w",w),("reference",y)]:
        t.float().contiguous().numpy().astype("<f4").tofile(out/(name+".bin"))

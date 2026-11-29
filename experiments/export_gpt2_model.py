import pathlib
import torch
from transformers import GPT2LMHeadModel
torch.set_num_threads(1)
model=GPT2LMHeadModel.from_pretrained("openai-community/gpt2",revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",use_safetensors=True,attn_implementation="eager").eval()
out=pathlib.Path("results/full");out.mkdir(parents=True,exist_ok=True)
def save(name,t):
    t.detach().float().contiguous().numpy().astype("<f4").tofile(out/(name+".bin"))
with torch.no_grad():
    save("embedding",model.transformer.wte.weight)
    save("position",model.transformer.wpe.weight)
    save("finalw",model.transformer.ln_f.weight);save("finalb",model.transformer.ln_f.bias)
    for i,b in enumerate(model.transformer.h):
        for name,l in [("qkv",b.attn.c_attn),("proj",b.attn.c_proj),("fc",b.mlp.c_fc),("out",b.mlp.c_proj)]:
            save(str(i)+name+"w",l.weight.T);save(str(i)+name+"b",l.bias)
        for name,l in [("ln1",b.ln_1),("ln2",b.ln_2)]:
            save(str(i)+name+"w",l.weight);save(str(i)+name+"b",l.bias)
    ids=torch.tensor([[15496,11,995,0]])
    for i in range(5):
        logits=model(ids,use_cache=False).logits[0,-1]
        save("ref"+str(i),logits)
        ids=torch.cat([ids,logits.argmax().reshape(1,1)],dim=1)
    (out/"tokens.txt").write_text(" ".join(map(str,ids[0].tolist())))

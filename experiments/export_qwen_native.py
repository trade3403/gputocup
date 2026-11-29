import pathlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p=pathlib.Path("results/qwen"); p.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
name="Qwen/Qwen2.5-0.5B-Instruct"
m=AutoModelForCausalLM.from_pretrained(name,torch_dtype=torch.float32,attn_implementation="eager").eval()
c=m.config
assert (c.hidden_size,c.num_attention_heads,c.num_key_value_heads,c.num_hidden_layers,c.intermediate_size)==(896,14,2,24,4864)
def save(name,t): t.detach().float().contiguous().numpy().tofile(p/(name+".bin"))
for name,t in m.state_dict().items():
    if name=="lm_head.weight" and c.tie_word_embeddings: continue
    save(name,t)
ids=AutoTokenizer.from_pretrained(name).encode("The capital of France is",add_special_tokens=False) if False else AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").encode("The capital of France is",add_special_tokens=False)
with torch.inference_mode():
    for i in range(5):
        y=m(torch.tensor([ids])).logits[0,-1]
        save("ref"+str(i),y)
        ids.append(int(y.argmax()))
(p/"tokens.txt").write_text(" ".join(map(str,ids)))
(p/"config.txt").write_text(f"{c.vocab_size} {c.rope_theta} {c.rms_norm_eps}\n")

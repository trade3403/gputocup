"""Prepare GGUF header from official converter vocab-only metadata and exact FP32 fixture.
No model download or float conversion. Tensor bytes are appended on the physical node.
"""
import pathlib, struct, sys
meta, header, order, manifest = map(pathlib.Path,sys.argv[1:])
b=meta.read_bytes()
assert b[:4]==b"GGUF"
version,nt,nkv=struct.unpack_from("<IQQ",b,4)
assert version==3 and nt==0
p=24
def read(fmt):
    global p
    z=struct.unpack_from("<"+fmt,b,p);p+=struct.calcsize("<"+fmt)
    return z[0] if len(z)==1 else z
def string():
    global p
    n=read("Q");assert n<=len(b)-p
    z=b[p:p+n];p+=n;return z
def value(t):
    sizes={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
    if t in sizes:return read(sizes[t])
    if t==8:return string()
    if t==9:
        sub,n=read("IQ");assert n<=10000000
        for _ in range(n):value(sub)
        return None
    raise ValueError(t)
kv={}
for _ in range(nkv):
    k=string().decode();assert k not in kv;kv[k]=value(read("I"))
assert kv["general.architecture"]==b"qwen2"
assert kv["general.file_type"]==0
assert kv["qwen2.block_count"]==24 and kv["qwen2.embedding_length"]==896
alignment=kv.get("general.alignment",32);assert alignment==32
verified={line.split("  ",1)[1] for line in manifest.read_text().splitlines()}
tensors=[]
def add(src,dst,dims):
    name="results/qwen/"+src+".bin"
    assert name in verified
    count=1
    for d in dims:count*=d
    size=count*4;assert size%alignment==0
    tensors.append((name,dst,dims,size))
add("model.embed_tokens.weight","token_embd.weight",[896,151936])
add("model.norm.weight","output_norm.weight",[896])
for i in range(24):
    h=f"model.layers.{i}.";g=f"blk.{i}."
    for src,dst,dims in [
        ("input_layernorm.weight","attn_norm.weight",[896]),
        ("post_attention_layernorm.weight","ffn_norm.weight",[896]),
        ("self_attn.q_proj.weight","attn_q.weight",[896,896]),
        ("self_attn.k_proj.weight","attn_k.weight",[896,128]),
        ("self_attn.v_proj.weight","attn_v.weight",[896,128]),
        ("self_attn.o_proj.weight","attn_output.weight",[896,896]),
        ("self_attn.q_proj.bias","attn_q.bias",[896]),
        ("self_attn.k_proj.bias","attn_k.bias",[128]),
        ("self_attn.v_proj.bias","attn_v.bias",[128]),
        ("mlp.gate_proj.weight","ffn_gate.weight",[896,4864]),
        ("mlp.up_proj.weight","ffn_up.weight",[896,4864]),
        ("mlp.down_proj.weight","ffn_down.weight",[4864,896])]:
        add(h+src,g+dst,dims)
assert len(tensors)==290
out=bytearray(b[:24]);struct.pack_into("<Q",out,8,len(tensors));out+=b[24:p]
offset=0
for src,dst,dims,size in tensors:
    name=dst.encode();out+=struct.pack("<Q",len(name))+name+struct.pack("<I",len(dims))
    out+=struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",0,offset)
    offset+=size
out+=bytes((-len(out))%alignment)
header.write_bytes(out)
order.write_text("".join(f"{size}  {src}\n" for src,dst,dims,size in tensors),encoding="ascii")
print("D1_GGUF_F32_HEADER_PASS tensors=",len(tensors)," tensor_bytes=",offset," header_bytes=",len(out))

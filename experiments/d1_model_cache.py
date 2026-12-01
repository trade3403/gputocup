"""D-line model staging: verified original Qwen safetensors -> byte-exact F32 GGUF.
Only standard Python on physical controller. Never installs dependencies or rewrites A5.
"""
import argparse, hashlib, json, math, os, pathlib, re, shutil, struct, subprocess, sys, tempfile

MIB=1024**2
GIB=1024**3
MODELS=("Qwen2.5-1.5B-Instruct","Qwen2.5-3B-Instruct","Qwen2.5-7B-Instruct")
def need(ok,reason):
    if not ok: raise ValueError(reason)
def shape(c):
    need(c.get("model_type")=="qwen2" and c.get("architectures")==["Qwen2ForCausalLM"],"unsupported architecture")
    need(c.get("hidden_act")=="silu" and not c.get("use_sliding_window",False) and not c.get("rope_scaling"),"unsupported activation/attention/rope")
    d,f,l,h,k,v=[c[x] for x in ("hidden_size","intermediate_size","num_hidden_layers","num_attention_heads","num_key_value_heads","vocab_size")]
    need(all(type(x)==int and 0<x<=262144 for x in [d,f,l,h,k,v]),"invalid dimension")
    need(d%h==0 and h%k==0 and (d//h)%2==0 and c.get("head_dim",d//h)==d//h,"head layout")
    need(type(c.get("tie_word_embeddings")) is bool,"embedding tying missing")
    need(0<c["rms_norm_eps"]<1 and c["rope_theta"]>0 and c["max_position_embeddings"]>=4096,"config limits")
    return dict(hidden=d,ffn=f,layers=l,heads=h,kv_heads=k,head_dim=d//h,vocab=v,tied=c["tie_word_embeddings"],theta=c["rope_theta"],eps=c["rms_norm_eps"],context=c["max_position_embeddings"])
def schema(c):
    s=shape(c);d,f,l,v=s["hidden"],s["ffn"],s["layers"],s["vocab"];kv=s["kv_heads"]*s["head_dim"];out=[]
    def add(name,gg,sh,layer):out.append(dict(name=name,gguf=gg,shape=sh,layer=layer,bytes=4*math.prod(sh)))
    add("model.embed_tokens.weight","token_embd.weight",[v,d],-1)
    add("model.norm.weight","output_norm.weight",[d],-1)
    if not s["tied"]:add("lm_head.weight","output.weight",[v,d],-1)
    for i in range(l):
        a=f"model.layers.{i}.";b=f"blk.{i}."
        for n,g,z in [
          ("input_layernorm.weight","attn_norm.weight",[d]),
          ("post_attention_layernorm.weight","ffn_norm.weight",[d]),
          ("self_attn.q_proj.weight","attn_q.weight",[d,d]),
          ("self_attn.k_proj.weight","attn_k.weight",[kv,d]),
          ("self_attn.v_proj.weight","attn_v.weight",[kv,d]),
          ("self_attn.o_proj.weight","attn_output.weight",[d,d]),
          ("self_attn.q_proj.bias","attn_q.bias",[d]),
          ("self_attn.k_proj.bias","attn_k.bias",[kv]),
          ("self_attn.v_proj.bias","attn_v.bias",[kv]),
          ("mlp.gate_proj.weight","ffn_gate.weight",[f,d]),
          ("mlp.up_proj.weight","ffn_up.weight",[f,d]),
          ("mlp.down_proj.weight","ffn_down.weight",[d,f])]:
            add(a+n,b+g,z,i)
    return s,out
def plan(c,free,ram,context=4096,batch=128):
    s,t=schema(c);need(0<context<=s["context"] and 0<batch<=context,"invalid requested context/batch")
    d,f,l,k,a,v=[s[x] for x in ("hidden","ffn","layers","kv_heads","head_dim","vocab")]
    weights=sum(x["bytes"] for x in t)
    kv=2*context*k*a*4
    layer=sum(x["bytes"] for x in t if x["layer"]==0)
    shared=weights-l*layer
    # Conservative explicit workspace envelope: chunked prefill, score scratch, logits,
    # plus 512 MiB driver/library margin. Not measured peak.
    work=(8*d*batch+2*f*batch+2*k*a*batch+context*s["heads"]*batch+v)*4+512*MIB
    available=max(0,free-work)
    pure=available>=weights+l*kv
    gpu_shared=shared if pure else 0
    layers=l if pure else min(l,available//(layer+kv))
    cpu=weights-gpu_shared-layers*layer+(l-layers)*kv+work
    feasible=pure or cpu+1024*MIB<=ram
    return dict(**s,weights_bytes=weights,kv_bytes=l*kv,kv_per_layer_bytes=kv,layer_bytes=layer,shared_bytes=shared,workspace_estimate_bytes=work,gpu_free_bytes=free,ram_available_bytes=ram,pure_gpu_fits=pure,initial_gpu_layers=layers,gpu_shared_bytes=gpu_shared,host_estimate_bytes=0 if pure else cpu,capacity_status="pure_gpu_candidate" if pure else ("hybrid_candidate" if feasible else "multi_node_or_replan_required"),context_tokens=context,prefill_chunk=batch,estimated_not_measured=True)
def sha(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for block in iter(lambda:f.read(8*MIB),b""):h.update(block)
    return h.hexdigest()
def jsonwrite(p,obj):
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(obj,indent=2,sort_keys=True)+"\n",encoding="utf8");tmp.replace(p)
def gguf_header(meta,tensors):
    b=meta.read_bytes();need(b[:4]==b"GGUF","GGUF metadata magic")
    version,nt,nkv=struct.unpack_from("<IQQ",b,4);need(version==3 and nt==0,"GGUF vocab-only metadata required")
    p=24
    def read(fmt):
        nonlocal p
        z=struct.unpack_from("<"+fmt,b,p);p+=struct.calcsize("<"+fmt);return z[0] if len(z)==1 else z
    def string():
        nonlocal p
        n=read("Q");need(n<=len(b)-p,"GGUF string bounds");z=b[p:p+n];p+=n;return z
    def value(t):
        sizes={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        if t in sizes:return read(sizes[t])
        if t==8:return string()
        if t==9:
            sub,n=read("IQ");need(n<=10000000,"GGUF array bound")
            for _ in range(n):value(sub)
            return None
        raise ValueError("GGUF value type "+str(t))
    kv={}
    for _ in range(nkv):
        key=string().decode();need(key not in kv,"duplicate GGUF key");kv[key]=value(read("I"))
    need(kv["general.architecture"]==b"qwen2" and kv["general.file_type"]==0 and kv.get("general.alignment",32)==32,"GGUF metadata architecture/type/alignment")
    out=bytearray(b[:24]);struct.pack_into("<Q",out,8,len(tensors));out+=b[24:p];offset=0
    for x in tensors:
        name=x["gguf"].encode();dims=list(reversed(x["shape"]))
        out+=struct.pack("<Q",len(name))+name+struct.pack("<I",len(dims))+struct.pack("<"+"Q"*len(dims),*dims)+struct.pack("<IQ",0,offset)
        x["offset"]=offset;offset+=(x["bytes"]+31)//32*32
    out+=bytes((-len(out))%32)
    for x in tensors:x["offset"]+=len(out)
    return bytes(out),kv
def index_shards(files,tensors):
    expected={x["name"]:x for x in tensors};found={}
    for path in files:
        with path.open("rb") as f:
            n=struct.unpack("<Q",f.read(8))[0];need(0<n<=32*MIB,"safetensors header bound")
            h=json.loads(f.read(n));start=8+n
        ranges=[]
        for name,x in h.items():
            if name=="__metadata__":continue
            need(name in expected and name not in found,"unexpected/duplicate tensor "+name)
            want=expected[name]
            need(x["shape"]==want["shape"] and x["dtype"] in ("BF16","F32"),"tensor shape/dtype "+name)
            lo,hi=x["data_offsets"];nbytes=want["bytes"]//(2 if x["dtype"]=="BF16" else 1)
            need(type(lo)==int and type(hi)==int and 0<=lo<=hi and hi-lo==nbytes and start+hi<=path.stat().st_size,"tensor byte range "+name)
            ranges.append((lo,hi));found[name]=(path,start+lo,nbytes,x["dtype"])
        at=0
        for lo,hi in sorted(ranges):
            need(lo==at,"safetensors gap/overlap");at=hi
        need(start+at==path.stat().st_size,"safetensors trailing bytes")
    need(set(found)==set(expected),"missing tensors "+str(set(expected)-set(found)))
    return found
def cache_shard(repo,rev,x,root):
    name=x["name"];need(re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors",name),"unsafe shard name")
    expected=x["sha256"];need(re.fullmatch(r"[a-f0-9]{64}",expected) and type(x["size"])==int and x["size"]>0,"missing official LFS digest/size")
    dest=root/name
    if dest.is_file():
        need(dest.stat().st_size==x["size"] and sha(dest)==expected,"existing shard failed verification")
        return dest
    hf=pathlib.Path(os.environ.get("HF_HUB_CACHE",pathlib.Path(os.environ.get("HF_HOME",pathlib.Path.home()/".cache/huggingface"))/"hub"))
    cached=hf/("models--"+repo.replace("/","--"))/"blobs"/expected
    if cached.is_file():
        need(cached.stat().st_size==x["size"] and sha(cached)==expected,"HF cached shard hash")
        return cached
    # Inventory supplies verified local paths from existing caches. Do not copy a
    # second original onto this filesystem just to convert it.
    hints=root/"existing-sources.json"
    if hints.is_file():
        source=json.loads(hints.read_text()).get(expected)
        if source:
            source=pathlib.Path(source)
            need(source.is_file() and source.stat().st_size==x["size"] and sha(source)==expected,"inventory cached shard mismatch")
            return source
    part=root/(name+".partial")
    if part.exists():need(part.stat().st_size<=x["size"],"partial file too long")
    if not part.exists() or part.stat().st_size!=x["size"]:
        subprocess.run(["curl","--fail","--location","--retry","4","--retry-delay","3","--connect-timeout","30","--continue-at","-","--output",str(part),f"https://huggingface.co/{repo}/resolve/{rev}/{name}"],check=True)
    need(part.stat().st_size==x["size"] and sha(part)==expected,"source shard SHA256/size mismatch")
    part.replace(dest);return dest
def native_index(root,result):
    a=result["architecture"];t=result["tensors"]
    line=" ".join(str(a[k]) for k in ("hidden","ffn","layers","heads","kv_heads","head_dim","vocab"))
    line+=" "+str(int(a["tied"]))+" "+str(a["theta"])+" "+str(a["eps"])+" "+str(a["context"])
    lines=["D1FP32INDEX1",line,str(len(t))]
    for x in t:
        lines.append(" ".join([x["name"],str(x["offset"]),str(x["bytes"]),str(len(x["shape"])),*[str(d) for d in x["shape"]]]))
    dest=root/"model-f32.index"
    tmp=dest.with_suffix(".tmp");tmp.write_text("\n".join(lines)+"\n",encoding="ascii");tmp.replace(dest)
    return sha(dest)
def stage(meta,root):
    info=json.loads((meta/"source.json").read_text());repo=info["repo"];rev=info["revision"]
    need(repo in ["Qwen/"+m for m in MODELS] and re.fullmatch("[a-f0-9]{40}",rev),"model provenance")
    config=json.loads((meta/"config.json").read_text());s,t=schema(config);root=root/repo.split("/")[1]/rev;root.mkdir(parents=True,exist_ok=True)
    need(info["config_sha256"]==sha(meta/"config.json") and info["vocab_sha256"]==sha(meta/"vocab.gguf"),"metadata hash")
    target=root/"model-f32.gguf";manifest=root/"model-f32.json"
    if target.exists() or manifest.exists():
        need(target.is_file() and manifest.is_file(),"incomplete prior cache; inspect before repair")
        old=json.loads(manifest.read_text());need(old["revision"]==rev and old["source"]==info and old["gguf_sha256"]==sha(target),"existing GGUF mismatch")
        need(old["architecture"]==s and old["weights_bytes"]==sum(x["bytes"] for x in t),"existing cache architecture")
        need(old.get("index_sha256")==native_index(root,old),"existing index hash")
        print("D1_F32_CACHE_REUSED",repo,rev,target.stat().st_size,flush=True);return old
    w=sum(x["bytes"] for x in t)
    hints_path=root/"existing-sources.json"
    hints=json.loads(hints_path.read_text()) if hints_path.is_file() else {}
    missing=sum(max(0,x["size"]-((root/(x["name"]+".partial")).stat().st_size if (root/(x["name"]+".partial")).is_file() else 0)) for x in info["shards"] if not (root/x["name"]).exists() and x["sha256"] not in hints)
    # Replacing only our own previous partial output does not need a second full allocation.
    prior_partial=root/"model-f32.gguf.partial"
    reusable=prior_partial.stat().st_size if prior_partial.is_file() else 0
    need(shutil.disk_usage(root).free>=missing+max(0,w-reusable)+2*GIB,"insufficient disk for verified full FP32 cache")
    paths=[cache_shard(repo,rev,x,root) for x in info["shards"]]
    ix=index_shards(paths,t);header,kv=gguf_header(meta/"vocab.gguf",t)
    for a,b in [("block_count","layers"),("embedding_length","hidden"),("feed_forward_length","ffn"),("attention.head_count","heads"),("attention.head_count_kv","kv_heads")]:
        need(kv.get("qwen2."+a)==s[b],"GGUF metadata differs "+a)
    temp=root/"model-f32.gguf.partial";digest=hashlib.sha256()
    with temp.open("wb") as out:
        out.write(header);digest.update(header)
        for x in t:
            need(out.tell()==x["offset"],"GGUF alignment")
            path,off,count,typ=ix[x["name"]];td=hashlib.sha256()
            with path.open("rb") as f:
                f.seek(off);left=count
                while left:
                    raw=f.read(min(left,8*MIB));need(raw and len(raw)%2==0,"source read");left-=len(raw)
                    if typ=="BF16":
                        block=bytearray(len(raw)*2);block[2::4]=raw[0::2];block[3::4]=raw[1::2]
                    else:block=raw
                    out.write(block);digest.update(block);td.update(block)
            x["sha256"]=td.hexdigest();x["source_dtype"]=typ
            pad=bytes((-x["bytes"])%32);out.write(pad);digest.update(pad)
        out.flush();os.fsync(out.fileno())
    need(sha(temp)==digest.hexdigest(),"GGUF readback hash")
    result=dict(model=repo,revision=rev,source=info,precision="FP32",architecture=s,weights_bytes=w,tensors=t,gguf_bytes=temp.stat().st_size,gguf_sha256=digest.hexdigest())
    result["original_shards"]=[dict(name=x["name"],sha256=x["sha256"],size=x["size"],path=str(p)) for x,p in zip(info["shards"],paths)]
    result['index_sha256']=native_index(root,result)
    temp.replace(target);jsonwrite(manifest,result)
    print("D1_F32_CACHE_PASS",repo,rev,"tensors",len(t),"weights_bytes",w,"sha256",result["gguf_sha256"],flush=True)
    return result
def selftest():
    c=dict(model_type="qwen2",architectures=["Qwen2ForCausalLM"],hidden_act="silu",hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,vocab_size=64,tie_word_embeddings=False,rms_norm_eps=1e-6,rope_theta=1e6,max_position_embeddings=4096)
    s,t=schema(c);need(len(t)==27 and s["head_dim"]==8 and sum(x["bytes"] for x in t)>0,"shape selftest")
    need(plan(c,2*GIB,4*GIB,32,4)["pure_gpu_fits"],"pure GPU gate")
    need(not plan(c,0,4*GIB,32,4)["pure_gpu_fits"],"hybrid gate")
    raw=bytes.fromhex("803f00c000000100807f");block=bytearray(len(raw)*2);block[2::4]=raw[0::2];block[3::4]=raw[1::2]
    need(block.hex()=="0000803f000000c000000000000001000000807f","BF16 exact expansion")
    with tempfile.TemporaryDirectory() as d:
        p=pathlib.Path(d)/"model.safetensors";h={};off=0
        for x in t:
            n=x["bytes"]//2;h[x["name"]]=dict(dtype="BF16",shape=x["shape"],data_offsets=[off,off+n]);off+=n
        j=json.dumps(h).encode();p.write_bytes(struct.pack("<Q",len(j))+j+bytes(off))
        need(len(index_shards([p],t))==len(t),"tensor index selftest")
        p.write_bytes(p.read_bytes()[:-1])
        try:index_shards([p],t)
        except ValueError:pass
        else:raise ValueError("truncated shard accepted")
    print("D1_GENERIC_MODEL_SELFTEST_PASS")
def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="cmd",required=True)
    sub.add_parser("selftest")
    p=sub.add_parser("plan");p.add_argument("config",type=pathlib.Path);p.add_argument("--gpu-free",type=int,required=True);p.add_argument("--ram-free",type=int,required=True);p.add_argument("--context",type=int,default=4096);p.add_argument("--batch",type=int,default=128)
    p=sub.add_parser("stage");p.add_argument("metadata",type=pathlib.Path);p.add_argument("cache",type=pathlib.Path)
    a=ap.parse_args()
    if a.cmd=="selftest":selftest()
    elif a.cmd=="plan":print(json.dumps(plan(json.loads(a.config.read_text()),a.gpu_free,a.ram_free,a.context,a.batch),indent=2))
    else:stage(a.metadata,a.cache)
if __name__=="__main__":main()

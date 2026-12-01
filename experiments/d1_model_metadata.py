"""Hosted metadata preparation. Resolve revision exactly once; download metadata, never weights."""
import hashlib,json,pathlib,re,subprocess,sys
from huggingface_hub import HfApi,snapshot_download
from d1_model_cache import MODELS,schema,plan,sha,jsonwrite,GIB
out=pathlib.Path(sys.argv[1]);converter=pathlib.Path(sys.argv[2]).resolve()
api=HfApi()
selected=tuple(sys.argv[3:]) or MODELS
assert all(x in MODELS for x in selected) and len(set(selected))==len(selected)
for model in selected:
    repo="Qwen/"+model
    first=api.model_info(repo)
    rev=first.sha
    assert re.fullmatch(r"[a-f0-9]{40}",rev)
    info=api.model_info(repo,revision=rev,files_metadata=True)
    assert info.sha==rev
    root=out/model;root.mkdir(parents=True,exist_ok=True)
    snapshot_download(repo,revision=rev,local_dir=root,allow_patterns=["*.json","*.txt","*.model","*.tiktoken","README.md","LICENSE"])
    config=json.loads((root/"config.json").read_text())
    s,t=schema(config)
    shards=[]
    for x in info.siblings:
        if re.fullmatch(r"model(?:-\d+-of-\d+)?\.safetensors",x.rfilename):
            assert x.lfs and re.fullmatch(r"[a-f0-9]{64}",x.lfs.sha256) and x.size==x.lfs.size
            shards.append(dict(name=x.rfilename,size=x.size,sha256=x.lfs.sha256))
    assert shards
    ix=root/"model.safetensors.index.json"
    if ix.exists():
        mapping=json.loads(ix.read_text())["weight_map"]
        assert set(mapping)=={x["name"] for x in t} and set(mapping.values())=={x["name"] for x in shards}
    else:assert len(shards)==1
    subprocess.run([sys.executable,str(converter),str(root),"--vocab-only","--outtype","f32","--outfile",str(root/"vocab.gguf")],check=True)
    jsonwrite(root/"source.json",dict(repo=repo,revision=rev,config_sha256=sha(root/"config.json"),vocab_sha256=sha(root/"vocab.gguf"),shards=sorted(shards,key=lambda x:x["name"])))
    jsonwrite(root/"layout.json",dict(architecture=s,tensors=t,capacity_estimate_6GiB=plan(config,6*GIB,24*GIB)))
    print("D1_MODEL_METADATA_PASS",repo,rev,"tensors",len(t),"fp32_bytes",sum(x["bytes"] for x in t),flush=True)

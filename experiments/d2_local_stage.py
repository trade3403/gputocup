"""D2.1: strictly local original shards, reuse D1 exact FP32 staging."""
import pathlib,sys,json,os
import d1_model_cache as d
meta,original,cache=map(pathlib.Path,sys.argv[1:])
info=json.loads((meta/"source.json").read_text())
d.need(info["repo"]=="Qwen/Qwen2.5-3B-Instruct","3B only")
def local(repo,rev,x,root):
    p=original/x["name"]
    d.need(p.is_file() and p.stat().st_size==x["size"] and d.sha(p)==x["sha256"],"local original missing or hash mismatch: "+x["name"])
    return p
d.cache_shard=local
# No fallback to network; verify even on cache reuse.
for x in info["shards"]:local(info["repo"],info["revision"],x,cache)
root=cache/"Qwen2.5-3B-Instruct"/info["revision"]
root.mkdir(parents=True,exist_ok=True)
d.jsonwrite(root/"existing-sources.json",{x["sha256"]:str(original/x["name"]) for x in info["shards"]})
r=d.stage(meta,cache)
a=r["architecture"]
d.need(a["head_dim"] in (64,128) and a["hidden"]<=8192 and a["ffn"]<=65536,"native kernel shape")
print("D2_STAGE_PASS",json.dumps(dict(architecture=a,weights_bytes=r["weights_bytes"],gguf_sha256=r["gguf_sha256"],index_sha256=r["index_sha256"])),flush=True)

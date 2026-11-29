"""Controlled CPU UI coding smoke test. Original synthetic examples, no teacher distillation."""
import argparse
import gc
import json
import re
import resource
import time
from html.parser import HTMLParser
from pathlib import Path

import torch
from huggingface_hub import HfApi, snapshot_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

MODELS = {
    "qwen-coder-05b": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
    "qwen-coder-15b": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
    "deepseek-15b": "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
}
TRAIN = [
    ("实现IM联系人卡片，显示姓名小林和在线状态，提供查看按钮。",
     '<article style="display:flex;gap:12px;align-items:center;padding:16px"><div><strong>小林</strong><p>在线</p></div><button type="button" aria-label="查看小林资料">查看</button></article>'),
    ("实现群成员管理条目，显示管理员身份和移除操作。",
     '<article style="display:flex;justify-content:space-between;padding:12px"><div><strong>小周</strong><small>管理员</small></div><button type="button" aria-label="移除小周">移除</button></article>'),
    ("实现消息搜索表单，包含有标签的搜索输入框和搜索按钮。",
     '<form role="search" style="display:flex;gap:8px;padding:16px"><label for="query">搜索消息</label><input id="query" type="search" placeholder="关键词"><button type="submit">搜索</button></form>'),
    ("实现朋友圈评论条目，包含作者、评论、回复按钮。",
     '<article style="padding:12px;border-bottom:1px solid #ddd"><strong>小陈</strong><p>这张照片很漂亮！</p><button type="button">回复</button></article>'),
]
HOLDOUT = [
    ("实现一个移动端IM会话列表。包含标题消息、搜索输入框、两条会话、未读数量、底部导航消息和联系人。输出完整独立HTML和内联CSS，不用外部资源或JavaScript。",
     ["消息", "搜索", "联系人"], ["input", "nav"],
     '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>消息</title><body style="margin:0;padding:16px;font-family:sans-serif"><h1>消息</h1><label>搜索<input type="search"></label><main><article>小林 <span>2</span></article><article>小周</article></main><nav>消息 | 联系人</nav></body></html>'),
    ("实现一个移动端IM聊天页面。包含标题聊天、两条消息气泡、输入框、发送按钮。输出完整独立HTML和内联CSS，不用外部资源或JavaScript。",
     ["聊天", "发送"], ["input", "button"],
     '<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>聊天</title><body style="padding:16px;font-family:sans-serif"><h1>聊天</h1><main><p style="background:#eee">你好</p><p style="background:#d9f7be;text-align:right">你好！</p></main><label>消息<input type="text"></label><button type="button">发送</button></body></html>'),
]


class Audit(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.visible = []
        self.unsafe = []
        self.hidden = 0
    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        if tag in {"style", "script"}:
            self.hidden += 1
        if tag in {"script","iframe","object","embed","link","base","svg","math","video","audio"}:
            self.unsafe.append(tag)
        for k, v in attrs:
            if k.startswith("on") or k in {"srcdoc","http-equiv"}:
                self.unsafe.append(k)
            if k in {"src","href","action","formaction","poster","srcset"} and v and not v.startswith("#"):
                self.unsafe.append(k)
    def handle_endtag(self, tag):
        if tag in {"style", "script"}:
            self.hidden = max(0, self.hidden - 1)
    def handle_data(self, data):
        if not self.hidden:
            self.visible.append(data)


def extract_html(raw):
    # Ignore reasoning and code outside a complete HTML document.
    raw = raw.split("</think>")[-1]
    m = re.search(r"(?:<!doctype\s+html[^>]*>\s*)?<html(?:\s[^>]*)?>.*?</html\s*>",
                  raw, re.I | re.S)
    return m.group(0) if m else ""


def score(raw, words, tags):
    html = extract_html(raw)
    if not html:
        return {"complete_html": False, "checks_passed": 0, "checks_total": 4+len(words)+len(tags),
                "render_eligible": False}
    parser = Audit()
    parser.feed(html)
    visible = " ".join(parser.visible)
    checks = {
        "complete_html": True,
        "body": "body" in parser.tags,
        "viewport": bool(re.search(r"name\s*=\s*['\"]viewport['\"]", html, re.I)),
        "inline_css": "style" in parser.tags or bool(re.search(r"\bstyle\s*=", html, re.I)),
    }
    checks.update({f"text:{word}": word in visible for word in words})
    checks.update({f"tag:{tag}": tag in parser.tags for tag in tags})
    return {**checks, "checks_passed": sum(checks.values()), "checks_total": len(checks),
            "render_eligible": not parser.unsafe, "unsafe_markup": sorted(set(parser.unsafe))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", choices=MODELS)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--new-tokens", type=int, default=4096)
    args = p.parse_args()
    if not 1 <= args.steps <= 32 or not 64 <= args.new_tokens <= 4096:
        p.error("invalid test budget")
    if torch.version.cuda is not None:
        raise RuntimeError("CPU-only PyTorch required")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    start = time.perf_counter()
    out = Path("results")/args.model
    out.mkdir(parents=True, exist_ok=True)
    repo = MODELS[args.model]
    rev = {"qwen-coder-05b":"ea3f2471cf1b1f0db85067f1ef93848e38e88c25", "qwen-coder-15b":"2e1fd397ee46e1388853d2af2c993145b0f1098a", "deepseek-15b":"ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"}[args.model]
    path = snapshot_download(repo, revision=rev, allow_patterns=[
        "config.json", "generation_config.json", "*.safetensors", "*.safetensors.index.json",
        "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
        "special_tokens_map.json", "added_tokens.json", "chat_template.jinja"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True,
        torch_dtype=torch.float32, low_cpu_mem_usage=True, use_safetensors=True,
        trust_remote_code=False)
    base_count = sum(x.numel() for x in model.parameters())
    load_seconds = time.perf_counter()-start
    def prompt_ids(text):
        return tok.apply_chat_template([{"role":"user","content":text}],
                                       tokenize=True, add_generation_prompt=True)
    def example(q, a):
        prefix = prompt_ids(q)
        suffix = tok.encode(a, add_special_tokens=False) + [tok.eos_token_id]
        if len(prefix)+len(suffix)>768:
            raise ValueError("example exceeds token budget")
        ids = torch.tensor([prefix+suffix])
        return dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                    labels=torch.tensor([[-100]*len(prefix)+suffix]))
    def evaluate_loss(net):
        net.eval()
        with torch.no_grad():
            return sum(float(net(**example(q,a),use_cache=False).loss) for q,_,_,a in HOLDOUT)/len(HOLDOUT)
    def generate(net, phase):
        net.eval()
        result=[]
        for i,(q, words, tags, _) in enumerate(HOLDOUT):
            ids=torch.tensor([prompt_ids(q)])
            t=time.perf_counter()
            with torch.inference_mode():
                generated=net.generate(input_ids=ids,attention_mask=torch.ones_like(ids),
                    do_sample=False,max_new_tokens=args.new_tokens,use_cache=True,
                    pad_token_id=tok.pad_token_id)
            tail=generated[0,ids.shape[1]:]
            raw=tok.decode(tail,skip_special_tokens=True)
            (out/f"{phase}-{i+1}-with-special-tokens.log").write_text(tok.decode(tail,skip_special_tokens=False))
            (out/f"{phase}-{i+1}.txt").write_text(raw)
            item=dict(task=i+1, generated_tokens=len(tail), hit_token_budget=len(tail)==args.new_tokens, seconds=time.perf_counter()-t,
                      **score(raw,words,tags))
            result.append(item)
            print(phase,json.dumps(item,ensure_ascii=False),flush=True)
        return result
    before_loss=evaluate_loss(model)
    before=generate(model,"before")
    model.config.use_cache=False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant":False})
    model=get_peft_model(model,LoraConfig(task_type="CAUSAL_LM",r=4,lora_alpha=8,
        lora_dropout=0.0,target_modules=["q_proj","v_proj"]))
    params=[x for x in model.parameters() if x.requires_grad]
    count=sum(x.numel() for x in params)
    assert 0<count<base_count
    initial=[x.detach().clone() for x in params]
    opt=torch.optim.AdamW(params,lr=2e-4)
    losses=[]
    model.train()
    t=time.perf_counter()
    for step in range(args.steps):
        opt.zero_grad(set_to_none=True)
        q,a=TRAIN[step%len(TRAIN)]
        loss=model(**example(q,a),use_cache=False).loss
        assert torch.isfinite(loss)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(params,1.0)
        assert torch.isfinite(norm)
        opt.step()
        losses.append(float(loss.detach()))
        print("training step",step+1,"loss",losses[-1],flush=True)
    train_seconds=time.perf_counter()-t
    delta=max(float((x.detach()-y).abs().max()) for x,y in zip(params,initial))
    assert delta>0
    model.eval()
    model.gradient_checkpointing_disable()
    after_loss=evaluate_loss(model)
    after=generate(model,"after")
    adapter_path=out/"adapter"
    model.save_pretrained(adapter_path,safe_serialization=True)
    check=torch.tensor([prompt_ids(HOLDOUT[0][0])])
    with torch.no_grad():
        expected=model(input_ids=check,use_cache=False).logits[:,-1,:].clone()
    model.load_adapter(adapter_path,adapter_name="reload",is_trainable=False)
    model.set_adapter("reload")
    model.eval()
    with torch.no_grad():
        actual=model(input_ids=check,use_cache=False).logits[:,-1,:]
    torch.testing.assert_close(actual,expected,rtol=1e-5,atol=1e-5)
    report=dict(model=repo,revision=rev,base_parameters=base_count,trainable_parameters=count,
        precision="float32",optimizer="AdamW",lora_rank=4,steps=args.steps,
        training_examples=len(TRAIN),heldout_tasks=len(HOLDOUT),generation_budget=args.new_tokens,
        train_losses=losses,heldout_loss_before=before_loss,heldout_loss_after=after_loss,
        adapter_update_max=delta,adapter_reload_max_error=float((actual-expected).abs().max()),
        before=before,after=after,load_seconds=load_seconds,training_seconds=train_seconds,
        total_seconds=time.perf_counter()-start,
        peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        torch=torch.__version__,scope="single CPU process; synthetic SFT smoke only; static UI checks, not aesthetic judgment, distillation or distributed training")
    (out/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False))
    (out/"dataset.json").write_text(json.dumps({"train":TRAIN,"heldout":HOLDOUT},indent=2,ensure_ascii=False))
    print(json.dumps(report,indent=2,ensure_ascii=False),flush=True)

if __name__=="__main__":
    main()

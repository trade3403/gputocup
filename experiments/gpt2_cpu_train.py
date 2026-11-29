"""Full-parameter CPU fine-tuning smoke test using real GPT-2 weights."""
import argparse
import datetime
import json
import os
import resource
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from transformers import AutoModelForCausalLM, AutoTokenizer

TEXTS = [
    "A traveler walked across a stone bridge at sunrise and saw a quiet river below.",
    "The artist drew a mountain village with a blue sky and a small wooden house.",
    "A small computer can process data slowly and save the results for later use.",
    "The students shared their work and checked the results before finishing.",
]
VALID = "A traveler stopped near the river and watched the morning sunlight."

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="Local pinned model snapshot")
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--output", default="gpt2-results")
    args = p.parse_args()
    if not 1 <= args.steps <= 20:
        p.error("steps must be between 1 and 20")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if torch.version.cuda is not None:
        raise RuntimeError("CPU-only PyTorch required")
    dist.init_process_group("gloo", timeout=datetime.timedelta(minutes=15))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != 2:
        raise RuntimeError("exactly two CPU ranks required")
    try:
        torch.manual_seed(42)
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, use_safetensors=True,
            torch_dtype=torch.float32, resid_pdrop=0.0, embd_pdrop=0.0,
            attn_pdrop=0.0, use_cache=False)
        model.train()
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        ddp = DistributedDataParallel(model, gradient_as_bucket_view=True)
        opt = torch.optim.SGD(ddp.parameters(), lr=0.0005)
        def batch(text):
            t = tokenizer(text, return_tensors="pt", padding="max_length",
                          truncation=True, max_length=32)
            labels = t.input_ids.clone()
            labels[t.attention_mask == 0] = -100
            return dict(input_ids=t.input_ids, attention_mask=t.attention_mask, labels=labels)
        train = [batch(t) for t in TEXTS]
        valid = batch(VALID)
        def evaluate(data):
            model.eval()
            with torch.no_grad():
                val = float(model(**data).loss)
            model.train()
            return val
        initial_train = evaluate(train[rank])
        initial_valid = evaluate(valid)
        # Track one representative parameter and verify synchronized updates.
        initial = model.transformer.h[0].mlp.c_fc.weight.detach().clone()
        records = []
        start = time.perf_counter()
        for step in range(args.steps):
            sample = train[(step * world + rank) % len(train)]
            opt.zero_grad(set_to_none=True)
            loss = ddp(**sample).loss
            if not torch.isfinite(loss):
                raise RuntimeError("nonfinite loss")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not torch.isfinite(grad_norm):
                raise RuntimeError("nonfinite gradient")
            opt.step()
            pair = torch.tensor([float(loss.detach()), float(grad_norm)])
            dist.all_reduce(pair)
            pair /= world
            records.append({"step": step+1, "mean_loss": float(pair[0]),
                            "mean_grad_norm": float(pair[1])})
            if rank == 0:
                print(json.dumps(records[-1]), flush=True)
        elapsed = time.perf_counter() - start
        weight = model.transformer.h[0].mlp.c_fc.weight.detach()
        delta = float((weight-initial).abs().max())
        assert delta > 0, "no parameter update"
        peer = weight.clone() if rank == 0 else torch.empty_like(weight)
        dist.broadcast(peer, src=0)
        err = torch.tensor(float((weight-peer).abs().max()))
        dist.all_reduce(err, op=dist.ReduceOp.MAX)
        assert err.item() <= 1e-6, "rank weights diverged"
        final_train = evaluate(train[rank])
        final_valid = evaluate(valid)
        metrics = torch.tensor([initial_train, final_train, initial_valid, final_valid],
                               dtype=torch.float64)
        dist.all_reduce(metrics)
        metrics /= world
        rss = torch.tensor([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss])
        peaks = [torch.empty_like(rss) for _ in range(world)]
        dist.all_gather(peaks, rss)
        if rank == 0:
            out = Path(args.output)
            out.mkdir(exist_ok=True, parents=True)
            report = {
                "environment": "two CPU processes on one runner; not physical LAN",
                "model_snapshot": Path(args.model).name, "trainable_parameters": count,
                "precision": "float32", "optimizer": "SGD", "steps": args.steps,
                "max_sequence_length": 32, "per_rank_batch": 1,
                "training_seconds": elapsed, "records": records,
                "initial_train_loss": float(metrics[0]), "final_train_loss": float(metrics[1]),
                "initial_valid_loss": float(metrics[2]), "final_valid_loss": float(metrics[3]),
                "representative_weight_update_max": delta,
                "representative_weight_sync_max_error": float(err),
                "peak_rss_kib": [int(x.item()) for x in peaks],
                "torch": torch.__version__,
                "scope": "training smoke test on four toy sentences; no quality or convergence claim"
            }
            (out / "training.json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report, indent=2), flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    main()

import datetime
import json
import resource
import time
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn


def block(seed):
    torch.manual_seed(seed)
    return nn.TransformerEncoderLayer(16, 4, 32, dropout=0, batch_first=True).eval()


def main():
    torch.set_num_threads(1)
    dist.init_process_group('gloo', timeout=datetime.timedelta(seconds=60))
    rank = dist.get_rank()
    if dist.get_world_size() != 2:
        raise ValueError('exactly two ranks required')
    report = {'environment': 'two CPU processes; not two physical PCs', 'torch': torch.__version__}
    try:
        gen = torch.Generator().manual_seed(42)
        a, b = torch.randn(128, 64, generator=gen), torch.randn(64, 96, generator=gen)
        dist.barrier()
        start = time.perf_counter()
        chunk = a.chunk(2)[rank] @ b
        pieces = [torch.empty_like(chunk) for _ in range(2)]
        dist.all_gather(pieces, chunk)
        elapsed = time.perf_counter() - start
        torch.testing.assert_close(torch.cat(pieces), a @ b, rtol=1e-5, atol=1e-6)
        report['matrix'] = {'passed': True, 'distributed_seconds': elapsed}
        # Each rank owns one layer. Only rank 0 creates a reference after the timed run.
        layer = block(100 + rank)
        x = torch.randn(1, 8, 16, generator=gen)
        dist.barrier()
        start = time.perf_counter()
        with torch.no_grad():
            if rank == 0:
                h = layer(x).contiguous()
                dist.send(h, 1)
                out = torch.empty_like(h)
                dist.recv(out, 1)
            else:
                h = torch.empty_like(x)
                dist.recv(h, 0)
                out = layer(h).contiguous()
                dist.send(out, 0)
        elapsed = time.perf_counter() - start
        if rank == 0:
            with torch.no_grad():
                expected = block(101)(layer(x))
            torch.testing.assert_close(out, expected, rtol=1e-5, atol=1e-6)
            report['sharded_inference'] = {'passed': True, 'seconds': elapsed, 'activation_payload_bytes': 2 * h.numel() * h.element_size(), 'max_error': float((out-expected).abs().max())}
        # Data-parallel training: actual gradient synchronization and parameter updates.
        torch.manual_seed(9)
        net = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
        reference = nn.Sequential(nn.Linear(4, 8), nn.Tanh(), nn.Linear(8, 1))
        reference.load_state_dict(net.state_dict())
        opt = torch.optim.SGD(net.parameters(), lr=0.08)
        refopt = torch.optim.SGD(reference.parameters(), lr=0.08)
        features = torch.randn(32, 4, generator=gen)
        labels = features[:, :1] * 2 - features[:, 1:2]
        loss_fn = nn.MSELoss()
        initial = float(loss_fn(net(features), labels).detach())
        for _ in range(20):
            opt.zero_grad()
            loss_fn(net(features.chunk(2)[rank]), labels.chunk(2)[rank]).backward()
            for p in net.parameters():
                dist.all_reduce(p.grad)
                p.grad.div_(2)
            opt.step()
            refopt.zero_grad()
            loss_fn(reference(features), labels).backward()
            refopt.step()
        for p, q in zip(net.parameters(), reference.parameters()):
            torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
        final = float(loss_fn(net(features), labels).detach())
        assert final < initial, (initial, final)
        report['training'] = {'passed': True, 'initial_loss': initial, 'final_loss': final, 'steps': 20}
        rss = torch.tensor([resource.getrusage(resource.RUSAGE_SELF).ru_maxrss], dtype=torch.int64)
        all_rss = [torch.empty_like(rss) for _ in range(2)]
        dist.all_gather(all_rss, rss)
        if rank == 0:
            report['peak_rss_kib_including_reference'] = [int(r.item()) for r in all_rss]
            Path('benchmark.json').write_text(json.dumps(report, indent=2) + '\n')
            print(json.dumps(report, indent=2), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    main()

"""GPU timing of one stage-2 update without the evaluator: B states from a records shard (rl_gen.py output), K samples
each, sampling + replay (random advantages), fp32 vs bf16.  usage: python bench_gpu.py <rec_*.jsonl.gz> <ckpt> [B] [K]"""
import os, sys, gzip, json, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import online as O, policy as PL
path, ck = sys.argv[1], sys.argv[2]; B = int(sys.argv[3]) if len(sys.argv) > 3 else 64; K = int(sys.argv[4]) if len(sys.argv) > 4 else 16
dev = torch.device('cuda'); torch.cuda.set_per_process_memory_fraction(float(os.environ.get('MEMFRAC', 0.3)))
S = []
for line in gzip.open(path, 'rt'):
    S.append(json.loads(line))
    if len(S) >= B: break
F = [O.feats(s)[0] for s in S]
model, _ = O.load_gen(ck, dev); ref, _ = O.load_gen(ck, dev); tb = O.range_tables(dev)
opt = torch.optim.AdamW(model.parameters(), lr=1e-6)
for name, amp in (('fp32', None), ('bf16', lambda: torch.autocast(device_type='cuda', dtype=torch.bfloat16))):
    for rows in (384, 768, 1536):
        ts, tu = [], []
        torch.cuda.reset_peak_memory_stats()
        try:
          for rep in range(4):
            torch.cuda.synchronize(); t0 = time.time()
            Bt = O.Batch(F, dev, rep=K)
            ct, cd, lp, ai, atd, lps, ent, ok = PL.decode(model, Bt, tb, 'sample', amp=amp)
            torch.cuda.synchronize(); t1 = time.time()
            adv = torch.randn(Bt.B, device=dev)
            opt.zero_grad(); out = PL.replay(model, ref, Bt, tb, ai, atd, lps, adv, rows=rows, amp=amp); opt.step()
            torch.cuda.synchronize(); t2 = time.time()
            if rep: ts.append(t1 - t0); tu.append(t2 - t1)
        except torch.OutOfMemoryError:
            print(f'{name} rows {rows}: out of memory', flush=True); opt.zero_grad(); torch.cuda.empty_cache(); continue
        print(f'{name} rows {rows}: B {B} K {K} ({Bt.B} sequences, {out["n_rows"]} steps): sample {np.mean(ts):.2f} s, replay+step {np.mean(tu):.2f} s, '
              f'ratio dev {out["ratio_dev"]:.2e}, peak {torch.cuda.max_memory_allocated()/2**30:.2f} GiB', flush=True)

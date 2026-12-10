# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "torch"]
# ///
"""Offline evaluation of a generator checkpoint on held-out states (default: the test split, which neither the
generator nor the v5r scorer trained on): match with the teacher's best / the built-in layout, distance from the
built-in layout, v5r ratings (built-in, teacher-best, greedy, samples, best of K), and with --picker the current edit
picker (built-in + 63 random edits, scorer pick) next to a generator picker (built-in + greedy + K samples, scorer pick).
Picks rated by the scorer that picked them are optimistic (max of noisy predictions); the simulator has the last word.

usage: python eval_gen.py --data DIR --ckpt gen_b_best.pt [--split test] [--n 5000] [--K 16] [--temp 1.0] [--picker 1] [--json out.json]
"""
import os, sys, json, argparse
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import GenData
from model import Generator
import evaluate, scorer_ref

ap = argparse.ArgumentParser()
ap.add_argument('--data', required=True); ap.add_argument('--ckpt', required=True)
ap.add_argument('--split', default='test'); ap.add_argument('--n', type=int, default=5000)
ap.add_argument('--K', type=int, default=16); ap.add_argument('--temp', type=float, default=1.0)
ap.add_argument('--picker', type=int, default=1); ap.add_argument('--json', default='')
ap.add_argument('--scorer', default=os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../models/scorer_v5r.pt'))
ap.add_argument('--dev', default=''); ap.add_argument('--memfrac', type=float, default=0.4)
args = ap.parse_args()
dev = torch.device(args.dev or ('cuda' if torch.cuda.is_available() else 'cpu'))
if dev.type == 'cuda': torch.cuda.set_per_process_memory_fraction(args.memfrac)
D = GenData(args.data, dev)
ck = torch.load(args.ckpt, map_location=dev, weights_only=False)
cfg = dict(ck['cfg']); model = Generator(**cfg).to(dev); model.load_state_dict(ck['model']); model.eval()
print(f"checkpoint {args.ckpt}: stage {ck.get('stage')} epoch {ck.get('epoch')}, {sum(p.numel() for p in model.parameters())/1e6:.2f}M params", flush=True)
scorer = scorer_ref.load_scorer(args.scorer, dev)
idx = D.split_idx(args.split, best_only=True)
rs = np.random.RandomState(2); idx = np.sort(rs.choice(idx, min(args.n, len(idx)), replace=False))
raws = evaluate.load_raw(f'{args.data}/eval_raw.jsonl', idx)
out = evaluate.offline_eval(model, D, idx, raws, scorer, dev, K=args.K, temp=args.temp, label=args.split, picker=bool(args.picker))
# by data source (v1 rule-AI lineups, v2 full2, v3/v4 full6a)
if args.json: json.dump({'ckpt': args.ckpt, 'split': args.split, 'n': len(idx), 'K': args.K, 'temp': args.temp, 'result': out}, open(args.json, 'w'), indent=1)

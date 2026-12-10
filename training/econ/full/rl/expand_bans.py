"""Widen a full-control checkpoint's input by the match-ban features (cands.mjs encodeBans: 2 per bond + 1 per vocab
chess), with zero weights so the widened net plays exactly like the old one until training uses the new inputs.
python3 expand_bans.py <old.pt> <new.pt>"""
import sys, torch
from full_net import vocab
V = vocab(); EXTRA = 2 * len(V['bonds']) + len(V['chess'])
ck = torch.load(sys.argv[1], map_location='cpu'); st = dict(ck['state']); D = ck['D']
w = st['s0.weight']; assert w.shape[1] == D, (w.shape, D)
st['s0.weight'] = torch.cat([w, torch.zeros(w.shape[0], EXTRA, dtype=w.dtype)], 1)
torch.save({'state': st, 'D': D + EXTRA}, sys.argv[2])
print(f'D {D} → {D + EXTRA} (+{EXTRA} ban features)')

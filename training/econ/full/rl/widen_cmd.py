"""Widen a full-control policy for the 规程 command candidate (ECON_CMD_CAND=1, 2026-12-16; cands.mjs T.CMD = 13,
engine/src/econ/cands.rs T_CMD: use the live NO_TARGET command — 小贾斯汀's 私募基金, 1–6 funds, cooldown = funds gained).
Nothing else changes: the candidate has no unit / item ids (A = B = I = Y = 0) and the refresh-style misc columns (funds,
its cost 0, hand room), so every other candidate and observation scores exactly as before.

  type row 13 = a copy of the REFRESH row (T 3): the closest existing action — a no-target shop-bar button that costs at most
  the funds it is offered at (a free refresh is near-always taken, and using the command is free money), so the widened
  policy starts by using it about as readily as a free refresh instead of from an untrained row

Two net kinds:
  attention net (attn/export.py export `<net>` + `<net>.json` with "kind": "attn", or an attn/train.py / ppo_attn.py .pt):
      ctemb already has 16 rows (model.py NCT) — row 13 exists but was never trained (its init values); it is overwritten
  MLP net (full_net.py: a .pt with 'state', or an export prefix): embT gets a 14th row. T_CMD = 13 comes after 选择自编's
      T_DIY = 12, so the input must already have 13 types: run widen_diy.py first (it asserts 12 types, so it cannot run after
      this one). `--no-diy` takes a 12-type net instead and adds a placeholder DIY row (a copy of BUY, what widen_diy.py starts
      from; read only with ECON_DIY=1, which such a net cannot serve: no 自选 observation columns)
python widen_cmd.py <in.pt | in export prefix> <out prefix> [--no-diy]
  → attention: <out> + <out>.json (export input) or <out>.pt (checkpoint input); MLP: <out>.pt + export <out> (+ .json)"""
import sys, os, json
import numpy as np, torch

T_BUY, T_REFRESH, T_DIY, T_CMD = 1, 3, 12, 13


def attn_export(src, dst):
    spec = json.load(open(src + '.json'))
    w = np.fromfile(src, dtype='<f4').copy(); off = 0; where = {}
    for name, shape in spec['tensors']:
        n = int(np.prod(shape)); where[name] = (off, shape); off += n
    assert off == w.size, (off, w.size)
    o, shape = where['ctemb.weight']; m = w[o:o + int(np.prod(shape))].reshape(shape)
    assert m.shape[0] > T_CMD, f'{src}: ctemb has {m.shape[0]} rows'
    print(f'{src}: ctemb[{T_CMD}] (|w| max {np.abs(m[T_CMD]).max():.4f}) ← ctemb[{T_REFRESH}] (REFRESH)')
    m[T_CMD] = m[T_REFRESH]; w[o:o + m.size] = m.ravel()
    spec['widen_cmd'] = {'from': os.path.abspath(src), 'row': T_CMD, 'copy_of': T_REFRESH}
    w.astype('<f4').tofile(dst); json.dump(spec, open(dst + '.json', 'w'))
    print(f'→ {dst} + {dst}.json')


def attn_pt(ck, src, dst):
    sd = ck.get('model', ck.get('net', ck))
    E = sd['ctemb.weight']
    assert E.shape[0] > T_CMD, f'{src}: ctemb has {E.shape[0]} rows'
    print(f'{src}: ctemb[{T_CMD}] (|w| max {float(E[T_CMD].abs().max()):.4f}) ← ctemb[{T_REFRESH}] (REFRESH)')
    with torch.no_grad(): E[T_CMD] = E[T_REFRESH].clone()
    if isinstance(ck, dict): ck['widen_cmd'] = {'from': os.path.abspath(src), 'row': T_CMD, 'copy_of': T_REFRESH}
    torch.save(ck, dst + '.pt'); print(f'→ {dst}.pt')


def mlp(src, dst, no_diy):
    from full_net import Net, n_types, n_dyn, export, vocab
    from widen_diy import load_any
    V = vocab()
    st, D = load_any(src, V)
    nT = n_types(st); E = st['embT.weight']
    if nT == T_DIY:
        if not no_diy: sys.exit(f'{src}: 12 candidate types — run widen_diy.py first (T_CMD = 13 follows T_DIY = 12), or pass --no-diy')
        E = torch.cat([E, E[T_BUY:T_BUY + 1].clone()]); print('placeholder DIY row 12 = BUY (--no-diy)')
    elif nT != T_CMD:
        sys.exit(f'{src}: {nT} candidate types (already widened?)')
    st['embT.weight'] = torch.cat([E, E[T_REFRESH:T_REFRESH + 1].clone()])
    net = Net(D, V, nT=T_CMD + 1, dyn=n_dyn(st)); net.load_state_dict(st)
    info = {'from': os.path.abspath(src), 'row': T_CMD, 'copy_of': T_REFRESH, 'placeholderDiy': nT == T_DIY}
    torch.save({'state': net.state_dict(), 'D': D, 'widen_cmd': info}, dst + '.pt'); export(net, dst)
    print(f'{src} → {dst}: types {nT} → {T_CMD + 1} (CMD = REFRESH row) → {dst}.pt + export {dst}')


def main():
    a = sys.argv[1:]
    if len(a) < 2: sys.exit(__doc__)
    src, dst, no_diy = a[0], a[1], '--no-diy' in a
    if not src.endswith('.pt'):
        spec = json.load(open(src + '.json'))
        return attn_export(src, dst) if spec.get('kind') == 'attn' else mlp(src, dst, no_diy)
    ck = torch.load(src, map_location='cpu', weights_only=False)
    sd = ck.get('model', ck.get('net', ck)) if isinstance(ck, dict) else ck
    return attn_pt(ck, src, dst) if 'ctemb.weight' in sd else mlp(src, dst, no_diy)


if __name__ == '__main__':
    main()

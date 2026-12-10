"""Widen a full-control policy for the 变形同构体 features (ECON_MORPHFEAT=1, 2026-12-02; layout: ../cands.mjs MORPH_DYN), so
PPO can warm-start from a net trained without them.
What changes: MORPH_DYN (44) zero columns are appended to c1x — the candidate layer's input ends with the dyn block, and the
new features are appended to it (dyn 48 → 92). Every other weight is copied, so the widened net scores every candidate
exactly as the input net did (JS forward: bit for bit) until training moves the new columns.
Composes with the other two tools in any order: widen_diy.py (13 types, the 62 选择自编 observation columns) and
remap_version.py (another data version) keep the dyn block as it is; this tool keeps their rows / columns and carries their
records ('widen_diy', 'remap') over into the new checkpoint.
Run with the ECON_VERSION of the net (an export input takes CS / IS from that version's vocab).
python widen_morph.py <in.pt | in export prefix> <out prefix>   → <out>.pt + export <out> (+ .json)
Then train / play with ECON_MORPHFEAT=1 (env_full.mjs and ppo_full.py inherit it); without it the env refuses the net."""
import sys, os, torch
from full_net import Net, n_types, n_dyn, export, vocab, DYN_BASE, MORPH_DYN
from widen_diy import load_any


def main():
    src, dst = sys.argv[1], sys.argv[2]
    V = vocab()
    st, D = load_any(src, V)
    k = n_dyn(st, V)
    assert k == DYN_BASE, f'{src}: the net reads {k} dyn features, not {DYN_BASE} (already widened?)'
    assert st['embC.weight'].shape[0] == len(V['chess']) + 1, 'the net does not match this ECON_VERSION vocab'
    W = st['c1x.weight']; X0 = W.shape[1]
    st['c1x.weight'] = torch.cat([W, torch.zeros(W.shape[0], MORPH_DYN)], 1)
    net = Net(D, V, nT=n_types(st), dyn=DYN_BASE + MORPH_DYN); net.load_state_dict(st)
    prev = {}
    if src.endswith('.pt'):
        ck = torch.load(src, map_location='cpu')
        prev = {k2: v for k2, v in ck.items() if k2 not in ('state', 'D')}           # earlier widen / remap records
    info = {'from': os.path.abspath(src), 'cols': MORPH_DYN, 'dyn': [DYN_BASE, DYN_BASE + MORPH_DYN]}
    torch.save({**prev, 'state': net.state_dict(), 'D': D, 'widen_morph': info}, dst + '.pt'); export(net, dst)
    print(f'{src} → {dst}.pt + export {dst}: c1x {X0} → {net.X} columns (dyn {DYN_BASE} → {DYN_BASE + MORPH_DYN}, the new ones 0), '
          f'{n_types(st)} types, D {D}')


if __name__ == '__main__':
    main()

"""Convert a V3_1 full-control policy (checkpoint .pt or its export) to another data version's vocab (2026-12-02, 规程 V3_1_1),
so PPO can warm-start on the new version. Input: ../../versions/<tag>/map.json + full/vocab.json (build_version.mjs).

What moves (every operator matched by (charId, isGolden), items by id; see build_version.mjs):
  embC rows                  kept operator → its new index; a new operator: mean of the V3_1 rows of the same tier and elite flag
  embI rows                  by item id (new item: mean of the same tier / elite flag)
  CS / IS buffers            the new vocab's chessStatic / itemStatic (recomputed from the new data: bonds, tiers, stats)
  s0 input columns (the observation is GarrisonFarm's encoding | cands.mjs encodeExtra | encodeBans):
    GarrisonFarm per-base one-hots (owned normal copies, owned elite, each of the 5 shop slots)   by base operator; a new base:
                             the mean of the same block's columns of the V3_1 bases of its tier
    encodeExtra items block  by item id; the 64 board-hash slots stay (the new vocab's hslot keeps every V3_1 operator's slot)
    encodeBans per-chess     by operator; a new operator: mean of the V3_1 columns of the same tier and elite flag
  Removed operators' rows / columns are dropped; everything else (bond / global columns, the candidate MLP, value head) is copied.
A kept operator reads exactly the same weights as before; only the inputs that changed in the data (its bonds in chessStatic,
the new operators) differ. A net widened for 选择自编 (widen_diy.py: 13 types, the 62-column DIY block after the bans) keeps
both: the block's columns are per tier and per bond, not per operator, so they are copied as they are.

python3 remap_version.py <in.pt | in export prefix> <out prefix> [version=$ECON_VERSION]   → <out>.pt + export <out> (+ .json)
(the export has no CS/IS buffers: they are taken from the V3_1 vocab, which every V3_1 export was trained with)"""
import sys, os, json
import numpy as np, torch
from full_net import Net, n_types, n_dyn, export, ECON

BASE_VOCAB = os.path.join(ECON, 'full', 'vocab.json')
NAMES = {'s0.w': 's0.weight', 's0.b': 's0.bias', 's1.w': 's1.weight', 's1.b': 's1.bias', 'v.w': 'v.weight', 'v.b': 'v.bias',
         'c1s.w': 'c1s.weight', 'c1.b': 'c1s.bias', 'c1x.w': 'c1x.weight', 'c2.w': 'c2.weight', 'c2.b': 'c2.bias', 'c3.w': 'c3.weight', 'c3.b': 'c3.bias',
         'embT': 'embT.weight', 'embC': 'embC.weight', 'embI': 'embI.weight', 'embY': 'embY.weight'}
NB_FIXED, SLOT_REST, HAND = 32 + 10 + 26 + 26 * 4, 26 + 12, 10 * (26 + 10)   # gfexec.mjs obsSize: 172 + 2 NB + 5 (NB + 38) + 360


def gf_size(nb): return NB_FIXED + 2 * nb + 5 * (nb + SLOT_REST) + HAND
def ext_size(n_items): return 64 + n_items + 16 + 12
def ban_size(n_chess): return 2 * 26 + n_chess
DIY_OBS = 62                                                            # widen_diy.py / ../diy.mjs


def load_any(path, V0):
    """(state dict with CS / IS buffers, D) from a ppo/bc checkpoint or an export"""
    if path.endswith('.pt'):
        ck = torch.load(path, map_location='cpu')
        return {k: v.clone() for k, v in ck['state'].items()}, ck['D']
    spec = json.load(open(path + '.json'))
    f = np.fromfile(path, np.float32); off = 0; st = {}
    for name, shape in spec['tensors']:
        n = int(np.prod(shape)); st[NAMES[name]] = torch.from_numpy(f[off:off + n].reshape(shape).copy()); off += n
    assert off == len(f), (off, len(f))
    cs = torch.tensor(V0['chessStatic'], dtype=torch.float32); is_ = torch.tensor(V0['itemStatic'], dtype=torch.float32)
    st['CS'] = torch.cat([torch.zeros(1, cs.shape[1]), cs]); st['IS'] = torch.cat([torch.zeros(1, is_.shape[1]), is_])
    return st, st['s0.weight'].shape[1]


def column_map(M, V0, V1, bans):
    """for every new observation column: the V3_1 column it reads (>= 0), or -(1 + k) for the k-th fill group;
    fill groups are lists of V3_1 columns whose mean the new column gets"""
    nb0, gb = M['gfBases']['old'], M['gfBases']['new']; nb1 = len(gb)
    fills, cols = [], []
    def fill(src): fills.append(src); return -len(fills)
    tier_of_old_base = {}                                               # V3_1 base position → tier (bases kept into the new version)
    for _, _, o, t in gb:
        if o >= 0: tier_of_old_base[o] = t
    def bases(o0):                                                      # one per-base block: V3_1 block at o0
        same = lambda t: [o0 + p for p, tt in tier_of_old_base.items() if tt == t]
        for _, _, o, t in gb: cols.append(o0 + o if o >= 0 else fill(same(t)))
    cols.extend(range(NB_FIXED))                                        # global, leader, main bond, bonds × 4
    bases(NB_FIXED); bases(NB_FIXED + nb0)                              # owned normal copies, owned elite
    for k in range(5):                                                  # shop slots: base one-hot + 26 bonds + 12
        s0 = NB_FIXED + 2 * nb0 + k * (nb0 + SLOT_REST)
        bases(s0); cols.extend(range(s0 + nb0, s0 + nb0 + SLOT_REST))
    h0 = NB_FIXED + 2 * nb0 + 5 * (nb0 + SLOT_REST); cols.extend(range(h0, h0 + HAND))
    g0 = gf_size(nb0); assert len(cols) == gf_size(nb1)
    n_i0 = len(V0['items'])
    cols.extend(range(g0, g0 + 64))                                     # board hash slots (hslot keeps them)
    it_same = lambda t, e: [g0 + 64 + i for i, id_ in enumerate(V0['items']) if round(V0['itemStatic'][i][0] * 6) == t and V0['itemStatic'][i][1] == e]
    for _, _, oi, t, e in M['items']: cols.append(g0 + 64 + oi - 1 if oi > 0 else fill(it_same(t, e)))
    cols.extend(range(g0 + 64 + n_i0, g0 + ext_size(n_i0)))             # deploy / phase / score / funds / leader pair
    if bans:
        b0 = g0 + ext_size(n_i0)
        cols.extend(range(b0, b0 + 52))                                 # per bond: greyed, live share
        ch_same = lambda t, e: [b0 + 52 + i for i, st in enumerate(V0['chessStatic']) if round(st[0] * 6) == t and st[1] == e and st[7] == 0]
        for _, _, oi, t, e in M['chess']: cols.append(b0 + 52 + oi - 1 if oi > 0 else fill(ch_same(t, e)))
    return cols, fills


def remap_rows(W, M_rows, same):
    """embedding rows: row 0 kept; row j ← V3_1 row (1-based) or the mean of `same(tier, elite)` V3_1 rows"""
    out = [W[0]]
    for _, _, oi, t, e in M_rows: src = same(t, e) if oi == 0 else None; out.append(W[oi] if oi > 0 else W[src].mean(0) if src else torch.zeros_like(W[0]))
    return torch.stack(out)


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ver = sys.argv[3] if len(sys.argv) > 3 else os.environ.get('ECON_VERSION', '')
    if not ver or ver == 'act3autochess@V3_1': sys.exit('the target version (argument or ECON_VERSION), e.g. act3autochess@V3_1_1')
    root = os.path.join(ECON, 'versions', ver.split('@')[1].lower())
    M = json.load(open(os.path.join(root, 'map.json'))); V1 = json.load(open(os.path.join(root, 'full', 'vocab.json'))); V0 = json.load(open(BASE_VOCAB))
    assert M['version'] == ver and [c[0] for c in M['chess']] == V1['chess'] and [i[0] for i in M['items']] == V1['items']
    st, D0 = load_any(src, V0)
    g0, e0, b0 = gf_size(M['gfBases']['old']), ext_size(len(V0['items'])), ban_size(len(V0['chess']))
    nT = n_types(st); diy = nT > 12
    assert D0 in ((g0 + e0 + b0 + DIY_OBS,) if diy else (g0 + e0, g0 + e0 + b0)), f'input D {D0} ({nT} types): expected {g0 + e0} or {g0 + e0 + b0} (+ {DIY_OBS} when widened for 选择自编) for the V3_1 vocab'
    bans = D0 >= g0 + e0 + b0
    assert st['embC.weight'].shape[0] == len(V0['chess']) + 1 and st['embI.weight'].shape[0] == len(V0['items']) + 1
    cols, fills = column_map(M, V0, V1, bans)
    if diy: cols.extend(range(g0 + e0 + b0, D0))                        # the 选择自编 block: copied
    W = st['s0.weight']; cols_t = []
    for c in cols: cols_t.append(W[:, c] if c >= 0 else W[:, fills[-c - 1]].mean(1) if fills[-c - 1] else torch.zeros(W.shape[0]))   # no same-tier source: 0
    st['s0.weight'] = torch.stack(cols_t, 1)
    D1 = st['s0.weight'].shape[1]
    assert D1 == gf_size(len(M['gfBases']['new'])) + ext_size(len(V1['items'])) + (ban_size(len(V1['chess'])) if bans else 0) + (DIY_OBS if diy else 0)
    cs0 = V0['chessStatic']
    same_c = lambda t, e: [i + 1 for i, s in enumerate(cs0) if round(s[0] * 6) == t and s[1] == e and s[7] == 0]
    same_i = lambda t, e: [i + 1 for i, s in enumerate(V0['itemStatic']) if round(s[0] * 6) == t and s[1] == e]
    st['embC.weight'] = remap_rows(st['embC.weight'], M['chess'], same_c)
    st['embI.weight'] = remap_rows(st['embI.weight'], M['items'], same_i)
    cs = torch.tensor(V1['chessStatic'], dtype=torch.float32); is_ = torch.tensor(V1['itemStatic'], dtype=torch.float32)
    st['CS'] = torch.cat([torch.zeros(1, cs.shape[1]), cs]); st['IS'] = torch.cat([torch.zeros(1, is_.shape[1]), is_])
    net = Net(D1, V1, nT=nT, dyn=n_dyn(st)); net.load_state_dict(st)                   # strict: every shape matches the new vocab
    torch.save({'state': net.state_dict(), 'D': D1, 'remap': {'from': os.path.abspath(src), 'version': ver}}, dst + '.pt'); export(net, dst)
    n_new = sum(1 for c in M['chess'] if c[2] == 0)
    print(f'{src} → {dst}.pt + export {dst}: D {D0} → {D1} ({"with" if bans else "without"} ban features), chess {len(V0["chess"])} → {len(V1["chess"])} '
          f'({n_new} new, mean-filled), GarrisonFarm bases {M["gfBases"]["old"]} → {len(M["gfBases"]["new"])}, {len(fills)} filled columns')


if __name__ == '__main__':
    main()

"""The generator's layer-potential input (2026-12-17, placement plan B): per state a pair table of how many bond layers each
position-dependent 卫戍 trait holder would add with each other fielded operator on its acting tile, and the per-step
features the placement head and the unit tokens read from it (model.lp_step).

Holders (V3_1_1, layerpot.holder_kind): 华法琳 garrison_122 / 阿米娅 garrison_114 grant to the operator in front, 凛御银灰
garrison_227 / 228 raise the caps of itself and the operator in front (kind 1 front), 佩佩 garrison_237 adds to the operator
behind (2 behind), Mon3tr garrison_157 raises the 8 cells around (3 around).

pair table  the fielded operators (online.feats' fsl order) on a scattered layout (operator i at (0, 4 i) facing RIGHT, so
            no trait reaches another); base = the layout's potential; V[h][w] = the potential with w moved onto h's acting
            tile (front (0, 4h+1), behind (0, 4h−1), around (1, 4h)) − base; rows of operators with no holder kind are 0.
            lpv = min(V, 64) / 16 (in f64, then float32), lpk = the holder kind per operator.
            The realised pairs of a layout sum to layerpot.positional's value in most fights (lc30: corr 0.990, equal in
            98.4 % of 184 fights with a holder; lp_test.py positional).

Everything comes from a frozen table (layerpot.export_table(): fight lengths, casts per form, event rates, compact garrison
records, per-form garrisons / elite / tier / bonds / holder kind, morph items, grids, the 调和 core bonds, 绝技's sp_ratio),
which rl_gen --lp stores in its checkpoints (ck['lptab']) and export_gen_rs.py writes into the bundle: this file is the
reference implementation of engine/src/lpfeat.rs (the same operations in the same order, f64), and the inputs do not move
when the game data or the empirical tables next to layerpot.py change.

  state_table(tab, state, fsl) → (lpv float32 [P, P], lpk int64 [P])     fsl: the fielded slots (online.feats)
  pair_table(tab, units, bonds, round, kind) → (V [P][P] f64, hk [P])    units: [(form, t, items, rec bonds or None)]
"""
import math
import numpy as np

NEG_INF = -math.inf
VEC = {'UP': (1, 0), 'RIGHT': (0, 1), 'DOWN': (-1, 0), 'LEFT': (0, -1)}
VMAX, VSCALE = 64.0, 16.0


def rotate(dr, dc, d):
    if d == 'UP': return dc, -dr
    if d == 'LEFT': return -dr, -dc
    if d == 'DOWN': return -dc, dr
    return dr, dc


def tkey(tab, round_, kind):
    """layerpot.T_for's key: 'kind:round', else the kind alone (not normal), else 'default'"""
    k = f'{kind}:{int(round_)}'
    if k in tab['T']: return k
    if kind != 'normal' and kind in tab['T']: return kind
    return 'default'


class Op:
    __slots__ = ('i', 'form', 'r', 'c', 'dir', 'tier', 'gold', 'g', 'bonds', 'active', 'extra', 'insts')


class Inst:
    __slots__ = ('g', 'rec', 'holder', 'granter', 'cap', 'rate', 'flat')
    def __init__(s, gid, rec, holder, granter):
        s.g, s.rec, s.holder, s.granter = gid, rec, holder, granter
        s.cap = rec['cap'] if rec['cap'] is not None else math.inf
        s.rate, s.flat = np.float32(0), 0.0


def piece_bonds(tab, form, items, rec_bonds):
    """layerpot.piece_bonds: the record's bonds (a 自选 piece's rec) ∪ the morph-granted (bonds.rs granted_bonds_by_morph)"""
    out = list(rec_bonds if rec_bonds is not None else ((tab['pieces'].get(form) or {}).get('bonds') or []))
    if items and len(items) >= 2:
        recs = [tab['items'].get(i) or {} for i in items]
        if any(r.get('c') for r in recs):
            gb = []
            for r in recs:
                if r.get('c'): continue
                b = r.get('b')
                if b and b not in gb: gb.append(b)
            for b in gb:
                if b not in out: out.append(b)
    return out


def make_ops(tab, units, active):
    ops = []
    for i, (form, t, items, rb) in enumerate(units):
        pc = tab['pieces'].get(form) or {}
        o = Op(); o.i = i; o.form = form; o.r, o.c, o.dir = 0, 4 * i, 'RIGHT'
        o.tier = t if t is not None else float(pc.get('tier') or 1.0)
        o.gold = bool(pc.get('gold')) or form.endswith('_b')
        o.g = [g for g in (pc.get('g') or []) if g in tab['gar']]
        o.bonds = piece_bonds(tab, form, items, rb)
        o.active = [b for b in o.bonds if b in active]
        o.extra = 0.0; o.insts = []
        ops.append(o)
    return ops


def is_member(tab, o, bond, active):
    if bond in o.bonds: return True
    return bond in tab['core'] and 'maniShip' in o.bonds and 'maniShip' in active


def cells(tab, rid, r, c, d):
    g = tab['grids'].get(rid)
    if g is None: return []
    out = []
    for dr, dc in g:
        a, b = rotate(dr, dc, d)
        if (r + a, c + b) not in out: out.append((r + a, c + b))
    return out


def raised_cap(base, rate, flat):
    """engine/src/calibration.rs cap: the percentages added up in single precision, the base multiplied once, rounded up, then the fixed layers"""
    return float(np.ceil(np.float32(base) * (np.float32(1) + rate))) + flat


def build(tab, ops, active):
    """layerpot.build with the geometry"""
    G = tab['gar']
    at = {(o.r, o.c): o for o in ops}
    for o in ops: o.insts = []; o.extra = 0.0
    for o in ops:
        for gid in o.g:
            g = G[gid]
            if g['ab']: o.insts.append(Inst(gid, g, o, None))
            elif g['ex'] is not None: o.extra += g['ex']
    owned = set()
    for o in ops:
        for gid in o.g:
            g = G[gid]
            give = g['gr']
            if give is None: continue
            g2 = G.get(give)
            if g2 is None or not g2['ib']: continue
            need = g['chk']
            ok = lambda t: (not need) or is_member(tab, t, need, active)
            targets = []
            if g['all']: targets = [t for t in ops if ok(t)]
            elif g['rowr']: continue
            else:
                if g['sf'] and ok(o): targets.append(o)
                a, b = VEC[o.dir]
                f = at.get((o.r + a, o.c + b))
                if f is not None and ok(f): targets.append(f)
            for t in targets:
                key = (t.i, give, o.i if t is not o and not gid.startswith(('garrison_122_', 'garrison_72_')) else None)   # two 华法琳 of one form: one copy (the real client, 2026-12-24)
                if key in owned: continue
                owned.add(key)
                if g2['ab']: t.insts.append(Inst(give, g2, t, o))
                elif g2['ex'] is not None: t.extra += g2['ex']
    for o in ops:
        for gid in o.g:
            sm = G[gid]['sm']
            if sm is None: continue
            if not sm['glob'] and not sm['rid']: continue
            cs = None
            if not sm['glob']:
                cs = cells(tab, sm['rid'], o.r, o.c, o.dir)
                if sm['excl']: cs = [x for x in cs if x != (o.r, o.c)]
            for t in ops:
                if sm['self'] and (t is o or not any(b in o.bonds for b in t.bonds)): continue
                if sm['need'] and not any(is_member(tab, t, b, active) for b in sm['need']): continue
                if cs is not None and (t.r, t.c) not in cs: continue
                for inst in t.insts:
                    if not math.isfinite(inst.cap): continue
                    inst.rate, inst.flat = inst.rate + np.float32(sm['fac'] or 0), inst.flat + (sm['flat'] or 0)
                    inst.cap = raised_cap(inst.rec['cap'], inst.rate, inst.flat)


def targets(tab, inst, ops, active):
    """layerpot._targets with the geometry: [(bond, n targets)] in the dict's insertion order"""
    o = inst.holder; g = inst.rec; bt = g['bt']
    out = []
    if bt == 'bond_self':
        for b in o.active:
            if b not in out: out.append(b)
        return [(b, 1) for b in out]
    if bt == 'bond_allinrange':
        cs = [x for x in cells(tab, g['brid'] or 'b-4', o.r, o.c, o.dir) if x != (o.r, o.c)]
        cnt = {}
        for t in ops:
            if t is o or (t.r, t.c) not in cs: continue
            for b in t.active:
                if b not in cnt: out.append(b); cnt[b] = 0
                cnt[b] += 1
        return [(b, cnt[b]) for b in out]
    if bt == 'bond_actived_maxstack':
        return [(o.active[0], 1)] if o.active else []
    for b in g['bids']:
        if b in active and b not in out: out.append(b)
    return [(b, 1) for b in out]


def potential(tab, ops, active, tk, kind, sunt_on):
    """layerpot.potential(…, geometry=True, unknown='zero')['total'] on the table"""
    build(tab, ops, active)
    total = 0.0
    rt = tab['rates'].get(kind) or {}
    for o in ops:
        for inst in o.insts:
            g = inst.rec
            n = g['n'] * (o.tier if g['lvl'] else 1.0)
            if n <= 0: continue
            tg = targets(tab, inst, ops, active)
            if not tg: continue
            ev = g['ev']
            if ev == 'gar_event_useskill':
                cs = tab['casts'].get(o.form)
                k = cs[tk][1 if (o.gold and sunt_on) else 0] if cs is not None else 0.0
            elif ev in ('gar_event_battlestart', 'gar_event_onstart'): k = 1.0
            else: k = rt.get(inst.g)
            if g['tmp']: continue
            cap = inst.cap
            if k is None: base = 0.0; events = 0.0
            else:
                base = min(cap, n * k)
                events = min(k, math.ceil(cap / n)) if math.isfinite(cap) else k
            ex = o.extra * events
            for b, _ in tg:
                total += base + ex
    return total


def state_ctx(state):
    """(active set, tiers, round, kind) of a pdata state (common._active, layerpot.ops_from_state, combo._T / _kind)"""
    bonds = state.get('bonds') or {}
    active = {b for b, v in bonds.items() if v and v[1] > 0}
    tiers = {b: (v[1] if v and len(v) > 1 else 0) for b, v in bonds.items()}
    kind = 'hidden' if state.get('hidden') else ('final' if state.get('boss') else 'normal')
    return active, tiers, int(state.get('round') or 1), kind


def rate_kind(tab, kind, state):
    """the table's rates row of a state: '<kind>:fly' when the table has the event-cap switch baked in (layerpot.export_table:
    'fly' = the flying enemy keys, '<kind>:fly' rows) and every enemy of the state's wave flies; else the kind"""
    fly = tab.get('fly')
    if not fly or f'{kind}:fly' not in tab['rates']: return kind
    en = (state.get('wave') or {}).get('enemies') or {}
    return f'{kind}:fly' if en and all(k in fly for k in en) else kind


def pair_table(tab, units, active, tiers, round_, kind, rk=None):
    """→ (V [P][P] f64, hk [P]); units [(form, t or None, items, rec bonds or None)]; rk: the rates row (rate_kind), default kind"""
    rk = rk or kind
    P = len(units)
    hk = [int((tab['pieces'].get(u[0]) or {}).get('hk') or 0) for u in units]
    V = [[0.0] * P for _ in range(P)]
    if P < 2 or not any(hk): return V, hk
    ops = make_ops(tab, units, active)
    tk = tkey(tab, round_, kind)
    sunt_on = float(tiers.get('suntShip') or 0) >= 2
    base = potential(tab, ops, active, tk, rk, sunt_on)
    for h in range(P):
        if not hk[h]: continue
        at = {1: (0, 4 * h + 1), 2: (0, 4 * h - 1), 3: (1, 4 * h)}[hk[h]]
        for w in range(P):
            if w == h: continue
            ops[w].r, ops[w].c = at
            V[h][w] = potential(tab, ops, active, tk, rk, sunt_on) - base
            ops[w].r, ops[w].c = 0, 4 * w
    return V, hk


def units_of(state, fsl):
    """the fielded slots' (form, t, items, rec bonds) as layerpot.ops_from_state reads a piece"""
    out = []
    for i in fsl:
        p = state['pieces'][int(i)]
        rec = p.get('rec')
        out.append((p['id'], float(p.get('t') or 0) or None, list(p.get('it') or []), list(rec.get('bonds') or []) if rec else None))
    return out


def state_table(tab, state, fsl):
    """→ (lpv float32 [P, P] = min(V, 64) / 16, lpk int64 [P])"""
    units = units_of(state, fsl)
    active, tiers, rnd, kind = state_ctx(state)
    V, hk = pair_table(tab, units, active, tiers, rnd, kind, rate_kind(tab, kind, state))
    P = len(units)
    lpv = np.zeros((P, P), np.float32)
    for h in range(P):
        if not hk[h]: continue
        for w in range(P): lpv[h, w] = np.float32(min(V[h][w], VMAX) / VSCALE)
    return lpv, np.asarray(twins(tab, units, hk), np.int64)


def once(tab, form):
    """the trait of which an operator takes one copy, however many of this form face it (华法琳); None: no such form"""
    for g in (tab['pieces'].get(form) or {}).get('g') or []:
        if g.startswith(('garrison_122_', 'garrison_72_')): return (tab['gar'].get(g) or {}).get('gr')
    return None


def twins(tab, units, hk):
    """the holder kinds with the twins marked: kind + 4 × group for the operators of one `once` trait held twice or more (groups from 1, in the
    fielded order); everybody else keeps the kind. The pair table is per pair: only this tells lp_step that a second one facing the same
    operator adds nothing (engine/src/lpfeat.rs LpTab::twins)"""
    on = [once(tab, u[0]) for u in units]
    seen, out = [], list(hk)
    for i, g in enumerate(on):
        if g is None or on.count(g) < 2: continue
        if g not in seen: seen.append(g)
        out[i] = hk[i] + 4 * (seen.index(g) + 1)
    return out


# ---- per-step features (model.forward), written once for torch and numpy: X is the array backend (model.TX / NX here)
NR, NC = 19, 21
G = NR * NC
O8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]   # layerpot GRIDS x-4 without the centre, in order


class NX:
    """numpy backend of lp_step"""
    @staticmethod
    def gather(a, dim, idx): return np.take_along_axis(a, idx, dim)
    @staticmethod
    def where(c, a, b): return np.where(c, a, b)
    @staticmethod
    def cat(xs, dim): return np.concatenate(xs, dim)
    @staticmethod
    def stack(xs, dim): return np.stack(xs, dim)
    @staticmethod
    def zeros(shape, like): return np.zeros(shape, like.dtype)
    @staticmethod
    def full(shape, v, like): return np.full(shape, v, like.dtype)
    @staticmethod
    def arange(n, like): return np.arange(n, dtype=like.dtype)
    @staticmethod
    def const(v, like): return np.asarray(v, like.dtype)
    @staticmethod
    def expand(a, shape): return np.broadcast_to(a, shape)
    @staticmethod
    def amax(a, dim): return a.max(dim)
    @staticmethod
    def i64(a): return a.astype(np.int64)


def lp_step(X, lpv, lpk, fsl, fval, tiles, cur_t, cur_d, slot_at, lut):
    """the layer-potential features of one decoding step.
    lpv [B,P,P] float32 (pair values, scaled), lpk [B,P] int64 (holder kind, + 4 × group for twins: twins()), fsl [B,P] (T = padding), fval [B,P],
    tiles [B,NT] board indices (−1 padding), cur_t / cur_d [B,T] (deploy-tile index / facing, −1 off the board),
    slot_at [B,NT+1] the slot on each deploy tile (T none; column NT = T), lut [B,G+1] board index → deploy-tile index (NT none)
    → lf [B,P,NT,4,2] (placement head: per piece p, tile j, facing d —
         g_hold = V[p, the operator p would reach from (j, d)]: the one in front (kind 1) / behind (2), Σ of the 8 around (3);
         g_tgt  = Σ over the placed holders h whose reach covers j of V[h, p], h in fielded order;
         of twins (two 华法琳 of one form) reaching one tile only the first counts, and g_hold of a twin is 0 where another one already reaches),
       fs [B,T,4] (unit tokens: per fielded slot max_q V[p,q], max_h V[h,p] (both ≥ 0), and g_hold / g_tgt where it stands now,
         0 when not placed; 0 for other slots).
    Sums run in a fixed order (around: the 8 cells in O8 order; g_tgt: h ascending), as engine/src/gen.rs."""
    B, P = lpk.shape; NT = tiles.shape[1]; T = cur_t.shape[1]
    grp = lpk // 4; lpk = lpk % 4
    tw = bool((grp > 0).any())   # twins on some board of the batch
    iP = X.arange(P, lpk)
    eq = (fsl[:, :, None] == X.arange(T + 1, lpk)[None, None, :]) & fval[:, :, None]                     # [B,P,T+1]
    inv = X.where(eq.any(1), (X.i64(eq) * iP[None, :, None]).sum(1), X.full((B, T + 1), P, lpk))          # [B,T+1]
    occf = X.gather(inv, 1, slot_at)                                                                     # [B,NT+1]
    tv = tiles >= 0
    tr = X.where(tv, tiles // NC, X.full(tiles.shape, -100, tiles)); tc = X.where(tv, tiles % NC, X.full(tiles.shape, -100, tiles))

    def tile_of(rr, cc):
        ok = (rr >= 0) & (rr < NR) & (cc >= 0) & (cc < NC)
        bi = X.where(ok, rr * NC + cc, X.full(rr.shape, G, rr))
        return X.gather(lut, 1, bi.reshape(B, -1)).reshape(rr.shape)
    DR = X.const([1, 0, -1, 0], lpk); DC = X.const([0, 1, 0, -1], lpk)
    O8R = X.const([a for a, _ in O8], lpk); O8C = X.const([b for _, b in O8], lpk)
    fti = tile_of(tr[:, :, None] + DR, tc[:, :, None] + DC)                                              # [B,NT,4]
    bti = tile_of(tr[:, :, None] - DR, tc[:, :, None] - DC)
    nti = tile_of(tr[:, :, None] + O8R, tc[:, :, None] + O8C)                                            # [B,NT,8]
    Vp = X.cat([lpv, X.zeros((B, P, 1), lpv)], 2)                                                        # [B,P,P+1]

    def occ_val(ti, m):
        o = X.gather(occf, 1, ti.reshape(B, -1))                                                         # [B,NT*m]
        return X.gather(Vp, 2, X.expand(o[:, None, :], (B, P, NT * m))).reshape(B, P, NT, m)
    hf = occ_val(fti, 4); hb = occ_val(bti, 4); h8 = occ_val(nti, 8)
    ar = h8[..., 0]
    for n in range(1, 8): ar = ar + h8[..., n]
    k = lpk[:, :, None, None]
    zero4 = X.zeros((B, P, NT, 4), lpv)
    # the placed holders' reach (8 cells each; front / behind: cell 0 only)
    ct = X.cat([cur_t, X.full((B, 1), -1, cur_t)], 1); cd = X.cat([cur_d, X.zeros((B, 1), cur_d)], 1)
    ht = X.gather(ct, 1, fsl); hd = X.gather(cd, 1, fsl)                                                 # [B,P]
    hpl = (ht >= 0) & fval
    zP = X.zeros((B, P), lpk)
    htc = X.where(hpl, ht, zP); hdc = X.where(hpl, hd, zP)
    hbd = X.gather(tiles, 1, htc)
    hr = X.where(hpl, hbd // NC, X.full((B, P), -100, lpk)); hc = X.where(hpl, hbd % NC, X.full((B, P), -100, lpk))
    dr = DR[hdc]; dc = DC[hdc]
    n0 = (X.arange(8, lpk) == 0)[None, None, :]
    k3 = ((lpk == 3) & hpl)[:, :, None]; k1 = ((lpk == 1) & hpl)[:, :, None] & n0; k2 = ((lpk == 2) & hpl)[:, :, None] & n0
    none8 = X.full((B, P, 8), -100, lpk)
    e8 = lambda x: X.expand(x[:, :, None], (B, P, 8))
    rr = X.where(k3, hr[:, :, None] + O8R, X.where(k1, e8(hr + dr), X.where(k2, e8(hr - dr), none8)))
    cc = X.where(k3, hc[:, :, None] + O8C, X.where(k1, e8(hc + dc), X.where(k2, e8(hc - dc), none8)))
    rti = tile_of(rr, cc)                                                                                # [B,P,8]
    M = (rti[:, :, :, None] == X.arange(NT, lpk)[None, None, None, :]).any(2)                            # [B,P(h),NT]
    if tw:
        same = (grp[:, :, None] == grp[:, None, :]) & (grp[:, :, None] > 0)                              # [B,P,P]
        no = X.zeros((B, P, NT), lpv) > 0
        other, before = no, no                                                                           # a twin of p (any / an earlier one) reaches j
        for h in range(P):
            c = same[:, :, h, None] & M[:, h, None, :]                                                   # [B,P,NT]
            other = other | (c & (iP != h)[None, :, None]); before = before | (c & (iP > h)[None, :, None])
        ot = X.cat([other, no[:, :, :1]], 2)                                                             # [B,P,NT+1]
        hf = X.where(X.gather(ot, 2, X.expand(fti.reshape(B, 1, NT * 4), (B, P, NT * 4))).reshape(B, P, NT, 4), zero4, hf)
        M = M & ~before
    hold = X.where(k == 1, hf, X.where(k == 2, hb, X.where(k == 3, X.expand(ar[..., None], (B, P, NT, 4)), zero4)))
    zt = X.zeros((B, P, NT), lpv)
    tgt = zt
    for h in range(P): tgt = tgt + X.where(M[:, h, None, :], X.expand(lpv[:, h, :, None], (B, P, NT)), zt)
    lf = X.stack([hold, X.expand(tgt[..., None], (B, P, NT, 4))], -1)                                    # [B,P,NT,4,2]
    bh = X.amax(Vp, 2); bt = X.amax(X.cat([lpv, X.zeros((B, 1, P), lpv)], 1), 1)                        # [B,P]
    rh = X.gather(hold.reshape(B, P, NT * 4), 2, (htc * 4 + hdc)[:, :, None])[:, :, 0]
    rt = X.gather(tgt, 2, htc[:, :, None])[:, :, 0]
    zf = X.zeros((B, P), lpv)
    fp = X.stack([bh, bt, X.where(hpl, rh, zf), X.where(hpl, rt, zf)], -1)                               # [B,P,4]
    fpp = X.cat([fp, X.zeros((B, 1, 4), lpv)], 1)
    fs = X.gather(fpp, 1, X.expand(inv[:, :T, None], (B, T, 4)))                                         # [B,T,4]
    return lf, fs


def slot_lut_np(tiles, cur_t):
    """numpy: model.forward's slot_at [B,NT+1] and lut [B,G+1] (for lp_step with NX)"""
    B, NT = tiles.shape; T = cur_t.shape[1]
    slot_at = np.full((B, NT + 1), T, np.int64); lut = np.full((B, G + 1), NT, np.int64)
    for b in range(B):
        for s in range(T):
            if cur_t[b, s] >= 0: slot_at[b, cur_t[b, s]] = s
        for j in range(NT):
            if tiles[b, j] >= 0: lut[b, tiles[b, j]] = j
    slot_at[:, NT] = T; lut[:, G] = NT
    return slot_at, lut

"""Reader and checks for the SH_TOK=1 token files of stronghold-rs sh_env (src/econ/tokens.rs; DESIGN.md here).

Files in a run directory (next to games.json, obs.f16, kc.i32, ct.u8, cA.u16, …):
  tok.json  {TI, TF, T, N, K, ext, ban, diy}
  tn.u8     tokens per step (N)
  ti.i16    token int columns (T × TI)
  tf.f16    token float columns (T × TF)
  cp.i16    per candidate two pointers into its step's tokens (K × 2, −1 none)
  lg.f32    per candidate the policy's logit (K; 0 at single-candidate steps)
  tp.f16    SH_POOL_FEAT=1 only (tok.json "pool": 1): per token the pool-copies input (T; model.py pool=True)
  tmu.i16 / tmf.f16  联合模拟 only (tok.json "team" {N, U, UI, F}): per step the acting seat's teammates (model.py TM_*), N × U × UI
            ints and N × F floats

usage: python tokens.py <run dir> [max steps to check]   (checks tokens against obs / candidates / logp, prints a summary)
"""
import json, os, sys
import numpy as np

TY_GLOBAL, TY_UNIT, TY_SHOP, TY_BOND, TY_ITEM = range(5)
T_END, T_BUY, T_SELL, T_REFRESH, T_LEVEL, T_FREEZE, T_FIELD, T_BENCH, T_EQUIP, T_OFFER, T_CARD, T_LINK = range(12)


class Run:
    """memory-mapped view of one run: step s has tokens toff[s]:toff[s+1] and candidates koff[s]:koff[s+1]"""

    def __init__(self, d, obs=True):
        self.d = d
        with open(os.path.join(d, 'tok.json'), encoding='utf-8') as f: self.meta = json.load(f)
        with open(os.path.join(d, 'games.json'), encoding='utf-8') as f: g = json.load(f)
        self.raw = g; self.games, self.N, self.K, self.D = g['games'], g['N'], g['K'], g['D']   # raw: the whole games.json
        TI, TF, T = self.meta['TI'], self.meta['TF'], self.meta['T']
        m = lambda f, dt, shape=None: np.memmap(os.path.join(d, f), dtype=dt, mode='c', shape=shape)
        self.tn = np.fromfile(os.path.join(d, 'tn.u8'), np.uint8).astype(np.int64)
        assert len(self.tn) == self.N and self.tn.sum() == T, (len(self.tn), self.N, self.tn.sum(), T)
        self.toff = np.concatenate([[0], np.cumsum(self.tn)])
        self.ti = m('ti.i16', np.int16, (T, TI))
        self.tf = m('tf.f16', np.float16, (T, TF))
        self.cp = m('cp.i16', np.int16, (self.K, 2))
        self.lg = np.fromfile(os.path.join(d, 'lg.f32'), np.float32)
        self.kc = np.fromfile(os.path.join(d, 'kc.i32'), np.int32).astype(np.int64)
        self.koff = np.concatenate([[0], np.cumsum(self.kc)])
        self.ct = np.fromfile(os.path.join(d, 'ct.u8'), np.uint8)
        self.cA = np.fromfile(os.path.join(d, 'cA.u16'), np.uint16)
        self.cB = np.fromfile(os.path.join(d, 'cB.u16'), np.uint16)
        self.cI = np.fromfile(os.path.join(d, 'cI.u16'), np.uint16)
        self.a = np.fromfile(os.path.join(d, 'a.i16'), np.int16)
        self.logp = np.fromfile(os.path.join(d, 'logp.f32'), np.float32)
        self.value = np.fromfile(os.path.join(d, 'value.f32'), np.float32)
        self.round = np.fromfile(os.path.join(d, 'round.i16'), np.int16)
        self.obs = m('obs.f16', np.float16, (self.N, self.D)) if obs and os.path.exists(os.path.join(d, 'obs.f16')) and os.path.getsize(os.path.join(d, 'obs.f16')) else None   # (SH_NO_OBS=1: an empty file)
        tm = self.meta.get('team')   # 联合模拟: the teammate input per step (or None)
        self.tmu = m('tmu.i16', np.int16, (self.N, tm['N'], tm['U'], tm['UI'])) if tm and self.N else None
        self.tmf = m('tmf.f16', np.float16, (self.N, tm['N'], tm['F'])) if tm and self.N else None
        # SH_POOL_FEAT (tok.json "pool"): tp.f16, the pool-copies input per token (model.py pool=True), else None
        self.tp = m('tp.f16', np.float16, (T,)) if self.meta.get('pool') and T else None
        # ECON_LAYOUT_CHOICE (tok.json "lay": LAYF): ly.f16, LAYF floats per T_LAYOUT (14) candidate (model.py lay=True); a layout step's
        # candidates are all of that type. islay[s]: step s is one; lyoff[s]: its first row in ly (N + 1 entries). None without it
        # ECON_SWAP's T_SWAP (15) candidates have their rows in the same file, and islay counts their steps too (ct tells them apart)
        self.ly = self.islay = self.lyoff = None
        if self.meta.get('lay'):
            LF = int(self.meta['lay'])
            first = self.ct[self.koff[:-1]] if self.N else np.zeros(0, np.uint8)
            self.islay = (self.kc > 0) & ((first == 14) | (first == 15))
            nl = np.where(self.islay, self.kc, 0)
            assert int(nl.sum()) == int((self.ct >= 14).sum()), 'ly: a layout step with candidates of other types'
            self.lyoff = np.concatenate([[0], np.cumsum(nl)])
            self.ly = m('ly.f16', np.float16, (int(nl.sum()), LF)) if nl.sum() else np.zeros((0, LF), np.float16)

    def step(self, s):
        t0, t1, k0, k1 = self.toff[s], self.toff[s + 1], self.koff[s], self.koff[s + 1]
        return np.asarray(self.ti[t0:t1]), np.asarray(self.tf[t0:t1], np.float32), np.asarray(self.cp[k0:k1]), self.lg[k0:k1]


def obs_layout(run):
    """offsets of the gfexec observation blocks (encode.rs encode_gf) from D and the sizes in tok.json"""
    m = run.meta
    D = run.D
    for diy in (m['diy'], 0):
        for ban in (m['ban'], 0):
            base = D - m['ext'] - ban - diy
            if (base - 722) % 7 == 0 and base > 722:
                nb = (base - 722) // 7
                shop = 68 + 104 + 2 * nb
                return dict(base=base, nb=nb, bonds=68, shop=shop, sw=nb + 26 + 12, hand=shop + 5 * (nb + 38), ext=base, ban=base + m['ext'] if ban else None)
    raise ValueError('cannot split D=%d' % D)


def check(run, max_steps=20000, seed=0):
    """compare tokens with the observation (globals, bonds, shop, hand), the candidates (pointers) and logp; returns counts"""
    L = obs_layout(run)
    rng = np.random.default_rng(seed)
    steps = np.arange(run.N) if run.N <= max_steps else np.sort(rng.choice(run.N, max_steps, replace=False))
    bad = {k: 0 for k in ('global', 'bond', 'shop', 'hand', 'deploy', 'ptr', 'ptr_missing', 'logp', 'one_global', 'n_bond')}
    n_ptr = n_logp = 0
    tol = 2e-3
    for s in steps:
        ti, tf, cp, lg = run.step(s)
        ty = ti[:, 0]
        if (ty == TY_GLOBAL).sum() != 1 or ty[0] != TY_GLOBAL: bad['one_global'] += 1; continue
        if (ty == TY_BOND).sum() != 26: bad['n_bond'] += 1
        o = np.asarray(run.obs[s], np.float32) if run.obs is not None else None
        if o is not None:
            g = tf[0]
            if abs(g[0] - o[0]) > tol or np.abs(g[1:16] - o[16:31]).max() > tol: bad['global'] += 1
            bt = tf[ty == TY_BOND][:, :4]
            ob = o[L['bonds']:L['bonds'] + 104].reshape(26, 4)
            if np.abs(bt - ob).max() > tol: bad['bond'] += 1
            # shop: unsold slots as encode_gf writes them
            sh = tf[(ty == TY_SHOP) & (tf[:, 16] == 0)]
            for k in range(min(5, len(sh))):
                q = L['shop'] + k * L['sw'] + L['nb'] + 26
                f = sh[k]
                if f[5] > 0.5 or f[15] > 0.5: continue
                if f[0] > 0.5:
                    want = [o[q], o[q + 1], o[q + 2], o[q + 3], o[q + 4], o[q + 5], o[q + 8], o[q + 9]]
                    got = [1.0, f[6], f[2], f[3], f[7], f[8], f[9], f[13]]
                else:
                    want, got = [o[q + 10], o[q + 11], o[q + 2]], [1.0, f[3], f[2]]
                if np.abs(np.array(want) - np.array(got)).max() > 2 * tol: bad['shop'] += 1; break
            # hand: the chess slots in hand order vs the hand units (tier, golden, normal copies, healer, items, age)
            hs = [o[L['hand'] + j * 36 + 26:L['hand'] + j * 36 + 36] for j in range(10)]
            hs = [h for h in hs if h[0] > 0.5]
            hu = tf[(ty == TY_UNIT) & (ti[:, 11] == 2)]
            if len(hs) != len(hu): bad['hand'] += 1
            else:
                for h, u in zip(hs, hu):
                    if np.abs(np.array([h[1], h[2], h[3], h[5], h[6], h[7]]) - np.array([u[1], u[0], u[2], u[4], u[5], u[6]])).max() > tol: bad['hand'] += 1; break
            if abs(g[16] - o[L['ext'] + 64 + (run.meta['ext'] - 64 - 28)]) > tol: bad['deploy'] += 1
        # pointers: the pointed tokens carry the candidate's ids
        k0 = run.koff[s]
        for j in range(len(cp)):
            t, A, B, I = run.ct[k0 + j], run.cA[k0 + j], run.cB[k0 + j], run.cI[k0 + j]
            p0, p1 = cp[j]
            want = None
            if t == T_BUY: want = [(p0, TY_SHOP, 1, A) if A else (p0, TY_SHOP, 2, I)]
            elif t == T_OFFER and run.meta.get('offerDetail'):
                want = [(p0, TY_SHOP, 1, A) if A else (p0, TY_SHOP, 2, I)]
                if 0 <= p0 < len(ti) and tf[p0, 16] != 1: bad['ptr'] += 1
                if p1 >= 0: want.append((p1, TY_UNIT, 1, A))
            elif t == 13 and p0 >= 0:  # targeted command (unit or shop)
                if p0 >= len(ti) or ti[p0, 0] not in (TY_UNIT, TY_SHOP) or p1 != -1: bad['ptr'] += 1
                n_ptr += 1
                continue
            elif t == T_SELL: want = [(p0, TY_UNIT, 1, A) if A else (p0, TY_ITEM, 1, I)]
            elif t in (T_FIELD, T_BENCH): want = [(p0, TY_UNIT, 1, A)]
            elif t == T_LINK: want = [(p0, TY_UNIT, 1, A), (p1, TY_UNIT, 1, B)]
            elif t == T_EQUIP: want = [(p0, TY_UNIT, 1, B), (p1, TY_ITEM, 1, I)]
            if t == 15:   # ECON_SWAP: the operator coming in (整备区) and the one leaving (fielded); candidate 0 (the lineup as it is) none
                n_ptr += 1
                if j == 0: bad['ptr'] += int(p0 != -1 or p1 != -1)
                elif p0 < 0 or p1 < 0: bad['ptr_missing'] += 1
                elif ti[p0, 0] != TY_UNIT or ti[p1, 0] != TY_UNIT or ti[p0, 11] != 2 or ti[p1, 11] != 1: bad['ptr'] += 1
                continue
            if want is None:
                if p0 != -1 or p1 != -1: bad['ptr'] += 1
                continue
            n_ptr += 1
            for p, typ, col, v in want:
                if p < 0: bad['ptr_missing'] += 1
                elif p >= len(ti) or ti[p, 0] != typ or ti[p, col] != v: bad['ptr'] += 1
        # logp of the taken action from the stored logits
        if len(lg) > 1:
            z = lg.astype(np.float64); z = z - z.max(); lp = z[run.a[s]] - np.log(np.exp(z).sum())
            n_logp += 1
            if abs(lp - run.logp[s]) > 1e-3: bad['logp'] += 1
    return dict(steps=len(steps), cands_with_ptr=n_ptr, logp_steps=n_logp, bad=bad,
                tokens_mean=float(run.tn.mean()), tokens_max=int(run.tn.max()),
                types={k: int((run.ti[:, 0] == v).sum()) for k, v in (('global', 0), ('unit', 1), ('shop', 2), ('bond', 3), ('item', 4))})


if __name__ == '__main__':
    r = Run(sys.argv[1])
    print(json.dumps(check(r, int(sys.argv[2]) if len(sys.argv) > 2 else 20000)))

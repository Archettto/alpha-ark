"""Stage 2 helpers: the generator on raw states from the Rust layout evaluator (stronghold-rs `sh_env serve`).

- `feats(state)`: one state's generator inputs (as build_data.process, built-in layout included; no teacher target)
- `Batch`: stacks per-state features into a model batch on the device (the keys of data.GenData.batch)
- the evaluator's legality beyond placement class (stronghold-rs player.rs `legal`): a summon that must stay inside
  (ownerRange) or outside (ownerRangeOutside) its owner's range, read from the evaluator's tables (SH_TABLES). The state
  has no token owners, so the owner is inferred (the only fielded piece that can summon that token; with several, the one
  whose built-in placement covers the token; else they stay where they are). Constrained owners are placed first (`prio`)
  with an extra (tile, facing) mask (`xmask`), so their summons stay legal. The 指令 marks (enemy_9038_achest) are not in
  the state: such a plan comes back with err.
- `plan_of` (generated slots -> plan with every board piece), `plan_legal` (the same checks in Python),
  `load_gen` (a checkpoint, id embedding widened for operators the V3_1 index never saw: mean row, as the scorer; a
  checkpoint without the terrain input gets it at zero, model.add_terrain)
- the layer-potential input (2026-12-17, lpfeat.py): with LPTAB set (load_gen of a generator with lp, rl_gen --lp 1), feats adds
  lpv [P,P] (the pair values of the fielded operators, float32) and lpk [P] (their holder kinds) — zeros at once when no
  fielded operator holds a position-dependent trait —, Batch pads them to [B,P,P] / [B,P]; without LPTAB neither exists and the
  model skips its lp terms

- the route input: ROUTES 2 (load_gen of a generator with cfg.routes 2) reads the ways the round's enemies really take (state wave.ways,
  common.route_map2) instead of every route of the round's template

- the summon phase (2026-12-18): with SUMMON on (load_gen of a generator with it, rl_gen --summon 1) and a state that carries
  "summons" (stronghold-rs teach::summon_info: the summons on the board and the stacks in the 整备区, each with its summoner),
  every summon copy of a summoner the generator places is a slot of its own after the operators (`late`): it starts off the board,
  and once the operators stand the model decides per copy whether to field it and where (model.forward: the range rule against
  the summoner's place now; policy.step_dists: the field-or-stay gate). The owner constraints above (xmask / prio / pinned) are
  not needed then. A plan names a board summon by its uid and a stack copy by the stack's uid (one row per copy fielded); a
  summon left out goes back to the 整备区 (the evaluator: serve::validate_plan / teach::realize_plan).

Works on any ECON_VERSION: features.py maps ids into the frozen V3_1 index spaces; placement classes and range grids
come from the version's own data (common.place_class agrees with the evaluator's tables on all 312 V3_1_1 chess ids).
"""
import os, json
import numpy as np
import torch

import common as C
import lpfeat as LF
from model import Generator, Tables, add_terrain, add_lp, add_summon, SUMMON_ROWS
Fe = C.Fe
T, G, NR, NC = C.T, C.G, C.NR, C.NC
DIRS = C.DIRS                       # UP RIGHT DOWN LEFT (generator / features order)
CHESS_IDS = sorted(Fe.chess)        # range-table rows: 0 = [[0, 0]], 1.. = this version's chess ids
RGI = {c: i + 1 for i, c in enumerate(CHESS_IDS)}
ADJ_TOKEN = 'token_10032_jesca2_jckshd'   # summon_range: adjacent to the owner, any version
LPTAB = None                        # the frozen layer-potential table (layerpot.export_table, ck['lptab']); None: no lp inputs
SUMMON = False                      # the summon phase: feats makes the summons placeable slots (states with "summons")
SUMIDS = None                       # token ids in the order of the summon embedding's rows (row = index + 1); ck['sumids']
ROUTES = 1                          # the route input: 1 = common.route_map (every route of the template), 2 = route_map2 (state wave.ways)
KO = 16                             # owner-range offsets per summon (the largest ownerGrid has 13)


def _tables_path():
    p = os.environ.get('SH_TABLES')
    if p: return p
    tag = Fe.version.TAG
    base = os.environ.get('SH_RS', os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../../engine')))
    return f'{base}/tables.json' if Fe.version.IS_BASE else f'{base}/tables_{tag}.json'


TAB = json.load(open(_tables_path()))
TOK_INSIDE = {k for k, v in TAB['tokens'].items() if v.get('ownerRange')} | {ADJ_TOKEN}
TOK_OUTSIDE = {k for k, v in TAB['tokens'].items() if v.get('ownerRangeOutside')}
CHESS_TOKENS = {c: {t[0] for t in (r.get('tokens') or [])} for c, r in TAB['chess'].items()}
OWNER_GRID = {c: [tuple(int(x) for x in g) for g in (r.get('ownerGrid') or [])] for c, r in TAB['chess'].items()}


def _token_data():
    try: t = json.load(open(f'{Fe.V}/tokens.json', encoding='utf-8'))
    except OSError: return {}
    if isinstance(t, dict): return t.get('tokens', t)
    return {x.get('tokenId') or x.get('id'): x for x in t}


TOKDATA = _token_data()


def sum_ids():
    global SUMIDS
    if SUMIDS is None: SUMIDS = sorted(TAB['tokens'])
    return SUMIDS


def sum_row(tid):
    """row of the summon identity embedding (0: unknown to this generator)"""
    ids = sum_ids()
    i = ids.index(tid) + 1 if tid in ids else 0
    return i if i < SUMMON_ROWS else 0


def token_range(tid, owner_id):
    """a summon's own attack range, facing RIGHT (tokens.json: its summoner's variant first — the elite summoner's `_a` too —,
    else the token's, else its own tile; stronghold-rs bot.rs summon_range)"""
    t = TOKDATA.get(tid) or {}
    alt = owner_id[:-2] + '_a' if owner_id and owner_id.endswith('_b') else owner_id
    for k in (owner_id, alt):
        g = ((t.get('variants') or {}).get(k) or {}).get('rangeGrid') if k else None
        if g: return g
    return t.get('rangeGrid') or [[0, 0]]


def token_class(tid):
    pl = TAB['tokens'].get(tid, {}).get('place', 'all')
    return C.C_MELEE if pl == 'melee' else C.C_HIGH if pl == 'high' else C.C_ANY


def summon_copies(s):
    """the summon copies a layout may field: every copy (on the board or in a 整备区 stack) whose summoner is an operator
    standing on the deploy map → [dict(uid: the board summon's / the stack's, id, own, at, d, j: copy index in its stack)]"""
    dm = {k for k, _ in s['deployMap']}
    field = {p['uid'] for p in s['pieces'] if not p.get('kind') and p.get('at') in dm}
    out = []
    for m in s.get('summons') or []:
        if m.get('own') not in field or m.get('sim') is False: continue   # sim false: the battle engine cannot field this kind yet
        if m.get('at') and m['at'] not in dm: continue   # a summon standing off the deploy map stays where it is
        for j in range(max(1, int(m.get('n') or 1))): out.append(dict(uid=m['uid'], id=m['id'], own=m['own'], at=m.get('at'), d=m.get('d'), j=j))
    return out


# 自选 pieces (ECON_DIY, 2026-12-02): the state names a 自选 operator by its slot id (chess_char_5_diy1_a …), whose data record
# has no position / range; teacher2 stateOf adds `rec` (the operator's bonds / position / canHitFly / rangeGrid from the
# player's own record), which features.py already reads. Here: the placement class comes from rec.position (MELEE → melee
# tiles unless rec.placeOnRanged, else any deploy tile) and the range grid from rec.rangeGrid (extra range-table rows past
# the chess ids, registered on first sight; range_tables(dev) must be rebuilt when EXTRA_RG grows). States without rec
# (the Rust evaluator's, every non-自选 piece) are unchanged.
EXTRA_RG = {}


def range_row(p):
    rec = p.get('rec')
    if rec is not None and rec.get('rangeGrid'):
        key = tuple(tuple(int(x) for x in g) for g in rec['rangeGrid'])
        if key not in EXTRA_RG: EXTRA_RG[key] = len(CHESS_IDS) + 1 + len(EXTRA_RG)
        return EXTRA_RG[key]
    return RGI.get(p['id'], 0)


def piece_class(p):
    """generator placement class of a board / bench operator (common.place_class; a 自选 piece by its rec)"""
    rec = p.get('rec')
    if rec is None: return C.place_class(p['id'])
    return C.C_MELEE if (rec.get('position') or 'ALL').upper() == 'MELEE' and rec.get('placeOnRanged') is not True else C.C_ANY


def piece_place(p):
    """'melee' | 'high' | 'all' as the evaluator's tables (SH_TABLES place); a 自选 piece by its rec"""
    if p.get('kind') == 'token': return TAB['tokens'].get(p['id'], {}).get('place', 'all')
    if p.get('rec') is not None: return 'melee' if piece_class(p) == C.C_MELEE else 'all'
    return TAB['chess'].get(p['id'], {}).get('place', 'all')


def range_tables(dev):
    grids = [None] * (len(CHESS_IDS) + 1 + len(EXTRA_RG))
    for c, i in RGI.items(): grids[i] = C.range_offsets(c)
    for g, i in EXTRA_RG.items(): grids[i] = [list(x) for x in g]
    K = max(len(g) for g in grids[1:])
    rg_off = np.zeros((len(grids), K, 2), np.int8); rg_n = np.zeros(len(grids), np.int8)
    rg_n[0] = 1
    for i, g in enumerate(grids[1:], 1):
        rg_n[i] = len(g)
        for j, (a, b) in enumerate(g): rg_off[i, j] = (a, b)
    return Tables(dict(rg_off=rg_off, rg_n=rg_n, dm_tiles=np.zeros((1, 1), np.int16), dm_cls=np.zeros((1, 1), np.int8),
                       routes=np.zeros((1, G + 1, 3), np.float16)), dev)


def rot(dr, dc, d):   # = stronghold-rs rotate_offset = features.rot
    return Fe.rot(dr, dc, d)


def owner_cells(owner_id, token_id, r, c, d):
    if token_id == ADJ_TOKEN: grid = [(0, 1), (1, 0), (0, -1), (-1, 0)]
    else: grid = OWNER_GRID.get(owner_id, [])
    out = set()
    for dr, dc in grid:
        a, b = rot(dr, dc, d); out.add((r + a, c + b))
    return out


def token_owners(s):
    """[(token piece, owner piece or None, how)] for the board summons with a range rule; how = 'one' | 'start' | 'pin'
    (several possible owners, none decided by the built-in placement: the candidates stay where they are)"""
    out = []
    field = [p for p in s['pieces'] if not p.get('kind') and p.get('at')]
    for t in s['pieces']:
        if t.get('kind') != 'token' or not t.get('at'): continue
        tid = t['id']
        if tid not in TOK_INSIDE and tid not in TOK_OUTSIDE: continue
        cands = [p for p in field if tid in CHESS_TOKENS.get(p['id'], ())]
        if not cands: out.append((t, None, 'none')); continue
        if len(cands) == 1: out.append((t, cands[0], 'one')); continue
        tr, tc = map(int, t['at'].split(','))
        fit = []
        for p in cands:
            pr, pc = map(int, p['at'].split(','))
            cells = owner_cells(p['id'], tid, pr, pc, p.get('d') or 'RIGHT')
            if ((tr, tc) in cells) == (tid in TOK_INSIDE): fit.append(p)
        if len(fit) == 1: out.append((t, fit[0], 'start'))
        else: out.append((t, cands, 'pin'))
    return out


def feats(s):
    """one raw state (pdata state + start) -> numpy inputs of the generator (None + reason when unusable)"""
    sm_on = SUMMON and s.get('summons') is not None
    s_enc = s; cps = []
    if sm_on:   # the stacks' copies get slots of their own, right after the board pieces (the bench operators follow)
        cps = summon_copies(s)
        board = [p for p in s['pieces'] if p.get('at')]; bench = [p for p in s['pieces'] if not p.get('at')]
        extra = [dict(uid=('stack', c['uid'], c['j']), id=c['id'], kind='token', at=None, _sm=c) for c in cps if not c['at']]
        s_enc = dict(s); s_enc['pieces'] = board + extra + bench
    man = {c['uid']: c for c in cps if c['at']}   # the board summons the layout places
    st = Fe.encode_state(s_enc)
    pieces = st['pieces']; u2s = st['uid2slot']
    dmap = sorted((C.tile_index(k), C.T_MELEE if v == 'melee' else C.T_RANGED) for k, v in s['deployMap'])
    tpos = {t: j for j, (t, _) in enumerate(dmap)}
    kind = np.zeros(T, np.int64); pcls = np.full(T, C.C_ANY, np.int64); rg = np.zeros(T, np.int64)
    tok = np.full(T, -1, np.int64); tokd = np.zeros(T, np.int64); ys = np.full(T, -1, np.int64); ds = np.zeros(T, np.int64)
    note = []; ssl = []; smid = np.zeros(T, np.int64); rows = [None] * T
    by_uid = {p['uid']: p for p in s['pieces']}
    for p in s_enc['pieces'][T:]:
        if p.get('at'): return None, 'board piece past slot 24'
    for i, p in enumerate(pieces):
        at = p.get('at')
        if p.get('kind'):
            c = p.get('_sm') or man.get(p['uid'])
            if sm_on and p.get('kind') == 'token': smid[i] = sum_row(p['id'])
            if c is not None:   # a summon the layout places: off the board until its step
                kind[i] = C.K_TOKEN; pcls[i] = token_class(p['id'])
                rg[i] = range_row(dict(id='', rec=dict(rangeGrid=token_range(p['id'], (by_uid.get(c['own']) or {}).get('id')))))
                ssl.append((i, c)); rows[i] = ('sm', c['uid']); continue
            kind[i] = C.K_TOKEN if at else C.K_PAD
            if at:
                rows[i] = ('fix', p['uid'], at, p.get('d') or 'RIGHT')
                j = tpos.get(C.tile_index(at))
                if j is not None: tok[i] = j; tokd[i] = C.DI.get(p.get('d') or 'RIGHT', 1)
            continue
        if not at: kind[i] = C.K_BENCH; pcls[i] = piece_class(p); rg[i] = range_row(p); continue
        j = tpos.get(C.tile_index(at))
        pcls[i] = piece_class(p); rg[i] = range_row(p)
        if j is None:   # a fielded operator off the deploy map: it stays (treated as a fixed piece)
            kind[i] = C.K_TOKEN; rows[i] = ('fix', p['uid'], at, p.get('d') or 'RIGHT'); note.append('fielded off map'); continue
        kind[i] = C.K_FIELD; rows[i] = ('op', p['uid'])
        if not C.legal_tile(pcls[i], dmap[j][1]): pcls[i] = C.C_ANY; note.append('widened')
        ys[i] = j; ds[i] = C.DI.get(p.get('d') or 'RIGHT', 1)
    fsl = [i for i in range(T) if kind[i] == C.K_FIELD]
    if not fsl: return None, 'no operator on the board'
    nt = len(dmap)
    xm = None; prio = np.zeros(len(fsl), bool); pinned = np.zeros(len(fsl), bool)
    tiles = np.array([t for t, _ in dmap], np.int64)
    for t, own, how in ([] if sm_on else token_owners(s)):
        if own is None: continue
        if how == 'pin':
            for p in own:
                if u2s.get(p['uid']) in fsl: pinned[fsl.index(u2s[p['uid']])] = True
            note.append('pinned owners'); continue
        i = u2s.get(own['uid'])
        if i is None or i not in fsl: continue
        q = fsl.index(i); prio[q] = True
        if xm is None: xm = np.ones((len(fsl), nt, 4), bool)
        tr, tc = map(int, t['at'].split(','))
        inside = t['id'] in TOK_INSIDE
        for j in range(nt):
            r, c = divmod(int(tiles[j]), NC)
            for d in range(4):
                if ((tr, tc) in owner_cells(own['id'], t['id'], r, c, DIRS[d])) != inside: xm[q, j, d] = False
        if not xm[q, ys[i], ds[i]]: note.append('built-in owner placement fails the token rule')
    out = dict(sid=st['sid'].astype(np.int64), sf=st['sf'].astype(np.float32), smask=st['smask'].astype(np.int64), gl=st['gl'].astype(np.float32),
               ecnt=np.log1p(st['ecnt'].astype(np.float32)), stage=int(st['stage']), bossid=int(st['boss_id']), kind=kind, pcls=pcls, rg=rg,
               tok=tok, tokd=tokd, ys=ys, ds=ds, tiles=tiles, tcls=np.array([c for _, c in dmap], np.int64),
               route=C.route_map2(s['wave'].get('ways')) if ROUTES == 2 else C.route_map(s['stage'], s['wave'].get('routes')), fsl=np.array(fsl, np.int64), xm=xm, prio=prio, pinned=pinned,
               boss=bool(s['boss']), note=note)
    if LPTAB is not None: out['lpv'], out['lpk'] = LF.state_table(LPTAB, s_enc, fsl)
    if sm_on:   # the summon slots follow the operators
        nop = len(fsl); P = nop + len(ssl)
        late = np.zeros(P, bool); late[nop:] = True
        sm_own = np.full(P, -1, np.int64); sm_rule = np.zeros(P, np.int64); sm_n = np.zeros(P, np.int64); sm_off = np.zeros((P, 4, KO, 2), np.int64)
        for q, (i, c) in enumerate(ssl, nop):
            sm_own[q] = fsl.index(u2s[c['own']])
            tid = c['id']; sm_rule[q] = 1 if tid in TOK_INSIDE else 2 if tid in TOK_OUTSIDE else 0
            if not sm_rule[q]: continue
            grid = [(0, 1), (1, 0), (0, -1), (-1, 0)] if tid == ADJ_TOKEN else OWNER_GRID.get(by_uid[c['own']]['id'], [])
            sm_n[q] = len(grid[:KO])
            for d in range(4):
                for k, (dr, dc) in enumerate(grid[:KO]): sm_off[q, d, k] = rot(dr, dc, DIRS[d])
        out['fsl'] = np.array(fsl + [i for i, _ in ssl], np.int64)
        out['prio'] = np.zeros(P, bool); out['pinned'] = np.zeros(P, bool)
        out.update(late=late, sm_own=sm_own, sm_rule=sm_rule, sm_n=sm_n, sm_off=sm_off, smid=smid, rows=rows, nop=nop)
        if 'lpv' in out:   # the pair table of the operators; a summon holds and receives nothing
            lpv = np.zeros((P, P), np.float32); lpv[:nop, :nop] = out['lpv']; lpk = np.zeros(P, np.int64); lpk[:nop] = out['lpk']
            out['lpv'], out['lpk'] = lpv, lpk
    return out, None


class Batch:
    """stack feats -> the batch dict of data.GenData.batch (+ xmask [B,P,NT,4], prio [B,P], pinned [B,P]); rep repeats each state"""
    def __init__(s, F, dev, rep=1):
        B0 = len(F); B = B0 * rep
        NT = max(len(f['tiles']) for f in F); P = max(len(f['fsl']) for f in F)
        s.NT, s.P, s.B, s.rep = NT, P, B, rep
        def st(key, dtype=None):
            a = np.stack([f[key] for f in F]); a = np.repeat(a, rep, 0) if rep > 1 else a
            return torch.as_tensor(a, device=dev) if dtype is None else torch.as_tensor(a, device=dev, dtype=dtype)
        tiles = np.full((B0, NT), -1, np.int64); tcls = np.zeros((B0, NT), np.int64)
        fsl = np.full((B0, P), T, np.int64); xm = np.ones((B0, P, NT, 4), bool); prio = np.zeros((B0, P), bool); pin = np.zeros((B0, P), bool)
        for b, f in enumerate(F):
            n = len(f['tiles']); tiles[b, :n] = f['tiles']; tcls[b, :n] = f['tcls']
            m = len(f['fsl']); fsl[b, :m] = f['fsl']; prio[b, :m] = f['prio']; pin[b, :m] = f['pinned']
            if f['xm'] is not None: xm[b, :m, :n] = f['xm']
        R = lambda a: torch.as_tensor(np.repeat(a, rep, 0) if rep > 1 else a, device=dev)
        kind = st('kind'); pcls = st('pcls'); rg = st('rg')
        route = torch.as_tensor(np.stack([np.concatenate([f['route'], np.zeros((1, 3), np.float32)]) for f in F]), device=dev, dtype=torch.float16)
        route = route.repeat_interleave(rep, 0) if rep > 1 else route
        fslt = R(fsl); fval = fslt < T
        ext = lambda x, fill: torch.cat([x, torch.full((x.shape[0], 1), fill, dtype=x.dtype, device=x.device)], 1)
        tok = st('tok')
        s.bt = dict(sid=st('sid'), sf=st('sf'), smask=st('smask'), gl=st('gl'), ecnt=st('ecnt'), stage=st('stage'), bossid=st('bossid'),
                    kind=kind, pcls=pcls, fsl=fslt, fval=fval, fpcls=torch.gather(ext(pcls, 1), 1, fslt), frg=torch.gather(ext(rg, 0), 1, fslt),
                    tiles=R(tiles), tcls=R(tcls), route=route,
                    tok_t=torch.where(kind == C.K_TOKEN, tok, torch.full_like(tok, -1)),
                    tok_d=torch.where(kind == C.K_TOKEN, st('tokd'), torch.zeros_like(tok)))
        ys = st('ys')
        s.bt['st_t'] = torch.where(kind == C.K_FIELD, ys, torch.full_like(ys, -1)); s.bt['st_d'] = st('ds')
        if any('lpv' in f for f in F):   # the layer-potential pair tables (a state without one: zeros)
            lpv = np.zeros((B0, P, P), np.float32); lpk = np.zeros((B0, P), np.int64)
            for b, f in enumerate(F):
                if 'lpv' not in f: continue
                m = len(f['fsl']); lpv[b, :m, :m] = f['lpv']; lpk[b, :m] = f['lpk']
            s.bt['lpv'] = R(lpv); s.bt['lpk'] = R(lpk)
        if any('late' in f for f in F):   # the summon phase (a state without summons: no late slot)
            late = np.zeros((B0, P), bool); own = np.full((B0, P), -1, np.int64); rule = np.zeros((B0, P), np.int64); smn = np.zeros((B0, P), np.int64)
            off = np.zeros((B0, P, 4, KO, 2), np.int64); smid = np.zeros((B0, T), np.int64)
            for b, f in enumerate(F):
                if 'late' not in f: continue
                m = len(f['fsl']); late[b, :m] = f['late']; own[b, :m] = f['sm_own']; rule[b, :m] = f['sm_rule']; smn[b, :m] = f['sm_n']
                off[b, :m] = f['sm_off']; smid[b] = f['smid']
            s.bt.update(late=R(late), sm_own=R(own), sm_rule=R(rule), sm_n=R(smn), sm_off=R(off), smid=R(smid))
        s.xmask = R(xm); s.prio = R(prio); s.pinned = R(pin)
        s.tiles_np = np.repeat(tiles, rep, 0) if rep > 1 else tiles

    def init_cur(s):
        """slots standing before generation: summons / items / fixed pieces, and pinned owners at their built-in place"""
        bt = s.bt
        cur_t = bt['tok_t'].clone(); cur_d = bt['tok_d'].clone()
        if s.pinned.any():
            fsl = bt['fsl']; ar = torch.arange(s.B, device=fsl.device)[:, None].expand_as(fsl)
            m = s.pinned & bt['fval']
            cur_t[ar[m], fsl[m]] = bt['st_t'][ar[m], fsl[m]]; cur_d[ar[m], fsl[m]] = bt['st_d'][ar[m], fsl[m]]
        return cur_t, cur_d


def plan_of(state, kind, tiles, cur_t, cur_d, rows=None):
    """generated slots (deploy-tile index / facing per slot; kind = feats()['kind']) -> a full plan: every board piece
    exactly once (operators where the generator put them; summons, items and fixed pieces where they stand). None when
    an operator was left unplaced.
    rows (feats()['rows'], the summon phase): the operators, then one row per summon copy the generator fielded (a board
    summon by its uid, a stack copy by the stack's uid); a summon it left in the 整备区 has no row."""
    plan = []
    if rows is not None:
        late = []
        for i, r in enumerate(rows):
            if r is None: continue
            if r[0] == 'fix': plan.append([r[1], r[2], r[3]]); continue
            if cur_t[i] < 0:
                if r[0] == 'op': return None
                continue
            row = [r[1], C.tile_key(int(tiles[cur_t[i]])), DIRS[int(cur_d[i])]]
            (plan if r[0] == 'op' else late).append(row)
        return plan + late
    for i, p in enumerate(state['pieces']):
        if not p.get('at'): continue
        if i >= T or kind[i] != C.K_FIELD: plan.append([p['uid'], p['at'], p.get('d') or 'RIGHT']); continue
        if cur_t[i] < 0: return None
        plan.append([p['uid'], C.tile_key(int(tiles[cur_t[i]])), DIRS[int(cur_d[i])]])
    return plan


def plan_legal(s, plan):
    """None when the plan passes the checks the evaluator makes (except the 指令 marks), else the reason"""
    if s.get('summons') is not None: return _plan_legal_sm(s, plan)
    by = {p['uid']: p for p in s['pieces'] if p.get('at')}
    dm = {k: v for k, v in s['deployMap']}
    seen, occ, where = set(), set(), {}
    for u, k, d in plan:
        if u not in by: return f'{u} not on the board'
        if u in seen: return f'{u} twice'
        if k in occ: return f'{k} taken twice'
        if d not in C.DI: return f'bad dir {d}'
        seen.add(u); occ.add(k); where[u] = (k, d)
    if seen != set(by): return 'missing pieces'
    for u, (k, d) in where.items():
        p = by[u]
        if p.get('kind') and p.get('kind') != 'token': continue
        pl = piece_place(p)
        if k not in dm: return f'{u} off the deploy map at {k}'
        if pl == 'melee' and dm[k] != 'melee': return f'{u} melee on {k}'
        if pl == 'high' and dm[k] == 'melee': return f'{u} high on {k}'
    for t, own, how in token_owners(s):
        if own is None: continue
        owners = own if how == 'pin' else [own]
        tk = where[t['uid']][0]; tr, tc = map(int, tk.split(','))
        ok_any = False
        for o in owners:
            k, d = where[o['uid']]; r, c = map(int, k.split(','))
            if ((tr, tc) in owner_cells(o['id'], t['id'], r, c, d)) == (t['id'] in TOK_INSIDE): ok_any = True
        if not ok_any: return f'summon {t["uid"]} out of its owner\'s range rule'
    return None


def _plan_legal_sm(s, plan):
    """plan_legal for a state with "summons" (serve::validate_plan): the operators exactly once; a board summon at most once, a
    stack at most once per copy, each where its class and its summoner's range (at the summoner's planned place) allow"""
    board = {p['uid']: p for p in s['pieces'] if p.get('at')}
    dm = {k: v for k, v in s['deployMap']}
    ops = {u for u, p in board.items() if not p.get('kind')}
    sm = {m['uid']: m for m in s['summons']}
    used, occ, where = {}, set(), {}
    for u, k, d in plan:
        on = u in board
        if not on and (u not in sm or sm[u].get('at')): return f'{u} not on the board'
        n = used.get(u, 0)
        if on and n: return f'{u} twice'
        if not on:
            if sm[u].get('own') not in ops: return f'summon {u} has no summoner on the board'
            if sm[u].get('sim') is False: return f'summon {u} cannot be fielded (no battle kit)'
            if n >= int(sm[u].get('n') or 1): return f'summon stack {u} has {sm[u].get("n")} copies'
        if k in occ: return f'{k} taken twice'
        if d not in C.DI: return f'bad dir {d}'
        used[u] = n + 1; occ.add(k)
        if on: where[u] = (k, d)
    for u, p in board.items():
        if u in used: continue
        if p.get('kind') == 'token' and (sm.get(u) or {}).get('own') in ops: continue
        return 'missing pieces'
    for u, k, d in plan:
        p = board.get(u) or dict(id=sm[u]['id'], kind='token')
        if p.get('kind') and p.get('kind') != 'token': continue
        pl = piece_place(p)
        if k not in dm: return f'{u} off the deploy map at {k}'
        if pl == 'melee' and dm[k] != 'melee': return f'{u} melee on {k}'
        if pl == 'high' and dm[k] == 'melee': return f'{u} high on {k}'
        if p.get('kind') != 'token': continue
        tid = p['id']; own = (sm.get(u) or {}).get('own')
        if (tid not in TOK_INSIDE and tid not in TOK_OUTSIDE) or own not in where: continue
        ok, od = where[own]; r, c = map(int, ok.split(',')); tr, tc = map(int, k.split(','))
        if ((tr, tc) in owner_cells(board[own]['id'], tid, r, c, od)) != (tid in TOK_INSIDE): return f'summon {u} out of its owner\'s range rule'
    return None


def load_gen(path, dev, terrain=True, lp=None, summon=None, routes=None):
    """terrain (2026-12-15): a checkpoint from before the terrain input gets it at zero (model.add_terrain: the same outputs),
    so every generator trained from here on (gen_critic / rl_gen --init, the placement loop's rounds) learns it; terrain=False
    loads it as it was.
    lp (2026-12-17): None = as the checkpoint has it; True = the layer-potential input added at zero when missing (model.add_lp:
    the same outputs); False = without it (an lp checkpoint's lpg / lpp dropped). A generator with lp and a frozen table
    (ck['lptab']) sets LPTAB, so feats computes its inputs; one without the table gets none (its lp terms stay off) until the
    caller sets LPTAB.
    summon (2026-12-18): None = as the checkpoint has it; True = the summon phase added when missing (model.add_summon: the
    operators' outputs unchanged); False = without it. A generator with it turns SUMMON on and takes the checkpoint's token
    order (ck['sumids']; this version's sorted ids for a generator that had none).
    routes: None = as the checkpoint has it; 2 = read the ways the enemies really take from now on (the weights as they are: it must be
    trained on them); 1 = the first route input. The generator loaded last sets ROUTES."""
    global LPTAB, SUMMON, SUMIDS, ROUTES
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg = dict(ck['cfg']); sd = dict(ck['model'])
    nb = len(Fe.BASES) + 1
    if cfg['NB'] < nb:
        w = sd['idemb.weight']; w2 = w.mean(0, keepdim=True).repeat(nb, 1); w2[:cfg['NB']] = w; sd['idemb.weight'] = w2; cfg['NB'] = nb
    if terrain: add_terrain(cfg, sd)
    if lp is True: add_lp(cfg, sd)
    elif lp is False:
        cfg.pop('lp', None); sd.pop('lpg.weight', None); sd.pop('lpp.weight', None)
    if summon is True: add_summon(cfg, sd)
    elif summon is False:
        cfg.pop('summon', None)
        for k in ('sumemb.weight', 'gate.weight', 'gate.bias'): sd.pop(k, None)
    if routes is not None: cfg['routes'] = int(routes)
    m = Generator(**cfg); m.load_state_dict(sd); m.eval()
    ROUTES = int(cfg.get('routes') or 1)
    if m.use_lp and ck.get('lptab') is not None: LPTAB = ck['lptab']
    if m.use_sm:
        SUMMON = True
        if ck.get('sumids'): SUMIDS = list(ck['sumids'])
    return m.to(dev), ck

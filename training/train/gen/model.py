"""Autoregressive placement generator (stage 1 of the generative placement model).

Tokens: one global token (the scorer's global features + enemy counts + stage + leader), one token per piece slot (the
scorer's 24 slots: board pieces, tokens, bench; identity + static features + where it stands now) and one token per deploy
tile of the state (row / col / class / route features / occupancy). A Transformer encoder mixes them; two heads read it:
  piece head   p(i)         over the fielded pieces not placed yet
  place head   p(tile, dir | i)  over the legal (free, class-compatible) deploy tiles × 4 facings, scored from the piece's
               and the tile's hidden states plus the geometry of piece i standing on that tile with that facing (route tiles
               covered by its attack range, as features.encode_cand) and the piece already standing in front / behind.
Generation places the pieces one by one (piece, tile, facing), so every layout it emits is legal by construction.

Terrain (2026-12-15, `terrain` = number of tile-type ids, train/terrain.py): each tile token gets teremb(type of the tile:
its special floor — mire, infection, speedup, duelGrass, … —, else blower airflow, else its kind: road / low ground enemies
do not walk on / high)
added to tile_in's output (the encoder's tile token and the place head's tv(ht) both read it). The embedding starts at zero
(row 0, padding tiles, is a padding row: always zero), so a generator without it (an old checkpoint: add_terrain gives it
the zero tensor) computes exactly what it did. The type of a tile comes from the state's stage index and the tile's board
index through terrain.table() (a buffer, not saved).

Layer potential (2026-12-17, `lp` = 1, lpfeat.py): with bt['lpv'] / bt['lpk'] (online.feats with a frozen table) the
place head adds lpg(g_hold, g_tgt) after gg(gfeat) — the layer value of the operator piece p would reach from (tile, facing)
and the value of p to the placed holders whose reach covers the tile — and each unit token adds lpp(its best values as
holder / as target, the values where it stands now) to piece_in's output (lpfeat.lp_step). Both linears are created last and
start at zero (add_lp gives an old checkpoint the zero tensors), and a batch without 'lpv' skips them: an old generator
computes exactly what it did.

Training (teacher forcing, any order): a random subset of the target layout is already placed; the loss is
  −log Σ_{i remaining} p(i) p(tile*_i, dir*_i | i)        (the next placement is any remaining piece at its target)
  + β · mean_{i remaining} −log p(tile*_i, dir*_i | i)     (every remaining piece's conditional)
"""
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

import lpfeat as LF

NR, NC = 19, 21
G = NR * NC
GEO = 7
DVEC = torch.tensor([[1, 0], [0, 1], [-1, 0], [0, -1]])   # UP RIGHT DOWN LEFT (features.DIRS order)


def rotate(dr, dc):
    """facing-RIGHT offsets -> absolute offsets for the 4 facings (UP, RIGHT, DOWN, LEFT): [..., 4, K] each"""
    a = torch.stack([dc, dr, -dc, -dr], -2)
    b = torch.stack([-dr, dc, dr, -dc], -2)
    return a, b


def gslot(x, fsl, fill):
    """x[b, fsl[b, p]] with fsl == T (padding) -> fill; x [B,T] or [B,T,F]"""
    B, T = x.shape[:2]
    ext = torch.cat([x, torch.full((B, 1) + x.shape[2:], fill, dtype=x.dtype, device=x.device)], 1)
    if x.dim() == 2: return torch.gather(ext, 1, fsl)
    return torch.gather(ext, 1, fsl[..., None].expand(-1, -1, x.shape[2]))


def sslot(x, fsl, v):
    """x with x[b, fsl[b, p]] = v[b, p] (padding entries fsl == T are dropped); x [B,T]"""
    B, T = x.shape
    ext = torch.cat([x, torch.zeros(B, 1, dtype=x.dtype, device=x.device)], 1)
    ext.scatter_(1, fsl, v)
    return ext[:, :T]


class Tables:
    """static tables on the device: range grids, deploy maps, route maps"""
    def __init__(self, D, dev):
        self.rg_off = torch.as_tensor(np.asarray(D['rg_off']), dtype=torch.long, device=dev)    # [NRG, K, 2]
        self.rg_n = torch.as_tensor(np.asarray(D['rg_n']), dtype=torch.long, device=dev)        # [NRG]
        self.dm_tiles = torch.as_tensor(np.asarray(D['dm_tiles']), dtype=torch.long, device=dev)   # [ND, NT]
        self.dm_cls = torch.as_tensor(np.asarray(D['dm_cls']), dtype=torch.long, device=dev)    # [ND, NT]
        self.routes = torch.as_tensor(np.asarray(D['routes']), dtype=torch.float16, device=dev)  # [NRT, G+1, 3]
        self.K = self.rg_off.shape[1]


def geometry(tb, rg, tiles, route):
    """features.encode_cand's 7 geometry features of every piece × deploy tile × facing.
    rg [B,P] range-table rows, tiles [B,NT] board indices (−1 pad), route [B,G+1,3] → [B,P,NT,4,7]"""
    B, P = rg.shape; NT = tiles.shape[1]; K = tb.K
    off = tb.rg_off[rg]; n = tb.rg_n[rg]                                   # [B,P,K,2], [B,P]
    km = torch.arange(K, device=rg.device) < n.unsqueeze(-1)               # [B,P,K]
    a, b = rotate(off[..., 0], off[..., 1])                                # [B,P,4,K]
    tv = tiles.clamp(min=0)
    tr, tc = tv // NC, tv % NC                                             # [B,NT]
    R = tr[:, None, :, None, None] + a[:, :, None]                         # [B,P,NT,4,K]
    Cc = tc[:, None, :, None, None] + b[:, :, None]
    ok = (R >= 0) & (R < NR) & (Cc >= 0) & (Cc < NC) & km[:, :, None, None, :] & (tiles >= 0)[:, None, :, None, None]
    idx = torch.where(ok, R * NC + Cc, torch.full_like(R, G)).view(B, -1)
    v = torch.gather(route, 1, idx.unsqueeze(-1).expand(-1, -1, 3)).view(B, P, NT, 4, K, 3).float()
    gw, gp, fw = v[..., 0], v[..., 1], v[..., 2]
    cov_g = (gw > 0).sum(-1).float(); wsum = gw.sum(-1); prog = gp.amax(-1); cov_f = (fw > 0).sum(-1).float()
    selfv = torch.gather(route, 1, torch.where(tiles >= 0, tiles, torch.full_like(tiles, G)).unsqueeze(-1).expand(-1, -1, 3)).float()   # [B,NT,3]
    on_g = (selfv[..., 0] > 0).float()[:, None, :, None].expand(B, P, NT, 4)
    sp = selfv[..., 1][:, None, :, None].expand(B, P, NT, 4)
    rs = (n.float() / 20)[:, :, None, None].expand(B, P, NT, 4)
    return torch.stack([cov_g / 8, wsum / 16, prog, cov_f / 8, on_g, sp, rs], -1)


def terrain_table():
    """terrain.table(): int64 [stages, G + 1] (train/terrain.py; imported here so model.py needs the game data only with terrain)"""
    import os, sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    import terrain
    return terrain.table()


def add_terrain(cfg, sd, n=None):
    """an old checkpoint (cfg / state dict without terrain) → the same with the terrain input at zero: Generator(**cfg) then
    loads sd and computes exactly what the old model did (its terrain embedding starts at zero). In place; returns both."""
    if n is None:
        import os, sys
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        import terrain
        n = terrain.N
    if 'teremb.weight' not in sd: sd['teremb.weight'] = torch.zeros(int(n), sd['typ.weight'].shape[1], dtype=sd['typ.weight'].dtype)
    if not cfg.get('terrain'): cfg['terrain'] = int(sd['teremb.weight'].shape[0])
    return cfg, sd


def add_lp(cfg, sd):
    """a checkpoint without the layer-potential input → the same with lpg / lpp at zero (the same outputs). In place."""
    d, dh = sd['typ.weight'].shape[1], sd['pu.weight'].shape[0]
    dt = sd['typ.weight'].dtype
    if 'lpg.weight' not in sd: sd['lpg.weight'] = torch.zeros(dh, 2, dtype=dt)
    if 'lpp.weight' not in sd: sd['lpp.weight'] = torch.zeros(d, 4, dtype=dt)
    cfg['lp'] = 1
    return cfg, sd


SUMMON_ROWS = 64    # rows of the summon identity embedding (0 = not a summon; online.SUMIDS maps a token id to its row)
GATE_BIAS = 3.0     # the initial field / stay logit of a summon: fielded with probability 0.95


def add_summon(cfg, sd):
    """a checkpoint without the summon phase (2026-12-18) → the same with it: the summon identity embedding at zero and the
    field-or-stay gate at its initial bias (the operators' outputs are unchanged; summons were not placed before). In place."""
    d = sd['typ.weight'].shape[1]
    dt = sd['typ.weight'].dtype
    if 'sumemb.weight' not in sd: sd['sumemb.weight'] = torch.zeros(SUMMON_ROWS, d, dtype=dt)
    if 'gate.weight' not in sd: sd['gate.weight'] = torch.zeros(1, 2 * d, dtype=dt); sd['gate.bias'] = torch.full((1,), GATE_BIAS, dtype=dt)
    cfg['summon'] = 1
    return cfg, sd


class TX:
    """torch backend of lpfeat.lp_step"""
    gather = staticmethod(torch.gather)
    where = staticmethod(torch.where)
    cat = staticmethod(torch.cat)
    stack = staticmethod(torch.stack)
    @staticmethod
    def zeros(shape, like): return torch.zeros(shape, dtype=like.dtype, device=like.device)
    @staticmethod
    def full(shape, v, like): return torch.full(shape, v, dtype=like.dtype, device=like.device)
    @staticmethod
    def arange(n, like): return torch.arange(n, dtype=like.dtype, device=like.device)
    @staticmethod
    def const(v, like): return torch.tensor(v, dtype=like.dtype, device=like.device)
    @staticmethod
    def expand(a, shape): return a.expand(shape)
    @staticmethod
    def amax(a, dim): return a.amax(dim)
    @staticmethod
    def i64(a): return a.long()


class Generator(nn.Module):
    def __init__(s, NB, FS, FG, FE, d=192, L=4, heads=6, dh=96, drop=0.05, beta=1.0, cond_start=0, terrain=0, lp=0, summon=0, routes=1):
        super().__init__()
        s.cfg = dict(NB=NB, FS=FS, FG=FG, FE=FE, d=d, L=L, heads=heads, dh=dh, drop=drop, beta=beta, cond_start=cond_start)
        if terrain: s.cfg['terrain'] = int(terrain)   # only then: a checkpoint without terrain keeps its cfg
        if int(routes) != 1: s.cfg['routes'] = int(routes)   # 2: bt['route'] holds common.route_map2 (the ways the enemies really take); no parameter changes
        s.cs = int(cond_start)   # variant: the built-in layout as an input (each piece's built-in tile / facing, built-in occupancy of each tile)
        s.idemb = nn.Embedding(NB, 32); s.kemb = nn.Embedding(4, 8)
        s.remb = nn.Embedding(NR + 1, 16); s.cemb = nn.Embedding(NC + 1, 16)     # +1: not on the board
        s.demb = nn.Embedding(5, 8)                                             # 4 facings, 4 = not placed
        s.clsemb = nn.Embedding(3, 8)                                           # tile class 0 pad / melee / ranged
        s.pclsemb = nn.Embedding(3, 8)                                          # piece placement class
        s.piece_in = nn.Sequential(nn.Linear(32 + FS + 8 + 8 + 1 + 16 + 16 + 8 + GEO + s.cs * (16 + 16 + 8), d), nn.GELU(), nn.Linear(d, d))
        s.tile_in = nn.Sequential(nn.Linear(16 + 16 + 8 + 3 + 3 + s.cs * 5, d), nn.GELU(), nn.Linear(d, d))
        if s.cs: s.sremb = nn.Embedding(NR + 1, 16); s.scemb = nn.Embedding(NC + 1, 16); s.sdemb = nn.Embedding(5, 8)
        s.semb = nn.Embedding(16, 16); s.bemb = nn.Embedding(20, 16)
        s.glob_in = nn.Sequential(nn.Linear(FG + FE + 16 + 16 + 2, d), nn.GELU(), nn.Linear(d, d))
        s.typ = nn.Embedding(3, d)                                              # token type: global / piece / tile
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=drop, batch_first=True, norm_first=True)
        s.enc = nn.TransformerEncoder(layer, L)
        s.norm = nn.LayerNorm(d)
        s.piece_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        s.pu = nn.Linear(d, dh); s.tv = nn.Linear(d, dh); s.gg = nn.Linear(GEO + 2, dh); s.dd = nn.Embedding(4, dh)
        s.fr = nn.Linear(d, dh); s.bh = nn.Linear(d, dh); s.gc = nn.Linear(d, dh)
        s.place_head = nn.Sequential(nn.LayerNorm(dh), nn.GELU(), nn.Linear(dh, dh), nn.GELU(), nn.Linear(dh, 1))
        s.ter = int(terrain)
        if s.ter:   # created last: the other parameters draw the same initial values as without terrain
            s.teremb = nn.Embedding(s.ter, d, padding_idx=0); nn.init.zeros_(s.teremb.weight)
            s.register_buffer('ter_tab', torch.as_tensor(terrain_table()), persistent=False)
            assert int(s.ter_tab.max()) < s.ter, f'tile-type ids up to {int(s.ter_tab.max())}, the embedding has {s.ter} rows'
        s.use_lp = bool(lp)
        if s.use_lp:   # created last (after terrain): the other parameters draw the same initial values as without it
            s.cfg['lp'] = 1
            s.lpg = nn.Linear(2, dh, bias=False); s.lpp = nn.Linear(4, d, bias=False)
            nn.init.zeros_(s.lpg.weight); nn.init.zeros_(s.lpp.weight)
        s.use_sm = bool(summon)
        if s.use_sm:   # created last (after lp): the other parameters draw the same initial values as without it
            # the summon phase (2026-12-18): after the operators, each summon of a fielded summoner is a placeable slot too — its
            # identity (sumemb), a field-or-stay gate, and the game's range rule as a legality mask (online.feats: bt['late'] …)
            s.cfg['summon'] = 1
            s.sumemb = nn.Embedding(SUMMON_ROWS, d, padding_idx=0); nn.init.zeros_(s.sumemb.weight)
            s.gate = nn.Linear(2 * d, 1); nn.init.zeros_(s.gate.weight); nn.init.constant_(s.gate.bias, GATE_BIAS)

    def forward(s, bt, cur_t, cur_d, geo, ret_gate=False):
        """bt: batch dict (see Data.batch); cur_t [B,T] deploy-tile index of every slot standing on the board (−1 not; −2 a
        summon the layout decided to leave in the 整备区), cur_d [B,T] facing; geo [B,P,NT,4,7] for the fielded slots (bt['fsl']).
        → piece logits [B,P], place logits [B,P,NT,4] (unmasked), legal mask [B,P,NT,4], remaining [B,P]
        (ret_gate: + the field logit of each slot [B,P], zeros without the summon phase)"""
        B, T = cur_t.shape; NT = bt['tiles'].shape[1]; P = bt['fsl'].shape[1]
        dev = cur_t.device
        placed = cur_t >= 0
        ct = cur_t.clamp(min=0)
        board = torch.gather(bt['tiles'], 1, ct)                               # [B,T] board index of the slot's tile
        board = torch.where(placed, board, torch.full_like(board, -1))
        r = torch.where(placed, board // NC, torch.full_like(board, NR)); c = torch.where(placed, board % NC, torch.full_like(board, NC))
        # geometry at the current placement of the fielded slots (tokens / bench: zeros)
        fpos = gslot(cur_t, bt['fsl'], -1)                                     # [B,P] current tile of each fielded piece
        fdir = gslot(cur_d, bt['fsl'], 0)
        gidx = (fpos.clamp(min=0) * 4 + fdir.clamp(min=0))
        gcur = torch.gather(geo.reshape(B, P, NT * 4, GEO), 2, gidx[..., None, None].expand(-1, -1, 1, GEO)).squeeze(2)
        gcur = gcur * ((fpos >= 0) & bt['fval']).float().unsqueeze(-1)
        gsl = torch.zeros(B, T + 1, GEO, device=dev, dtype=gcur.dtype).scatter_add(1, bt['fsl'][..., None].expand(-1, -1, GEO), gcur)[:, :T]
        dirs = torch.where(placed, cur_d, torch.full_like(cur_d, 4))
        px = torch.cat([s.idemb(bt['sid']), bt['sf'], s.kemb(bt['kind']), s.pclsemb(bt['pcls']), placed.float().unsqueeze(-1),
                        s.remb(r), s.cemb(c), s.demb(dirs), gsl], -1)
        if s.cs:   # built-in layout of the fielded pieces (tokens stand where they stand)
            sp = bt['st_t'] >= 0
            sb = torch.where(sp, torch.gather(bt['tiles'], 1, bt['st_t'].clamp(min=0)), torch.full_like(bt['st_t'], -1))
            sr = torch.where(sp, sb // NC, torch.full_like(sb, NR)); sc = torch.where(sp, sb % NC, torch.full_like(sb, NC))
            px = torch.cat([px, s.sremb(sr), s.scemb(sc), s.sdemb(torch.where(sp, bt['st_d'], torch.full_like(bt['st_d'], 4)))], -1)
        hp = s.piece_in(px)
        if s.use_sm and 'smid' in bt: hp = hp + s.sumemb(bt['smid']).to(hp.dtype)
        tiles = bt['tiles']; tvalid = tiles >= 0
        # the slot standing on each deploy tile (T: none), board index -> deploy-tile index (NT: none)
        slot_at = torch.full((B, NT + 1), T, dtype=torch.long, device=dev)
        slot_at.scatter_(1, torch.where(placed, cur_t, torch.full_like(cur_t, NT)), torch.arange(T, device=dev).expand(B, T).clone())
        slot_at[:, NT] = T
        lut = torch.full((B, G + 1), NT, dtype=torch.long, device=dev)
        lut.scatter_(1, torch.where(tvalid, tiles, torch.full_like(tiles, G)), torch.arange(NT, device=dev).expand(B, NT).clone())
        lut[:, G] = NT
        lf = None
        if s.use_lp and 'lpv' in bt:   # layer potential (lpfeat.lp_step): unit tokens now, the place head below
            lf, fs = LF.lp_step(TX, bt['lpv'], bt['lpk'], bt['fsl'], bt['fval'], tiles, cur_t, cur_d, slot_at, lut)
            hp = hp + s.lpp(fs)
        # tiles: occupancy and the pieces facing into / backing onto them
        occ = torch.zeros(B, NT + 1, device=dev).scatter_add(1, torch.where(placed, cur_t, torch.full_like(cur_t, NT)), placed.float())[:, :NT]
        tr = torch.where(tvalid, tiles // NC, torch.full_like(tiles, NR)); tc = torch.where(tvalid, tiles % NC, torch.full_like(tiles, NC))
        dv = DVEC.to(dev)[cur_d.clamp(0, 3)]                                    # [B,T,2]
        fb = torch.where(placed, (r + dv[..., 0]) * NC + (c + dv[..., 1]), torch.full_like(r, -9))   # front tile (board index)
        bb_ = torch.where(placed, (r - dv[..., 0]) * NC + (c - dv[..., 1]), torch.full_like(r, -9))
        into = (fb[:, None, :] == tiles[:, :, None]).float().sum(-1) * tvalid.float()
        back = (bb_[:, None, :] == tiles[:, :, None]).float().sum(-1) * tvalid.float()
        rt = torch.gather(bt['route'], 1, torch.where(tvalid, tiles, torch.full_like(tiles, G)).unsqueeze(-1).expand(-1, -1, 3)).float()
        tx = torch.cat([s.remb(tr), s.cemb(tc), s.clsemb(bt['tcls']), rt[..., :1] / 8, rt[..., 1:2], rt[..., 2:3] / 8, occ.unsqueeze(-1), into.unsqueeze(-1), back.unsqueeze(-1)], -1)
        if s.cs:   # tile held in the built-in layout, and its facing there
            socc = torch.zeros(B, NT + 1, 5, device=dev).scatter_add(1, torch.where(bt['st_t'] >= 0, bt['st_t'], torch.full_like(bt['st_t'], NT))[..., None].expand(-1, -1, 5),
                                                                    F.one_hot(torch.where(bt['st_t'] >= 0, bt['st_d'], torch.full_like(bt['st_d'], 4)), 5).float())[:, :NT]
            tx = torch.cat([tx, socc[..., :4], socc[..., :4].sum(-1, keepdim=True)], -1)
        ht = s.tile_in(tx)
        if s.ter:   # terrain of each deploy tile (padding tiles: none)
            ht = ht + s.teremb(torch.where(tvalid, s.ter_tab[bt['stage'][:, None], tiles.clamp(min=0)], torch.zeros_like(tiles))).to(ht.dtype)
        nf = bt['fval'].float().sum(1, keepdim=True); npl = ((fpos >= 0) & bt['fval']).float().sum(1, keepdim=True)
        hg = s.glob_in(torch.cat([bt['gl'], bt['ecnt'], s.semb(bt['stage']), s.bemb(bt['bossid']), nf / 10, npl / 10], -1)).unsqueeze(1)
        x = torch.cat([hg + s.typ.weight[0], hp + s.typ.weight[1], ht + s.typ.weight[2]], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=dev), bt['smask'] == 0, ~tvalid], 1)
        h = s.norm(s.enc(x, src_key_padding_mask=pad))
        h_g, h_p, h_t = h[:, 0], h[:, 1:1 + T], h[:, 1 + T:]
        hf = gslot(h_p, bt['fsl'], 0.0)                                       # [B,P,d] fielded pieces
        plog = s.piece_head(torch.cat([hf, h_g[:, None].expand(-1, P, -1)], -1)).squeeze(-1)
        # occupant in front of / behind tile j when facing dd: hidden state of the slot standing there (slot_at, lut above)
        trr = tr[:, :, None]; tcc = tc[:, :, None]
        D4 = DVEC.to(dev)
        def nb(sign):
            rr = trr + sign * D4[:, 0]; cc = tcc + sign * D4[:, 1]                  # [B,NT,4]
            okb = (rr >= 0) & (rr < NR) & (cc >= 0) & (cc < NC) & tvalid[:, :, None]
            bi = torch.where(okb, rr * NC + cc, torch.full_like(rr, G))
            ti = torch.gather(lut, 1, bi.view(B, -1)).view(B, NT, 4)              # deploy-tile index or NT
            si = torch.gather(slot_at, 1, ti.view(B, -1)).view(B, NT, 4)          # slot or T
            hp_pad = torch.cat([h_p, torch.zeros(B, 1, h.shape[-1], device=dev, dtype=h_p.dtype)], 1)
            hh = torch.gather(hp_pad, 1, si.view(B, -1, 1).expand(-1, -1, h.shape[-1])).view(B, NT, 4, -1)
            return hh, (si < T).float()
        hfr, ofr = nb(1); hbh, obh = nb(-1)
        gfeat = torch.cat([geo, ofr[:, None, :, :, None].expand(B, P, NT, 4, 1), obh[:, None, :, :, None].expand(B, P, NT, 4, 1)], -1)
        # the sum in model order: ((((pu + tv) + gg) [+ lpg]) + dd) + (fr + bh)) + gc (engine/src/gen.rs the same)
        z = s.pu(hf)[:, :, None, None] + s.tv(ht)[:, None, :, None] + s.gg(gfeat)
        if lf is not None: z = z + s.lpg(lf)
        z = z + s.dd.weight[None, None, None] + (s.fr(hfr) + s.bh(hbh))[:, None] + s.gc(h_g)[:, None, None, None]
        llog = s.place_head(z).squeeze(-1)                                     # [B,P,NT,4]
        # legality: free deploy tile, class-compatible, the piece not placed yet
        pc = bt['fpcls']                                                        # [B,P]
        tcl = bt['tcls']                                                        # [B,NT] 0 pad 1 melee 2 ranged
        comp = ((pc[:, :, None] == 1) & (tcl[:, None] > 0)) | ((pc[:, :, None] == 0) & (tcl[:, None] == 1)) | ((pc[:, :, None] == 2) & (tcl[:, None] == 2))
        free = occ < 0.5
        remaining = bt['fval'] & (fpos == -1)
        legal = comp & free[:, None] & remaining[:, :, None]
        if 'late' in bt:   # a summon with a range rule: the tiles inside (1) / outside (2) its summoner's range where the summoner stands now
            own = bt['sm_own'].clamp(min=0); rule = bt['sm_rule']
            opos = torch.gather(fpos, 1, own); odir = torch.gather(fdir, 1, own).clamp(0, 3)
            ob = torch.gather(tiles, 1, opos.clamp(min=0))
            KO = bt['sm_off'].shape[3]
            off = torch.gather(bt['sm_off'], 2, odir[:, :, None, None, None].expand(-1, -1, 1, KO, 2)).squeeze(2)   # [B,P,KO,2]
            rr = (ob // NC)[..., None] + off[..., 0]; cc = (ob % NC)[..., None] + off[..., 1]
            okc = (rr >= 0) & (rr < NR) & (cc >= 0) & (cc < NC) & (torch.arange(KO, device=dev) < bt['sm_n'][..., None]) & (opos >= 0)[..., None]
            ti = torch.gather(lut, 1, torch.where(okc, rr * NC + cc, torch.full_like(rr, G)).view(B, -1)).view(B, P, KO)
            inr = torch.zeros(B, P, NT + 1, dtype=torch.bool, device=dev).scatter_(2, ti, torch.ones_like(ti, dtype=torch.bool))[:, :, :NT]
            legal = legal & torch.where(rule[..., None] == 1, inr, torch.where(rule[..., None] == 2, ~inr, torch.ones_like(inr)))
        legal = legal[..., None].expand(B, P, NT, 4)
        if ret_gate:
            glog = s.gate(torch.cat([hf, h_g[:, None].expand(-1, P, -1)], -1)).squeeze(-1) if s.use_sm else torch.zeros_like(plog)
            return plog, llog, legal, remaining, glog
        return plog, llog, legal, remaining


def masked_logsoftmax(x, m, dim):
    x = x.masked_fill(~m, -1e9)
    return torch.log_softmax(x, dim)


def step_logprobs(plog, llog, legal, remaining):
    B, P, NT, _ = llog.shape
    lpp = masked_logsoftmax(plog.float(), remaining, 1)                              # [B,P]
    lm = legal.reshape(B, P, NT * 4)
    lpl = masked_logsoftmax(llog.float().reshape(B, P, NT * 4), lm | ~remaining[:, :, None], 2)   # rows of placed pieces: dummy
    return lpp, lpl


def any_order_loss(model, bt, tgt_t, tgt_d, geo, gen):
    """tgt_t / tgt_d [B,T] target deploy-tile / facing of the fielded slots (−1 elsewhere). A random prefix of a random
    order is placed (tokens always); loss on the next placement."""
    B, T = tgt_t.shape; P = bt['fsl'].shape[1]
    dev = tgt_t.device
    fval = bt['fval'] & ~bt['late'] if 'late' in bt else bt['fval']   # the operators (summon slots have no target here)
    nf = fval.sum(1)
    k = (torch.rand(B, device=dev, generator=gen) * nf.float()).floor().long()        # placed: 0 .. nf−1
    pri = torch.rand(B, P, device=dev, generator=gen).masked_fill(~fval, 2.0)
    rank = pri.argsort(1).argsort(1)
    pl = (rank < k[:, None]) & fval                                                  # [B,P] placed fielded pieces
    ft = gslot(tgt_t, bt['fsl'], -1); fd = gslot(tgt_d, bt['fsl'], 0)
    cur_t = sslot(bt['tok_t'], bt['fsl'], torch.where(pl, ft, gslot(bt['tok_t'], bt['fsl'], -1)))
    cur_d = sslot(bt['tok_d'], bt['fsl'], torch.where(pl, fd, gslot(bt['tok_d'], bt['fsl'], 0)))
    plog, llog, legal, remaining = model(bt, cur_t, cur_d, geo)
    remaining = remaining & fval; legal = legal & fval[:, :, None, None]
    lpp, lpl = step_logprobs(plog, llog, legal, remaining)
    tgt = (ft.clamp(min=0) * 4 + fd.clamp(min=0))
    lt = torch.gather(lpl, 2, tgt.unsqueeze(-1)).squeeze(-1)                          # [B,P]
    tlegal = torch.gather(legal.reshape(B, P, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
    rem = remaining & tlegal
    joint = (lpp + lt).masked_fill(~rem, -1e9)
    l_marg = -torch.logsumexp(joint, 1)
    l_cond = -(lt * rem.float()).sum(1) / rem.float().sum(1).clamp(min=1)
    ok = rem.any(1)
    loss = ((l_marg + model.cfg['beta'] * l_cond) * ok.float()).sum() / ok.float().sum().clamp(min=1)
    with torch.no_grad():   # metrics stay on the device (no sync per step); torch.stack(list(m.values())) to read them
        am = lpl.argmax(2); okf = ok.float(); nok = okf.sum().clamp(min=1)
        acc_tile = ((am // 4 == tgt // 4) & rem).float().sum() / rem.float().sum().clamp(min=1)
        acc_td = ((am == tgt) & rem).float().sum() / rem.float().sum().clamp(min=1)
        pick = lpp.masked_fill(~remaining, -1e9).argmax(1)
        jp = (am.gather(1, pick[:, None]).squeeze(1) == tgt.gather(1, pick[:, None]).squeeze(1)).float()
        m = dict(loss=loss.detach(), marg=(l_marg.detach() * okf).sum() / nok, cond=(l_cond.detach() * okf).sum() / nok,
                 acc_tile=acc_tile, acc_td=acc_td, acc_joint=(jp * okf).sum() / nok)
    return loss, m


def path_loss(model, bt, tgt_t, tgt_d, geo, gen=None):
    """The any-order loss on the prefixes a greedy decode of the target visits (2026-12-13, placement plan step 2): from
    the tokens alone, each step takes any_order_loss's terms (marginal over the next piece + β × the remaining pieces'
    conditionals) and then places the piece the model ranks first with its target tile (argmax of log p(piece) + log
    p(target | piece)). any_order_loss's random prefixes moved a generator tuned by RL (t2g2) off its own greedy path: trained
    on its own layouts, its greedy kept them in 30 % of the states (88 % before); this loss trains the steps greedy decoding
    takes. P forward passes per batch (one per fielded piece). Tested the same day: no better — trained on its own layouts
    (lr 1e-4, 3 epochs) the greedy kept them in 35 % of the states (any-order 29 %; any-order at lr 2e-6 still only 46 %): the
    greedy layouts sit among many near-ties that any update reshuffles, whatever the prefixes."""
    B, T = tgt_t.shape; P = bt['fsl'].shape[1]
    fval = bt['fval'] & ~bt['late'] if 'late' in bt else bt['fval']
    ar = torch.arange(B, device=tgt_t.device)
    ft = gslot(tgt_t, bt['fsl'], -1); fd = gslot(tgt_d, bt['fsl'], 0)
    tgt = (ft.clamp(min=0) * 4 + fd.clamp(min=0))
    cur_t = bt['tok_t'].clone(); cur_d = bt['tok_d'].clone()
    tot = torch.zeros((), device=tgt_t.device); cnt = torch.zeros((), device=tgt_t.device)
    sm = dict(marg=0., cond=0., acc_tile=0., acc_td=0., acc_joint=0.); nrem = torch.zeros((), device=tgt_t.device)
    hit_t = torch.zeros((), device=tgt_t.device); hit_td = torch.zeros((), device=tgt_t.device); hit_j = torch.zeros((), device=tgt_t.device)
    for _ in range(P):
        plog, llog, legal, remaining = model(bt, cur_t, cur_d, geo)
        remaining = remaining & fval
        if not remaining.any(): break
        lpp, lpl = step_logprobs(plog, llog, legal, remaining)
        lt = torch.gather(lpl, 2, tgt.unsqueeze(-1)).squeeze(-1)
        tlegal = torch.gather(legal.reshape(B, P, -1), 2, tgt.unsqueeze(-1)).squeeze(-1)
        rem = remaining & tlegal & (ft >= 0)
        ok = rem.any(1)
        joint = (lpp + lt).masked_fill(~rem, -1e9)
        l_marg = -torch.logsumexp(joint, 1)
        l_cond = -(lt * rem.float()).sum(1) / rem.float().sum(1).clamp(min=1)
        okf = ok.float()
        tot = tot + ((l_marg + model.cfg['beta'] * l_cond) * okf).sum(); cnt = cnt + okf.sum()
        with torch.no_grad():
            am = lpl.argmax(2)
            hit_t = hit_t + ((am // 4 == tgt // 4) & rem).float().sum(); hit_td = hit_td + ((am == tgt) & rem).float().sum(); nrem = nrem + rem.float().sum()
            pick_m = lpp.masked_fill(~remaining, -1e9).argmax(1)
            hit_j = hit_j + ((am.gather(1, pick_m[:, None]).squeeze(1) == tgt.gather(1, pick_m[:, None]).squeeze(1)).float() * okf).sum()
            sm['marg'] = sm['marg'] + (l_marg * okf).sum(); sm['cond'] = sm['cond'] + (l_cond * okf).sum()
            i = joint.detach().argmax(1)
            act = ok
            slot = torch.where(act, bt['fsl'][ar, i], torch.zeros_like(i))
            cur_t = cur_t.clone(); cur_d = cur_d.clone()
            cur_t[ar, slot] = torch.where(act, ft[ar, i], cur_t[ar, slot]); cur_d[ar, slot] = torch.where(act, fd[ar, i], cur_d[ar, slot])
            # a step with no placeable target (illegal target tile): place the rest of that row's pieces at their targets too
            stuck = remaining.any(1) & ~ok
            if stuck.any():
                for j in range(P):
                    sl = bt['fsl'][:, j]; m = stuck & remaining[:, j] & (ft[:, j] >= 0)
                    cur_t[ar, sl] = torch.where(m, ft[:, j], cur_t[ar, sl]); cur_d[ar, sl] = torch.where(m, fd[:, j], cur_d[ar, sl])
    loss = tot / cnt.clamp(min=1)
    n = cnt.clamp(min=1)
    m = dict(loss=loss.detach(), marg=(sm['marg'] / n).detach() if torch.is_tensor(sm['marg']) else torch.zeros(()), cond=(sm['cond'] / n).detach() if torch.is_tensor(sm['cond']) else torch.zeros(()),
             acc_tile=hit_t / nrem.clamp(min=1), acc_td=hit_td / nrem.clamp(min=1), acc_joint=hit_j / n)
    return loss, m


@torch.no_grad()
def decode(model, bt, geo, mode='greedy', temp=1.0, gen=None):
    """Place every fielded piece. Returns cur_t, cur_d [B,T] (deploy-tile index / facing; tokens included) and the
    log-probability of the generated sequence at temperature 1 [B]."""
    B, T = bt['tok_t'].shape; P = bt['fsl'].shape[1]
    cur_t = bt['tok_t'].clone(); cur_d = bt['tok_d'].clone()
    logp = torch.zeros(B, device=cur_t.device)
    for _ in range(P):
        plog, llog, legal, remaining = model(bt, cur_t, cur_d, geo)
        act = remaining.any(1)
        if not act.any(): break
        lpp, lpl = step_logprobs(plog, llog, legal, remaining)
        NT4 = lpl.shape[2]
        lm = legal.reshape(B, P, NT4)
        ar = torch.arange(B, device=cur_t.device)
        if mode == 'greedy':
            joint = (lpp[:, :, None] + lpl).masked_fill(~lm, -1e9).reshape(B, -1)
            a = joint.argmax(1); i = a // NT4; td = a % NT4
        else:
            pi = torch.softmax(plog.float().masked_fill(~remaining, -1e9) / temp, 1)
            pi = torch.where(act[:, None], pi, torch.ones_like(pi) / P)
            i = torch.multinomial(pi, 1, generator=gen).squeeze(1)
            ll = llog.float().reshape(B, P, NT4)[ar, i].masked_fill(~lm[ar, i], -1e9)
            pt = torch.softmax(ll / temp, 1)
            pt = torch.where(act[:, None], pt, torch.ones_like(pt) / NT4)
            td = torch.multinomial(pt, 1, generator=gen).squeeze(1)
        lp = lpp[ar, i] + lpl[ar, i, td]
        logp += torch.where(act, lp, torch.zeros_like(lp))
        slot = torch.where(act, bt['fsl'][ar, i], torch.zeros_like(i))
        newt = torch.where(act, td // 4, cur_t[ar, slot]); newd = torch.where(act, td % 4, cur_d[ar, slot])
        cur_t[ar, slot] = newt; cur_d[ar, slot] = newd
    return cur_t, cur_d, logp

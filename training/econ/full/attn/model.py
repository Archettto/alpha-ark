"""The attention economy net (DESIGN.md): token embeddings → pre-norm transformer → value head and a candidate scorer
with pointers and one cross-attention over the tokens. Inputs are the SH_TOK columns (stronghold-rs src/econ/tokens.rs)
and the existing candidate encoding (ct, cA, cB, cI, cY, cd)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

TI, TF, NTYPE = 12, 32, 5
NCHESS, NITEM, NBOND, NY, NCT = 313, 117, 27, 64, 16
# embedding sections (size = largest value + 1; value 0 = absent → the shared zero row)
SECS = [('chess', NCHESS), ('item', NITEM), ('bond', NBOND), ('boss', 12), ('pair', 12), ('round', 17), ('phase', 5),
        ('cell', 37), ('slot', 9), ('face', 5), ('where', 4), ('hcboss', 7), ('stage', 11), ('tilecnt', 121)]
# 'hcboss' (2026-12-06, stronghold-rs tokens.rs HIDDEN): the global token's column 5, the hidden core from the Hidden Core round
# on. It is the last section, so the rows before it keep their places: an older checkpoint loads with pad_emb (zero rows: the
# same outputs until training moves them).
# 'stage' + 'tilecnt' (2026-12-15, SH_MAP_FEAT=1, stronghold-rs tokens.rs STAGES / tile_counts), appended after 'hcboss' the same
# way: the global token's column 6 = the map (10 stages + 1; 0 unknown) and columns 7–11 = the special tiles on the deployable
# cells of the coming fight's field, one (kind, count) per column: (kind − 1) × 15 + min(count, 15) with kind 1 mire, 2 smog,
# 3 deepsea, 4 infection, 5 speedup, 6 duelGrass, 7 another special floor, 8 airflow (8 × 15 + 1 rows; the five columns share
# the section: a bag of the map's tile kinds). The same switch fills the unit token's float columns 23–31 (the special tile
# under a board operator: kind one-hot 23–29, airflow 30, its ATK change 31 = fproj columns 55–63), zeroed in an older net with
# ECON_ZERO_IN / zero_inputs.py.
STAGES = ['act3autochess_m01', 'act3autochess_m02', 'act3autochess_m03', 'act3autochess_m04', 'act3autochess_m05',
          'act3autochess_m06', 'act3autochess_m09', 'act3autochess_m10', 'act3autochess_m11', 'act3autochess_m12']
MAP_FEAT_FPROJ = list(range(1 * TF + 23, 1 * TF + 32))   # 55–63
# (token type, int column) → section
MAP = {(0, 1): 'boss', (0, 2): 'pair', (0, 3): 'round', (0, 4): 'phase',
       (1, 1): 'chess', (1, 2): 'item', (1, 3): 'item', (1, 4): 'item', (1, 5): 'cell', (1, 6): 'face',
       (1, 7): 'bond', (1, 8): 'bond', (1, 9): 'bond', (1, 10): 'bond', (1, 11): 'where',
       (2, 1): 'chess', (2, 2): 'item', (2, 5): 'slot', (2, 7): 'bond', (2, 8): 'bond', (2, 9): 'bond', (2, 10): 'bond',
       (3, 1): 'bond', (4, 1): 'item', (4, 11): 'where', (0, 5): 'hcboss', (0, 6): 'stage',
       (0, 7): 'tilecnt', (0, 8): 'tilecnt', (0, 9): 'tilecnt', (0, 10): 'tilecnt', (0, 11): 'tilecnt'}


# 联合模拟 (2026-12-16, stronghold-rs src/econ/team.rs): the acting seat's three teammates as of the last snapshot (round start /
# end), per step: units TM_N × TM_UNITS × TM_UI ints [chess vocab id, item 1, item 2, item 3, on board] and TM_N × TM_F floats
# (bond layers / active × 26, LP, alive, shop level, deploy count, band one-hot × 8). team=True adds the pathway: per teammate
# u = mean over its units of (E[chess] + Σ E[items] + onboard · tm_board) (the emb rows the candidate pointers use), s = tm_lin(f);
# the global token gets tm_proj(Σ (u + s)) before the encoder. tm_proj (weight and bias) and tm_board start at zero, so a net
# loaded from one without the pathway (pad_team) gives the same outputs until training moves them.
TM_N, TM_UNITS, TM_UI, TM_F = 3, 24, 5, 64


def pad_team(sd, m):
    """a state dict without the teammate tensors, for a team=True model m: m's own initial values added (tm_proj and tm_board
    zero, tm_lin its init; in place; returns sd); likewise SH_POOL_FEAT's pool_emb, ECON_LAYOUT_CHOICE's lay / lay_b0 and ECON_SWAP's
    swp / swa / swb / swp_b0"""
    if getattr(m, 'team', False):
        for k, v in m.state_dict().items():
            if k.startswith('tm_') and k not in sd: sd[k] = v.detach().clone()
    if getattr(m, 'pool', False) and 'pool_emb.weight' not in sd: sd['pool_emb.weight'] = m.pool_emb.weight.detach().clone()   # SH_POOL_FEAT's tensor, zero
    if getattr(m, 'lay_on', False):   # ECON_LAYOUT_CHOICE's tensors at their init (lay zero, lay_b0 LAY_B0)
        for k in ('lay.weight', 'lay.bias', 'lay_b0.b'):
            if k not in sd: sd[k] = m.state_dict()[k].detach().clone()
    if getattr(m, 'swap_on', False):   # ECON_SWAP's tensors at their init (all zero, swp_b0 LAY_B0)
        for k in ('swp.weight', 'swp.bias', 'swa.weight', 'swb.weight', 'swp_b0.b'):
            if k not in sd: sd[k] = m.state_dict()[k].detach().clone()
    return sd


# ECON_LAYOUT_CHOICE (engine/src/laychoice.rs): at a prep's end the net picks one of up to 6 layouts whose layers per bond differ —
# candidates of type T_LAYOUT (14, one of NCT's spare rows), candidate 0 the placement model's own. Each carries LAYF floats (sh_env
# ly.f16; per bond, minus candidate 0's: predicted, tried permanent and temporary battle layers, the prep end's and the next prep start's
# layers; then LP lost, leaks, totals, seconds, moved, is-0). lay=True adds lay (LAYF → d, zero at init) onto those candidates' q0 and
# lay_b0 (LAY_B0 at init) onto candidate 0's logit: with 6 candidates the net starts at ~87 % candidate 0 and the greedy choice is
# candidate 0, so a widened net plays as before. The two are registered last (after pool_emb). A step's ly rows come as b['ly'] (n × LAYF)
# with their positions in the flattened B × K candidates, b['lyk'].
T_LAYOUT, LAYF, LAY_B0 = 14, 26 * 5 + 14, 3.5
# ECON_SWAP (engine/src/swapchoice.rs): before the layout the net may put an operator of the 整备区 in the place of a fielded one —
# candidates of type T_SWAP (15, the last of NCT's rows), candidate 0 the lineup as it is. Each carries LAYF floats of its own meaning in
# the same ly / lyk (a step's candidates are all of one of the two types), and its pointers cp name the operator coming in and the one
# leaving. swap=True (with lay=True) adds swp (LAYF → d) + swa · h[in] + swb · h[out] onto q0, the pointers then go nowhere else, and swp_b0
# onto candidate 0's logit: swp, swa, swb start at zero and swp_b0 at LAY_B0, so a widened net's greedy choice is always candidate 0.
# Registered last, after lay_b0.
T_SWAP = 15


class Scalar(nn.Module):
    """one learnable scalar (its tensor: <name>.b)"""
    def __init__(self, v):
        super().__init__(); self.b = nn.Parameter(torch.tensor(float(v)))


# SH_POOL_FEAT (2026-12-16, stronghold-rs tokens.rs pool_feat): per token one more float, tp — for a unit token or a shop slot holding
# an operator, the copies of its base chess still in the shared pool as the seat can infer them (cap − teammates' copies at the last
# snapshot − its own copies) ÷ cap; 0 elsewhere. Every unit float column is taken, so it is not a TF column: pool=True adds the
# tensor pool_emb.weight (NTYPE × d, zero at init) and token t gets tp_t · pool_emb[type] after fproj (no symlog: tp ∈ [0, 1]). A net without
# pool_emb (pad_team adds it at zero) plays exactly as before; sh_env writes tp.f16 (tok.json "pool": 1).
def pad_opt_new(osd, m):
    """an Adam state dict saved before pool_emb existed, for model m that has it as its last parameter: m's extra parameter indices
    appended to the param group (their moments start empty, as a fresh parameter's; in place; returns osd)"""
    n = len(list(m.parameters()))
    g = osd['param_groups'][-1]; have = sum(len(x['params']) for x in osd['param_groups'])
    if have < n: g['params'] = list(g['params']) + list(range(have, n))
    return osd


def pad_emb(sd, m):
    """a state dict whose emb table predates the last sections: zero rows appended to m's size (in place; returns sd)"""
    w = sd.get('emb.weight')
    n = m.emb.weight.shape[0]
    if w is not None and w.shape[0] < n:
        sd['emb.weight'] = torch.cat([w, w.new_zeros(n - w.shape[0], w.shape[1])])
    return sd


def pad_adam(osd, idx, n):
    """an Adam state dict (optimizer.state_dict()) saved with a smaller emb table: the moments (exp_avg, exp_avg_sq, any 2-D
    state) of parameter index `idx` get zero rows up to n (in place; returns osd). The step count stays (shared per tensor)."""
    st = osd['state'].get(idx, {})
    for k, v in list(st.items()):
        if torch.is_tensor(v) and v.dim() == 2 and v.shape[0] < n:
            st[k] = torch.cat([v, v.new_zeros(n - v.shape[0], v.shape[1])])
    return osd


def symlog(x):
    return torch.sign(x) * torch.log1p(torch.abs(x))


class AttnNet(nn.Module):
    def __init__(self, d=128, layers=3, heads=4, ffn=512, dyn=92, team=False, pool=False, lay=False, swap=False):
        super().__init__()
        self.d, self.dyn, self.team, self.pool, self.lay_on, self.swap_on = d, dyn, team, pool, lay, swap
        assert lay or not swap, 'swap=True needs lay=True (the parameter order of a saved Adam state)'
        off, o = {}, 1
        for name, n in SECS: off[name] = o - 1; o += n - 1  # value v ≥ 1 of section s → row off[s] + v
        self.sec_off = off
        table = torch.full((NTYPE, TI), -1, dtype=torch.long)
        for (t, c), s in MAP.items(): table[t, c] = off[s]
        self.register_buffer('off', table, persistent=False)
        self.emb = nn.Embedding(o, d, padding_idx=0)
        self.temb = nn.Embedding(NTYPE, d)
        self.fproj = nn.Linear(NTYPE * TF, d)
        layer = nn.TransformerEncoderLayer(d, heads, ffn, dropout=0.0, batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.vhead = nn.Sequential(nn.Linear(2 * d + 1, 256), nn.GELU(), nn.Linear(256, 1))
        # candidates
        self.ctemb = nn.Embedding(NCT, d)
        self.yemb = nn.Embedding(NY, d)
        self.la, self.lb, self.li = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
        self.ldyn = nn.Linear(dyn, d)
        self.qmlp = nn.Sequential(nn.Linear(4 * d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.qln = nn.LayerNorm(d)
        self.xattn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1))
        if team:   # 联合模拟's teammate input (TM_*); exactly neutral at init
            self.tm_board = nn.Parameter(torch.zeros(d))
            self.tm_lin = nn.Linear(TM_F, d)
            self.tm_proj = nn.Linear(d, d)
            nn.init.zeros_(self.tm_proj.weight); nn.init.zeros_(self.tm_proj.bias)
        if pool:   # SH_POOL_FEAT's input (below); the last parameter (pad_opt_new), exactly neutral at init
            self.pool_emb = nn.Embedding(NTYPE, d); nn.init.zeros_(self.pool_emb.weight)   # a module of its own, registered last: its weight is the last parameter
        if lay:    # ECON_LAYOUT_CHOICE's input (above T_LAYOUT); after pool_emb, the last parameters
            self.lay = nn.Linear(LAYF, d); nn.init.zeros_(self.lay.weight); nn.init.zeros_(self.lay.bias)
            self.lay_b0 = Scalar(LAY_B0)   # a module of its own: a parameter on the root would come first in parameters() (before every submodule's) and shift a resumed Adam's slots
        if swap:   # ECON_SWAP's input (above T_SWAP); after lay_b0, the last parameters
            self.swp = nn.Linear(LAYF, d); self.swa, self.swb = nn.Linear(d, d, bias=False), nn.Linear(d, d, bias=False)
            for p in (self.swp.weight, self.swp.bias, self.swa.weight, self.swb.weight): nn.init.zeros_(p)
            self.swp_b0 = Scalar(LAY_B0)

    def tok_ids(self, ti):
        ty = ti[..., 0].long().clamp(0, NTYPE - 1)
        off = self.off[ty]  # B T TI
        v = ti.long()
        return torch.where((off >= 0) & (v > 0), off + v, torch.zeros_like(v)), ty

    def team_vec(self, tmu, tmf):
        """tmu B×TM_N×TM_UNITS×TM_UI (int), tmf B×TM_N×TM_F → the global token's addition B×d"""
        E = self.emb.weight
        c = tmu[..., 0].long(); um = (c > 0).to(E.dtype)
        row = lambda v, sec: F.embedding(torch.where(v > 0, v + self.sec_off[sec], torch.zeros_like(v)), E, padding_idx=0)
        v = row(c, 'chess') + sum(row(tmu[..., k].long(), 'item') for k in (1, 2, 3)) + tmu[..., 4].to(E.dtype)[..., None] * self.tm_board
        u = (v * um[..., None]).sum(2) / um.sum(2, keepdim=True).clamp(min=1)
        s = self.tm_lin(tmf.to(E.dtype))
        return self.tm_proj((u + s).sum(1))

    def encode(self, ti, tf, tmask, tmu=None, tmf=None, tp=None):
        """ti B×T×TI (int), tf B×T×TF, tmask B×T (True = a token), optionally the team input tmu / tmf (team=True) → token outputs
        B×T×d"""
        ids, ty = self.tok_ids(ti)
        x = self.emb(ids).sum(2) + self.temb(ty)
        oh = F.one_hot(ty, NTYPE).to(tf.dtype)
        x = x + self.fproj((oh[..., :, None] * symlog(tf)[..., None, :]).flatten(2))
        if self.pool and tp is not None:   # SH_POOL_FEAT: token t += p_t · pool_emb[type]
            x = x + tp.to(x.dtype)[..., None] * self.pool_emb(ty)
        if self.team and tmu is not None:
            x = torch.cat([x[:, :1] + self.team_vec(tmu, tmf)[:, None].to(x.dtype), x[:, 1:]], 1)
        h = self.enc(x, src_key_padding_mask=~tmask)
        return self.ln(h), ty

    def value(self, h, ty, tmask):
        g = h[:, 0]
        um = ((ty == 1) & tmask).to(h.dtype)
        n = um.sum(1, keepdim=True)
        u = (h * um[..., None]).sum(1) / n.clamp(min=1)
        return self.vhead(torch.cat([g, u, n / 10], 1))[:, 0]

    def logits(self, h, tmask, ct, cA, cB, cI, cY, cd, cp, cmask, ly=None, lyk=None):
        E = self.emb.weight
        ch = lambda v: F.embedding(torch.where(v > 0, v + self.sec_off['chess'], torch.zeros_like(v)), E, padding_idx=0)
        it = lambda v: F.embedding(torch.where(v > 0, v + self.sec_off['item'], torch.zeros_like(v)), E, padding_idx=0)
        q0 = self.ctemb(ct) + self.la(ch(cA)) + self.lb(ch(cB)) + self.li(it(cI)) + self.yemb(cY) + self.ldyn(symlog(cd))
        B, K = ct.shape
        if self.lay_on and ly is not None and ly.shape[0] > 0:   # ECON_LAYOUT_CHOICE: lay(symlog(features)) on the T_LAYOUT candidates
            xl = symlog(ly.to(q0.dtype)); add = self.lay(xl).to(q0.dtype)
            if self.swap_on:   # ECON_SWAP: the rows of T_SWAP candidates (the padding row's type is 0)
                sw = torch.cat([ct.reshape(B * K), ct.new_zeros(1)])[lyk] == T_SWAP
                p2 = torch.cat([cp.reshape(B * K, 2), cp.new_full((1, 2), -1)])[lyk]; bi = lyk.clamp(max=B * K - 1) // K
                hp = lambda s: h[bi, p2[:, s].clamp(min=0)] * (p2[:, s] >= 0)[:, None].to(h.dtype)
                add = torch.where(sw[:, None], (self.swp(xl) + self.swa(hp(0)) + self.swb(hp(1))).to(q0.dtype), add)
            # (row B·K is the trainer's padding, ECON_BUCKET: dropped)
            q0 = torch.cat([q0.reshape(B * K, self.d), q0.new_zeros(1, self.d)]).index_add(0, lyk, add)[:B * K].reshape(B, K, self.d)
        def ptr(p):
            ok = (p >= 0)
            hp = torch.gather(h, 1, p.clamp(min=0)[..., None].expand(B, K, self.d))
            return hp * ok[..., None].to(h.dtype)
        g = h[:, :1].expand(B, K, self.d)
        if self.swap_on: cp = torch.where((ct == T_SWAP)[..., None], torch.full_like(cp, -1), cp)   # ECON_SWAP: only through swa / swb
        q = self.qln(self.qmlp(torch.cat([q0, ptr(cp[..., 0]), ptr(cp[..., 1]), g], 2)))
        a, _ = self.xattn(q, h, h, key_padding_mask=~tmask, need_weights=False)
        lg = self.out(q + a)[..., 0]
        if self.lay_on:   # ECON_LAYOUT_CHOICE: lay_b0 on candidate 0 of a layout decision
            first = torch.zeros_like(lg); first[:, 0] = (ct[:, 0] == T_LAYOUT).to(lg.dtype)
            lg = lg + self.lay_b0.b.to(lg.dtype) * first
        if self.swap_on:   # ECON_SWAP: swp_b0 likewise
            first = torch.zeros_like(lg); first[:, 0] = (ct[:, 0] == T_SWAP).to(lg.dtype)
            lg = lg + self.swp_b0.b.to(lg.dtype) * first
        return lg.masked_fill(~cmask, -1e9)

    def forward(self, b):
        h, ty = self.encode(b['ti'], b['tf'], b['tmask'], b.get('tmu'), b.get('tmf'), b.get('tp'))
        v = self.value(h, ty, b['tmask'])
        lg = self.logits(h, b['tmask'], b['ct'], b['cA'], b['cB'], b['cI'], b['cY'], b['cd'], b['cp'], b['cmask'], b.get('ly'), b.get('lyk'))
        return lg, v

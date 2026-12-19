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
    zero, tm_lin its init; in place; returns sd)"""
    if getattr(m, 'team', False):
        for k, v in m.state_dict().items():
            if k.startswith('tm_') and k not in sd: sd[k] = v.detach().clone()
    if getattr(m, 'pool', False) and 'pool_emb.weight' not in sd: sd['pool_emb.weight'] = m.pool_emb.weight.detach().clone()   # SH_POOL_FEAT's tensor, zero
    return sd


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
    def __init__(self, d=128, layers=3, heads=4, ffn=512, dyn=92, team=False, pool=False):
        super().__init__()
        self.d, self.dyn, self.team, self.pool = d, dyn, team, pool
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

    def logits(self, h, tmask, ct, cA, cB, cI, cY, cd, cp, cmask):
        E = self.emb.weight
        ch = lambda v: F.embedding(torch.where(v > 0, v + self.sec_off['chess'], torch.zeros_like(v)), E, padding_idx=0)
        it = lambda v: F.embedding(torch.where(v > 0, v + self.sec_off['item'], torch.zeros_like(v)), E, padding_idx=0)
        q0 = self.ctemb(ct) + self.la(ch(cA)) + self.lb(ch(cB)) + self.li(it(cI)) + self.yemb(cY) + self.ldyn(symlog(cd))
        B, K = ct.shape
        def ptr(p):
            ok = (p >= 0)
            hp = torch.gather(h, 1, p.clamp(min=0)[..., None].expand(B, K, self.d))
            return hp * ok[..., None].to(h.dtype)
        g = h[:, :1].expand(B, K, self.d)
        q = self.qln(self.qmlp(torch.cat([q0, ptr(cp[..., 0]), ptr(cp[..., 1]), g], 2)))
        a, _ = self.xattn(q, h, h, key_padding_mask=~tmask, need_weights=False)
        lg = self.out(q + a)[..., 0]
        return lg.masked_fill(~cmask, -1e9)

    def forward(self, b):
        h, ty = self.encode(b['ti'], b['tf'], b['tmask'], b.get('tmu'), b.get('tmf'), b.get('tp'))
        v = self.value(h, ty, b['tmask'])
        lg = self.logits(h, b['tmask'], b['ct'], b['cA'], b['cB'], b['cI'], b['cY'], b['cd'], b['cp'], b['cmask'])
        return lg, v

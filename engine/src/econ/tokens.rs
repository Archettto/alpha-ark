//! SH_TOK=1: the attention net's input (stronghold-rl econ/full/attn/DESIGN.md): per decision a set of tokens — one
//! global, one per operator (board, hand, overflow), one per shop slot, one per main bond, one per item card — and per
//! candidate up to two pointers into that set. Written next to the usual step files (sh_env: tn.u8, ti.i16, tf.f16,
//! cp.i16, lg.f32); reading the game state only (no RNG, no state change), so the games are the same with or without it.
//!
//! Int columns (TI), by token type:
//!   0 type: 0 global, 1 unit, 2 shop, 3 bond, 4 item card
//!   1 id: global boss family + 1 · unit / shop chess vocab index (1-based) · bond index + 1 (BONDS order) · item vocab index
//!   2 global leader pair + 1 (11 = other) · unit item 1 · shop item vocab index (item slots)
//!   3 global round · unit item 2
//!   4 global phase (1 econ, 2 offer, 3 card, 4 diy) · unit item 3
//!   5 global hidden core + 1 from the Hidden Core round on (HIDDEN order; 0 before) · unit board cell 1 + (r − 9) × 9 + (c − 2)
//!     (0 off the board) · shop slot + 1
//!   6 unit facing (1 up, 2 right, 3 down, 4 left; 0 none)
//!   7–10 unit / shop chess: its bonds + 1 (BONDS order, morph-granted included for units; up to 4)
//!   11 unit / item card: where (1 board, 2 hand, 3 overflow / temp)
//! Float columns (TF): see the fill functions (`gl`, `unit`, `shop`, `bond`, `item`).
use super::cands::{lg, Act, Cand, Ctx, BONDS};
use super::encode::St;
use super::tabs::Tabs;
use crate::data::CId;
use crate::game::*;

pub const TI: usize = 12;
pub const TF: usize = 32;
pub const TY_GLOBAL: i16 = 0;
pub const TY_UNIT: i16 = 1;
pub const TY_SHOP: i16 = 2;
pub const TY_BOND: i16 = 3;
pub const TY_ITEM: i16 = 4;
const BOSSES: [&str; 10] = ["boss_1", "boss_2", "boss_3", "boss_4", "boss_6", "boss_7", "boss_11", "boss_12", "boss_13", "boss_17"];
/// the hidden cores (mode hiddenBossWeights): 胄 铳 管 械 茧 鳍
const HIDDEN: [&str; 6] = ["boss_8", "boss_9", "boss_10", "boss_14", "boss_15", "boss_16"];
const LEADER_PAIRS: [&str; 10] = ["1000/25", "1100/60", "700/50", "500/50", "1030/20", "800/40", "600/30", "800/30", "1000/10", "1200/30"];
const RULE_LEVEL: [f64; 16] = [1.0, 1.0, 2.0, 2.0, 3.0, 3.0, 4.0, 4.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0];

/// SH_TOK == "1"
pub fn on() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("SH_TOK").ok().as_deref() == Some("1")) }

/// one decision's tokens (n = i.len() / TI) and per candidate two pointers (token index, −1 none)
#[derive(Clone, Debug, Default)]
pub struct Toks { pub i: Vec<i16>, pub f: Vec<f32>, pub ptr: Vec<[i16; 2]> }
impl Toks {
    pub fn n(&self) -> usize { self.i.len() / TI }
    fn push(&mut self) -> (usize, usize) { let t = self.n(); self.i.extend_from_slice(&[0; TI]); self.f.extend_from_slice(&[0.0; TF]); (t * TI, t * TF) }
}

fn dir_code(d: Option<Dir>) -> i16 { match d { Some(Dir::Up) => 1, Some(Dir::Right) => 2, Some(Dir::Down) => 3, Some(Dir::Left) => 4, None => 0 } }
fn bond_code(b: &str) -> i16 { BONDS.iter().position(|x| *x == b).map(|i| i as i16 + 1).unwrap_or(0) }
fn z(x: f64) -> f64 { if x.is_finite() { x } else { 0.0 } }

impl<'d> Game<'d> {
    /// the tokens of the decision now (`cands` as enumerated, `phase` econ / offer / card / diy, `score` the prep's last
    /// lineup score as encodeExtra takes it)
    pub fn tokens(&mut self, tabs: &Tabs, ctx: &Ctx, st: &St, phase: &str, score: Option<(f64, f64, f64, f64)>, cands: &[Cand]) -> Toks {
        let d = self.d;
        let n = d.chess.len();
        let mut tk = Toks::default();
        // owned copies per base (gfexec view: board + hand + overflow chess)
        let pieces = self.all_chess();
        let mut normal = vec![0i64; n]; let mut elite = vec![false; n]; let mut healers = 0i64;
        for &u in &pieces {
            let id = self.piece(u).unwrap().id; let b = d.base_chess(id) as usize;
            if d.ch(id).is_golden { elite[b] = true; } else { normal[b] += 1; }
            if d.ch(id).profession == "MEDIC" { healers += 1; }
        }
        let mut board_bases = vec![0i64; n];
        for (_, p) in &self.board.v { if p.kind == Kind::Chess { board_bases[d.base_chess(p.id) as usize] += 1; } }
        let hand_free = self.hand.iter().filter(|x| x.is_none()).count() as f64;
        let r = self.round;
        // ---- global
        {
            let (oi, of) = tk.push();
            fn fam(b: &str) -> &str { match b { "boss_8" => "boss_1", "boss_9" => "boss_2", "boss_10" => "boss_3", "boss_14" => "boss_11", "boss_15" => "boss_12", "boss_16" => "boss_13", x => x } }
            tk.i[oi] = TY_GLOBAL;
            tk.i[oi + 1] = self.boss_id.as_deref().and_then(|b| BOSSES.iter().position(|x| *x == fam(b))).map(|i| i as i16 + 1).unwrap_or(0);
            tk.i[oi + 2] = LEADER_PAIRS.iter().position(|x| *x == ctx.pair).map(|i| i as i16 + 1).unwrap_or(11);
            tk.i[oi + 3] = r.clamp(0, 16) as i16;
            tk.i[oi + 4] = match phase { "econ" => 1, "offer" => 2, "card" => 3, "diy" => 4, _ => 0 };
            // the hidden core (HIDDEN order + 1) from the Hidden Core round on: the game shows it at that round's prep (since
            // 2026-12-06); 0 before. A net without the 'hcboss' section (stronghold-rl attn/model.py) does not read the column.
            tk.i[oi + 5] = if d.hidden_round().map(|h| r >= h).unwrap_or(false) { self.setup.hidden_boss_id.as_deref().and_then(|b| HIDDEN.iter().position(|x| *x == b)).map(|i| i as i16 + 1).unwrap_or(0) } else { 0 };
            let up = crate::jsmath::max(0.0, self.shop.upgrade_price);
            let (t, dm, sv, pn) = score.unwrap_or((0.0, 0.0, 0.0, 0.0));
            let mut items_on = 0usize; for (_, p) in &self.board.v { if p.kind == Kind::Chess { items_on += p.items.len(); } }
            let temp_chess = self.temp.iter().skip(TEMP_SIZE).flatten().filter(|p| p.kind == Kind::Chess).count();
            let g = [r as f64 / 14.0, self.funds / 20.0, self.lp / 40.0, self.shop.level as f64 / 6.0, up / 15.0, self.shop.free_refreshes as f64 / 3.0,
                st.refreshes as f64 / 16.0, st.buys as f64 / 10.0, st.sells as f64 / 3.0, hand_free / 10.0, self.deploy_cap() as f64 / 10.0, healers as f64 / 3.0,
                pieces.len() as f64 / 18.0, if self.funds >= up { 1.0 } else { 0.0 }, RULE_LEVEL[(r.clamp(0, 15)) as usize] / 6.0, st.steps as f64 / 40.0,
                self.deploy_count() as f64 / crate::jsmath::max(1.0, self.deploy_cap() as f64), self.offers.len() as f64 / 2.0,
                z(t) / 50.0, z(dm) / 50.0, z(sv) / 10.0, z(pn) / 5.0, self.bounties.len() as f64 / 3.0, items_on as f64 / 10.0,
                if self.shop.frozen { 1.0 } else { 0.0 }, self.item_cards().len() as f64 / 6.0, temp_chess as f64 / 5.0,
                if self.shop.level < d.max_shop_level() { 1.0 } else { 0.0 }, self.econ_links.len() as f64 / 3.0, 1.0];
            for (k, x) in g.iter().enumerate() { tk.f[of + k] = *x as f32; }
        }
        // ---- units: board (top row first, then column), hand, overflow
        let mut uid_tok: Vec<(u32, i16)> = vec![];
        let mut units: Vec<(Piece, i16, Option<Key>)> = vec![];
        for k in self.board.order() { let p = self.board.get(k).unwrap(); if p.kind == Kind::Chess { units.push((p.clone(), 1, Some(k))); } }
        for p in self.hand.iter().flatten() { if p.kind == Kind::Chess { units.push((p.clone(), 2, None)); } }
        for p in self.temp.iter().skip(TEMP_SIZE).flatten() { if p.kind == Kind::Chess { units.push((p.clone(), 3, None)); } }
        let link_src: Vec<u32> = self.econ_links.iter().map(|x| x.0).collect();
        let link_tgt: Vec<u32> = self.econ_links.iter().map(|x| x.1).collect();
        for (p, wh, key) in &units {
            let id = p.id; let b = d.base_chess(id) as usize; let rec = d.ch(id);
            let items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
            let (oi, of) = tk.push();
            uid_tok.push((p.uid, (oi / TI) as i16));
            tk.i[oi] = TY_UNIT;
            tk.i[oi + 1] = tabs.vocab.chess_idx[id as usize] as i16;
            for (j, it) in items.iter().take(3).enumerate() { tk.i[oi + 2 + j] = tabs.vocab.item_idx[*it as usize] as i16; }
            if let Some((kr, kc)) = key { if in_field(*kr, *kc) { tk.i[oi + 5] = (1 + (kr - FIELD_R0) * 9 + (kc - FIELD_C0)) as i16; } }
            tk.i[oi + 6] = if *wh == 1 { dir_code(p.dir) } else { 0 };
            let bl = self.piece_bonds_c(id, &items, None);
            for (j, bd) in bl.iter().take(4).enumerate() { tk.i[oi + 7 + j] = bond_code(&d.bond(*bd).id); }
            tk.i[oi + 11] = *wh;
            let sp = self.sell_price_of(p);
            let mc = d.merge_count(b as CId).max(1) as f64;
            let free = d.equip_slots(id) as f64 - items.len() as f64;
            let fv = [if rec.is_golden { 1.0 } else { 0.0 }, d.chess_tier(id) as f64 / 6.0, normal[b] as f64 / 2.0, if elite[b] { 1.0 } else { 0.0 },
                if rec.profession == "MEDIC" { 1.0 } else { 0.0 }, items.len() as f64 / 2.0, (r - p.bought_round) as f64 / 14.0,
                if self.banned_chess.contains(&(b as CId)) { 1.0 } else { 0.0 }, z(sp) / 6.0, lg(tabs.t0(&self.tab_key(id), &ctx.pair)),
                if rec.is_diy { 1.0 } else { 0.0 }, free / 3.0, normal[b] as f64 / mc, board_bases[b] as f64 / 2.0,
                if *wh == 1 { 1.0 } else { 0.0 }, if *wh == 2 { 1.0 } else { 0.0 }, if *wh == 3 { 1.0 } else { 0.0 },
                if link_src.contains(&p.uid) { 1.0 } else { 0.0 }, if link_tgt.contains(&p.uid) { 1.0 } else { 0.0 },
                key.map(|k| (k.0 - FIELD_R0) as f64 / 3.0).unwrap_or(0.0), key.map(|k| (k.1 - FIELD_C0) as f64 / 8.0).unwrap_or(0.0), 1.0];
            for (k, x) in fv.iter().enumerate() { tk.f[of + k] = *x as f32; }
        }
        // ---- shop slots (sold and empty slots too: the slot's state is the information)
        let mut shop_tok = [-1i16; 8];
        for k in 0..self.shop.slots.len().min(8) {
            let s = self.shop.slots[k].clone();
            let (oi, of) = tk.push();
            shop_tok[k] = (oi / TI) as i16;
            tk.i[oi] = TY_SHOP; tk.i[oi + 5] = k as i16 + 1;
            let s = match s { Some(s) => s, None => { tk.f[of + 15] = 1.0; continue } };
            let price = self.price_of(&s);
            let mut fv = [0f64; 16];
            fv[2] = price / 5.0; fv[3] = if price <= self.funds { 1.0 } else { 0.0 }; fv[4] = if s.frozen { 1.0 } else { 0.0 }; fv[5] = if s.sold { 1.0 } else { 0.0 };
            if s.kind == Kind::Chess {
                let b = d.base_chess(s.id) as usize; let rec = d.ch(s.id);
                tk.i[oi + 1] = tabs.vocab.chess_idx[s.id as usize] as i16;
                for (j, bd) in rec.bonds.iter().take(4).enumerate() { tk.i[oi + 7 + j] = bond_code(&d.bond(*bd).id); }
                let t = d.chess_tier(s.id) as f64;
                fv[0] = 1.0; fv[6] = t / 6.0; fv[7] = normal[b] as f64 / 2.0; fv[8] = if elite[b] { 1.0 } else { 0.0 };
                fv[9] = if rec.profession == "MEDIC" { 1.0 } else { 0.0 }; fv[10] = if self.completes_chess_merge(s.id) { 1.0 } else { 0.0 };
                fv[11] = lg(tabs.t0(&self.tab_key(s.id), &ctx.pair)); fv[12] = if self.banned_chess.contains(&(b as CId)) { 1.0 } else { 0.0 };
                // gfexec slotScore / 40 (RULE_W, no plan)
                let owned = elite[b] || normal[b] > 0;
                let mut sc = 3.0 * t;
                if !elite[b] { if (normal[b] + 1) as f64 >= d.merge_count(b as CId) as f64 { sc += 26.0; } else if normal[b] >= 1 { sc += 3.0; } } else { sc -= 20.0; }
                if rec.profession == "MEDIC" { sc += if healers >= 1 { -25.0 } else if r >= 3 { 8.0 } else { 0.0 }; }
                for bd in &rec.bonds { if let Some(st2) = self.bonds[*bd as usize] { if st2.count > 0.0 && !owned { sc += 3.0; } } }
                fv[13] = sc / 40.0;
            } else { tk.i[oi + 2] = tabs.vocab.item_idx[s.id as usize] as i16; fv[1] = 1.0; }
            fv[14] = 1.0;
            for (j, x) in fv.iter().enumerate() { tk.f[of + j] = *x as f32; }
        }
        // ---- main bonds: state now, greyed (mode-disabled), the share of their operators still in the pool
        let off: Vec<u8> = self.disabled_bonds.iter().chain(self.static_inactive_bonds.iter()).copied().collect();
        let mut tot = [0f64; 26]; let mut live = [0f64; 26];
        for &id in &d.visible_chess {
            let rec = d.ch(id);
            if rec.is_golden { continue; }
            let in_pool = self.pool.has(id);
            for bn in &rec.bond_names { if let Some(i) = BONDS.iter().position(|x| x == bn) { tot[i] += 1.0; if in_pool { live[i] += 1.0; } } }
        }
        for (i, bn) in BONDS.iter().enumerate() {
            let (oi, of) = tk.push();
            tk.i[oi] = TY_BOND; tk.i[oi + 1] = i as i16 + 1;
            let bid = d.bid(bn);
            let s = bid.and_then(|b| self.bonds[b as usize]);
            let (count, active, tier, layers) = s.map(|s| (s.count, s.active, s.tier as f64, s.layers)).unwrap_or((0.0, false, 0.0, 0.0));
            let th: Vec<f64> = bid.map(|b| d.bond(b).thresholds.clone()).unwrap_or_default();
            let next = th.iter().copied().find(|&x| count < x);
            let fv = [count / 6.0, if active { 1.0 } else { 0.0 }, tier / 2.0, crate::jsmath::min(3.0, z(layers) / 100.0),
                if bid.map(|b| off.contains(&b)).unwrap_or(false) { 1.0 } else { 0.0 }, if tot[i] != 0.0 { live[i] / tot[i] } else { 0.0 },
                th.first().copied().unwrap_or(0.0) / 6.0, next.map(|x| (x - count) / 6.0).unwrap_or(0.0), if next.is_none() && !th.is_empty() { 1.0 } else { 0.0 },
                if s.is_none() { 1.0 } else { 0.0 }, 1.0];
            for (k, x) in fv.iter().enumerate() { tk.f[of + k] = *x as f32; }
        }
        // ---- item cards (hand, then the equipment row)
        let mut item_tok: Vec<(u32, i16)> = vec![];
        let cards: Vec<(Piece, i16)> = self.hand.iter().flatten().filter(|p| p.kind == Kind::Item).map(|p| (p.clone(), 2)).chain(self.temp.iter().flatten().filter(|p| p.kind == Kind::Item).map(|p| (p.clone(), 3))).collect();
        for (p, wh) in &cards {
            let rec = d.it(p.id);
            let (oi, of) = tk.push();
            item_tok.push((p.uid, (oi / TI) as i16));
            tk.i[oi] = TY_ITEM; tk.i[oi + 1] = tabs.vocab.item_idx[p.id as usize] as i16; tk.i[oi + 11] = *wh;
            let consume = rec.kind.as_deref().map(|k| k.starts_with("consume_on_equip")).unwrap_or(false);
            let fv = [if rec.item_type == "EQUIP" { 1.0 } else { 0.0 }, if consume { 1.0 } else { 0.0 }, if rec.is_golden { 1.0 } else { 0.0 },
                rec.tier.unwrap_or(1) as f64 / 6.0, z(self.sell_price_of(p)) / 6.0, if *wh == 3 { 1.0 } else { 0.0 }, 1.0];
            for (k, x) in fv.iter().enumerate() { tk.f[of + k] = *x as f32; }
        }
        // ---- candidate pointers
        let ut = |u: u32| uid_tok.iter().find(|x| x.0 == u).map(|x| x.1).unwrap_or(-1);
        let it = |u: u32| item_tok.iter().find(|x| x.0 == u).map(|x| x.1).unwrap_or(-1);
        for c in cands {
            tk.ptr.push(match c.act {
                Act::Buy(i) => [shop_tok.get(i).copied().unwrap_or(-1), -1],
                Act::Sell(u) => { let t = ut(u); if t >= 0 { [t, -1] } else { [it(u), -1] } }
                Act::Field(u) | Act::Bench(u) => [ut(u), -1],
                Act::Link(s, t) => [ut(s), ut(t)],
                Act::Equip(i, t) => [ut(t), it(i)],
                _ => [-1, -1],
            });
        }
        tk
    }
}

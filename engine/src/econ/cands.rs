//! stronghold-rl/econ/full/cands.mjs: candidate actions, their features, apply, encodeExtra / encodeBans, autoLinks /
//! placeLinks — and GarrisonFarm gfexec.mjs encode (the main observation).
use super::gains::{Gains, Link};
use super::tabs::Tabs;
use crate::data::{BId, CId, Data};
use crate::game::*;
use serde_json::{json, Value};

pub const T_END: u8 = 0; pub const T_BUY: u8 = 1; pub const T_SELL: u8 = 2; pub const T_REFRESH: u8 = 3; pub const T_LEVEL: u8 = 4; pub const T_FREEZE: u8 = 5;
pub const T_FIELD: u8 = 6; pub const T_BENCH: u8 = 7; pub const T_EQUIP: u8 = 8; pub const T_OFFER: u8 = 9; pub const T_CARD: u8 = 10; pub const T_LINK: u8 = 11;
/// ECON_CMD_CAND=1: use the strategy's command (cands.mjs T.CMD = TYPES.length + 1, after 选择自编's T_DIY = 12); a net needs
/// 14 type rows (rl/widen_cmd.py)
pub const T_CMD: u8 = 13;
/// ECON_LAYOUT_CHOICE (crate::laychoice): one of the layouts after the placement model's (candidate 0: its own); the
/// layout's features go in Toks.ly, not in the dyn columns. The attention nets carry 16 type rows (model.py NCT)
pub const T_LAYOUT: u8 = 14;
/// ECON_SWAP (crate::swapchoice): the lineup as it is (candidate 0, Act::Stay) or one 整备区 operator in the place of a fielded one, its features in
/// Toks.ly likewise. The last of the 16 type rows
pub const T_SWAP: u8 = 15;
pub const BONDS: [&str; 26] = ["yanShip", "sargonShip", "victoriaShip", "kjeragShip", "egirShip", "siracusaShip", "kazimierzShip", "ursusShip", "iberiaShip", "lethaniaShip", "preciShip", "swiftShip", "skillfulShip", "steadShip", "deputShip", "visiShip", "miraShip", "investShip", "raidShip", "indomShip", "maniShip", "emptyShip", "soloShip", "suntShip", "docShip", "arcaneShip"];
pub const PIECE_DYN: usize = 8;
/// the dyn width the vocab files, the 选择自编 table and every unwidened net have (cands.mjs DYN_BASE)
pub const DYN: usize = 48;
/// ECON_MORPHFEAT=1 (stronghold-rl 2c80d6d): 变形同构体 columns appended after the 48 (cands.mjs MORPH_DYN, layout at
/// morph_equip / morph_piece); a net widened by rl/widen_morph.py reads them
pub const MORPH_DYN: usize = 44;
pub const MORPH_OFF: usize = DYN;
const MP_A: usize = MORPH_OFF + 38;
const MP_B: usize = MORPH_OFF + 41;
/// Cand.dy capacity; the width in use (written to cd.f16, read by the net) is dyn_w()
pub const DYN_MAX: usize = DYN + MORPH_DYN;
pub type Dy = [f32; DYN_MAX];
/// ECON_NO_ITEM_SELL == "1": no sell candidates for bench items (the game never sells an item)
pub fn no_item_sell() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_NO_ITEM_SELL").ok().as_deref() == Some("1")) }
/// ECON_OFFER_WAIT == "1": a reward offer whose open slots all wait for room (a full 整备区 for operators, a full
/// equipment row for items) is kept, as the game keeps it until the prep ends: the seat plays econ decisions (sell,
/// field, equip …) and the offer is back as soon as a slot frees; ending the prep with it pending lets it expire.
/// Off: the offer is dropped at once (its only candidate is skipOffer; ~2 % of games lost a tier-5/6 reward that way)
pub fn offer_wait() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_OFFER_WAIT").ok().as_deref() == Some("1")) }
/// SH_OFFER_LOCK == "1" (2026-12-14, from a comparison with official-game matches): a reward offer waiting for room (ECON_OFFER_WAIT)
/// keeps the shop bar, as in the real game — no buy, refresh, shop level or freeze until it is taken or the prep ends (only
/// selling, fielding, benching, equipping … stay). Off: the shop stays usable while the offer waits (in the official game those buys were
/// skipped and only the sells ran: the lineup shrank). The offer itself never had a skip candidate while a slot can land.
pub fn offer_lock() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("SH_OFFER_LOCK").ok().as_deref() == Some("1")) }
/// ECON_ITEM_DESTROY == "1" (2026-12-12, the real game's 销毁): a destroy candidate (items.js destroy, Game::destroy_item)
/// for each unequipped item in the 整备区 or the equipment row (not the overflow queue). Encoded as the old item-sell candidate
/// (T_SELL with the item, no price), which the net has an embedding for.
pub fn item_destroy() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_ITEM_DESTROY").ok().as_deref() == Some("1")) }
/// ECON_MERGE_FEAT == "1" (2026-12-12, the net held 拟态物质 for rounds without using it): the tokens say when a
/// 拟态物质-like item (use_equip_reward_same_tier: a target with ≥ 2 normal copies gets one more) would complete a merge — the item
/// card's float column 7 and each such operator's unit column 22, both unused before (tokens.rs), so a net with those input
/// weights zeroed (attn/zero_inputs.py, ppo_attn ECON_ZERO_IN) is unchanged.
pub fn merge_feat() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_MERGE_FEAT").ok().as_deref() == Some("1")) }
/// ECON_OFFER_FEAT == "1" (2026-12-12): the global token's float columns 30 / 31 (unused before) say what a reward offer waiting
/// for room (ECON_OFFER_WAIT, an econ decision with the first offer blocked) holds: its best open slot's tier / 6, and 1 when an
/// open operator slot would complete a merge. 0 otherwise.
pub fn offer_feat() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_OFFER_FEAT").ok().as_deref() == Some("1")) }
/// T_CMD requires the command action embedding in the policy.
pub fn cmd_cand() -> bool { if crate::curriculum::enabled() { return true; } static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_CMD_CAND").ok().as_deref() == Some("1")) }
/// ECON_NO_LINK == "1" (2026-12-29): no T_LINK candidates (whom a 华法琳 / 阿米娅 … faces). With layer plans (ECON_LAYOUT_CHOICE + ECON_LAYOUT_PLACE) the
/// chosen plan and the placement model decide it at the prep's end; the links stay an input of the net, set by auto_links. Nets with layer plans need it
/// (prepfin::SWITCHES). Off (default): offered, as to every net before them.
pub fn no_link() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_NO_LINK").ok().as_deref() == Some("1")) }
/// SH_EQUIP_BAN (2026-12-15; env.sh bans 投机骰子 for every operator since 2026-12-23, before that analysis only): a comma list
/// of `item:chess` id prefixes (e.g. `chess_item_3_14:chess_char_5_11`); no equip candidate puts a matching item on a matching
/// operator. Unset (the default): no change.
pub fn equip_ban() -> &'static [(String, String)] {
    static M: std::sync::OnceLock<Vec<(String, String)>> = std::sync::OnceLock::new();
    M.get_or_init(|| std::env::var("SH_EQUIP_BAN").ok().map(|s| s.split(',').filter_map(|x| x.split_once(':').map(|(a, b)| (a.trim().to_string(), b.trim().to_string()))).collect()).unwrap_or_default())
}
/// ECON_MORPHFEAT == "1"
pub fn morph_on() -> bool { static M: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *M.get_or_init(|| std::env::var("ECON_MORPHFEAT").ok().as_deref() == Some("1")) }
/// cands.mjs DYN: 48, or 92 with ECON_MORPHFEAT=1
pub fn dyn_w() -> usize { if morph_on() { DYN_MAX } else { DYN } }
pub const MISC: usize = 2 * PIECE_DYN + 26;
const LEADER_PAIRS: [&str; 10] = ["1000/25", "1100/60", "700/50", "500/50", "1030/20", "800/40", "600/30", "800/30", "1000/10", "1200/30"];

#[derive(Clone, Debug, PartialEq)]
pub enum Act { End, SkipOffer, Refresh, Level, Freeze, Buy(usize), Sell(u32), Offer(usize), Equip(u32, u32), Link(u32, u32), Bench(u32), Field(u32), Card(usize), Destroy(u32),
    /// 选择自编 (crate::diy): bring candidate (tier index, candidate index) of the table / stop bringing this tier
    Diy(usize, usize), DiyStop,
    /// Released action for 小贾斯汀. It cannot fire a different command after a draft.
    Command,
    /// Bind decisions to an effect id. A dice draft can invalidate an action.
    CommandAt(String, crate::command::Target),
    /// Draft id prevents a stale policy action from consuming a later choice.
    CommandDraft(String, usize),
    /// ECON_LAYOUT_CHOICE: layout k of crate::laychoice's list (0: the placement model's); laychoice applies it, apply_cand does not
    Layout(usize),
    /// ECON_SWAP: the 整备区 operator .0 in the place of the fielded operator .1, or the lineup as it is; swapchoice applies them, apply_cand does not
    Swap(u32, u32), Stay }
impl Act {
    pub(crate) fn command(effect: &str, target: crate::command::Target) -> Self {
        if effect == crate::command::FUND && target == crate::command::Target::None {
            Self::Command
        } else {
            Self::CommandAt(effect.to_owned(), target)
        }
    }
    pub fn kind(&self) -> &'static str {
        match self { Act::End => "end", Act::SkipOffer => "skipOffer", Act::Refresh => "refresh", Act::Level => "level", Act::Freeze => "freeze", Act::Buy(_) => "buy", Act::Sell(_) => "sell", Act::Offer(_) => "offer", Act::Equip(..) => "equip", Act::Link(..) => "link", Act::Bench(_) => "bench", Act::Field(_) => "field", Act::Card(_) => "card", Act::Destroy(_) => "destroy", Act::Diy(..) => "diy", Act::DiyStop => "diyStop", Act::Command | Act::CommandAt(..) => "command", Act::CommandDraft(..) => "commandDraft", Act::Layout(_) => "layout", Act::Swap(..) => "swap", Act::Stay => "stay" }
    }
    pub fn json(&self) -> String {
        match self {
            Act::CommandAt(e,t) => json!({"kind":"command","effectId":e,"target":t.json()}).to_string(),
            Act::CommandDraft(id, i) => json!({"kind": self.kind(), "id": id, "idx": i}).to_string(),
            Act::Buy(i) | Act::Offer(i) | Act::Card(i) | Act::Layout(i) => json!({"kind": self.kind(), "idx": i}).to_string(),
            Act::Swap(h, b) => json!({"kind": "swap", "in": h, "out": b}).to_string(),
            Act::Sell(u) | Act::Bench(u) | Act::Field(u) | Act::Destroy(u) => json!({"kind": self.kind(), "uid": u}).to_string(),
            Act::Equip(i, t) => json!({"kind": "equip", "item": i, "target": t}).to_string(),
            Act::Link(s, t) => json!({"kind": "link", "source": s, "target": t}).to_string(),
            _ => json!({"kind": self.kind()}).to_string(),
        }
    }
}
#[derive(Clone, Debug)]
pub struct Cand { pub t: u8, pub a: u16, pub b: u16, pub i: u16, pub y: u8, pub dy: Dy, pub act: Act }
fn cand(t: u8, act: Act) -> Cand { Cand { t, a: 0, b: 0, i: 0, y: 0, dy: [0.0; DYN_MAX], act } }
impl Cand {
    /// the dyn features in use (dyn_w() wide)
    pub fn dyv(&self) -> &[f32] { &self.dy[..dyn_w()] }
}
/// ECON_MORPHFEAT: per-enumerate cache (cands.mjs `mc`): the greyed set, the bonds now
#[derive(Default)]
struct MorphCache { off: Option<Vec<bool>>, now: Option<Vec<Option<BondState>>> }

pub struct Ctx { pub normal: Vec<i64>, pub elite: Vec<bool>, pub owned: Vec<bool>, pub board_bases: Vec<i64>, pub pair: String }

/// lg(x) = Math.log1p(Math.max(0, x) / 100) / 3
pub fn lg(x: f64) -> f64 { crate::jsmath::log1p(crate::jsmath::max(0.0, x) / 100.0) / 3.0 }
/// hashY: FNV-1a over UTF-16 code units → 1 + h % 63
// Dense hash is retained for old checkpoints. Numeric ids distinguish collisions.
fn effect_number(effect:&str)->f32 {effect.rsplit('_').next().and_then(|v|v.parse::<f32>().ok()).unwrap_or_default()/256.}
pub fn hash_y(s: &str) -> u8 { let mut h: u32 = 2166136261; for ch in s.encode_utf16() { h ^= ch as u32; h = h.wrapping_mul(16777619); } (1 + (h % 63)) as u8 }

pub struct EnumExtra<'a> { pub froze: bool, pub fielded: &'a [u32], pub benched: &'a [u32], pub linked: &'a [u32] }

impl<'d> Game<'d> {
    /// cands.mjs context(m, ps)
    pub fn cctx(&self, tabs: &Tabs) -> Ctx {
        let n = self.d.chess.len();
        let mut c = Ctx { normal: vec![0; n], elite: vec![false; n], owned: vec![false; n], board_bases: vec![0; n], pair: String::new() };
        for uid in self.all_chess() { let p = self.piece(uid).unwrap(); let b = self.d.base_chess(p.id) as usize; c.owned[b] = true; if self.d.ch(p.id).is_golden { c.elite[b] = true; } else { c.normal[b] += 1; } }
        for (_, p) in &self.board.v { if p.kind == Kind::Chess { c.board_bases[self.d.base_chess(p.id) as usize] += 1; } }
        c.pair = self.boss_pair_key(tabs);
        c
    }
    /// `${def}/${res}` of this match's leader when the table has it, else '300/30'
    pub fn boss_pair_key(&self, tabs: &Tabs) -> String {
        let st = self.boss_id.as_ref().and_then(|b| self.d.rec("bosses", b)).and_then(|b| b.get("enemyKey")).and_then(|k| k.as_str()).and_then(|k| self.d.rec("enemies", k)).and_then(|e| e.get("stats")).filter(|s| s.is_object());
        let pair = match st { Some(s) => format!("{}/{}", crate::jsmath::num_to_string(crate::jsv::to_number(s.get("def"))), crate::jsmath::num_to_string(crate::jsv::to_number(s.get("res")))), None => "300/30".into() };
        if tabs.pairs.contains(&pair) { pair } else { "300/30".into() }
    }
    pub(crate) fn piece_bonds_c(&self, id: CId, items: &[u16], extra: Option<u16>) -> Vec<BId> {
        let mut out: Vec<BId> = self.d.ch(id).bonds.clone();
        let mut its = items.to_vec(); if let Some(e) = extra { its.push(e); }
        for b in crate::bonds::granted_bonds_by_morph(self.d, &its) { if !out.contains(&b) { out.push(b); } }
        let mut u = vec![]; for b in out { if !u.contains(&b) { u.push(b); } } u
    }
    fn bond_tier_at(&self, b: BId, count: f64) -> f64 { self.d.bond(b).thresholds.iter().filter(|&&x| count >= x).count() as f64 }
    /// pieceDyn(…, piece, loc, ctx, out, o): shop pieces carry their slot price
    fn piece_dyn(&mut self, tabs: &Tabs, id: CId, items_len: usize, sell_piece: Option<&Piece>, loc: &str, slot_price: f64, ctx: &Ctx, out: &mut Dy, o: usize) {
        let b = self.d.base_chess(id) as usize;
        out[o] = if loc == "board" { 1.0 } else { 0.0 };
        out[o + 1] = if loc == "hand" { 1.0 } else { 0.0 };
        out[o + 2] = (items_len as f64 / 2.0) as f32;
        out[o + 3] = (ctx.normal[b] as f64 / 3.0) as f32;
        out[o + 4] = if ctx.elite[b] { 1.0 } else { 0.0 };
        out[o + 5] = if loc == "shop" || (loc == "offer" && super::tokens::offer_detail()) { if self.completes_chess_merge(id) { 1.0 } else { 0.0 } } else { 0.0 };
        out[o + 6] = lg(tabs.t0(&self.tab_key(id), &ctx.pair)) as f32;
        out[o + 7] = if loc == "shop" { (slot_price / 6.0) as f32 } else { let sp = match sell_piece { Some(p) => self.sell_price_of(p), None => self.d.sell_price(id) }; ((if sp != 0.0 && !sp.is_nan() { sp } else { 0.0 }) / 6.0) as f32 };
    }
    /// bondDelta(ps, gd, piece, sign, ctx, out, o, only)
    fn bond_delta(&self, id: CId, items: &[u16], sign: i32, ctx: &Ctx, board_bases_empty: bool, out: &mut Dy, o: usize, only: Option<&[BId]>) {
        let b0 = self.d.base_chess(id) as usize;
        let list = match only { Some(l) => l.to_vec(), None => self.piece_bonds_c(id, items, None) };
        for bd in list {
            let i = match BONDS.iter().position(|x| *x == self.d.bond(bd).id) { Some(i) => i, None => continue };
            let cur = self.bonds[bd as usize].map(|s| s.count).filter(|x| *x != 0.0).unwrap_or(0.0);
            if sign == 0 { out[o + i] = if ctx.owned[b0] { 0.0 } else { 0.5 }; continue; }
            let present = if board_bases_empty { 0 } else { ctx.board_bases[b0] };
            if sign > 0 && present > 0 { continue; }
            if sign < 0 && present > 1 { continue; }
            out[o + i] = (self.bond_tier_at(bd, cur + sign as f64) - self.bond_tier_at(bd, cur)) as f32;
        }
    }
    // ---------------------------------------------------------------- 变形同构体 (ECON_MORPHFEAT=1)
    /// morphState(gd, piece, items, mode) (official pairing / slot policy): None without a 变形同构体 among `items`, else
    /// (granted bonds, those not the piece's own, a slot left)
    fn morph_state(&self, id: CId, items: &[u16]) -> Option<(Vec<BId>, Vec<BId>, bool)> {
        let d = self.d;
        if !items.iter().any(|&i| crate::jsv::truthy(d.it(i).raw.get("canGiveBond"))) { return None; }
        let own = &d.ch(id).bonds;
        let g = crate::bonds::granted_bonds_by_morph(d, items);
        let fresh = g.iter().copied().filter(|b| !own.contains(b)).collect();
        Some((g, fresh, (items.len() as i64) < d.equip_slots(id)))
    }
    /// morphPiece: waits · dead · works at o (nothing without a 变形同构体)
    fn morph_piece(&self, id: CId, items: &[u16], out: &mut Dy, o: usize) {
        if items.is_empty() { return; }
        if let Some((_, fresh, free)) = self.morph_state(id, items) { out[o + if !fresh.is_empty() { 2 } else if free { 0 } else { 1 }] = 1.0; }
    }
    /// morphEquip: what putting item `it` on piece `p` does to its 变形同构体 bonds (block 0–37)
    fn morph_equip(&self, p: &Piece, it: &Piece, mc: &mut MorphCache, out: &mut Dy) {
        let d = self.d;
        let items0: Vec<u16> = p.items.iter().map(|x| x.id).collect();
        let mut items1 = items0.clone(); items1.push(it.id);
        let (g1, fresh1, free1) = match self.morph_state(p.id, &items1) { Some(s) => s, None => return };
        let o = MORPH_OFF;
        if fresh1.is_empty() { out[o + if free1 { 11 } else { 10 }] = 1.0; }
        let g0 = crate::bonds::granted_bonds_by_morph(d, &items0);
        let added: Vec<BId> = g1.into_iter().filter(|b| !g0.contains(b)).collect();
        if added.is_empty() { return; }
        let own = &d.ch(p.id).bonds;
        let off = mc.off.get_or_insert_with(|| self.diy_off());
        out[o] = 1.0;
        for &b in &added {
            if let Some(i) = BONDS.iter().position(|x| *x == d.bond(b).id) { out[o + 12 + i] = 1.0; }
            out[o + if own.contains(&b) { 2 } else { 1 }] = 1.0;
            if !off[b as usize] { out[o + 3] = 1.0; }
        }
        let fresh: Vec<BId> = added.into_iter().filter(|b| !own.contains(b)).collect();
        if fresh.is_empty() { return; }
        // exact bond states (computeBonds) before / after: the target's items replaced by items1 wherever it is
        if mc.now.is_none() { mc.now = Some(self.compute_bonds()); }
        let now = mc.now.as_ref().unwrap();
        let mut board = self.board.clone();
        for x in board.v.iter_mut() { if x.1.uid == p.uid { x.1.items.push(it.clone()); } }
        let mut hand = self.hand.clone();
        for q in hand.iter_mut().flatten() { if q.uid == p.uid { q.items.push(it.clone()); } }
        let after = crate::bonds::compute_available(d, &board, &hand, &self.layers, &self.bond_count_bonus,if self.strict_bans { &self.disabled_bonds } else { &[] });
        for &b in &fresh {
            let (x, y) = match (now[b as usize], after[b as usize]) { (Some(x), Some(y)) => (x, y), _ => continue };
            if y.count > x.count { out[o + 4] = 1.0; if x.active { out[o + 7] = 1.0; } }
            if x.tier == 0 && y.tier >= 1 { out[o + 5] = 1.0; }
            if x.tier >= 1 && y.tier > x.tier { out[o + 6] = 1.0; }
            let th = crate::bonds::thresholds_of(d, b);
            out[o + 8] = crate::jsmath::max(out[o + 8] as f64, crate::jsmath::min(1.0, y.count / crate::jsmath::max(1.0, th[0]))) as f32;
        }
        let mut ts = 0i64;
        for (bi, y) in after.iter().enumerate() { if let Some(y) = y { ts += y.tier - now[bi].map(|x| x.tier).unwrap_or(0); } }
        out[o + 9] = ts as f32;
    }
    fn misc(&self, c: &mut Cand, slot: f64, price: f64, hand_free: f64) {
        c.dy[MISC] = (self.funds / 20.0) as f32;
        c.dy[MISC + 1] = (price / crate::jsmath::max(1.0, self.funds)) as f32;
        c.dy[MISC + 2] = (slot / 5.0) as f32;
        c.dy[MISC + 3] = (self.deploy_count() as f64 / crate::jsmath::max(1.0, self.deploy_cap() as f64)) as f32;
        c.dy[MISC + 4] = (hand_free / 10.0) as f32;
    }
    /// enumerate(m, ps, ctx, 'card', { cards, available, killChance })
    pub fn enumerate_cards(&mut self, tabs: &Tabs, cards: &[Value], available: &[usize], kill: &dyn Fn(&mut Game, &Value) -> f64) -> Vec<Cand> {
        let mut out = vec![];
        for &i in available {
            let k = match cards.get(i) { Some(k) if !k.is_null() => k.clone(), _ => continue };
            let mut c = cand(T_CARD, Act::Card(i));
            if k.get("kind").and_then(|x| x.as_str()) == Some("item") { c.i = k.get("id").and_then(|x| x.as_str()).and_then(|s| self.d.iid(s)).map(|x| tabs.vocab.item_idx[x as usize]).unwrap_or(0); }
            else {
                let key = [k.get("id"), k.get("key"), k.get("kind")].into_iter().find_map(|v| v.filter(|x| crate::jsv::truthy(Some(x))).map(|x| match x { Value::String(s) => s.clone(), o => o.to_string() })).unwrap_or_default();
                c.y = hash_y(&key);
            }
            let tier = crate::jsv::to_number(k.get("tier"));
            c.dy[MISC + 5] = ((if tier != 0.0 && !tier.is_nan() { tier } else { 1.0 }) / 6.0) as f32;
            c.dy[MISC] = (self.funds / 20.0) as f32;
            if k.get("kind").and_then(|x| x.as_str()) == Some("bounty") {
                let coin = crate::jsv::to_number(k.get("coin"));
                c.dy[MISC + 1] = ((if coin != 0.0 && !coin.is_nan() { coin } else { 0.0 }) / 10.0) as f32;
                c.dy[MISC + 2] = if k.get("payout").and_then(|x| x.as_str()) == Some("perfect") { 1.0 } else { 0.0 };
                c.dy[MISC + 3] = kill(self, &k) as f32;
            }
            out.push(c);
        }
        out
    }
    /// Drafts preempt shop and offer decisions. T_CARD and the existing
    /// card identity feature keep old checkpoints and token shapes usable.
    fn pending_choices(&self) -> Option<Vec<Cand>> {
        if self.gate().is_err() { return Some(Vec::new()); }
        let draft = self.command_drafts.first()?;
        let mut out = Vec::new();
        if let (Some(id), Some(cards), Some(cmd)) = (
            draft["id"].as_str(), draft["cards"].as_array(), self.command.as_ref()
        ) {
            if Some(&cmd.band_id) == self.band_id.as_ref() {
                for (index, card) in cards.iter().enumerate() {
                    let Some(effect) = card.as_str() else { continue };
                    let Some(row) = self.skill_row(effect) else { continue };
                    if !matches!(row["type"].as_str(),Some("ACTIVE"|"PASSIVE")) {continue;}
                    let mut c = cand(T_CARD, Act::CommandDraft(id.to_owned(), index));
                    c.y = hash_y(effect);
                    c.dy[0] = effect_number(effect);
                    c.dy[1] = row["availCount"].as_f64().unwrap_or_default() as f32 / 10.;
                    if let Some(r)=cmd.records.iter().find(|r|r.effect_id==effect){
                        c.dy[2]=(r.ready_round-self.round).max(0) as f32/10.;
                        c.dy[3]=r.total_used as f32/10.;
                        c.dy[4]=r.current_cost as f32/10.;
                    }
                    c.dy[MISC] = (self.funds / 20.0) as f32;
                    c.dy[MISC + 1] = (row["cost"].as_f64().unwrap_or(0.) / 10.) as f32;
                    c.dy[MISC + 2] = (row["type"] == "PASSIVE") as u8 as f32;
                    out.push(c);
                }
            }
        }
        Some(out)
    }

    pub fn prep_phase(&self) -> &'static str {
        if !self.command_drafts.is_empty() { "commandDraft" }
        else if !self.offers.is_empty() && !(offer_wait() && self.offer_blocked()) { "offer" }
        else { "econ" }
    }

    /// the first offer has open slots and none of them has room to land (ECON_OFFER_WAIT keeps such an offer waiting)
    pub fn offer_blocked(&self) -> bool {
        let o = match self.offers.first() { Some(o) => o, None => return false };
        let mut open = o.slots.iter().filter(|s| !s.sold).peekable();
        open.peek().is_some() && open.all(|s| self.hand_slot(s.kind).is_none())
    }
    /// enumerate(m, ps, ctx, 'offer')
    pub fn enumerate_offer(&mut self, tabs: &Tabs, ctx: &Ctx) -> Vec<Cand> {
        let mut out = vec![];
        if let Some(choices) = self.pending_choices() { return choices; }
        let Some(offer) = self.offers.first().cloned() else { return out };
        let hand_free = self.hand.iter().filter(|x| x.is_none()).count() as f64;
        for (i, s) in offer.slots.iter().enumerate() {
            if s.sold || self.hand_slot(s.kind).is_none() { continue; }
            let mut c = cand(T_OFFER, Act::Offer(i));
            if s.kind == Kind::Chess {
                c.a = tabs.vocab.chess_idx[s.id as usize];
                let mut dy = c.dy;
                self.piece_dyn(tabs, s.id, 0, None, "offer", 0.0, ctx, &mut dy, 0);
                self.bond_delta(s.id, &[], 0, ctx, false, &mut dy, 2 * PIECE_DYN, None);
                c.dy = dy;
            } else { c.i = tabs.vocab.item_idx[s.id as usize]; }
            self.misc(&mut c, i as f64, 0.0, hand_free);
            out.push(c);
        }
        if out.is_empty() { out.push(cand(T_END, Act::SkipOffer)); }
        self.diy_y(tabs, &mut out);
        out
    }
    /// cands.mjs diyY: a brought 自选 piece is its slot's vocab id; Y = diyHashY(charId:skill) tells the operator
    fn diy_y(&self, tabs: &Tabs, out: &mut [Cand]) {
        let s = match &self.diy { Some(s) if !s.roster.is_empty() => s, _ => return };
        for c in out.iter_mut() {
            if c.a == 0 || c.y != 0 { continue; }
            let id = &tabs.vocab.chess[c.a as usize - 1];
            if !id.contains("_diy") { continue; }
            if let Some(p) = self.d.cid(id).and_then(|x| self.diy_pick_of(x)) { let k = s.cand(&p); c.y = crate::diy::diy_hash_y(&format!("{}:{}", k.char_id, k.skill_index)); }
        }
    }
    /// enumerate(m, ps, ctx, 'econ', extra)
    pub fn enumerate_econ(&mut self, tabs: &Tabs, gn: &Gains, ctx: &Ctx, ex: &EnumExtra) -> Vec<Cand> {
        if let Some(choices) = self.pending_choices() { return choices; }
        let d = self.d;
        let morph = morph_on();
        let mut out = vec![];
        let hand_free = self.hand.iter().filter(|x| x.is_none()).count() as f64;
        { let mut c = cand(T_END, Act::End); self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c); }
        let shop_open = !(offer_lock() && !self.offers.is_empty());   // SH_OFFER_LOCK: a waiting offer holds the shop bar
        if shop_open && (self.shop.free_refreshes > 0 || self.funds >= 1.0) { let mut c = cand(T_REFRESH, Act::Refresh); self.misc(&mut c, 0.0, if self.shop.free_refreshes > 0 { 0.0 } else { 1.0 }, hand_free); out.push(c); }
        if shop_open && self.shop.level < d.max_shop_level() && self.funds >= crate::jsmath::max(0.0, self.shop.upgrade_price) { let mut c = cand(T_LEVEL, Act::Level); self.misc(&mut c, 0.0, crate::jsmath::max(0.0, self.shop.upgrade_price), hand_free); out.push(c); }
        if shop_open && !self.shop.frozen && !ex.froze { let mut c = cand(T_FREEZE, Act::Freeze); self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c); }
        if cmd_cand() {
            use crate::command::Target;
            if let Some(row)=self.command_skill(){
                let e=row["effectId"].as_str().unwrap();
                if let Some(rec)=self.command.as_ref().and_then(|cmd|cmd.records.iter().find(|x|x.effect_id==e)) {
                    for target in self.command_targets(){
                        let mut c=cand(T_CMD,Act::command(e,target));
                        let mut slot=0.;
                        // Released policies saw 私募基金 as a plain T_CMD with only misc fields.
                        // Match the live effect so replacement commands get their own features.
                        if c.act != Act::Command {
                            c.y=hash_y(e);
                            c.dy[0]=effect_number(e);
                            c.dy[1]=rec.used as f32/10.;
                            c.dy[2]=rec.total_used as f32/10.;
                            c.dy[3]=row["availCount"].as_f64().unwrap_or_default() as f32/10.;
                        }
                        match target {
                            Target::Unit(uid)=>{
                                let p=self.piece(uid).unwrap();
                                c.a=tabs.vocab.chess_idx[p.id as usize];
                                c.dy[4]=1.;
                                c.dy[5]=p.items.len() as f32/3.;
                                if let Some((k,_))=self.board.v.iter().find(|x|x.1.uid==uid) {
                                    c.dy[6]=k.0 as f32/12.;c.dy[7]=k.1 as f32/10.;
                                } else {slot=self.hand.iter().position(|p|p.as_ref().is_some_and(|p|p.uid==uid)).unwrap() as f64;}
                            }
                            Target::Slot(i)=>{
                                let x=self.shop.slots[i].as_ref().unwrap();
                                if x.kind==Kind::Chess{c.a=tabs.vocab.chess_idx[x.id as usize]}else{c.i=tabs.vocab.item_idx[x.id as usize]}
                                slot=i as f64;c.dy[4]=2.;
                            }
                            Target::Tile(r,col)=>{c.dy[4]=3.;c.dy[6]=r as f32/12.;c.dy[7]=col as f32/10.;}
                            Target::None=>{}
                        }
                        self.misc(&mut c,slot,rec.current_cost,hand_free);
                        out.push(c);
                    }
                }
            }
        }
        for i in 0..if shop_open { self.shop.slots.len() } else { 0 } {
            let s = match &self.shop.slots[i] { Some(s) if !s.sold => s.clone(), _ => continue };
            let price = self.price_of(&s);
            if price > self.funds { continue; }
            // The real game's buy refuses a full hand even when this copy would complete a merge
            // (player.rs::buy_js returns ERR_HAND_FULL before acquire_chess). Never offer a Buy the
            // runtime is guaranteed to reject: the policy would otherwise waste a decision on it.
            if self.hand_slot(s.kind).is_none() { continue; }
            let mut c = cand(T_BUY, Act::Buy(i));
            if s.kind == Kind::Chess {
                c.a = tabs.vocab.chess_idx[s.id as usize];
                let mut dy = c.dy;
                self.piece_dyn(tabs, s.id, 0, None, "shop", price, ctx, &mut dy, 0);
                self.bond_delta(s.id, &[], 0, ctx, false, &mut dy, 2 * PIECE_DYN, None);
                c.dy = dy;
            } else { c.i = tabs.vocab.item_idx[s.id as usize]; }
            self.misc(&mut c, i as f64, price, hand_free);
            out.push(c);
        }
        let bench_chess: Vec<Piece> = self.hand.iter().flatten().filter(|p| p.kind == Kind::Chess).cloned().collect();
        // SH_ITEM_ROW: the overflow queue's items cannot be equipped (or destroyed); they wait for a row slot
        let overflow: Vec<u32> = self.temp.iter().skip(TEMP_SIZE).flatten().map(|p| p.uid).collect();
        let bench_items: Vec<Piece> = self.item_cards().into_iter().filter(|p| !crate::game::item_row_only() || !overflow.contains(&p.uid)).cloned().collect();
        let temp_chess: Vec<Piece> = self.temp.iter().skip(TEMP_SIZE).flatten().filter(|p| p.kind == Kind::Chess).cloned().collect();
        let fielded: Vec<Piece> = self.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.clone()).collect();
        for (p, loc) in bench_chess.iter().map(|p| (p, "hand")).chain(fielded.iter().map(|p| (p, "board"))) {
            let mut c = cand(T_SELL, Act::Sell(p.uid));
            c.a = tabs.vocab.chess_idx[p.id as usize];
            let items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
            let mut dy = c.dy;
            self.piece_dyn(tabs, p.id, p.items.len(), Some(p), loc, 0.0, ctx, &mut dy, 0);
            if morph { self.morph_piece(p.id, &items, &mut dy, MP_A); }
            if loc == "board" { self.bond_delta(p.id, &items, -1, ctx, false, &mut dy, 2 * PIECE_DYN, None); }
            c.dy = dy;
            self.misc(&mut c, 0.0, 0.0, hand_free);
            out.push(c);
        }
        // the game refuses to sell an item ('items cannot be sold'): these candidates are no-ops, which the net learned to use as
        // a pass (13 failures end the prep), ~12 % of its decisions at T4 i39. ECON_NO_ITEM_SELL=1 leaves them out.
        if !no_item_sell() { for p in &bench_items { let mut c = cand(T_SELL, Act::Sell(p.uid)); c.i = tabs.vocab.item_idx[p.id as usize]; self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c); } }
        if item_destroy() {
            for p in bench_items.iter().filter(|p| !overflow.contains(&p.uid)) {
                let mut c = cand(T_SELL, Act::Destroy(p.uid)); c.i = tabs.vocab.item_idx[p.id as usize]; self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c);
            }
        }
        for p in &temp_chess {
            let mut c = cand(T_SELL, Act::Sell(p.uid)); c.a = tabs.vocab.chess_idx[p.id as usize];
            let mut dy = c.dy; self.piece_dyn(tabs, p.id, p.items.len(), Some(p), "temp", 0.0, ctx, &mut dy, 0);
            if morph { let items: Vec<u16> = p.items.iter().map(|x| x.id).collect(); self.morph_piece(p.id, &items, &mut dy, MP_A); }
            c.dy = dy;
            self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c);
        }
        if self.deploy_count() < self.deploy_cap() {
            for p in &bench_chess {
                if ex.benched.contains(&p.uid) { continue; }
                let mut c = cand(T_FIELD, Act::Field(p.uid)); c.a = tabs.vocab.chess_idx[p.id as usize];
                let items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
                let mut dy = c.dy; self.piece_dyn(tabs, p.id, p.items.len(), Some(p), "hand", 0.0, ctx, &mut dy, 0); self.bond_delta(p.id, &items, 1, ctx, false, &mut dy, 2 * PIECE_DYN, None);
                if morph { self.morph_piece(p.id, &items, &mut dy, MP_A); }
                c.dy = dy;
                self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c);
            }
        }
        if hand_free > 0.0 {
            for p in &fielded {
                if ex.fielded.contains(&p.uid) { continue; }
                let mut c = cand(T_BENCH, Act::Bench(p.uid)); c.a = tabs.vocab.chess_idx[p.id as usize];
                let items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
                let mut dy = c.dy; self.piece_dyn(tabs, p.id, p.items.len(), Some(p), "board", 0.0, ctx, &mut dy, 0); self.bond_delta(p.id, &items, -1, ctx, false, &mut dy, 2 * PIECE_DYN, None);
                if morph { self.morph_piece(p.id, &items, &mut dy, MP_A); }
                c.dy = dy;
                self.misc(&mut c, 0.0, 0.0, hand_free); out.push(c);
            }
        }
        for src in &fielded {
            let lk = match &gn.traits[src.id as usize].link { Some(l) => l.clone(), None => continue };
            if no_link() || ex.linked.contains(&src.uid) { continue; }
            for tgt in &fielded {
                if tgt.uid == src.uid || self.econ_links.iter().find(|x| x.0 == src.uid).map(|x| x.1) == Some(tgt.uid) { continue; }
                if let Link::Cap { bonds: Some(bs), .. } = &lk { if !d.ch(tgt.id).bond_names.iter().any(|b| bs.contains(b)) { continue; } }
                let mut c = cand(T_LINK, Act::Link(src.uid, tgt.uid));
                c.a = tabs.vocab.chess_idx[src.id as usize]; c.b = tabs.vocab.chess_idx[tgt.id as usize];
                let mut dy = c.dy; self.piece_dyn(tabs, tgt.id, tgt.items.len(), Some(tgt), "board", 0.0, ctx, &mut dy, PIECE_DYN);
                if morph { let items: Vec<u16> = tgt.items.iter().map(|x| x.id).collect(); self.morph_piece(tgt.id, &items, &mut dy, MP_B); }
                c.dy = dy;
                let mut tot = 0.0; for (_, v) in gn.base_rates(d, tgt.id) { let x = v.get(2).copied().unwrap_or(f64::NAN); tot += if x != 0.0 && !x.is_nan() { x } else { 0.0 }; }
                self.misc(&mut c, 0.0, 0.0, hand_free);
                c.dy[MISC + 5] = crate::jsmath::min(3.0, tot / 20.0) as f32;
                out.push(c);
            }
        }
        let mut mc = MorphCache::default();
        let targets: Vec<(Piece, &str)> = fielded.iter().map(|p| (p.clone(), "board")).chain(bench_chess.iter().map(|p| (p.clone(), "hand"))).collect();
        for it in &bench_items {
            let rec = d.it(it.id);
            if rec.item_type != "EQUIP" { continue; }
            let rejects_golden_target = Self::equip_rejects_golden_target(&rec.raw);
            for (p, loc) in &targets {
                let cap = d.equip_slots(p.id) as usize;
                let consume = rec.kind.as_deref().map(|k| k.starts_with("consume_on_equip")).unwrap_or(false);
                if !consume && p.items.len() >= cap { continue; }
                // 博士投影的两种形态（普通/金）在 Hook::Equip 里都会对已精锐目标返回 BAD_TARGET
                // （effects.rs: equip_round_start_upgrade_char / use_equip_upgrade_char）。
                // 先过滤掉必然回滚的候选，避免策略尝试不可能执行的装备动作。
                if rejects_golden_target && d.ch(p.id).is_golden { continue; }
                // 信标: not on a 自选 piece (the game refuses it)
                if self.diy.as_ref().map(|s| !s.roster.is_empty()).unwrap_or(false) && d.ch(p.id).is_diy && d.item_forbids_diy(it.id) { continue; }
                if equip_ban().iter().any(|(a, b)| rec.id.starts_with(a.as_str()) && d.ch(p.id).id.starts_with(b.as_str())) { continue; }
                let mut c = cand(T_EQUIP, Act::Equip(it.uid, p.uid));
                c.i = tabs.vocab.item_idx[it.id as usize]; c.b = tabs.vocab.chess_idx[p.id as usize];
                let items: Vec<u16> = p.items.iter().map(|x| x.id).collect();
                let mut dy = c.dy; self.piece_dyn(tabs, p.id, p.items.len(), Some(p), loc, 0.0, ctx, &mut dy, PIECE_DYN);
                if *loc == "board" {
                    let before = self.piece_bonds_c(p.id, &items, None);
                    let gained: Vec<BId> = self.piece_bonds_c(p.id, &items, Some(it.id)).into_iter().filter(|x| !before.contains(x)).collect();
                    if !gained.is_empty() { self.bond_delta(p.id, &[], 1, ctx, true, &mut dy, 2 * PIECE_DYN, Some(&gained)); }
                }
                if morph { self.morph_piece(p.id, &items, &mut dy, MP_B); if !consume { self.morph_equip(p, it, &mut mc, &mut dy); } }
                c.dy = dy;
                self.misc(&mut c, 0.0, 0.0, hand_free);
                out.push(c);
            }
        }
        self.diy_y(tabs, &mut out);
        out
    }

    /// Whether an equipment's Hook::Equip handler refuses an already-golden target.
    /// Mirrors effects.rs `equip_round_start_upgrade_char` / `use_equip_upgrade_char` (both return BAD_TARGET
    /// for is_golden targets). Candidate enumeration must share this legality check with the runtime; otherwise
    /// the model is offered an EQUIP action that equip() rolls back.
    fn equip_rejects_golden_target(raw: &serde_json::Value) -> bool {
        raw.get("buffs").and_then(serde_json::Value::as_array).map(|a| a.iter().any(|b| {
            matches!(b.get("key").and_then(serde_json::Value::as_str),
                Some("equip_round_start_upgrade_char") | Some("use_equip_upgrade_char"))
        })).unwrap_or(false)
    }
    /// apply(m, ps, c) → ok
    pub fn apply_cand(&mut self, act: &Act) -> bool {
        if self.gate().is_err() { return false; }
        match act {
            Act::CommandDraft(id, index) => self.pick_command_draft(id, *index).is_ok(),
            _ if !self.command_drafts.is_empty() => false,
            Act::End | Act::SkipOffer => true,
            Act::Refresh => self.refresh().is_ok(),
            Act::Level => self.level_up().is_ok(),
            Act::Freeze => self.freeze().is_ok(),
            Act::Command => self.use_command(crate::command::FUND).is_ok(),
            Act::CommandAt(e,t) => self.use_command_at(e,*t).is_ok(),
            Act::Buy(i) => self.buy(*i).is_ok(),
            Act::Sell(u) => self.sell(*u).is_ok(),
            Act::Destroy(u) => self.destroy_item(*u),
            Act::Offer(i) => self.pick_reward(*i).is_ok(),
            Act::Equip(i, t) => self.equip(*i, *t).is_ok(),
            Act::Link(s, t) => { if let Some(x) = self.econ_links.iter_mut().find(|x| x.0 == *s) { x.1 = *t; } else { self.econ_links.push((*s, *t)); } true }
            Act::Bench(u) => { match self.hand.iter().position(|x| x.is_none()) { Some(i) => self.move_to_hand(*u, i).is_ok(), None => false } }
            Act::Field(u) => {
                if self.find(*u).is_none() { return false; }
                for r in 9..=12 { for col in 2..=10 { if self.board.has((r, col)) { continue; } if self.move_to_board(*u, r, col, Dir::Right).is_ok() { return true; } } }
                false
            }
            Act::Card(_) | Act::Diy(..) | Act::DiyStop | Act::Layout(_) | Act::Swap(..) | Act::Stay => false,
        }
    }
    /// autoLinks(m, ps)
    pub fn auto_links(&mut self, gn: &Gains) {
        let d = self.d;
        let fielded: Vec<Piece> = self.board.v.iter().filter(|x| x.1.kind == Kind::Chess).map(|x| x.1.clone()).collect();
        let uids: Vec<u32> = fielded.iter().map(|p| p.uid).collect();
        for src in &fielded {
            let lk = match &gn.traits[src.id as usize].link { Some(l) => l.clone(), None => continue };
            let cur = self.econ_links.iter().find(|x| x.0 == src.uid).map(|x| x.1);
            if let Some(c) = cur { if uids.contains(&c) && c != src.uid { continue; } }
            let mut pool: Vec<Piece> = fielded.iter().filter(|p| p.uid != src.uid).cloned().collect();
            if let Link::Cap { bonds: Some(bs), .. } = &lk { pool.retain(|p| d.ch(p.id).bond_names.iter().any(|b| bs.contains(b))); }
            // a second 华法琳 of one form gives nothing to the operator the first one faces (realfix WFLSAME): another target, if there is one
            if matches!(lk, Link::Grant { .. }) && crate::realfix::on(crate::realfix::WFLSAME) {
                let taken: Vec<u32> = fielded.iter().filter(|p| p.uid != src.uid && p.id == src.id).filter_map(|p| self.econ_links.iter().find(|x| x.0 == p.uid).map(|x| x.1)).collect();
                if pool.iter().any(|p| !taken.contains(&p.uid)) { pool.retain(|p| !taken.contains(&p.uid)); }
            }
            if pool.is_empty() { continue; }
            let active_bonds = |g: &Game, p: &Piece| d.ch(p.id).bonds.iter().filter(|&&b| g.bond_active(b)).count() as f64;
            let late = |p: &Piece| { let mut t = 0.0; for (_, v) in gn.base_rates(d, p.id) { let x = v.get(2).copied().unwrap_or(f64::NAN); t += if x != 0.0 && !x.is_nan() { x } else { 0.0 }; } t };
            let score = |g: &Game, p: &Piece| -> f64 { match &lk { Link::Grant { .. } => gn.skill_acts(d, p.id) * active_bonds(g, p), Link::Amiya { .. } | Link::Cap { .. } => late(p), _ => active_bonds(g, p) * 10.0 + d.chess_tier(p.id) as f64 } };
            let scores: Vec<f64> = pool.iter().map(|p| score(self, p)).collect();
            let mut idx: Vec<usize> = (0..pool.len()).collect();
            idx.sort_by(|&a, &b| { let x = scores[b] - scores[a]; if x < 0.0 { std::cmp::Ordering::Less } else if x > 0.0 { std::cmp::Ordering::Greater } else { std::cmp::Ordering::Equal } });
            let t = pool[idx[0]].uid;
            if let Some(x) = self.econ_links.iter_mut().find(|x| x.0 == src.uid) { x.1 = t; } else { self.econ_links.push((src.uid, t)); }
        }
    }
    /// placeLinks(m, ps, frontOf): prep-time front / behind traits next to their target
    pub fn place_links(&mut self, gn: &Gains) {
        let links = self.econ_links.clone();
        for (src_uid, tgt_uid) in links {
            let (s, t) = (self.find(src_uid), self.find(tgt_uid));
            let (sk, _tk) = match (s, t) { (Some(Loc::Board(a)), Some(Loc::Board(b))) => (a, b), _ => continue };
            let sp = self.board.get(sk).unwrap().clone();
            let behind = match &gn.traits[sp.id as usize].link { Some(Link::Prep { behind }) => *behind, _ => continue };
            let (r, c) = sk;
            let sdir = sp.dir.unwrap_or(Dir::Right);
            let mut order = vec![sdir];
            for d in [Dir::Right, Dir::Up, Dir::Down, Dir::Left] { if d != sdir { order.push(d); } }
            for d in order {
                let (fr, fc) = front_of(r, c, if behind { d.opposite() } else { d });
                if fr < 9 || fr > 12 || fc < 2 || fc > 10 { continue; }
                let t2 = self.find(tgt_uid);
                let t2k = match t2 { Some(Loc::Board(k)) => Some(k), _ => None };
                let tdir = self.piece(tgt_uid).and_then(|p| p.dir).unwrap_or(Dir::Right);
                if t2k != Some((fr, fc)) && self.move_to_board(tgt_uid, fr, fc, tdir).is_err() { continue; }
                if self.piece(src_uid).and_then(|p| p.dir).unwrap_or(Dir::Right) != d { let _ = self.move_to_board(src_uid, r, c, d); }
                break;
            }
        }
    }

    // ================================================================ observation
    /// gfexec obsSize
    pub fn obs_base_size(&self) -> usize { let nb = self.base_index().len(); 32 + 10 + 26 + 26 * 4 + 2 * nb + 5 * (nb + 26 + 12) + 10 * (26 + 10) }
    /// the visible bases sorted by id (static: computed once per Data)
    pub fn base_index(&self) -> &'d [CId] {
        let d: &'d crate::data::Data = self.d;
        d.base_index_cache.get_or_init(|| {
            let mut v: Vec<CId> = vec![];
            for &c in &d.visible_chess { let b = d.base_chess(c); if !v.contains(&b) { v.push(b); } }
            v.sort_by(|a, b| crate::data::js_str_cmp(&d.ch(*a).id, &d.ch(*b).id));
            v
        })
    }
    pub fn extra_size(tabs: &Tabs) -> usize { 64 + tabs.vocab.items.len() + 16 + 12 }
    pub fn ban_size(tabs: &Tabs) -> usize { 2 * 26 + tabs.vocab.chess.len() }
}

#[cfg(test)]
mod legality_tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn doctor_projection_blocks_golden_target_only_for_upgrade_equip_effects() {
        let normal = json!({"buffs": [{"key": "equip_round_start_upgrade_char"}]});
        let merged = json!({"buffs": [{"key": "use_equip_upgrade_char"}]});
        let ordinary = json!({"buffs": [{"key": "attr_common_global_buff"}]});
        assert!(Game::equip_rejects_golden_target(&normal));
        assert!(Game::equip_rejects_golden_target(&merged));
        assert!(!Game::equip_rejects_golden_target(&ordinary));
        assert!(!Game::equip_rejects_golden_target(&json!({})));
    }
}
// 2026-12-16: the economy candidates never offer an action the engine refuses (live: a buy with a full 整备区 for the third
// copy of a pair; 博士投影 onto an elite). Needs the data checkout (SP_REPO / the built-in SP_DIR) and the econ tables (ECON_DIR).
#[cfg(test)]
mod invalid_cands_tests {
    use super::*;
    use crate::data::IId;
    use crate::econ::gains::Gains;
    use crate::econ::tabs::Tabs;

    fn load() -> Option<(&'static Data, &'static Tabs, &'static Gains)> {
        if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
        let dir = crate::data::version_dir();
        if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
        let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_single_20")));
        let tabs: &'static Tabs = Box::leak(Box::new(Tabs::load(d)));
        let gains: &'static Gains = Box::leak(Box::new(Gains::load(d)));
        Some((d, tabs, gains))
    }
    /// a fresh seat in the round-3 prep
    fn prep(d: &'static Data) -> Game<'static> {
        let mut g = Game::new(d, 4242);
        g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true;
        g.bond_choice = None;   // a pending 盟约 choice (no pick yet) refuses every gain
        g.funds = 50.0;
        g
    }
    fn econ(g: &mut Game, tabs: &Tabs, gains: &Gains) -> Vec<Cand> {
        let ctx = g.cctx(tabs);
        g.enumerate_econ(tabs, gains, &ctx, &EnumExtra { froze: false, fielded: &[], benched: &[], linked: &[] })
    }
    /// shop operators: visible, not elite, not 自选, with a price, not banned
    fn normals(d: &Data, g: &Game) -> Vec<CId> {
        (0..d.chess.len() as CId).filter(|&c| { let r = d.ch(c); r.visible && !r.is_golden && !r.is_diy && !r.is_hidden && r.tier.is_some() && r.price.is_some() && !g.banned_chess.contains(&c) && !g.chess_excluded(c) }).collect()
    }

    #[test]
    fn dice_offers_only_resolvable_choices_and_blocks_prep_end() {
        let Some((d, tabs, gains)) = load() else { return };
        let mut g = prep(d);
        g.round = 9;
        g.band_id = Some("band_bonus".into());
        g.sync_command();
        let op = g.acquire_chess(d.cid("chess_char_1_01_a").unwrap(), "test", false, true).unwrap();
        let die = g.acquire_item(d.iid("chess_item_5_06_e_a").unwrap(), "test", false, false, false, false).unwrap();
        let choices = econ(&mut g, tabs, gains);
        // env.sh bans equipping dice by default. A draft that already exists
        // must still be resolved, even when the ban is enabled.
        let banned = equip_ban().iter().any(|(a, b)| {
            "chess_item_5_06_e_a".starts_with(a) && "chess_char_1_01_a".starts_with(b)
        });
        assert_eq!(choices.iter().any(|c| c.act == Act::Equip(die, op)), !banned);
        assert_eq!(choices.iter().any(|c| c.act == Act::Sell(die)), !no_item_sell());
        assert!(g.apply_cand(&Act::Equip(die, op)));
        assert_eq!(g.prep_phase(), "commandDraft");
        let pending = g.command_drafts.clone();
        assert_eq!(pending.len(), 1);
        let id = pending[0]["id"].as_str().unwrap();
        assert!(!g.apply_cand(&Act::End));
        assert!(!g.apply_cand(&Act::Refresh));
        assert!(g.set_ready(true).is_err());
        assert!(!g.ready);
        assert!(g.pick_command_draft("stale", 0).is_err());
        assert!(g.pick_command_draft(id, 3).is_err());
        assert_eq!(g.command_drafts, pending);
        let options = econ(&mut g, tabs, gains);
        assert_eq!(options.len(), 3);
        for (i, c) in options.iter().enumerate() {
            assert_eq!(c.t, T_CARD);
            assert_eq!(c.act, Act::CommandDraft(id.to_owned(), i));
            let mut h = g.clone();
            assert!(h.apply_cand(&c.act));
            assert!(!h.apply_cand(&c.act));
            assert!(h.command_drafts.is_empty());
            assert_eq!(h.band_id.as_deref(), Some("band_bonus"));
            let cmd = h.command.as_ref().unwrap();
            assert!(cmd.swapped);
            assert_eq!(cmd.current_effect_id.as_deref(), pending[0]["cards"][i].as_str());
            assert!(h.set_ready(true).is_ok());
            assert!(econ(&mut h, tabs, gains).is_empty());
        }
    }

    #[test]
    fn drafts_are_fifo_and_restore_cost_and_cooldown() {
        let Some((d, tabs, gains)) = load() else { return };
        let mut g = prep(d);
        g.band_id = Some("band_bonus".into());
        g.sync_command();
        let effect = g.command.as_ref().unwrap().current_effect_id.clone().unwrap();
        let rec = &mut g.command.as_mut().unwrap().records[0];
        rec.used = 1;
        rec.total_used = 4;
        rec.ready_round = 8;
        rec.current_cost = 7.;
        g.command_drafts = vec![
            json!({"id":"a","cards":["aceffect_band_80","aceffect_band_22"]}),
            json!({"id":"b","cards":[effect]}),
        ];
        let choices = econ(&mut g, tabs, gains);
        assert_eq!(choices.len(), 2);
        assert!(g.pick_command_draft("b", 0).is_err());
        assert!(g.apply_cand(&choices[0].act));
        assert!(!g.apply_cand(&choices[0].act));
        assert!(g.set_ready(true).is_err());
        g.pick_command_draft("b", 0).unwrap();
        let cmd = g.command.as_ref().unwrap();
        let rec = &cmd.records[0];
        assert_eq!((rec.used, rec.total_used, rec.ready_round, rec.current_cost), (1, 4, 8, 7.));
        assert_eq!(cmd.records.len(), 2);
        g.command_drafts.push(json!({"id":"bad","cards":["missing"]}));
        assert!(econ(&mut g, tabs, gains).is_empty());
        assert!(g.pick_command_draft("bad", 0).is_err());
        assert!(!g.command_drafts.is_empty());
        assert!(g.set_ready(true).is_err());
    }

    #[test]
    fn full_hand_no_merge_buy() {
        let Some((d, tabs, gains)) = load() else { return };
        let mut g = prep(d);
        let ns = normals(d, &g);
        let pair = ns[0];
        for _ in 0..2 { assert!(g.acquire_chess(pair, "test", false, true).is_some(), "grant the pair"); }
        for &c in &ns[1..] { if g.hand_slot(Kind::Chess).is_none() { break; } if g.count_copies(d.ch(c).base) == 0 { g.acquire_chess(c, "test", false, true); } }
        assert!(g.hand_slot(Kind::Chess).is_none(), "整备区 is full");
        assert_eq!(g.count_copies(d.ch(pair).base), 2, "the pair is still two copies");
        if g.shop.slots.is_empty() { g.shop.slots.push(None); }
        g.shop.slots[0] = Some(Slot { kind: Kind::Chess, id: pair, base_price: d.ch(pair).price.unwrap(), frozen: false, sold: false });
        assert!(g.completes_chess_merge(pair), "the shop copy would complete the merge");
        let buys = econ(&mut g, tabs, gains).into_iter().filter(|c| matches!(c.act, Act::Buy(0))).count();
        assert_eq!(g.buy(0), Err("HAND_FULL"), "the engine refuses the purchase");
        assert_eq!(buys, 0, "a buy candidate for the third copy with a full 整备区");
    }

    #[test]
    fn projection_not_on_elite() {
        let Some((d, tabs, gains)) = load() else { return };
        let projs: Vec<IId> = (0..d.items.len() as IId).filter(|&i| Game::equip_rejects_golden_target(&d.it(i).raw)).collect();
        assert!(projs.len() >= 2, "博士投影 (normal + 进阶) in the data: {:?}", projs);
        for &proj in &projs {
            let mut g = prep(d);
            let ns = normals(d, &g);
            let normal = ns[0];
            let elite = ns.iter().filter_map(|&c| d.ch(c).golden).find(|&e| d.ch(e).base != d.ch(normal).base).expect("an elite operator");
            let nu = g.acquire_chess(normal, "test", false, true).expect("normal");
            let eu = g.acquire_chess(elite, "test", false, true).expect("elite");
            let iu = g.acquire_item(proj, "test", true, true, false, true).expect("博士投影");
            let eq: Vec<(u32, u32)> = econ(&mut g, tabs, gains).into_iter().filter_map(|c| match c.act { Act::Equip(i, t) if i == iu => Some((i, t)), _ => None }).collect();
            assert!(!eq.iter().any(|&(_, t)| t == eu), "{}: an equip candidate onto an elite", d.it(proj).id);
            assert!(eq.iter().any(|&(_, t)| t == nu), "{}: no equip candidate onto the normal operator", d.it(proj).id);
            assert!(g.equip(iu, eu).is_err(), "{}: the engine equips it onto an elite", d.it(proj).id);
        }
    }

    /// two 华法琳 of one form (realfix WFLSAME): the second one's link goes to another operator, and on one target both count once
    #[test]
    fn twins_link_to_two_targets() {
        let Some((d, _, gains)) = load() else { return };
        if !crate::realfix::on(crate::realfix::WFLSAME) { return; }
        let w = (0..d.chess.len() as CId).find(|&c| d.ch(c).id == "chess_char_4_26_a").expect("华法琳");
        let mut g = prep(d);
        let casters: Vec<CId> = normals(d, &g).into_iter().filter(|&c| gains.skill_acts(d, c) > 0.0 && d.ch(c).base != d.ch(w).base).take(3).collect();
        for c in [w, w].into_iter().chain(casters) { assert!(g.acquire_chess(c, "test", false, true).is_some()); }
        let us: Vec<u32> = g.hand.iter().flatten().map(|p| p.uid).collect();
        for u in us { assert!(g.apply_cand(&Act::Field(u))); }
        g.auto_links(gains);
        let ws: Vec<u32> = g.board.v.iter().filter(|x| x.1.id == w).map(|x| x.1.uid).collect();
        let t: Vec<u32> = ws.iter().map(|u| g.econ_links.iter().find(|x| x.0 == *u).unwrap().1).collect();
        assert_eq!(ws.len(), 2); assert_ne!(t[0], t[1], "both 华法琳 linked to one operator");
        let op = |uid: u32, id: CId, b: &str| super::super::gains::OpSnap { uid, id, key: (9, uid as i32), elite: false, bonds: vec![b.to_string()] };
        let c = d.chess.iter().position(|x| x.id == d.ch(g.board.v.iter().find(|x| x.1.uid == t[0]).unwrap().1.id).id).unwrap() as CId;
        let ops = [op(1, w, "w"), op(2, w, "w"), op(3, c, "y")];
        let sum = |l: &[(u32, Vec<u32>)]| -> f64 { super::super::gains::battle_gains(gains, d, 8, &ops, &["y".to_string()], l, false, 0.0).iter().map(|x| x.1).sum() };
        let (none, a, both) = (sum(&[]), sum(&[(1, vec![3])]), sum(&[(1, vec![3]), (2, vec![3])]));
        assert!(a > none && both == a, "{} {} {}", none, a, both);
    }
}

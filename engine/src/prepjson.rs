//! `sh_env prepfin <economy net>`: the prep end (crate::prepfin) for a front end in another language. One JSON object a line on stdin, one a line on stdout.
//! The first line of the answer tells what is loaded: {"ready": true, "net", "swap", "lay", "leader", "normal", "missing": […]}; "missing" names every switch or
//! file the net still needs (prepfin::missing), and as long as it names one a request is refused.
//!
//! Request {"id"?, "st": the seat's state (below), "us": {"refreshes", "buys", "sells", "steps"}: the prep's counters (econ::encode::St), "sc"?: {"total",
//!   "dmg", "surv", "pen"}: the lineup score the prep's last decision had (absent: the board's now), "tm"? (co-op): {"u": TM_N × TM_UNITS × TM_UI ints, "f":
//!   TM_N × TM_F floats (econ/team.rs), "held": [[base chess id, copies], …]: the pool copies the three teammates hold, "items"?: [[base item id, copies], …]:
//!   the pieces of equipment they hold (an advanced one counts 2), the four seats' stock being one}, "summons"? (true): lay summons out, "overflow"? (false),
//!   "trial"? (as ECON_LAYOUT_TRIAL says): see prepfin::Opts, "search"? (as ECON_LAYOUT_SEARCH, ECON_LAYOUT_UNITE and ECON_BOSS_SEARCH say): true: step 7
//!   (crate::prepsearch), with those switches' numbers or their defaults, false: none, "unite"? (true): false: a normal round's search without the 联防 stage, "ms"?: how
//!   long the search may take (prepsearch::MS), "mates"? (co-op, a leader round's search needs it): the three teammates, each null (out) or {"lp", "band", "level":
//!   the shop's, "board": [["r,c", piece], …] with "k", "id", "it", "d" of a piece as below, "layers": {bond: layers}, "diy"?}, "teamLp"? (the Hidden Core):
//!   the team's life, absent: the seats' "lp" together}
//! Answer {"id", "swaps": [[uid that comes in, uid that goes out], …], "board": [[uid, "r,c", facing, "chess" | "token" | "item", id, summoner's uid], …],
//!   "links": the state's "econLinks" from here on (who faces whom, by the built-in layout: an input of the net, so the next request brings it back as it is),
//!   "sw", "pick", "lc": the steps' records, "search": step 7's (crate::search::run, crate::prepsearch::leader; {"why"} or {"error"}: none, the board is step 6's; null:
//!   not asked for), "check": {"bonds", "cap"}: where the rebuilt seat differs from the "bonds" and "cap" the state brought along
//!   (empty, 0: nowhere), "ms"} or {"id", "error"}
//! A front end carries out the swaps, then puts every piece where "board" has it. A summon taken off a stack has a new uid; its row's last entry and id tell
//! which stack.
//!
//! The state: `state` writes it, `game` reads it. SH_PREP_DUMP=<file> makes every real-battle match (env.rs, coop.rs) append its preps: {"q": request, "a": {"board",
//! "links", "sw", "lc", "search"} as the match went on; a leader round's before ECON_BOSS_SEARCH}, for examples and to check a front end against. Fields:
//!   seed, round, band, lp, funds, pendingFunds, uidSeq (the largest uid in use), level under shop: {level, upgradePrice, freeRefreshes, frozen, slots: [null |
//!   {kind, id, basePrice, frozen, sold}]}
//!   stage, factions, bossId, hiddenBossId, typeSlots, picks: [null | {round, type, key, normal, elite, fly, firstHalf}]: the match's waves (waves::Setup)
//!   boss, hidden, pair: a leader round's prep, the Hidden Core's, a leader field of two seats
//!   disabled, staticOff: bonds off in this match; banned: operators; pool: [[base chess id, copies left], …]
//!   hand, temp: [null | piece], board: [["r,c", piece], …], piece = {u: uid, k: "chess" | "item" | "token", id, it: [items], n: copies in a stack, o: summoner's
//!   uid, d: facing, pc: pool copies in it, br: round it was bought, meta, dm, pf: merge flags}
//!   layers, bondCountBonus, effects, bounties, counters, rc, stats, capBonus, capMin, command, commandMarks, prepsEnded, tempDue, econAcc, econLinks, econBounty
//!   diy: [[tier, character id, skill index, module, slot chess id], …], diyStock: [[slot chess id, copies left], …]: the 自选 operators brought (ECON_DIY=1)
//!   rng: {bots, meta}: the engine's own matches only, so that a dumped prep comes out the same again: the random streams that break the built-in layout's ties
//!   (step 2) and draw what a strategy or trait leaves to chance at the prep's end (band_takecare: the operators whose bonds gain layers), which the layer
//!   forecast of step 4 then draws the same way. A front end cannot know them: absent, they are made of the seed
//!   tiles: [["r,c", "melee" | "ranged" | null], …]: deploy tiles that differ from the data's; bonds: {id: {count, active, tier, layers}}, cap: only checked
//! Absent: empty, 0, null; pool: full. Everything the player sees belongs in it; `bonds` and `cap` from the screen are the cheapest check of the rest.
use crate::data::{BId, Data};
use crate::econ::encode::St;
use crate::env::Shared;
use crate::game::*;
use crate::prepfin::{self, Fin, Net, Opts, Prep, Tables};
use serde_json::{json, Map, Value};
use std::io::{BufRead, Write};

// ---- reading
fn s<'a>(v: &'a Value, k: &str) -> Option<&'a str> { v.get(k).and_then(|x| x.as_str()) }
fn f(v: &Value, k: &str) -> f64 { v.get(k).and_then(|x| x.as_f64()).unwrap_or(0.0) }
fn i(v: &Value, k: &str) -> i64 { f(v, k) as i64 }
fn b(v: &Value, k: &str) -> bool { crate::jsv::truthy(v.get(k)) }
fn own(v: &Value, k: &str) -> Option<String> { s(v, k).map(|x| x.to_string()) }
fn list<'a>(v: &'a Value, k: &str) -> &'a [Value] { v.get(k).and_then(|x| x.as_array()).map(|a| a.as_slice()).unwrap_or(&[]) }
fn strs(v: &Value, k: &str) -> Vec<String> { list(v, k).iter().filter_map(|x| x.as_str().map(|s| s.to_string())).collect() }
fn key(x: &Value) -> Result<Key, String> { let t = x.as_str().unwrap_or(""); t.split_once(',').and_then(|(a, b)| Some((a.trim().parse().ok()?, b.trim().parse().ok()?))).ok_or_else(|| format!("{x} is not a tile \"r,c\"")) }
fn piece(d: &Data, v: &Value) -> Result<Option<Piece>, String> {
    if v.is_null() { return Ok(None); }
    let id = s(v, "id").ok_or("a piece without an id")?;
    let (kind, ix) = match s(v, "k") { Some("chess") => (Kind::Chess, d.cid(id)), Some("item") => (Kind::Item, d.iid(id)), Some("token") => (Kind::Token, d.token_ix.get(id).copied()), x => return Err(format!("piece kind {x:?}")) };
    let ix = ix.ok_or_else(|| format!("{} {id} is unknown to this engine", s(v, "k").unwrap_or("")))?;
    let mut items = vec![];
    for x in list(v, "it") { items.extend(piece(d, x)?); }
    Ok(Some(Piece { uid: i(v, "u") as u32, kind, id: ix, items, count: v.get("n").and_then(|x| x.as_i64()), owner_uid: v.get("o").and_then(|x| x.as_u64()).map(|x| x as u32), pool_copies: i(v, "pc"), bought_round: i(v, "br"),
        meta: v.get("meta").and_then(|x| x.as_object()).cloned().unwrap_or_default(), dir: s(v, "d").and_then(Dir::parse), defer_merge: b(v, "dm"), pending_fusion: b(v, "pf"), merged_into: None }))
}
fn bond_nums(d: &Data, v: &Value, k: &str) -> Vec<(BId, f64)> { v.get(k).and_then(|x| x.as_object()).map(|o| o.iter().filter_map(|(k, x)| Some((d.bid(k)?, x.as_f64()?))).collect()).unwrap_or_default() }
const RC: [&str; 6] = ["refreshes", "buys", "sells", "spent", "gainedChess", "arts"];

/// a seat's state as a Game in its prep. The caller holds a crate::diy::ViewGuard: the 自选 data view is this thread's
pub fn game<'d>(sh: &'d Shared, v: &Value) -> Result<Game<'d>, String> {
    let d = &sh.d;
    let mut g = Game::new(d, v.get("seed").and_then(|x| x.as_u64()).unwrap_or(0) as u32);
    let bonds = |k: &str| -> Vec<BId> { strs(v, k).iter().filter_map(|x| d.bid(x)).collect() };
    let picks = list(v, "picks").iter().map(|p| if p.is_object() { Some(crate::waves::Pick { round: i(p, "round"), ty: own(p, "type").unwrap_or_default(), key: own(p, "key").unwrap_or_default(), normal: own(p, "normal"), elite: own(p, "elite"), fly: b(p, "fly"), first_half: b(p, "firstHalf") }) } else { None }).collect();
    let stream = |k: &str| v.get("rng").and_then(|x| x.get(k)).and_then(|x| x.as_u64()).map(|x| crate::rng::Rng::from_state(x as u32));
    if let Some(x) = stream("bots") { g.rng_bots = x; }
    if let Some(x) = stream("meta") { g.rng_meta = x; }
    g.setup = crate::waves::Setup { stage_id: own(v, "stage"), factions: strs(v, "factions"), boss_id: own(v, "bossId"), hidden_boss_id: own(v, "hiddenBossId"), type_slots: strs(v, "typeSlots"), picks };
    g.stage_id = g.setup.stage_id.clone(); g.boss_id = g.setup.boss_id.clone();
    g.round = v.get("round").and_then(|x| x.as_i64()).ok_or("the state has no round")?;
    g.phase = Phase::Prep; g.ready = false; g.alive = true; g.real_battles = true;
    g.disabled_bonds = bonds("disabled"); g.static_inactive_bonds = bonds("staticOff"); g.bond_choice = None;
    g.banned_chess = strs(v, "banned").iter().filter_map(|x| d.cid(x)).collect();
    g.pool = crate::pool::SharedPool::new(d, &g.banned_chess);
    for x in list(v, "pool") { if let Some(e) = x[0].as_str().and_then(|c| d.cid(c)).and_then(|c| g.pool.entries.get_mut(c as usize)).and_then(|e| e.as_mut()) { e.left = x[1].as_i64().unwrap_or(e.left); } }
    g.band_id = own(v, "band"); g.lp = f(v, "lp"); g.funds = f(v, "funds"); g.pending_funds = f(v, "pendingFunds");
    let slot = |x: &Value| -> Option<Slot> {
        let id = s(x, "id")?; let (kind, ix) = if s(x, "kind") == Some("chess") { (Kind::Chess, d.cid(id)?) } else { (Kind::Item, d.iid(id)?) };
        Some(Slot { kind, id: ix, base_price: f(x, "basePrice"), frozen: b(x, "frozen"), sold: b(x, "sold") })
    };
    let sp = &v["shop"];
    g.shop.level = i(sp, "level"); g.shop.upgrade_price = f(sp, "upgradePrice"); g.shop.free_refreshes = i(sp, "freeRefreshes"); g.shop.frozen = b(sp, "frozen");
    g.shop.slots = list(sp, "slots").iter().map(slot).collect();
    if v.get("diy").map(|x| x.is_array()).unwrap_or(false) {
        let tab = sh.diy.ok_or("the seat has 自选 operators: ECON_DIY=1 is not set")?;
        let mut picks = vec![];
        for x in list(v, "diy") {
            let (t, ch, sk, sl) = (x[0].as_i64().unwrap_or(0), x[1].as_str().unwrap_or(""), x[2].as_i64().unwrap_or(0), x[4].as_str().unwrap_or(""));
            let ti = tab.tier_ix(t).ok_or_else(|| format!("自选 tier {t}"))?; let tr = &tab.tiers[ti];
            let ci = tr.cands.iter().position(|c| c.char_id == ch && c.skill_index == sk).ok_or_else(|| format!("自选 {ch} skill {sk} is not in the table"))?;
            let base = d.cid(sl).ok_or_else(|| format!("自选 slot {sl}"))?; let si = tr.slots.iter().position(|c| *c == base).ok_or_else(|| format!("自选 slot {sl}"))?;
            picks.push(crate::diy::DiyPick { base, golden: d.ch_raw(base).golden.ok_or("自选 slot without an elite form")?, tier: t, ti, ci, si });
        }
        let off = g.diy_off();
        g.diy_apply(&crate::diy::BringSt { tier: 0, picks, used_owned: vec![], off, tab });
        for x in list(v, "diyStock") { if let (Some(c), Some(st)) = (x[0].as_str().and_then(|c| d.cid(c)), g.diy.as_mut()) { if let Some(e) = st.stock.iter_mut().find(|e| e.0 == c) { e.1.left = x[1].as_i64().unwrap_or(0); } } }
    }
    let hand = list(v, "hand");
    if hand.len() > HAND_SIZE { return Err(format!("hand: {} places, there are {HAND_SIZE}", hand.len())); }
    for (k, p) in hand.iter().enumerate() { g.hand[k] = piece(d, p)?; }
    g.temp = vec![]; for p in list(v, "temp") { g.temp.push(piece(d, p)?); }
    while g.temp.len() < TEMP_SIZE { g.temp.push(None); }
    g.board = Board::default(); for x in list(v, "board") { if let Some(p) = piece(d, &x[1])? { g.board.v.push((key(&x[0])?, p)); } }
    let mut uids: Vec<u32> = vec![];
    for p in g.hand.iter().chain(g.temp.iter()).flatten().chain(g.board.v.iter().map(|x| &x.1)) { uids.push(p.uid); uids.extend(p.items.iter().map(|x| x.uid)); }
    g.uid_seq = (i(v, "uidSeq") as u32).max(uids.iter().copied().max().unwrap_or(0));
    uids.sort_unstable(); let n = uids.len(); uids.dedup(); if uids.len() != n { return Err("two pieces share a uid".into()); }
    g.preps_ended = i(v, "prepsEnded"); g.temp_due = list(v, "tempDue").iter().filter_map(|x| Some((x[0].as_u64()? as u32, x[1].as_i64()?))).collect();
    g.layers = bond_nums(d, v, "layers"); g.bond_count_bonus = bond_nums(d, v, "bondCountBonus").into_iter().map(|x| (x.0, x.1 as i64)).collect();
    g.effects = list(v, "effects").iter().filter_map(|x| x.as_object().cloned()).collect();
    g.bounties = list(v, "bounties").iter().map(|x| Bounty { id: own(x, "id").unwrap_or_default(), card: x.get("card").cloned().unwrap_or(Value::Null), rounds_left: i(x, "roundsLeft"), chooser: own(x, "chooser"), econ_pick: x.get("econPick").and_then(|c| c.as_i64()) }).collect();
    g.counters = v.get("counters").and_then(|x| x.as_object()).cloned().unwrap_or_default();
    let r = &v["rc"];
    g.rc = RoundStats { refreshes: i(r, "refreshes"), buys: i(r, "buys"), sells: i(r, "sells"), spent: f(r, "spent"), gained_chess: i(r, "gainedChess"), arts: i(r, "arts"),
        extra: r.as_object().map(|o| o.iter().filter(|(k, _)| !RC.contains(&k.as_str())).filter_map(|(k, x)| Some((k.clone(), x.as_f64()?))).collect()).unwrap_or_default() };
    let t = &v["stats"];
    g.stats = Stats { dmg_dealt: f(t, "dmgDealt"), kills: f(t, "kills"), leaks: f(t, "leaks"), gold: f(t, "gold"), refreshes: i(t, "refreshes"), merges: i(t, "merges"), item_merges: i(t, "itemMerges"), items_equipped: i(t, "itemsEquipped"),
        boss_damage: f(t, "bossDamage"), lp_lost: f(t, "lpLost"), buys: i(t, "buys"), sells: i(t, "sells"), perfect_rounds: i(t, "perfectRounds"), funds_gained: f(t, "fundsGained"), healing: f(t, "healing"), perfect_streak: i(t, "perfectStreak") };
    g.deploy_cap_bonus = i(v, "capBonus"); g.deploy_cap_min = i(v, "capMin");
    g.command = v.get("command").filter(|x| x.is_object()).map(|c| Command { band_id: own(c, "bandId").unwrap_or_default(), current_effect_id: own(c, "currentEffectId"), swapped: b(c, "swapped"),
        records: list(c, "records").iter().map(|x| CommandRecord { effect_id: own(x, "effectId").unwrap_or_default(), current_cost: f(x, "currentCost"), used: i(x, "used"), round: i(x, "round"), ready_round: i(x, "readyRound"), total_used: i(x, "totalUsed") }).collect() });
    g.command_marks = list(v, "commandMarks").to_vec();
    g.econ_acc = bond_nums(d, v, "econAcc"); g.econ_links = list(v, "econLinks").iter().filter_map(|x| Some((x[0].as_u64()? as u32, x[1].as_u64()? as u32))).collect(); g.econ_bounty = f(v, "econBounty");
    if b(v, "boss") {
        let bid = if b(v, "hidden") { g.setup.hidden_boss_id.clone() } else { g.boss_id.clone() }.ok_or("a leader round without its leader")?;
        g.boss_wave = Some(crate::waves::build_boss_wave(d, &g.setup, g.round, &bid, !b(v, "pair")));
    } else { g.wave = Some(crate::waves::build_normal_wave(d, &g.setup, g.round)); }
    g.deploy_map = None; g.deploy_field = None; g.deploy_map_now(); g.legality_stale = false;
    if let Some(m) = g.deploy_map.as_mut() {
        for x in list(v, "tiles") {
            let k = key(&x[0])?;
            match (m.iter().position(|e| e.0 == k), x[1].as_str()) { (Some(i), Some(c)) => m[i].1 = c == "melee", (Some(i), None) => { m.remove(i); } (None, Some(c)) => m.push((k, c == "melee")), (None, None) => {} }
        }
    }
    g.bonds = g.compute_bonds();
    Ok(g)
}

// ---- writing
fn piece_json(g: &Game, p: &Piece) -> Value {
    let mut o = Map::new();
    for (k, v) in [("u", json!(p.uid)), ("k", json!(p.kind.as_str())), ("id", json!(g.id_str(p))), ("it", Value::Array(p.items.iter().map(|x| piece_json(g, x)).collect())), ("n", json!(p.count)), ("o", json!(p.owner_uid)),
        ("d", json!(p.dir.map(|d| d.as_str()))), ("pc", json!(p.pool_copies)), ("br", json!(p.bought_round)), ("meta", json!(p.meta)), ("dm", json!(p.defer_merge)), ("pf", json!(p.pending_fusion))] {
        if !(v.is_null() || v == json!([]) || v == json!({}) || v == json!(false)) { o.insert(k.into(), v); }
    }
    Value::Object(o)
}
/// the state of a seat in its prep, as `game` reads it
pub fn state(g: &Game) -> Value {
    let d = g.d;
    let ids = |v: &[BId]| json!(v.iter().map(|b| d.bond(*b).id.clone()).collect::<Vec<_>>());
    let nums = |v: &mut dyn Iterator<Item = (BId, f64)>| Value::Object(v.map(|(b, x)| (d.bond(b).id.clone(), json!(x))).collect());
    let w = g.boss_wave.as_ref().filter(|_| g.wave.is_none());
    let t = &g.stats;
    let mut rc: Map<String, Value> = RC.iter().map(|k| k.to_string()).zip([json!(g.rc.refreshes), json!(g.rc.buys), json!(g.rc.sells), json!(g.rc.spent), json!(g.rc.gained_chess), json!(g.rc.arts)]).collect();
    for (k, x) in &g.rc.extra { rc.insert(k.clone(), json!(x)); }
    let hidden = w.is_some() && Some(g.round) == d.hidden_round() && g.round != d.boss_round();
    let mut v = json!({
        "seed": g.seed, "round": g.round, "band": g.band_id, "lp": g.lp, "funds": g.funds, "pendingFunds": g.pending_funds, "uidSeq": g.uid_seq, "rng": { "bots": g.rng_bots.state(), "meta": g.rng_meta.state() },
        "shop": { "level": g.shop.level, "upgradePrice": g.shop.upgrade_price, "freeRefreshes": g.shop.free_refreshes, "frozen": g.shop.frozen,
            "slots": g.shop.slots.iter().map(|x| x.as_ref().map(|x| json!({ "kind": x.kind.as_str(), "id": if x.kind == Kind::Chess { d.ch(x.id).id.clone() } else { d.it(x.id).id.clone() }, "basePrice": x.base_price, "frozen": x.frozen, "sold": x.sold }))).collect::<Vec<_>>() },
        "stage": g.setup.stage_id, "factions": g.setup.factions, "bossId": g.setup.boss_id, "hiddenBossId": g.setup.hidden_boss_id, "typeSlots": g.setup.type_slots,
        "picks": g.setup.picks.iter().map(|p| p.as_ref().map(|p| json!({ "round": p.round, "type": p.ty, "key": p.key, "normal": p.normal, "elite": p.elite, "fly": p.fly, "firstHalf": p.first_half }))).collect::<Vec<_>>(),
        "boss": w.is_some(), "hidden": hidden, "pair": w.map(|w| !w.template_id.as_deref().unwrap_or("").ends_with("_s")).unwrap_or(false),
        "disabled": ids(&g.disabled_bonds), "staticOff": ids(&g.static_inactive_bonds), "banned": g.banned_chess.iter().map(|c| d.ch_raw(*c).id.clone()).collect::<Vec<_>>(),
        "pool": g.pool.order.iter().filter_map(|&c| g.pool.entries[c as usize].map(|e| json!([d.ch_raw(c).id, e.left]))).collect::<Vec<_>>(),
        "hand": g.hand.iter().map(|p| p.as_ref().map(|p| piece_json(g, p))).collect::<Vec<_>>(), "temp": g.temp.iter().map(|p| p.as_ref().map(|p| piece_json(g, p))).collect::<Vec<_>>(),
        "board": g.board.v.iter().map(|(k, p)| json!([key_str(*k), piece_json(g, p)])).collect::<Vec<_>>(),
        "layers": nums(&mut g.layers.iter().copied()), "bondCountBonus": nums(&mut g.bond_count_bonus.iter().map(|x| (x.0, x.1 as f64))), "effects": g.effects,
        "bounties": g.bounties.iter().map(|x| json!({ "id": x.id, "card": x.card, "roundsLeft": x.rounds_left, "chooser": x.chooser, "econPick": x.econ_pick })).collect::<Vec<_>>(),
        "counters": g.counters, "rc": rc, "capBonus": g.deploy_cap_bonus, "capMin": g.deploy_cap_min, "commandMarks": g.command_marks, "prepsEnded": g.preps_ended, "tempDue": g.temp_due,
        "econAcc": nums(&mut g.econ_acc.iter().copied()), "econLinks": g.econ_links, "econBounty": g.econ_bounty, "cap": g.deploy_cap()
    });
    v["stats"] = json!({ "dmgDealt": t.dmg_dealt, "kills": t.kills, "leaks": t.leaks, "gold": t.gold, "refreshes": t.refreshes, "merges": t.merges, "itemMerges": t.item_merges, "itemsEquipped": t.items_equipped, "bossDamage": t.boss_damage,
        "lpLost": t.lp_lost, "buys": t.buys, "sells": t.sells, "perfectRounds": t.perfect_rounds, "fundsGained": t.funds_gained, "healing": t.healing, "perfectStreak": t.perfect_streak });
    v["bonds"] = Value::Object(g.bonds.iter().enumerate().filter_map(|(i, x)| x.as_ref().map(|x| (d.bond(i as BId).id.clone(), json!({ "count": x.count, "active": x.active, "tier": x.tier, "layers": x.layers })))).collect());
    if let Some(c) = &g.command { v["command"] = json!({ "bandId": c.band_id, "currentEffectId": c.current_effect_id, "swapped": c.swapped,
        "records": c.records.iter().map(|r| json!({ "effectId": r.effect_id, "currentCost": r.current_cost, "used": r.used, "round": r.round, "readyRound": r.ready_round, "totalUsed": r.total_used })).collect::<Vec<_>>() }); }
    if let Some(y) = &g.diy {
        v["diy"] = y.roster.iter().map(|p| { let c = y.cand(p); json!([p.tier, c.char_id, c.skill_index, c.uni_equip_id, d.ch_raw(p.base).id]) }).collect();
        v["diyStock"] = y.stock.iter().map(|x| json!([d.ch_raw(x.0).id, x.1.left])).collect();
    }
    v
}
/// uids of teammate j's pieces start here × j
pub const FAR: u32 = 1_000_000;
/// the state of teammate `j` (1 …) from the front end's own, `st`, and what the screen shows of it, `m` (module comment, "mates"): the match's part is `st`'s, what nobody else
/// sees (its cards, 整备区, funds) is left out
pub fn mate(st: &Value, m: &Value, j: usize) -> Value {
    let mut v = st.clone();
    let mut u = FAR * j as u32;
    let mut row = |x: &Value| {
        let mut p = x[1].clone();
        u += 1; p["u"] = json!(u);
        for y in p.get_mut("it").and_then(|y| y.as_array_mut()).into_iter().flatten() { u += 1; y["u"] = json!(u); y["k"] = json!("item"); }
        json!([x[0], p])
    };
    let rows: Vec<Value> = list(m, "board").iter().filter(|x| s(&x[1], "k") != Some("token")).map(&mut row).collect();
    for k in ["hand", "temp", "effects", "bounties", "econLinks", "tempDue", "diyStock", "commandMarks", "tiles"] { v[k] = json!([]); }
    for k in ["bondCountBonus", "counters", "econAcc", "rc", "stats"] { v[k] = json!({}); }
    for k in ["command", "cap", "bonds"] { v[k] = Value::Null; }
    for (k, x) in [("lp", json!(f(m, "lp"))), ("band", m["band"].clone()), ("board", Value::Array(rows)), ("layers", m["layers"].clone()), ("diy", m["diy"].clone()), ("uidSeq", json!(FAR * 4)), ("funds", json!(0)), ("pendingFunds", json!(0)),
        ("shop", json!({ "level": m.get("level").cloned().unwrap_or(json!(1)) }))] { v[k] = x; }
    v
}
/// a request of the seat as it stands ("overflow" true: the match's own prep end resolves the queue)
pub fn request(g: &Game, st: &St, score: Option<(f64, f64, f64, f64)>) -> Value {
    let mut q = json!({ "st": state(g), "us": { "refreshes": st.refreshes, "buys": st.buys, "sells": st.sells, "steps": st.steps }, "overflow": true });
    if let Some(x) = score { q["sc"] = json!({ "total": x.0, "dmg": x.1, "surv": x.2, "pen": x.3 }); }
    if let Some(t) = crate::econ::team::current() { q["tm"] = json!({ "u": t.u, "f": t.f, "held": t.held.iter().enumerate().filter(|x| *x.1 != 0).map(|(c, n)| json!([g.d.ch_raw(c as u16).id, n])).collect::<Vec<_>>(),
        "items": g.mates_items.iter().enumerate().filter(|x| *x.1 != 0).map(|(c, n)| json!([g.d.it(c as u16).id, n])).collect::<Vec<_>>() }); }
    q
}
/// [uid, "r,c", facing, kind, id, summoner's uid] of every piece on the board
pub fn board(g: &Game) -> Value { Value::Array(g.board.v.iter().map(|(k, p)| json!([p.uid, key_str(*k), p.dir.unwrap_or(Dir::Right).as_str(), p.kind.as_str(), g.id_str(p), p.owner_uid])).collect()) }

/// SH_PREP_DUMP (module comment)
pub fn dump_on() -> bool { static C: std::sync::OnceLock<bool> = std::sync::OnceLock::new(); *C.get_or_init(|| std::env::var("SH_PREP_DUMP").map(|v| !v.is_empty()).unwrap_or(false)) }
/// one line of it: the request made before the prep end, and the seat after it
pub fn dump(q: Value, g: &Game, sw: &[Value], lc: Option<&Value>, search: Option<&Value>) {
    static F: std::sync::OnceLock<std::sync::Mutex<std::fs::File>> = std::sync::OnceLock::new();
    let now = |x: &&Value| x["r"] == json!(g.round);
    let l = json!({ "q": q, "a": { "board": board(g), "links": g.econ_links, "sw": sw.iter().filter(now).collect::<Vec<_>>(), "lc": lc.filter(now), "search": search.filter(now) } }).to_string() + "\n";
    let f = F.get_or_init(|| { let p = std::env::var("SH_PREP_DUMP").unwrap(); std::sync::Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&p).unwrap_or_else(|e| panic!("SH_PREP_DUMP {p}: {e}"))) });
    let _ = f.lock().unwrap().write_all(l.as_bytes());
}

// ---- answering
struct NoTeam;
impl Drop for NoTeam { fn drop(&mut self) { crate::econ::team::set(None); } }
fn team(d: &Data, v: &Value) -> Result<Option<std::sync::Arc<crate::econ::team::Team>>, String> {
    use crate::econ::team::{Team, TM_F, TM_N, TM_UI, TM_UNITS};
    let Some(t) = v.get("tm").filter(|x| x.is_object()) else { return Ok(None) };
    let mut held = vec![0i64; d.chess.len()];
    for x in list(t, "held") { if let Some(c) = x[0].as_str().and_then(|k| d.cid(k)) { held[d.base_chess(c) as usize] += x[1].as_i64().unwrap_or(0); } }
    let t = Team { u: list(t, "u").iter().map(|x| x.as_i64().unwrap_or(0) as i16).collect(), f: list(t, "f").iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect(), held };
    if t.u.len() != TM_N * TM_UNITS * TM_UI || t.f.len() != TM_N * TM_F { return Err(format!("tm: {} ints and {} floats, not {} and {}", t.u.len(), t.f.len(), TM_N * TM_UNITS * TM_UI, TM_N * TM_F)); }
    Ok(Some(std::sync::Arc::new(t)))
}
fn check(g: &Game, v: &Value) -> Value {
    let mut off = vec![];
    for (k, x) in v.get("bonds").and_then(|x| x.as_object()).into_iter().flatten() {
        let Some(id) = g.d.bid(k) else { off.push(k.clone()); continue };
        let (c, a, t, l) = g.bonds[id as usize].map(|s| (s.count, s.active, s.tier, s.layers)).unwrap_or((0.0, false, 0, 0.0));
        if c != f(x, "count") || a != b(x, "active") || (a && t != i(x, "tier")) || (l - f(x, "layers")).abs() > 1e-9 { off.push(format!("{k}: {c} / {a} / {t} / {l} here, {} / {} / {} / {} given", f(x, "count"), b(x, "active"), i(x, "tier"), f(x, "layers"))); }
    }
    json!({ "bonds": off, "cap": if v.get("cap").is_some() { g.deploy_cap() - i(v, "cap") } else { 0 } })
}
/// step 7 on the board of step 6: its record, null when it was not asked for. A battle that cannot be fought costs the search, not the layout
fn search(sh: &'static Shared, gc: &crate::teach::GenCfg, g: &mut Game<'static>, q: &Value, placed: &crate::teach::Plan) -> Value {
    let want = q.get("search").and_then(|x| x.as_bool());
    if want == Some(false) { return Value::Null; }
    let (ask, r) = (want == Some(true), g.round);
    let set = |e: String| json!({ "r": r, "error": e });
    let (sc, un, bc) = match (crate::search::env(), crate::search::env_unite(), crate::coop::leader::env()) {
        (Ok(a), Ok(b), Ok(c)) => (a.or(ask.then(Default::default)), b.or(ask.then(Default::default)), c.or(ask.then(Default::default))),
        (a, b, c) => return set([a.err(), b.err(), c.err()].into_iter().flatten().collect::<Vec<_>>().join("; ")),
    };
    let boss = g.wave.is_none();
    let mates = list(q, "mates");
    if if boss { bc.is_none() } else { sc.is_none() } { return Value::Null; }
    if boss && sh.d.is_solo() { return json!({ "r": r, "why": "solo" }); }
    if boss && mates.is_empty() { return json!({ "r": r, "why": "mates" }); }
    let mut t = g.clone();
    let view = crate::diy::take_view();
    crate::diy::put_view(view.clone());
    let run = std::panic::AssertUnwindSafe(|| {
        let st = if boss { state(&t) } else { Value::Null };
        let team: Vec<Option<Value>> = if boss { mates.iter().take(crate::coop::SEATS - 1).enumerate().map(|(j, m)| (f(m, "lp") > 0.0).then(|| mate(&st, m, j + 1))).collect() } else { vec![] };
        let a = crate::prepsearch::Ask { ms: q.get("ms").and_then(|x| x.as_u64()), unite: q.get("unite").and_then(|x| x.as_bool()).unwrap_or(true), mates: crate::econ::team::current().map(|t| t.living()).unwrap_or(0),
            team: &team, team_lp: q.get("teamLp").and_then(|x| x.as_f64()), placed: Some(placed) };
        if boss { crate::prepsearch::leader(sh, gc, &mut t, &bc.unwrap(), &a) } else { Ok(crate::prepsearch::normal(sh, &mut t, &sc.unwrap(), un.as_ref(), &a).unwrap_or(Value::Null)) }
    });
    let out = std::panic::catch_unwind(run);
    crate::diy::put_view(view);   // (the seat's own, whatever broke off)
    match out {
        Ok(Ok(x)) => { *g = t; x }
        Ok(Err(e)) => set(e),
        Err(e) => set(e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default()),
    }
}
/// one request with the engine's own forward of Shared's net
pub fn answer(sh: &'static Shared, gc: &crate::teach::GenCfg, q: &Value) -> Result<Value, String> {
    let _view = crate::diy::ViewGuard::new();
    let t0 = std::time::Instant::now();
    let net = sh.attn.as_ref().ok_or("no attention net")?;
    let mut g = game(sh, &q["st"])?;
    let chk = check(&g, &q["st"]);
    let _clear = NoTeam;
    crate::econ::team::set(team(&sh.d, q)?);
    for x in list(&q["tm"], "items") { if let Some(c) = x[0].as_str().and_then(|k| sh.d.iid(k)) {
        if g.mates_items.len() < sh.d.items.len() { g.mates_items.resize(sh.d.items.len(), 0); }
        g.mates_items[sh.d.it(c).base as usize] += x[1].as_i64().unwrap_or(0);
    } }
    let us = &q["us"];
    let p = Prep { st: St { refreshes: i(us, "refreshes"), buys: i(us, "buys"), sells: i(us, "sells"), steps: i(us, "steps") }, score: q.get("sc").filter(|x| x.is_object()).map(|x| (f(x, "total"), f(x, "dmg"), f(x, "surv"), f(x, "pen"))) };
    let o = Opts { summons: q.get("summons").and_then(|x| x.as_bool()).unwrap_or(true), overflow: b(q, "overflow"), trial: q.get("trial").and_then(|x| x.as_bool()) };
    let mut logits = prepfin::forward(net);
    let Fin { swapped, sw, pick, lc, placed } = prepfin::finish(&mut g, &Tables { tabs: &sh.tabs, score: &sh.score, gains: &sh.gains }, gc, &p, o, &mut Net { swap: net.has_swap(), lay: net.has_lay(), logits: &mut logits })?;
    let se = search(sh, gc, &mut g, q, &placed);
    Ok(json!({ "swaps": swapped, "board": board(&g), "links": g.econ_links, "sw": sw, "pick": pick, "lc": lc, "search": se, "check": chk, "ms": t0.elapsed().as_millis() as u64 }))
}
/// the command (module comment)
pub fn serve(net: &str) {
    let mode = std::env::var("ECON_MODE").ok().filter(|m| !m.is_empty()).unwrap_or_else(|| "mode_single_20".into());
    // a file that is not there would stop the loading below with a panic: say which one, and refuse the requests by it
    let files = [net.to_string(), format!("{net}.json")].into_iter().chain(["ECON_GEN_RS", "ECON_GEN_RS_NORMAL", "ECON_STAKE_TAB"].iter().filter_map(|k| std::env::var(k).ok().filter(|v| !v.is_empty())));
    let lost: Vec<String> = files.filter(|f| !std::path::Path::new(f).is_file()).map(|f| format!("{f}: no such file")).collect();
    if !lost.is_empty() {
        println!("{}", json!({ "ready": false, "net": net, "mode": mode, "missing": lost }));
        for line in std::io::stdin().lock().lines().map_while(Result::ok).filter(|l| !l.trim().is_empty()) {
            let id = serde_json::from_str::<Value>(&line).ok().and_then(|q| q.get("id").cloned());
            println!("{}", match id { Some(id) => json!({ "error": lost.join("; "), "id": id }), None => json!({ "error": lost.join("; ") }) });
        }
        return;
    }
    let sh: &'static Shared = Box::leak(Box::new(Shared::load_mode(Some(net), &mode)));   // (the search's threads hold it)
    let (swap, lay) = sh.attn.as_ref().map(|n| (n.has_swap(), n.has_lay())).unwrap_or((false, false));
    let gc = crate::teach::GenCfg::from_env();
    let mut miss = prepfin::missing(swap, lay);
    if sh.attn.is_none() { miss.push(format!("{net} is not an attention net")); }
    let path = |m: Option<&crate::gen::GenRs>| m.map(|m| m.path.clone());
    let mut out = std::io::stdout().lock();
    let mut say = |v: Value| { let _ = writeln!(out, "{v}").and_then(|_| out.flush()); };
    say(json!({ "ready": miss.is_empty(), "net": net, "mode": mode, "swap": swap, "lay": lay, "leader": path(crate::gen::rs()), "normal": path(crate::gen::rs_normal()), "missing": miss }));
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() { continue; }
        let q: Value = match serde_json::from_str(&line) { Ok(q) => q, Err(e) => { say(json!({ "error": format!("not JSON: {e}") })); continue; } };
        let r = if !miss.is_empty() { Err(miss.join("; ")) } else {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| answer(sh, gc.as_ref().unwrap(), &q)))
                .unwrap_or_else(|p| Err(format!("panic: {}", p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default())))
        };
        let mut a = r.unwrap_or_else(|e| json!({ "error": e }));
        if let Some(id) = q.get("id") { a["id"] = id.clone(); }
        say(a);
    }
}

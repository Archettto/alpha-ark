//! Target enumeration is deterministic: no trial rolls in observations. Bind actions to
//! the live effect and a concrete target, then re-check both at the time of execution.
use super::*;
use crate::data::{BId, CId};
use serde_json::json;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    None,
    Unit(u32),
    Slot(usize),
    Tile(i32, i32),
}

impl Target {
    pub fn json(self) -> Value {
        match self {
            Self::None => json!({}),
            Self::Unit(uid) => json!({"uid":uid}),
            Self::Slot(slot) => json!({"slot":slot}),
            Self::Tile(row, col) => json!({"row":row,"col":col}),
        }
    }
}

pub(super) fn plan(row: &Value) -> Option<(&str, Map<String, Value>)> {
    buffs(row).iter().find_map(|b| {
        let k = st(b, "key")?;
        PLAN_KEYS.contains(&k).then(|| (k, params_of(b)))
    })
}
fn n(p: &Map<String, Value>, k: &str) -> i64 {
    crate::jsv::to_number(p.get(k)) as i64
}

impl<'d> Game<'d> {
    pub(crate) fn command_slots(&self) -> Vec<usize> {
        self.shop
            .slots
            .iter()
            .enumerate()
            .filter_map(|(i, s)| s.as_ref().filter(|v| !v.sold && v.kind == Kind::Chess).map(|_| i))
            .collect()
    }

    fn stock_for(&self, tier: i64, exact: bool, bond: Option<BId>) -> bool {
        let valid = |id: CId, left: i64, t: i64| {
            left > 0 && (t == tier || !exact && t < tier) && bond.is_none_or(|b| self.d.ch(id).bonds.contains(&b))
        };
        self.pool
            .order
            .iter()
            .any(|&c| self.pool.entries[c as usize].is_some_and(|e| valid(c, e.left, e.tier)))
            || self.diy_stock_entries().into_iter().any(|(c, l, t)| valid(c, l, t))
    }
    fn item_slot(&self) -> usize {
        self.shop
            .layout
            .map(|l| l.0)
            .unwrap_or_else(|| self.d.shop_slots(self.shop.level).0 as usize)
    }
    fn command_tiles(&self, build: bool) -> Vec<Target> {
        let Some(stage) = self.stage_id.as_deref().and_then(|s| self.d.rec("stages", s)) else {
            return vec![];
        };
        let field = self.deploy_field_of();
        let deploy = crate::board::build_deploy_map(self.d, self.stage_id.as_deref(), field);
        let mut out = vec![];
        for r in FIELD_R0..=FIELD_R1 {
            for c in FIELD_C0..=FIELD_C1 {
                let (sr, sc) = crate::board::field_tile(field, r, c);
                let Some(ch) = stage["rows"][sr as usize]
                    .as_str()
                    .and_then(|l| l.chars().nth(sc as usize))
                else {
                    continue;
                };
                let tile = &stage["tiles"][ch.to_string()];
                if tile["passable"] != "ALL" {
                    continue;
                }
                if build {
                    if self.board.get((r, c)).is_some() || !deploy.iter().any(|x| x.0 == (r, c)) {
                        continue;
                    }
                } else if matches!(st(tile, "tileKey"), Some("tile_start" | "tile_end")) {
                    continue;
                }
                if !self.command_marks.iter().any(|m| {
                    m["row"] == r && m["col"] == c && (m["persistent"] == true || m["round"] == self.round)
                }) {
                    out.push(Target::Tile(r, c))
                }
            }
        }
        out
    }

    pub fn command_targets(&self) -> Vec<Target> {
        if self.gate().is_err() || !self.command_drafts.is_empty() {
            return vec![];
        }
        let Some(s) = self.command_skill() else { return vec![] };
        if self.command_reason(s).is_some() {
            return vec![];
        }
        let Some((key, p)) = plan(s) else { return vec![] };
        let lv = self.shop.level;
        let bond = p.get("bond").and_then(Value::as_str).and_then(|id| self.d.bid(id));
        let d = self.d;
        if p.contains_key("bond") && bond.is_none() {
            return vec![];
        }
        match st(s, "targetType").unwrap_or_default() {
            "NO_TARGET" => {
                let exists = match key {
                    "skill_gain_bond_char" => self.stock_for(lv, false, bond),
                    "skill_refresh_shop_high_tier" => self.stock_for(6.min(lv + n(&p, "lv_up")), true, None),
                    "skill_take_shop_char" | "skill_gain_all_shop_char" => !self.command_slots().is_empty(),
                    "skill_change_shop_equip" => {
                        let i = self.item_slot();
                        let old = self.shop.slots.get(i).and_then(|x| x.as_ref()).map(|s| s.id);
                        i < self.shop.slots.len()
                            && (1..=lv.min(6) as usize).any(|t| {
                                d.shop_items_by_tier[t].iter().any(|&id| {
                                    Some(id) != old && self.item_can_gain(id) && item_w(&d.it(id).id) > 0.
                                })
                            })
                    }
                    "skill_drop_hp_to_low_gain_coin" => {
                        !self.d.is_solo()
                            && self
                                .counters
                                .get("command:ally")
                                .and_then(|v| v["lp"].as_f64())
                                .is_some_and(|lp| lp > 0. && lp < self.lp)
                    }
                    _ => true,
                };
                if exists {
                    vec![Target::None]
                } else {
                    vec![]
                }
            }
            "COMMON_CHESS" => self
                .board
                .v
                .iter()
                .map(|x| &x.1)
                .chain(self.hand.iter().flatten())
                .filter(|v| {
                    if v.kind != Kind::Chess {
                        return false;
                    }
                    let ch = d.ch(v.id);
                    match key {
                        "skill_mark_char_inst_tag" if p.get("cond").and_then(Value::as_str) != Some("gold") => {
                            true
                        }
                        "skill_mark_char_inst_tag" | "skill_upgrade_char" => {
                            !ch.is_golden && d.golden_chess(v.id).is_some()
                        }
                        "skill_trigger_garr_event" | "skill_garr_event_extra_exec" => ch
                            .garrisons
                            .iter()
                            .any(|gid| d.garrison(gid).is_some_and(|g| g.raw["eventType"] == p["event"])),
                        "skill_act_bond_grow_garr_cnt" => {
                            self.meta_bonds_uid(v.uid, Some(v)).iter().any(|&b| self.bond_active(b))
                        }
                        "skill_transform_char_up_tier" => {
                            self.stock_for((d.chess_tier(v.id) + 1).min(6), true, None)
                        }
                        "skill_remove_gain_bond_char" => self.stock_for(d.chess_tier(v.id), false, bond),
                        _ => true,
                    }
                })
                .map(|v| Target::Unit(v.uid))
                .collect(),
            "SHOP_SLOT" => self
                .shop
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, x)| {
                    let x = x.as_ref()?;
                    if x.sold {
                        return None;
                    }
                    let ok = if st(s, "targetFilterType") == Some("EQUIP") {
                        x.kind == Kind::Item
                            && d.it(x.id).raw["itemType"] == "EQUIP"
                            && !st(&d.it(x.id).raw, "desc").unwrap_or("").contains("装备时销毁")
                    } else {
                        x.kind == Kind::Chess
                            && self.stock_for(d.chess_tier(x.id), key == "skill_transform_char_same_tier", bond)
                    };
                    ok.then_some(Target::Slot(i))
                })
                .collect(),
            "MAP_TILE" => self.command_tiles(st(s, "targetFilterType") == Some("PASSABLE_AND_BUILDABLE")),
            _ => vec![],
        }
    }

    pub fn command_usable_no_target(&self) -> Option<&'d str> {
        let s = self.command_skill()?;
        if st(s, "targetType") != Some("NO_TARGET") || !self.command_targets().contains(&Target::None) {
            return None;
        }
        st(s, "effectId")
    }
    pub fn use_command(&mut self, effect_id: &str) -> R {
        self.use_command_at(effect_id, Target::None)
    }
    pub fn use_command_at(&mut self, effect_id: &str, target: Target) -> R {
        self.gate()?;
        let s = self.command_skill().ok_or(ERR_BAD_TARGET)?;
        if st(s, "effectId") != Some(effect_id) {
            return Err(ERR_BAD_TARGET);
        }
        if let Some(r) = self.command_reason(s) {
            return Err(if r == "funds" { ERR_NO_FUNDS } else { ERR_BAD_TARGET });
        }
        if !self.command_targets().contains(&target) {
            return Err(ERR_BAD_TARGET);
        }
        // A pool can become empty. No partial charge, RNG advancement or event on failure.
        let mut trial = self.clone();
        trial.execute_command(s, effect_id, target)?;
        *self = trial;
        Ok(())
    }
    fn mark_command(&mut self, mut m: Value) {
        m["id"] = json!(self.next_uid());
        m["round"] = json!(self.round);
        self.command_marks.push(m)
    }
    fn transform_command(&mut self, uid: u32, id: CId) -> R {
        let loc = self.find(uid).ok_or(ERR_BAD_TARGET)?;
        let mut old = self.detach(loc);
        self.remove_tokens_of(uid);
        self.return_copies(&mut old);
        for it in old.items {
            self.stow(it, true, None);
        }
        self.check_item_merges(false);
        self.acquire_chess(id, "transform", true, false).ok_or(ERR_BAD_TARGET)?;
        Ok(())
    }
    fn execute_command(&mut self, s: &Value, effect_id: &str, t: Target) -> R {
        let (k, p) = plan(s).ok_or(ERR_NOT_PORTED)?;
        let lv = self.shop.level;
        let d = self.d;
        let bond = p.get("bond").and_then(Value::as_str).and_then(|x| d.bid(x));
        let count = n(&p, "count");
        let cd = if k == "skill_gain_gold_cd_by_gold" {
            let low = n(&p, "mingold");
            Some(low + self.rng_meta.int((n(&p, "maxgold") - low + 1) as f64) as i64)
        } else {
            None
        };
        let eff = effect_id.to_string();
        let cost = self.command_record(&eff).map(|r| r.current_cost).unwrap_or(0.0);
        self.spend(cost);
        let round = self.round;
        let avail_cooldown = st(s, "availType") == Some("COOLDOWN");
        let avail_count = crate::jsv::to_number(s.get("availCount")) as i64;
        let base_cost = crate::jsv::to_number(s.get("cost"));
        let grow: f64 = buffs(s)
            .iter()
            .filter(|b| st(b, "key") == Some("skill_cost_grow_per_use"))
            .map(|b| crate::jsv::to_number(params_of(b).get("count")))
            .sum();
        let reset = buffs(s).iter().any(|b| {
            matches!(
                st(b, "key"),
                Some("skill_cost_round_grow_reset_on_use") | Some("skill_cost_reduce_on_buy_bond")
            )
        });
        if let Some(state) = self
            .command
            .as_mut()
            .and_then(|c| c.records.iter_mut().find(|r| r.effect_id == eff))
        {
            state.used += 1;
            state.total_used += 1;
            if avail_cooldown {
                state.ready_round = round + cd.unwrap_or(avail_count);
            }
            // (buff order: a reset and a grow on one row do not occur together in the data)
            if reset {
                state.current_cost = base_cost;
            }
            state.current_cost += grow;
        }
        match (k, t) {
            ("skill_mark_char_inst_tag", Target::Unit(uid)) => {
                self.mark_command(json!({"uid":uid,"tag":p["tag"]}))
            }
            ("skill_mark_pos_grow_use_cnt", Target::Tile(r, c)) => {
                self.mark_command(json!({"row":r,"col":c,"tag":p["tag"]}))
            }
            ("skill_add_pos_effect_enemy", Target::Tile(r, c)) => self
                .mark_command(json!({"row":r,"col":c,"enemyId":p["enemy_id"],"coin":p["coin"],"persistent":true})),
            ("skill_next_equip_buy_discount", _) => {
                let list = self.counters.entry("command:discounts").or_insert_with(|| json!([]));
                list.as_array_mut()
                    .unwrap()
                    .push(json!({"remaining":p["times"],"amount":count}));
            }
            ("skill_mark_shop_equip_tag", Target::Slot(i)) => {
                let item = &d.it(self.shop.slots[i].as_ref().unwrap().id).id;
                self.set_shop_slot(i, None);
                self.mark_command(json!({"tag":p["tag"],"itemId":item}));
            }
            ("skill_transform_char_same_tier" | "skill_remove_gain_bond_char", Target::Slot(i)) => {
                let tier = d.chess_tier(self.shop.slots[i].as_ref().unwrap().id);
                let id = self
                    .roll_chess(
                        tier,
                        (k == "skill_transform_char_same_tier").then_some(tier),
                        bond,
                        None,
                        false,
                        &[],
                    )
                    .ok_or(ERR_BAD_TARGET)?;
                if !self.set_shop_slot(i, Some((Kind::Chess, id, None, None))) {
                    return Err(ERR_BAD_TARGET);
                }
            }
            ("skill_transform_char_up_tier" | "skill_remove_gain_bond_char", Target::Unit(uid)) => {
                let tier = d.chess_tier(self.piece(uid).unwrap().id);
                let up = (k == "skill_transform_char_up_tier").then_some((tier + 1).min(6));
                let id = self
                    .roll_chess(tier, up, bond, None, false, &[])
                    .ok_or(ERR_BAD_TARGET)?;
                self.transform_command(uid, id)?;
            }
            ("skill_copy_char_with_equip", Target::Unit(uid)) => {
                let pc = self.piece(uid).unwrap().clone();
                let copy = self
                    .acquire_chess(pc.id, "command", true, false)
                    .ok_or(ERR_BAD_TARGET)?;
                for eq in pc.items {
                    if let Some(it) = self.acquire_item(eq.id, "command", false, true, true, true) {
                        // The copy can merge immediately. Non-wearable extras stay in hand.
                        let _ = self.equip(it, copy);
                    }
                }
            }
            ("skill_act_bond_grow_garr_cnt", Target::Unit(uid)) => {
                for b in self.meta_bonds_uid(uid, None) {
                    self.add_layers(b, n(&p, "initial_count") as f64, true, "command");
                }
            }
            ("skill_upgrade_char", Target::Unit(uid)) => {
                if !self.promote(uid) {
                    return Err(ERR_BAD_TARGET);
                }
            }
            ("skill_layer_limit_grow_round", Target::Unit(uid)) => {
                self.mark_command(json!({"uid":uid,"layerCapBonus":self.round}))
            }
            ("skill_gain_gold_cd_by_gold", _) => {
                self.add_funds(cd.unwrap() as f64);
            }
            ("skill_trigger_garr_event", Target::Unit(uid)) => {
                for _ in 0..count {
                    self.trigger_garrisons(uid, p["event"].as_str().unwrap(), None);
                }
            }
            ("skill_garr_event_extra_exec", Target::Unit(uid)) => {
                self.mark_command(json!({"uid":uid,"event":p["event"],"count":count}))
            }
            ("skill_drop_hp_to_low_gain_coin", _) => {
                let other = self.counters["command:ally"].clone();
                let lost = self.lp - other["lp"].as_f64().unwrap();
                self.lp -= lost;
                self.stats.lp_lost += lost;
                self.add_funds(lost.min(n(&p, "max_count") as f64));
                self.mark_command(json!({"healPlayerId":other["seat"],"heal":lost}));
            }
            ("skill_take_shop_char" | "skill_gain_all_shop_char", _) => {
                let mut slots = self.command_slots();
                self.rng_meta.shuffle(&mut slots);
                if k == "skill_take_shop_char" {
                    slots.truncate(count as usize);
                }
                for i in slots {
                    let id = self.shop.slots[i].take().unwrap().id;
                    self.acquire_chess(id, "command", true, false).ok_or(ERR_BAD_TARGET)?;
                }
            }
            ("skill_sell_char_bond_layer", Target::Unit(uid)) => {
                let tier = d.chess_tier(self.piece(uid).unwrap().id);
                let bs: Vec<_> = d.bond_ids.iter().copied().filter(|&b| self.bond_active(b)).collect();
                self.sell(uid)?;
                for b in bs {
                    self.add_layers(b, tier as f64, false, "command");
                }
            }
            (
                "skill_refresh_shop_high_tier" | "skill_refresh_shop_bond_char" | "skill_refresh_shop_board_char",
                _,
            ) => {
                let board: Vec<_> = self
                    .board
                    .v
                    .iter()
                    .filter(|x| x.1.kind == Kind::Chess)
                    .map(|x| d.base_chess(x.1.id))
                    .collect();
                let allowed = |id| k != "skill_refresh_shop_board_char" || board.contains(&d.base_chess(id));
                let tier = (k == "skill_refresh_shop_high_tier").then_some(6.min(lv + n(&p, "lv_up")));
                let num = if p.contains_key("count") {
                    count
                } else {
                    d.shop_slots(lv).0
                };
                // PRTS: deployed hidden operators (暴躁铁皮 and Pith) are
                // candidates for this one refresh too. Ordinary rolls stay unchanged.
                let mut special = vec![];
                if k == "skill_refresh_shop_board_char" {
                    for &id in &board {
                        if d.ch(id).is_hidden && !self.chess_excluded(id) && !special.contains(&id) {
                            special.push(id);
                        }
                    }
                }
                let ids: Vec<_> = (0..num)
                    .filter_map(|_| {
                        if special.is_empty() {
                            return self.roll_chess(lv, tier, bond, Some(&allowed), false, &[]);
                        }
                        let mut bag: Vec<_> = self
                            .pool
                            .order
                            .iter()
                            .copied()
                            .filter(|&id| allowed(id) && d.chess_tier(id) <= lv)
                            .map(|id| (id, self.pool.left(id)))
                            .collect();
                        bag.extend(
                            self.diy_stock_entries()
                                .into_iter()
                                .filter(|&(id, l, t)| allowed(id) && l > 0 && t <= lv)
                                .map(|(id, l, _)| (id, l)),
                        );
                        bag.extend(special.iter().map(|&id| (id, d.pool_copies(id).max(1))));
                        let mut roll = self.rng_meta.next() * bag.iter().map(|x| x.1 as f64).sum::<f64>();
                        bag.into_iter().find_map(|(id, w)| {
                            roll -= w as f64;
                            (roll < 0.).then_some(id)
                        })
                    })
                    .collect();
                if tier.is_some() && ids.len() < num as usize {
                    return Err(ERR_BAD_TARGET);
                }
                self.roll_shop_inner(false, false);
                for (i, id) in self.command_slots().into_iter().zip(ids) {
                    self.set_shop_slot(i, Some((Kind::Chess, id, None, None)));
                }
            }
            ("skill_change_shop_equip", _) => {
                let i = self.item_slot();
                let exclude: Vec<_> = self.shop.slots[i].iter().map(|x| x.id).collect();
                let id = self.roll_item_id(None, None, lv, lv, &exclude).ok_or(ERR_BAD_TARGET)?;
                self.set_shop_slot(i, Some((Kind::Item, id, None, None)));
            }
            ("skill_gain_bond_char", _) => {
                let ids: Vec<_> = (0..count)
                    .filter_map(|_| self.roll_chess(lv, None, bond, None, false, &[]))
                    .collect();
                if ids.is_empty() {
                    return Err(ERR_BAD_TARGET);
                }
                for id in ids {
                    self.acquire_chess(id, "command", true, false).ok_or(ERR_BAD_TARGET)?;
                }
            }
            _ => return Err(ERR_NOT_PORTED),
        }
        self.after_spend(cost, "command");
        self.recompute();
        Ok(())
    }
}

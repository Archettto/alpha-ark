//! Commands react to actual events only. Quoting a price never consumes a discount.
//! The live row owns its hooks. Persistent discounts, marks and the original
//! opening strategy (notably 追随者们) survive a dice replacement.
use super::*;
use crate::ev::{Ev, Hook};
use serde_json::json;

impl Game<'_> {
    pub(crate) fn swap_pending(&self) -> bool {
        self.cmd_round_count("command:swap") == 0.
            && self
                .command_skill()
                .is_some_and(|s| buffs(s).iter().any(|b| b["key"] == "sell_char_swap_shop_char"))
    }
    fn cmd_round_count(&self, k: &str) -> f64 {
        self.rc.extra.iter().find(|x| x.0 == k).map_or(0., |x| x.1)
    }
    fn change_cmd_cost(&mut self, eff: &str, delta: f64) {
        if let Some(r) = self
            .command
            .as_mut()
            .and_then(|c| c.records.iter_mut().find(|r| r.effect_id == eff))
        {
            r.current_cost = (r.current_cost + delta).max(0.);
        }
    }
    pub(crate) fn command_hook(&mut self, hook: Hook, ev: &mut Ev) {
        let d = self.d;
        let Some(s) = self.command_skill() else { return };
        let eff = st(s, "effectId").unwrap();
        let lv = self.shop.level;
        if ev.kind == Some("item") && matches!(hook, Hook::Price | Hook::Buy) {
            if let Some(list) = self.counters.get_mut("command:discounts").and_then(Value::as_array_mut) {
                if hook == Hook::Price {
                    let off: f64 = list.iter().filter_map(|x| x["amount"].as_f64()).sum();
                    crate::effects::modify_price(ev, -off);
                } else {
                    for item in list.iter_mut() {
                        item["remaining"] = json!(item["remaining"].as_i64().unwrap_or(1) - 1);
                    }
                    list.retain(|x| x["remaining"].as_i64().unwrap_or_default() > 0);
                }
            }
        }
        for bf in buffs(s) {
            let key = st(bf, "key").unwrap_or("");
            // Do not copy the blackboard for unrelated callbacks on the hot path.
            if !matches!(
                hook,
                Hook::PrepStart
                    | Hook::PrepEnd
                    | Hook::RoundStart
                    | Hook::Income
                    | Hook::Refresh
                    | Hook::Merge
                    | Hook::LevelUp
                    | Hook::Price
                    | Hook::Buy
                    | Hook::Sold
                    | Hook::Gain
            ) {
                break;
            }
            if matches!(hook, Hook::Price) && key != "round_buy_bond_char_price" {
                continue;
            }
            if matches!(
                key,
                "promote_char_extra_award"
                    | "preparation_start_gain_chess_from_round"
                    | "prep_finish_char_bond_add_layer"
                    | "env_gbuff_new_with_verify"
                    | "auto_chess_effect_replace"
            ) {
                continue;
            }
            let p = params_of(bf);
            let x = |k: &str| p.get(k).and_then(Value::as_f64).unwrap_or_default();
            let i = |k: &str| x(k) as i64;
            let count = i("count");
            let bond = p.get("bond").and_then(Value::as_str).and_then(|s| d.bid(s));
            let matches = |id| bond.is_some_and(|b| d.ch(id).bonds.contains(&b));
            let buying = ev.kind == Some("chess") && ev.slot.as_ref().is_some_and(|slot| matches(slot.id));
            match (hook, key) {
                (Hook::Income, "give_coin_in_round") if self.round == i("round") => ev.income = x("coin"),
                (Hook::Income, "coin_carry_over") if x("capital") > 0. => {
                    ev.income += ((self.funds / x("capital")).floor() * x("interest")).min(x("max"));
                }
                (Hook::RoundStart, "gain_bond_char_per_round")
                    if self.round >= i("round") && (self.round - i("round")) % i("preround").max(1) == 0 =>
                {
                    for _ in 0..count {
                        if let Some(id) = self.roll_chess(lv, None, bond, None, false, &[]) {
                            self.grant_chess(id, false, false, "band");
                        }
                    }
                }
                (Hook::PrepStart, "prep_start_gain_chess_from_pool_in_round") if self.round == i("round") => {
                    for _ in 0..count {
                        if let Some((Kind::Chess, id, _)) =
                            p["pool"].as_str().and_then(|pool| self.roll_pool(pool))
                        {
                            self.grant_chess(id, false, false, "band");
                        }
                    }
                }
                (Hook::PrepStart, "prep_start_random_equip_in_round") if self.round == i("round") => {
                    if let Some(id) = self.roll_item_id(None, Some(lv), lv, lv, &[]) {
                        self.grant_item(id, false, "band");
                    }
                }
                (Hook::PrepEnd, "skill_cost_round_grow_reset_on_use") => self.change_cmd_cost(eff, -x("delta")),
                (Hook::Price, "round_buy_bond_char_price")
                    if buying && self.cmd_round_count("command:cheap") < x("n") =>
                {
                    ev.price = ev.price.min(x("price"));
                }
                (Hook::Buy, "round_buy_bond_char_price") if buying => {
                    self.rc_bump("command:cheap");
                }
                (Hook::Buy, "skill_cost_reduce_on_buy_bond") if buying => self.change_cmd_cost(eff, -x("count")),
                (Hook::Buy, "buy_bond_char_cnt_gain_equip") if buying && count > 0 => {
                    if self.inc_counter(&format!("command:buy:{eff}"), 1.) as i64 % count == 0 {
                        for _ in 0..i("count2") {
                            if let Some(id) = self.roll_item_id(None, None, lv, lv, &[]) {
                                self.grant_item(id, false, "command");
                            }
                        }
                    }
                }
                (Hook::Buy, "buy_bond_char_gain_coin") if buying => {
                    let left = x("max_count") - self.cmd_round_count("command:pending");
                    if left > 0. {
                        self.add_pending_funds(left.min(x("count")));
                        self.rc_bump("command:pending");
                    }
                }
                (Hook::Gain, "gain_bond_cnt_shop_up_discount")
                    if ev.kind == Some("chess") && ev.piece.as_ref().is_some_and(|pc| matches(pc.id)) =>
                {
                    if self.inc_counter(&format!("command:discount:{lv}"), 1.) == x("count") {
                        self.shop.upgrade_price = (self.shop.upgrade_price - x("value")).max(0.);
                    }
                }
                (Hook::Sold, "sell_char_swap_shop_char") if self.cmd_round_count("command:swap") == 0. => {
                    if let Some(piece) = ev
                        .piece
                        .as_ref()
                        .filter(|p| p.kind == Kind::Chess && !d.ch(p.id).is_golden)
                    {
                        let mut slots = self.command_slots();
                        self.rng_meta.shuffle(&mut slots);
                        if !slots.is_empty() {
                            self.rc_bump("command:swap");
                            for j in slots.into_iter().take(count as usize) {
                                let id = self.shop.slots[j].as_ref().unwrap().id;
                                self.set_shop_slot(j, Some((Kind::Chess, piece.id, None, None)));
                                self.acquire_chess(id, "command", true, false);
                            }
                            if !piece.meta.get("sellPrice").is_some_and(Value::is_number) {
                                ev.gain = 0.;
                            }
                        }
                    }
                }
                (Hook::LevelUp, "shop_up_bond_refresh_once") => {
                    if p["lvlist"]
                        .as_str()
                        .unwrap_or("")
                        .split(',')
                        .any(|s| s.parse::<i64>() == Ok(ev.level))
                    {
                        self.inc_counter("command:pepe", 1.);
                    }
                }
                (Hook::Refresh, "shop_up_bond_refresh_once") if self.counter("command:pepe") > 0. => {
                    self.inc_counter("command:pepe", -1.);
                    for j in self.command_slots() {
                        if matches(self.shop.slots[j].as_ref().unwrap().id) {
                            continue;
                        }
                        if let Some(c) = self.roll_chess(lv, None, bond, None, false, &[]) {
                            self.set_shop_slot(j, Some((Kind::Chess, c, None, None)));
                        }
                    }
                }
                (Hook::Refresh, "refresh_shop_count_gain_coin_bond_char_chess")
                    if self.rc.refreshes % i("refresh_count").max(1) == 0
                        && self.cmd_round_count("command:chiave") < x("max_count") =>
                {
                    if let Some(id) = self.roll_chess(lv, None, bond, None, false, &[]) {
                        if self.grant_chess(id, false, false, "band").is_some() {
                            self.rc_bump("command:chiave");
                        }
                    }
                }
                (Hook::Refresh, "n_round_refresh_cnt_gain_coin")
                    if self.round % i("round").max(1) == 0 && self.rc.refreshes <= i("refresh_count") =>
                {
                    self.add_funds(x("coin"));
                }
                (Hook::Merge, "promote_equip_extra_award")
                    if ev.kind == Some("item") && self.rc_bump("command:equip") <= x("n") =>
                {
                    let mut ids = Vec::new();
                    for _ in 0..count {
                        if let Some(id) = self.roll_item_id(None, None, 6.min(lv + 1), lv, &ids) {
                            ids.push(id);
                        }
                    }
                    if !ids.is_empty() {
                        for _ in 0..i("select_count") {
                            self.push_item_offer(&ids, "command", None, None, None);
                        }
                    }
                }
                _ => {}
            }
        }
        if hook == Hook::PrepStart {
            if let Some(band) = self.band_id.as_ref().and_then(|id| d.rec("bands", id)) {
                for b in buffs(band)
                    .iter()
                    .filter(|b| b["key"] == "gain_band_skill_from_pool_in_prep")
                {
                    if let Some(id) = b["bbStr"]["choice_event"].as_str() {
                        self.open_skill_change_draft(id);
                    }
                }
            }
        }
        if hook == Hook::PrepEnd {
            for i in 0..self.command_marks.len() {
                let m = &mut self.command_marks[i];
                if m["round"] != self.round || m["prepApplied"] == true || m["event"].is_null() {
                    continue;
                }
                m["prepApplied"] = json!(true);
                let v = m.clone();
                if let (Some(uid), Some(event)) = (v["uid"].as_u64(), v["event"].as_str()) {
                    for _ in 0..v["count"].as_i64().unwrap_or(1) {
                        self.trigger_garrisons(uid as u32, event, None);
                    }
                }
            }
        }
    }
}

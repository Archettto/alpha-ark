//! server/sim/targeting.js + battle/queries.js + battle/blocking.js + body.js (point bodies; huge hit areas: todo).
use super::hooks::Ctx;
use super::content::lethania;
use super::unit::*;
use super::{Battle, COLS, ENEMY_COLLIDER_RADIUS, ROWS};
use crate::detmath::{round_half_even};
use crate::game::Dir;
use std::cmp::Ordering;

pub const BLOCK_RADIUS_SQ_GROUND: f64 = 0.49999037;
pub const BLOCK_RADIUS_SQ_FLY: f64 = 0.79995137;

/// Higher taunt wins. At equal taunt, Character.UpdateHatred uses deployment
/// order, while Enemy.get_hatred uses negative cursor distance (zero if absent).
pub(crate) fn aggro_key(b: &mut Battle, u: UId) -> (f64, f64) {
    let taunt = b.units[u].s().taunt;
    let unit = &b.units[u];
    // Compare the two native taunt coefficients in units of 100 million.
    // Keep the upstream cursor distance and tie-breaking for allied enemies.
    let allied_enemy = crate::realfix::on(crate::realfix::LETHHATE) && lethania::is_allied_enemy(unit);
    let taunt = if allied_enemy { taunt / 3.0 } else { taunt };
    let order = if allied_enemy {
        -lethania::pursuit_distance(b, u)
    } else if unit.aggro_seq != 0 {
        unit.aggro_seq as f64
    } else {
        unit.deploy_seq as f64
    };
    (if taunt.is_nan() { 0.0 } else { taunt }, order)
}

pub(crate) fn aggro_cmp(a: (f64, f64), b: (f64, f64)) -> f64 {
    if a.0 != b.0 { b.0 - a.0 } else { b.1 - a.1 }
}
pub const BLOCK_RADIUS_SQ_DEVICE: f64 = 0.4472 * 0.4472;
pub const STEALTH_RESTORE: f64 = 3.0;

/// a JS comparator chain `a - b || c - d || …` (0 and NaN fall through)
pub fn js_chain(diffs: &[f64]) -> Ordering {
    for &d in diffs { if d > 0.0 { return Ordering::Greater; } if d < 0.0 { return Ordering::Less; } }
    Ordering::Equal
}

/// targeting.js absoluteRangeKeys(grid, r, c, dir, extend)
pub fn absolute_range_keys(grid: &[(f64, f64)], r: i32, c: i32, dir: Dir, extend: f64) -> Vec<i32> {
    let mut keys = vec![];
    let mut add = |dr: i32, dc: i32, keys: &mut Vec<i32>| {
        let (ar, ac) = crate::game::rotate_offset(dr, dc, dir);
        let (rr, cc) = (r + ar, c + ac);
        if rr < 0 || rr >= ROWS || cc < 0 || cc >= COLS { return; }
        let k = rr * COLS + cc;
        if !keys.contains(&k) { keys.push(k); }
    };
    let cells: Vec<(i32, i32)> = grid.iter().filter(|p| p.0.fract() == 0.0 && p.1.fract() == 0.0).map(|p| (p.0 as i32, p.1 as i32)).collect();
    for &(dr, dc) in &cells { add(dr, dc, &mut keys); }
    if extend > 0.0 && extend.is_finite() {
        let mut by_row: Vec<(i32, i32)> = vec![];
        for &(dr, dc) in &cells { if let Some(x) = by_row.iter_mut().find(|x| x.0 == dr) { x.1 = x.1.max(dc); } else { by_row.push((dr, dc)); } }
        for (dr, mx) in by_row { let n = extend.min(COLS as f64) as i32; for k in 1..=n { add(dr, mx + k, &mut keys); } }
    }
    keys
}

/// a profile's targeting fields read by canTargetEnemy
#[derive(Clone, Copy, Default)]
pub struct TargetRule { pub hit_sleep: bool, pub can_hit_fly: bool, pub doll_hits_fly: bool, pub ground_only: bool }

// Comparator experiment for PRTS 仇恨 filter 4. Keep the near-zero
// interval exact and distinguish 0.1 from the adjacent open bucket.
fn threat_key(d: f64) -> f64 {
    threat_bucket(d, 10.)
}

// PRTS 仇恨, filters 4 and 76 have a coarser ordinary weight.
// AlphaArk priorities are a proxy; the original filter IDs are not exported.
pub(crate) fn threat_bucket(d: f64, scale: f64) -> f64 {
    if d.abs() <= 1. / scale { return d; }
    if d.abs() < 2. / scale { return (1.5 / scale).copysign(d); }
    (d * scale).trunc() / scale
}

fn filter_distance(d: f64, priority: Option<&str>) -> f64 {
    if priority.is_none() { threat_key(d) } else { threat_bucket(d, 1000.) }
}

fn resumes_contact(last: &serde_json::Value, blocker: UId, deployment: u64, time: f64) -> bool {
    last[0].as_u64() == Some(blocker as u64)
        && last[1].as_u64() == Some(deployment)
        && last[2].as_f64().is_some_and(|until| time <= until + 1e-9)
}

#[test]
fn recontact_expires_and_cannot_cross_deployment_or_owner() {
    let mark = serde_json::json!([3, 9, 10., 0.6]);
    assert!(resumes_contact(&mark, 3, 9, 10.));
    assert!(!resumes_contact(&mark, 3, 9, 10. + super::TICK));
    assert!(!resumes_contact(&mark, 3, 10, 9.9));
    assert!(!resumes_contact(&mark, 4, 9, 9.9));
}

#[test]
fn special_priority_does_not_inherit_the_default_tenth() {
    assert_eq!(filter_distance(2.3112, None), filter_distance(2.3149, None));
    assert!(filter_distance(2.3112, Some("fly")) < filter_distance(2.3149, Some("fly")));
    assert_eq!(filter_distance(2.3112, Some("fly")), filter_distance(2.3119, Some("fly")));
    for sign in [-1., 1.] {
        let fine = |d: f64| sign * filter_distance(sign * d, Some("ground"));
        assert!(fine(0.0005) < fine(0.001));
        assert!(fine(0.001) < fine(0.0011));
        assert!(fine(0.0019) < fine(0.002));
    }
}

#[test]
fn threat_step_preserves_ties_and_small_distances() {
    assert_eq!(threat_key(4.604), threat_key(4.699));
    assert!(threat_key(4.699) < threat_key(4.7));
    assert!(threat_key(0.09) < threat_key(0.1));
    assert!(threat_key(0.1) < threat_key(0.101));
    assert!(threat_key(-0.101) < threat_key(-0.1));
}

impl Battle {
    /// targeting.js enemyStealthed(e)
    pub fn enemy_stealthed(&mut self, e: UId) -> bool {
        let f = self.units[e].s().flags;
        if !f.has("stealth") || f.has("reveal") || self.units[e].blocked_by.is_some() { return false; }
        if !f.has("stealthOff") { return true; }
        // a stealth source without its own stealthOff:<key> still hides it
        let u = &self.units[e];
        u.buffs.iter().any(|b| { let b = b.borrow(); b.flags.map(|f| f.has("stealth")).unwrap_or(false) && !u.has_buff(&format!("stealthOff:{}", b.key)) })
    }
    /// targeting.js canTargetEnemy(attacker, e, profile)
    pub fn can_target_enemy(&mut self, attacker: Option<UId>, e: UId, p: Option<TargetRule>) -> bool {
        { let u = &self.units[e]; if !u.alive || u.hidden || !u.deployed { return false; } }
        let f = self.units[e].s().flags;
        if f.has("untargetable") {
            // Only the S3 caster can select her own heart candles. Other
            // operators must choose a legal enemy at acquisition time.
            let owner = self.units[e].mem.get("candleOwner").and_then(|v| v.as_u64());
            if owner.is_none() || owner != attacker.map(|a| a as u64) { return false; }
        }
        if f.has("sleep") && !p.map(|p| p.hit_sleep).unwrap_or(false) { return false; }
        if f.has("stealth") && self.enemy_stealthed(e) { return false; }
        let fly = self.units[e].is_flying();
        if fly && !p.map(|p| p.can_hit_fly || (p.doll_hits_fly && attacker.map(|a| crate::jsv::truthy(self.units[a].mem.get("_trait_doll"))).unwrap_or(false))).unwrap_or(false) { return false; }
        if p.map(|p| p.ground_only).unwrap_or(false) && fly { return false; }
        true
    }
    /// targeting.js canTargetAlly(e, a, ranged)
    pub fn can_target_ally(&mut self, e: UId, a: UId, ranged: bool) -> bool {
        { let u = &self.units[a]; if !u.alive || !u.deployed || u.hidden || u.kind == Kind::Device { return false; } }
        let f = self.units[a].s().flags;
        if f.has("untargetable") || f.has("sleep") { return false; }
        if ranged && (f.has("stealth") || f.has("camou")) && (self.units[e].blocked_by != Some(a) || self.units[e].eprofile.block_free) { return false; }
        if f.has("liftoff") && self.evades_ground(Some(e), a) { return false; }
        true
    }
    pub fn evades_ground(&mut self, src: Option<UId>, a: UId) -> bool {
        if !self.units[a].s().flags.has("liftoff") { return false; }
        match src { Some(s) => self.units[s].side == Side::Enemy && !self.units[s].is_flying(), None => false }
    }
    /// battle.remainingDistance(e)
    pub fn remaining_distance(&mut self, e: UId) -> f64 { super::ai::remaining_distance(self, e) }
    /// targeting.js sortEnemyTargets(battle, attacker, cands, priority)
    pub fn sort_enemy_targets(&mut self, attacker: UId, cands: &mut Vec<UId>, priority: Option<&str>) {
        if cands.len() <= 1 { return; }
        let air_first = priority == Some("fly");
        // "hatredDesc" (hatred, descending) does not put the blocked enemy first
        let prefer_blocked = priority != Some("hatredDesc");

        let grid = self.kind == "normal" && crate::calibration::full();

        let by_filter = self.kind == "normal" && crate::calibration::full();
        let audit = self.has_hook("targetRank");
        let mut details = vec![];
        let (ax, ay) = (self.units[attacker].x, self.units[attacker].y);
        let mut keyed: Vec<(UId, f64, f64, f64, f64, f64)> = vec![];
        for &e in cands.iter() {
            let ranged = crate::calibration::full()
                && self.units[attacker].kind == Kind::Op && self.units[attacker].def.op().position == "RANGED";
            let b = if prefer_blocked && !ranged && self.units[e].blocked_by == Some(attacker) { 0.0 } else { 1.0 };
            let p = match priority {
                None | Some("hatredDesc") => 0.0,
                Some("fly") => if self.units[e].is_flying() { 0.0 } else { 1.0 },
                Some("ground") => if self.units[e].is_flying() { 1.0 } else { 0.0 },
                Some("lowDef") => self.units[e].s().def, Some("highDef") => -self.units[e].s().def,
                Some("lowestHp") => self.units[e].hp, Some("highestHp") => -self.units[e].hp,
                Some("lowestHpRatio") => self.units[e].hp_ratio(), Some("highestAtk") => -self.units[e].s().atk,
                Some("boss") => if self.units[e].is_boss { 0.0 } else { 1.0 },
                Some("elite") => if self.units[e].is_boss || matches!(&self.units[e].def, Def::Enemy(d) if matches!(d.rank.as_str(), "ELITE" | "BOSS")) { 0.0 } else { 1.0 },
                Some("ranged") => if self.units[e].base.range_radius > 0.0 && !matches!(&self.units[e].def, Def::Enemy(d) if d.apply_way == "MELEE") { 0.0 } else { 1.0 },
                Some("nearest") => super::body::body_dist(&self.units[e], ax, ay),
                Some("farthest") => -super::body::body_dist(&self.units[e], ax, ay),
                Some("notBurst") => if self.units[e].s().flags.has("burstLock") { 1.0 } else { 0.0 },
                Some("heaviest") => -self.units[e].weight(),
                Some(o) => todo!("target priority {}", o),
            };
            let t = -self.units[e].s().taunt;
            let old = self.remaining_distance(e);
            let cost = if grid || audit { super::ai::threat_distance(self, e).unwrap_or(old) } else { old };
            let raw = if grid { cost } else { old };
            let d = if by_filter { filter_distance(raw, priority) }
                    else { raw };
            if audit {
                let u = &self.units[e];
                details.push(serde_json::json!([e, b, p, t, old, cost, d, u.spawn_seq, [u.x, u.y],
                    u.route.motion.cursor(u.x, u.y), u.blocked_by]));
            }
            keyed.push((e, b, p, if t == 0.0 { 0.0 } else { t }, d, self.units[e].spawn_seq as f64));
        }
        {
            keyed.sort_by(|a, b| js_chain(&[if air_first { a.2 - b.2 } else { 0.0 }, a.1 - b.1, a.2 - b.2, a.3 - b.3, a.4 - b.4, a.5 - b.5]));
        }
        for (i, k) in keyed.iter().enumerate() { cands[i] = k.0; }
        if audit {
            let mut ctx = Ctx { source: Some(attacker), targets: cands.clone(),
                value: serde_json::json!([priority, details]), ..Default::default() };
            self.emit("targetRank", &mut ctx);
        }
    }
    /// targeting.js sortAllyTargets(enemy, cands)
    pub fn sort_ally_targets(&mut self, enemy: UId, cands: &mut Vec<UId>) {
        if cands.len() <= 1 { return; }
        let bl = if self.units[enemy].eprofile.block_free { None } else { self.units[enemy].blocked_by };
        let mut ks: Vec<_> = cands.iter().map(|&a| (a, bl != Some(a), aggro_key(self, a))).collect();
        ks.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| js_chain(&[aggro_cmp(a.2, b.2)])));
        for (i, k) in ks.iter().enumerate() { cands[i] = k.0; }
    }
    /// body.js colliderKeys(u): an enemy's ENEMY_COLLIDER_RADIUS circle over the tiles (an ally: its position tile)
    pub fn collider_keys(&self, u: UId) -> Vec<i32> {
        let un = &self.units[u];
        if un.hit_area.is_some() { return super::body::body_keys(un); }
        let (x, y) = (un.x, un.y);
        if un.side == Side::Ally {
            let (r, c) = (round_half_even(y) as i32, round_half_even(x) as i32);
            return if r < 0 || r >= ROWS || c < 0 || c >= COLS { vec![] } else { vec![r * COLS + c] };
        }
        let rho = ENEMY_COLLIDER_RADIUS;
        let r0 = 0i32.max((y - rho + 0.5 + 1e-9).floor() as i32); let r1 = (ROWS - 1).min((y + rho - 0.5 - 1e-9).ceil() as i32);
        let c0 = 0i32.max((x - rho + 0.5 + 1e-9).floor() as i32); let c1 = (COLS - 1).min((x + rho - 0.5 - 1e-9).ceil() as i32);
        let mut out = vec![];
        for r in r0..=r1 {
            let rf = r as f64;
            let dy = if y < rf - 0.5 { rf - 0.5 - y } else if y > rf + 0.5 { y - rf - 0.5 } else { 0.0 };
            for c in c0..=c1 {
                let cf = c as f64;
                let dx = if x < cf - 0.5 { cf - 0.5 - x } else if x > cf + 0.5 { x - cf - 0.5 } else { 0.0 };
                if dx > 0.0 && dy > 0.0 && dx * dx + dy * dy >= rho * rho { continue; }
                out.push(r * COLS + c);
            }
        }
        out
    }
    /// body.js bodyInRangeTile(u, r, c)
    pub fn body_in_range_tile(&self, u: UId, r: i32, c: i32) -> bool {
        if r < 0 || r >= ROWS || c < 0 || c >= COLS { return false; }
        self.collider_keys(u).contains(&(r * COLS + c))
    }
    // ------------------------------------------------------------------ queries.js
    /// _buildEnemyIndex()
    #[inline(never)] pub fn build_enemy_index(&mut self) {
        let n = (ROWS * COLS) as usize;
        // reuse the buckets (their capacity) from the last tick; only the ones filled then need clearing
        let mut eb = std::mem::take(&mut self.eb); let mut et = std::mem::take(&mut self.et);
        let mut used = std::mem::take(&mut self.eb_used);
        if eb.len() != n || et.len() != n { eb = vec![vec![]; n]; et = vec![vec![]; n]; }
        else { for &k in &used { eb[k as usize].clear(); et[k as usize].clear(); } }
        used.clear();
        macro_rules! put { ($v:expr, $k:expr, $e:expr) => {{ let k = $k as usize; if $v[k].is_empty() { used.push(k as u32); } $v[k].push($e); }} }
        let rho = ENEMY_COLLIDER_RADIUS; let rho2 = rho * rho;
        for &e in &self.enemies {
            let u = &self.units[e];
            if !u.alive || u.hidden { continue; }
            if u.hit_area.is_some() {
                let keys = super::body::body_keys(u);
                let multi = keys.len() > 1;
                for k in keys { put!(eb, k, e); put!(et, k, e); }
                self.units[e].eb_multi = multi;
                continue;
            }
            let (x, y) = (u.x, u.y);
            let (tr, tc) = (round_half_even(y) as i32, round_half_even(x) as i32);
            if tr >= 0 && tr < ROWS && tc >= 0 && tc < COLS { put!(et, tr * COLS + tc, e); }
            let r0 = 0i32.max((y - rho + 0.5 + 1e-9).floor() as i32); let r1 = (ROWS - 1).min((y + rho - 0.5 - 1e-9).ceil() as i32);
            let c0 = 0i32.max((x - rho + 0.5 + 1e-9).floor() as i32); let c1 = (COLS - 1).min((x + rho - 0.5 - 1e-9).ceil() as i32);
            let mut cnt = 0;
            for r in r0..=r1 {
                let rf = r as f64;
                let dy = if y < rf - 0.5 { rf - 0.5 - y } else if y > rf + 0.5 { y - rf - 0.5 } else { 0.0 };
                for c in c0..=c1 {
                    let cf = c as f64;
                    let dx = if x < cf - 0.5 { cf - 0.5 - x } else if x > cf + 0.5 { x - cf - 0.5 } else { 0.0 };
                    if dx > 0.0 && dy > 0.0 && dx * dx + dy * dy >= rho2 { continue; }
                    put!(eb, r * COLS + c, e); cnt += 1;
                }
            }
            self.units[e].eb_multi = cnt > 1;
        }
        self.eb = eb; self.et = et; self.eb_used = used;
    }
    /// enemiesInKeys(keys, attacker, profile)
    pub fn enemies_in_keys(&mut self, keys: &[i32], attacker: Option<UId>, p: Option<TargetRule>) -> Vec<UId> {
        if attacker.and_then(|a| self.units[a].profile.as_ref().map(|p| p.range_tiles)).unwrap_or(false) { todo!("enemiesOnTiles (profile.rangeTiles)"); }
        let mut out = vec![]; let mut seen: Vec<UId> = vec![];
        for &k in keys {
            // the index is rebuilt only by build_enemy_index (once a tick), never inside these calls
            let mut j = 0;
            while j < self.eb[k as usize].len() {
                let e = self.eb[k as usize][j]; j += 1;
                if self.units[e].eb_multi { if seen.contains(&e) { continue; } seen.push(e); }
                if self.units[e].alive && self.can_target_enemy(attacker, e, p) { out.push(e); }
            }
        }
        out
    }
    /// enemiesOnTiles(keys, attacker, profile): enemies whose position tile (a huge one: its rectangle) is listed
    pub fn enemies_on_tiles(&mut self, keys: &[i32], attacker: Option<UId>, p: Option<TargetRule>) -> Vec<UId> {
        let mut out: Vec<UId> = vec![];
        for &k in keys {
            if k as usize >= self.et.len() { continue; }
            let mut j = 0;
            while j < self.et[k as usize].len() { let e = self.et[k as usize][j]; j += 1; if self.units[e].alive && (self.units[e].hit_area.is_none() || !out.contains(&e)) && self.can_target_enemy(attacker, e, p) { out.push(e); } }
        }
        out
    }
    /// anyEnemyInKeys(keys, unit): a living enemy on the enemy index of those tiles
    pub fn any_enemy_in_keys(&self, keys: &[i32], u: UId) -> bool {
        let tiles = self.units[u].profile.as_ref().map(|p| p.range_tiles).unwrap_or(false);
        for &k in keys { let idx = if tiles { &self.et } else { &self.eb }; if let Some(b) = idx.get(k as usize) { for &e in b { if self.units[e].alive && self.units[e].deployed { return true; } } } }
        false
    }
    /// injuredAlliesInKeys(keys, healer, includeElement)
    pub fn element_load(&self, a: UId) -> f64 {
        // A bursting element remains full until the lock expires (resolve_burst).
        self.units[a].elem.iter().copied().fold(0.0, f64::max)
    }
    pub fn injured_allies_in_keys(&mut self, keys: &[i32], healer: UId, include_element: bool) -> Vec<UId> {
        let mut out = vec![];
        for i in 0..self.ally_units.len() {
            let a = self.ally_units[i];
            { let u = &self.units[a]; if !u.alive || !u.deployed || u.hidden || u.kind == Kind::Device { continue; } if !keys.contains(&(u.tile_r * COLS + u.tile_c)) { continue; } }
            if a != healer {
                if self.units[a].s().flags.has("noHeal") && !self.units[healer].profile.as_ref().and_then(|p| p.heal_through.clone()).map(|f| f(self, healer, a)).unwrap_or(false) { continue; }
                if self.units[a].profile.as_ref().map(|p| p.no_heal).unwrap_or(false) { continue; }
            }
            let mh = self.units[a].s().max_hp;
            let injured = self.units[a].hp < mh - 1e-6;
            let el = self.units[a].elem;
            let elem = include_element && (el[0] + el[1] + el[2] + el[3] + el[4] + el[5]) > 0.0;
            if injured || elem { out.push(a); }
        }
        let mut keyed: Vec<(UId, f64, f64)> = out.iter().map(|&a| (a, self.units[a].hp_ratio(), self.units[a].deploy_seq as f64)).collect();
        if include_element && crate::realfix::on(crate::realfix::EPMEDIC) {
            keyed.sort_by(|a,b| js_chain(&[a.1 - b.1, self.element_load(b.0) - self.element_load(a.0), a.2 - b.2]));
        } else {
            keyed.sort_by(|a, b| js_chain(&[a.1 - b.1, a.2 - b.2]));
        }
        keyed.into_iter().map(|k| k.0).collect()
    }

    pub fn chnut_patient(&mut self, healer: UId) -> Option<UId> {
        let keys = self.units[healer].range_keys.clone();
        // The ordinary list is already ordered by HP ratio and deployment order.
        self.injured_allies_in_keys(&keys, healer, true).into_iter()
            .min_by(|&a,&b| self.element_load(b).total_cmp(&self.element_load(a)))
    }
    /// enemiesInRadius(x, y, r, centre)
    pub fn enemies_in_radius(&mut self, x: f64, y: f64, r: f64, centre: bool) -> Vec<UId> {
        let mut out = vec![]; let r2 = r * r + 1e-9;
        for &e in &self.enemies {
            let u = &self.units[e];
            if !u.alive || u.hidden { continue; }
            if u.hit_area.is_some() && !centre { if super::body::body_in_radius(u, x, y, r) { out.push(e); } continue; }
            let (dx, dy) = (u.x - x, u.y - y);
            if dx * dx + dy * dy <= r2 { out.push(e); }
        }
        out
    }
    /// queries.js allyTargetsInKeys(keys, attacker): the registered ally targets (set_ally_target) standing on one of `keys`,
    /// alive and deployed — never for an attacker that is one itself. Empty while none is registered.
    pub fn ally_targets_in_keys(&self, keys: &[i32], attacker: UId) -> Vec<UId> {
        if self.ally_targets.is_empty() || self.ally_targets.contains(&attacker) { return vec![]; }
        self.ally_targets.iter().copied().filter(|&a| { let x = &self.units[a]; x.alive && x.deployed && !x.hidden && keys.contains(&(x.tile_r * super::COLS + x.tile_c)) }).collect()
    }
    /// queries.js allyTargetsInRadius(x, y, r, attacker): the registered ally targets within `r` (centre distance)
    pub fn ally_targets_in_radius(&self, x: f64, y: f64, r: f64, attacker: UId) -> Vec<UId> {
        if self.ally_targets.is_empty() || self.ally_targets.contains(&attacker) { return vec![]; }
        let r2 = r * r + 1e-9;
        self.ally_targets.iter().copied().filter(|&a| { let u = &self.units[a]; u.alive && u.deployed && !u.hidden && (u.x - x) * (u.x - x) + (u.y - y) * (u.y - y) <= r2 }).collect()
    }
    /// queries.js setAllyTarget(unit, on): register / drop an ally target
    pub fn set_ally_target(&mut self, unit: UId, on: bool) -> bool {
        if self.units[unit].side != Side::Ally { return false; }
        if on { if !self.ally_targets.contains(&unit) { self.ally_targets.push(unit); } } else { self.ally_targets.retain(|&a| a != unit); }
        if self.ally_targets.is_empty() { self.mem_bits &= !1; } else { self.mem_bits |= 1; }
        true
    }
    /// queries.js isAllyTarget(unit)
    pub fn is_ally_target(&self, unit: UId) -> bool { self.ally_targets.contains(&unit) }
    /// foesInRadius(x, y, r, centre)
    pub fn foes_in_radius(&mut self, x: f64, y: f64, r: f64, centre: bool) -> Vec<UId> {
        let out = self.enemies_in_radius(x, y, r, centre);
        let mut res = vec![];
        for e in out { let f = self.units[e].s().flags; if f.has("untargetable") || (f.has("stealth") && self.enemy_stealthed(e)) { continue; } res.push(e); }
        res
    }
    /// alliesInRadius(x, y, r, ownerId, { includeDevices })
    pub fn allies_in_radius(&self, x: f64, y: f64, r: f64, owner: Option<&str>, include_devices: bool) -> Vec<UId> {
        let r2 = r * r + 1e-9;
        self.ally_units.iter().copied().filter(|&a| { let u = &self.units[a];
            u.alive && u.deployed && !u.hidden && (include_devices || u.kind != Kind::Device) && (owner.is_none() || u.owner_id.as_deref() == owner)
            && { let (dx, dy) = (u.x - x, u.y - y); dx * dx + dy * dy <= r2 } }).collect()
    }
    pub fn unit_at(&self, r: i32, c: i32) -> Option<UId> { self.occ[(r * COLS + c) as usize].filter(|&u| self.units[u].alive) }
    /// _refreshRange(u)
    pub fn refresh_range(&mut self, u: UId) {
        let tg = self.units[u].skill.as_ref().filter(|s| s.active).and_then(|s| s.spec.as_ref().and_then(|sp| sp.targeting.clone()));
        let grid = tg.as_ref().and_then(|t| t.range_grid.clone()).unwrap_or_else(|| if self.units[u].range_grid.is_empty() { vec![(0.0, 0.0)] } else { self.units[u].range_grid.clone() });
        let re = self.units[u].s().range_extend; let bre = self.units[u].s().base_range_extend;
        let ext = (if tg.as_ref().map(|t| t.no_range_extend).unwrap_or(false) { 0.0 } else { re }) + tg.as_ref().map(|t| t.range_extend).unwrap_or(0.0);
        let (tr, tc, dir) = (self.units[u].tile_r, self.units[u].tile_c, self.units[u].dir);
        let mut keys = absolute_range_keys(&grid, tr, tc, dir, ext);
        if let Some(extra) = self.units[u].mem.get("_extraRangeKeys").and_then(|x| x.as_array()).cloned() { for k in extra { let k = k.as_i64().unwrap() as i32; if !keys.contains(&k) { keys.push(k); } } }
        let base = if self.units[u].kind != Kind::Device { Some(absolute_range_keys(if self.units[u].range_grid.is_empty() { &[(0.0, 0.0)] } else { &self.units[u].range_grid }, tr, tc, dir, bre)) } else { None };
        let un = &mut self.units[u];
        un.range_extend_seen = Some((re, bre));
        un.range_keys = keys;
        if let Some(b) = base { un.base_range_keys = Some(b); }
        if let Some(s) = un.skill.as_mut() { s.trig_keys = None; }
    }
    /// rangeChanged(u)
    pub fn range_changed(&mut self, u: UId) -> bool {
        match self.units[u].range_extend_seen { None => false, Some((re, bre)) => { let s = self.units[u].s(); re != s.range_extend || bre != s.base_range_extend } }
    }
    // ------------------------------------------------------------------ blocking.js
    // Only a field with a post-movement scan can defer stationary ground contacts.
    pub(super) fn ground_contacts_after_move(&self) -> bool {
        self.kind == "normal"
    }

    /// _checkBlock(e)
    pub fn check_block(&mut self, e: UId) -> bool {
        if self.units[e].blocked_by.is_some() || self.units[e].hidden || !self.units[e].alive { return self.units[e].blocked_by.is_some(); }
        let f = self.units[e].s().flags;
        if f.has("unblockable") || f.has("levitate") || f.has("fear") || f.has("sleep") { return false; }
        let (r0, c0) = (crate::jsmath::round(self.units[e].y) as i32, crate::jsmath::round(self.units[e].x) as i32);
        let w = self.units[e].block_weight;
        let mut best: Option<UId> = None; let mut bd = f64::INFINITY;
        let fly = self.units[e].is_flying();
        // Flying targets and moving pursuit tokens retain the engine's own contact path.
        if fly || !self.ground_contacts_after_move() {
            for r in r0 - 1..=r0 + 1 {
                if r < 0 || r >= ROWS { continue; }
                for c in c0 - 1..=c0 + 1 {
                    if c < 0 || c >= COLS || (!fly && r != r0 && c != c0) { continue; }
                    let o = match self.occ[(r * COLS + c) as usize] { Some(o) => o, None => continue };
                    if self.units[o].leth_pursuit { continue; }
                    if !self.blocker_for(o, e, w, fly) { continue; }
                    let (ex, ey) = (self.units[e].x, self.units[e].y);
                    let d2 = (ex - c as f64) * (ex - c as f64) + (ey - r as f64) * (ey - r as f64);
                    let k = if fly { 1.0 + self.units[o].s().block_radius_scale } else { 1.0 };
                    let r2 = if self.units[o].kind == Kind::Device { BLOCK_RADIUS_SQ_DEVICE } else if fly { BLOCK_RADIUS_SQ_FLY * k * k } else { BLOCK_RADIUS_SQ_GROUND };
                    if d2 < r2 && d2 < bd { best = Some(o); bd = d2; }
                }
            }
        }
        if self.mem_bits & 2 != 0 && (fly || !self.scan_notes()) {
            for i in 0..self.ally_units.len() {
                let o = self.ally_units[i];
                { let x = &self.units[o]; if !x.leth_pursuit || x.kind != Kind::Token || !x.alive || !x.deployed { continue; } }
                if !self.blocker_for(o, e, w, fly) { continue; }
                let (ex, ey, ox, oy) = (self.units[e].x, self.units[e].y, self.units[o].x, self.units[o].y);
                let d2 = (ex - ox) * (ex - ox) + (ey - oy) * (ey - oy);
                let k = if fly { 1.0 + self.units[o].s().block_radius_scale } else { 1.0 };
                let r2 = if fly { BLOCK_RADIUS_SQ_FLY * k * k } else { BLOCK_RADIUS_SQ_GROUND };
                if d2 < r2 && d2 < bd { best = Some(o); bd = d2; }
            }
        }
        let u = match best { Some(u) => u, None => return false };
        self.attach_block(u, e);
        true
    }

    fn free_block_offset(&self, owner: UId, (x, y): (f64, f64)) -> bool {
        let pad = 0.5 + ENEMY_COLLIDER_RADIUS;
        for r in (y - pad).ceil() as i32..=(y + pad).floor() as i32 {
            for c in (x - pad).ceil() as i32..=(x + pad).floor() as i32 {
                let dx = ((x - c as f64).abs() - 0.5).max(0.);
                let dy = ((y - r as f64).abs() - 0.5).max(0.);
                if dx * dx + dy * dy < ENEMY_COLLIDER_RADIUS.powi(2)
                    && !self.grid.ground_passable(r, c, false) { return false; }
            }
        }
        self.units[owner].blocking.iter().all(|&id| {
            let other = &self.units[id];
            let (a, b) = other.route.motion.separation.as_ref()
                .map_or((other.x, other.y), |s| s.goal);
            (a - x).powi(2) + (b - y).powi(2) >= (2. * ENEMY_COLLIDER_RADIUS).powi(2)
        })
    }

    fn attach_block(&mut self, u: UId, e: UId) {
        // Test whether a short loss of contact resets the animation sequence.
        // Never restore a swing, target or time remaining from an earlier hit.
        if self.kind == "normal" && crate::calibration::full() {
            if let Some(last) = self.units[e].mem.remove("releasedContact") {
                if resumes_contact(&last, u, self.units[u].deploy_seq as u64, self.time) {
                    self.units[e].mem.insert("openedContact".into(), true.into());
                    // The hit and release can precede enemy_attack's next
                    // opportunity to consume the intro-to-repeat transition.
                    // Carry only a pending transition. Cooldown kept running.
                    if let Some(wind) = last[3].as_f64() {
                        self.units[e].mem.insert("introWind".into(), wind.into());
                    }
                }
            }
        }
        let slide = self.kind == "normal" && crate::calibration::full()
            && self.units[e].motion == "WALK" && (self.units[u].kind == Kind::Op);
        if slide && self.units[e].unbalance_until <= self.time + 1e-9 {
            let center = (self.units[u].x, self.units[u].y);
            let pos = (self.units[e].x, self.units[e].y);
            if let Some(goal) = super::steering::ring(center, pos) {
                let dest = if crate::calibration::full() && self.units[u].blocking.is_empty() {
                    super::steering::approach_ring(center, goal, self.units[e].route.motion.velocity,
                        |q| self.free_block_offset(u, q))
                } else if crate::calibration::full() {
                    super::steering::clear_ring(center, goal, |q| self.free_block_offset(u, q))
                } else { Some(goal) };
                self.units[e].route.motion.separation = dest.map(super::steering::Separation::new);
            }
        }
        // Keep the real contact threshold. This probe only considers
        // where an isolated, already blocked enemy could settle.

        self.units[e].blocked_by = Some(u);
        self.units[u].blocking.push(e);
        self.units[e].moving = false;
        if self.has_hook("blocked") { let mut c = Ctx { unit: Some(u), enemy: Some(e), ..Default::default() }; c.extra.insert("blocker".into(), (u as u64).into()); self.emit("blocked", &mut c); }
    }

    fn scan_notes(&self) -> bool {
        false
    }

    /// Scan grounded contacts relative to deployment. Stable ties keep enemy list order.
    pub(super) fn scan_ground_contacts(&mut self) {
        let (prior_gate, prior_rank) = (false, false);
        let log_delta = self.has_hook("scanDelta");
        for i in 0..self.ally_units.len() {
            if self.end_req.is_some() { return; }
            let u = self.ally_units[i];
            let op = &self.units[u];
            let (r, c) = (op.tile_r, op.tile_c);
            if !op.alive || !op.deployed || r < 0 || c < 0 || r >= ROWS || c >= COLS { continue; }
            // Pursuit summons do not occupy a deployment slot. Always use
            // their actual position, also when sharing a tile with an operator.
            let (cx, cy) = if op.leth_pursuit {
                if !self.scan_notes() || op.kind != Kind::Token { continue; }
                (op.x, op.y)
            } else {
                if self.occ[(r * COLS + c) as usize] != Some(u) { continue; }
                (c as f64, r as f64)
            };
            let birth = (op.deployed_at / self.dt).round().max(0.) as u64;
            if !self.units[u].next_block_search() { continue; }
            if !self.blocker_for(u, u, 0., false) { continue; }
            let limit = if self.units[u].kind == Kind::Device { BLOCK_RADIUS_SQ_DEVICE } else { BLOCK_RADIUS_SQ_GROUND };
            let mut near = Vec::new();
            let mut samples = Vec::new();
            for &e in &self.enemies {
                let enemy = &self.units[e];
                if !enemy.alive || enemy.hidden || enemy.blocked_by.is_some() || enemy.kind == Kind::Device { continue; }
                // Independent ground-scan control. Existing slots are
                // managed by displacement and never freed by this gate.

                // Isolate a boundary crossing from a change of nearest candidate.
                // Nothing in this probe writes back position or navigation state.
                let distance = |x: f64, y: f64| (x - cx).powi(2) + (y - cy).powi(2);
                let current = distance(enemy.x, enemy.y);
                let previous = self.contact_positions.get(e).copied().flatten()
                    .map_or(current, |(x, y)| distance(x, y));
                let gate = if prior_gate { previous } else { current };
                let rank = if prior_rank { previous } else { current };
                if log_delta && (current < limit || previous < limit) {
                    samples.push((e, previous, current, gate < limit, rank));
                }
                if gate < limit { near.push((e, rank)); }
            }
            if !samples.is_empty() {
                let mut event = Ctx { source: Some(u), amount: limit,
                    value: serde_json::json!([birth, prior_gate, prior_rank, samples]), ..Default::default() };
                self.emit("scanDelta", &mut event);
            }
            near.sort_by(|a,b| a.1.total_cmp(&b.1));
            if !near.is_empty() && self.has_hook("contactScan") {
                let mut ctx = Ctx { unit: Some(u), ..Default::default() };
                ctx.extra.insert("near".into(), serde_json::json!(near));
                self.emit("contactScan", &mut ctx);
            }
            // Only deaths consume a slot until the next frame in this
            // probe. A live release or a new deployment is not penalized.
            let reserved: f64 = self.spent_slots.iter()
                .filter(|&&(owner, seq, _)| owner == u && seq == self.units[u].deploy_seq)
                .map(|entry| entry.2).sum();
            if self.has_hook("slotScan") && (!near.is_empty() || !self.units[u].blocking.is_empty() || reserved > 0.) {
                let mut event = Ctx { source: Some(u), amount: reserved,
                    value: serde_json::json!([birth,self.units[u].blocking,near]), ..Default::default() };
                self.emit("slotScan", &mut event);
            }
            for (e, _) in near {
                if self.end_req.is_some() { return; }
                if !self.units[e].alive || self.units[e].blocked_by.is_some() || self.units[e].is_flying() { continue; }
                let f = self.units[e].s().flags;
                if f.has("unblockable") || f.has("levitate") || f.has("fear") || f.has("sleep") { continue; }
                if self.blocker_for(u, e, self.units[e].block_weight + reserved, false) {
                    self.attach_block(u, e);

                }
            }
        }
    }
    /// blockedTargets(u, profile)
    /// `blockrange`: an operator of a ranged position picks its targets by its attack range alone, so blocking adds none. The remake lets
    /// every blocker hit what it blocks, whatever its facing.
    pub fn blocked_targets(&mut self, u: UId, p: Option<TargetRule>) -> Vec<UId> {
        if crate::realfix::on(crate::realfix::BLOCKRANGE) && self.units[u].kind == Kind::Op && self.units[u].def.op().position == "RANGED" { return vec![]; }
        let list = self.units[u].blocking.clone();
        let mut out = vec![];
        for e in list { if self.units[e].blocked_by == Some(u) && self.can_target_enemy(Some(u), e, p) { out.push(e); } }
        out
    }
    /// _blockerFor(u, e, w, fly)
    pub fn blocker_for(&mut self, u: UId, _e: UId, w: f64, fly: bool) -> bool {
        { let x = &self.units[u]; if !x.alive || !x.deployed || x.hidden { return false; } }
        let (flags, cap) = { let s = self.units[u].s(); (s.flags, s.block_cnt) };
        if flags.has("noBlock") || flags.has("sleep") || flags.has("noNewBlock") { return false; }
        if fly && !(flags.has("blockFly") || self.units[u].profile.as_ref().map(|p| p.block_fly).unwrap_or(false)) { return false; }
        if !fly && (!self.units[u].ground || flags.has("liftoff") || self.grid.tile(self.units[u].tile_r, self.units[u].tile_c).pass != "ALL") { return false; }
        if cap <= 0.0 { return false; }
        let used = self.units[u].blocking.iter().fold(0.0, |a, &b| a + self.units[b].block_weight);
        used + w <= cap
    }
    /// _unblock(e)
    pub fn unblock(&mut self, e: UId) {
        let bl = match self.units[e].blocked_by { Some(b) => b, None => return };
        if let Some(i) = self.units[bl].blocking.iter().position(|&x| x == e) { self.units[bl].blocking.remove(i); }

        self.units[e].blocked_by = None;
        self.block_ended(e, bl);
    }
    /// releaseBlocked(u)
    pub fn release_blocked(&mut self, u: UId) {
        // ClearAllBlockees B1B000: unregister in reverse order before Clear.
        // Capacity is derived from blocking, so clearing it also clears total volume.
        for index in (0..self.units[u].blocking.len()).rev() {
            let Some(&e) = self.units[u].blocking.get(index) else { continue };
            if self.units[e].blocked_by == Some(u) {
                self.units[e].blocked_by = None;
                self.block_ended(e, u);
            }
        }
        self.units[u].blocking.clear();
        if self.has_hook("blockeeChanged") {
            self.emit("blockeeChanged", &mut Ctx {unit:Some(u),..Default::default()});
        }
    }
    /// _blockEnded(e, blocker) (upstream 260a5a2b, r112): a block on enemy `e` by `blocker` just ended — every release goes
    /// through here (unblock: displacement, hiding, the enemy's removal; release_blocked: the blocker's death, retreat or
    /// substitution; ai.rs enforce_block_capacity: a block count drop), `e.blocked_by` already cleared and `e` during bulk release still in
    /// `blocker.blocking`: the enemy's 隐匿 switch-off (stealth_switch, as 0.4.1) and an 'unblocked' { unit: blocker, enemy }
    /// event in the phase that ended the block, before the allies' swings that tick. Only SH_DEV_FIXES=tumor listens
    /// (content/enemies.rs), so with it off no event is built and this is 0.4.1's stealth_switch.
    pub fn block_ended(&mut self, e: UId, blocker: UId) {
        self.units[e].route.motion.separation = None;

        if crate::calibration::full() {
            if self.kind == "normal" && crate::calibration::full() && self.units[e].alive
                && self.units[blocker].alive && self.units[e].unbalance_until > self.time
                && self.units[e].mem.contains_key("openedContact") && !self.units[e].swing
                && self.units[e].atk_cd > 0. {
                let intro = self.units[e].mem.get("introWind").and_then(|v| v.as_f64());
                let mark = serde_json::json!([blocker, self.units[blocker].deploy_seq,
                                              self.time + self.units[e].atk_cd, intro]);
                self.units[e].mem.insert("releasedContact".into(), mark);
            }
            self.units[e].mem.remove("openedContact");
            self.units[e].mem.remove("introWind");
        }
        // Separate bound on a hit *already delivered*. Test whether a short
        // break in contact spends the remaining attack interval preparing the
        // next blow. The credit is specific to one deployment, not one tile.

        // A blocker change must never silently redirect a projectile or an
        // already landed hit. Only cache the remaining time of one melee swing.
        // Narrow control: the old target left play. Losing contact with
        // a living blocker (for example on a push) is a different case.
        let removed = !self.units[blocker].alive && crate::calibration::full();
        if self.kind == "normal" && (removed)
            && self.units[e].alive && self.units[e].swing
            && self.units[e].swing_targets.as_deref() == Some(&[blocker][..])
            && self.units[e].mem.get("_profileMelee").and_then(|v| v.as_bool())
                .unwrap_or_else(|| self.units[e].def.enemy_rc().apply_way == "MELEE") {
            let actor = &mut self.units[e];
            let left = actor.atk_cd.max(0.0);

            actor.swing = false;
            actor.swing_targets = None;
            actor.swing_deployment = None;
            actor.atk_cd = 0.0;
            if self.has_hook("windRelease") {
                let mut c = Ctx { source: Some(e), target: Some(blocker), amount: left / self.dt, ..Default::default() };
                self.emit("windRelease", &mut c);
            }
        }
        if self.kind == "normal" && (crate::calibration::push_window() > 0)
            && self.units[e].unbalance_until > self.time + 1e-9
            && self.units[e].swing_targets.as_deref() == Some(&[blocker][..]) {
            self.units[e].swing = false;
            self.units[e].swing_targets = None;
            self.units[e].swing_deployment = None;
        }
        self.stealth_switch(e);
        if self.has_hook("unblocked") { let mut c = Ctx { unit: Some(blocker), enemy: Some(e), ..Default::default() }; c.extra.insert("blocker".into(), (blocker as u64).into()); self.emit("unblocked", &mut c); }
    }
    /// _stealthSwitch(e)
    pub fn stealth_switch(&mut self, e: UId) {
        if self.units[e].side != Side::Enemy || !self.units[e].alive || !self.units[e].s().flags.has("stealth") { return; }
        // each stealth source stays off for its restore time (buff data.stealthRestore, else STEALTH_RESTORE 3 s)
        let srcs: Vec<BuffRef> = self.units[e].buffs.clone();
        for b in srcs {
            let (key, t) = { let b = b.borrow(); if !b.flags.map(|f| f.has("stealth")).unwrap_or(false) { continue; }
                (b.key.clone(), b.data.get("stealthRestore").and_then(|x| x.as_f64()).filter(|x| x.is_finite()).unwrap_or(3.0)) };
            if t > 0.0 { let mut bs = BuffSpec::new(&format!("stealthOff:{}", key)); bs.duration = Some(t); bs.flags = Some(Flags::of(&["stealthOff"])); self.add_buff(e, bs); }
        }
    }
}

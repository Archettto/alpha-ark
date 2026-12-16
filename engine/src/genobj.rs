//! The placement generator's normal-round objectives (stage 2, crate::serve eval `obj`; training/train/gen/README.md).
//!
//! - `old` (the teacher's): −LP lost + λ·(battle layer gains + temporary layers + positional prep layers) + 0.001·kills.
//! - `norm` (2026-12-16, for 联合模拟): W_L·Lnorm − STEP·[counted leaks ≥ 1] − HPcost − γ·through
//!   - Lnorm = min(CAP, layers / (2·max(FLOOR, μ_r))), layers = the same layer quantity as `old`, μ_r = the round's mean of it
//!     for the current models in solo play (training/train/gen/mu_v0.3.0.json);
//!   - STEP when the seat's own battle has a counted leak (in co-op it calls 联防 and costs the perfect round);
//!   - HPcost = (ln(1+lp) − ln(1+max(0, lp−loss))) / (ln 19 − ln 18) (a 1-LP loss at 18 LP costs 1, more at low LP) + ELIM when
//!     lp − loss ≤ 0; lp = the seat's LP at the fight, loss = min(cap, counted leaks) solo, the LP the seat actually loses after
//!     the 联防 in co-op;
//!   - γ·through: a 联防 helper is charged the enemies that got through the 联防 field (0 for others and solo).
use serde_json::Value;

#[derive(Clone, Debug, PartialEq)]
pub struct ObjCfg { pub norm: bool, pub lam: f64, pub mu: Vec<f64>, pub wl: f64, pub cap: f64, pub floor: f64, pub step: f64, pub elim: f64, pub gamma: f64 }
impl Default for ObjCfg {
    fn default() -> Self { ObjCfg { norm: false, lam: 0.5, mu: vec![], wl: 2.0, cap: 1.5, floor: 2.0, step: 1.0, elim: 20.0, gamma: 0.25 } }
}
impl ObjCfg {
    /// an eval request's `obj`: absent / null → the old objective with λ; {"kind": "norm", "mu": [μ by round, index = round] or
    /// {"<round>": μ}, "wl", "cap", "floor", "step", "elim", "gamma"} (defaults as above)
    pub fn from_req(v: Option<&Value>, lam: f64) -> Result<ObjCfg, String> {
        let mut o = ObjCfg { lam, ..Default::default() };
        let v = match v { Some(v) if !v.is_null() => v, _ => return Ok(o) };
        match v.get("kind").and_then(|x| x.as_str()).unwrap_or("norm") { "old" => return Ok(o), "norm" => o.norm = true, k => return Err(format!("obj.kind {:?} (old | norm)", k)) }
        match v.get("mu") {
            Some(Value::Array(a)) => o.mu = a.iter().map(|x| x.as_f64().unwrap_or(0.0)).collect(),
            Some(Value::Object(m)) => { for (k, x) in m { let r: usize = k.parse().map_err(|_| format!("obj.mu: round {:?}", k))?; if o.mu.len() <= r { o.mu.resize(r + 1, 0.0); } o.mu[r] = x.as_f64().unwrap_or(0.0); } }
            _ => return Err("obj.mu missing (the per-round layer means)".into()),
        }
        for (k, f) in [("wl", &mut o.wl), ("cap", &mut o.cap), ("floor", &mut o.floor), ("step", &mut o.step), ("elim", &mut o.elim), ("gamma", &mut o.gamma)] {
            if let Some(x) = v.get(k) { *f = x.as_f64().ok_or_else(|| format!("obj.{} is not a number", k))?; }
        }
        Ok(o)
    }
    /// μ_r floored at FLOOR
    pub fn mu_of(&self, round: i64) -> f64 { self.mu.get(round.max(0) as usize).copied().unwrap_or(0.0).max(self.floor) }
    /// the LP cost of losing `loss` at `lp`
    pub fn hp_cost(&self, lp: f64, loss: f64) -> f64 {
        let lp = lp.max(0.0);
        let after = (lp - loss).max(0.0);
        let c = ((1.0 + lp).ln() - (1.0 + after).ln()) / (19f64.ln() - 18f64.ln());
        c + if lp - loss <= 0.0 { self.elim } else { 0.0 }
    }
    /// one battle's value: `row` = eval_normal's [LP lost, counted leaks, battle layers, kills, temp layers], `pos` the positional
    /// prep layers, `lp` the seat's LP at the fight, `loss` the LP it loses (None: min(cap, counted), solo), `through` the 联防
    /// enemies through when the seat was a helper (0 otherwise)
    pub fn value(&self, round: i64, row: &[f64; 5], pos: f64, lp: f64, loss: Option<f64>, lp_cap: f64, through: f64) -> f64 {
        let layers = row[2] + row[4] + pos;
        if !self.norm { return -row[0] + self.lam * layers + 0.001 * row[3]; }
        let ln = (layers / (2.0 * self.mu_of(round))).min(self.cap);
        let loss = loss.unwrap_or_else(|| row[1].min(lp_cap));
        self.wl * ln - if row[1] >= 1.0 { self.step } else { 0.0 } - self.hp_cost(lp, loss) - self.gamma * through
    }
    pub fn tag(&self) -> String {
        if !self.norm { return format!("old{}", self.lam); }
        format!("norm wl{} cap{} floor{} step{} elim{} gamma{}", self.wl, self.cap, self.floor, self.step, self.elim, self.gamma)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cfg() -> ObjCfg { ObjCfg::from_req(Some(&serde_json::json!({ "kind": "norm", "mu": { "3": 1.0, "9": 50.0 } })), 0.5).unwrap() }

    #[test]
    fn hp_cost_is_one_for_a_point_at_18_and_grows_at_low_lp() {
        let o = cfg();
        assert!((o.hp_cost(18.0, 1.0) - 1.0).abs() < 1e-12);
        assert_eq!(o.hp_cost(18.0, 0.0), 0.0);
        assert!(o.hp_cost(5.0, 1.0) > 2.5 * o.hp_cost(18.0, 1.0), "a point at 5 LP costs more: {}", o.hp_cost(5.0, 1.0));
        // (ln 4 − ln 2) / (ln 19 − ln 18) for 3 → 1
        assert!((o.hp_cost(3.0, 2.0) - (4f64.ln() - 2f64.ln()) / (19f64.ln() - 18f64.ln())).abs() < 1e-12);
        // eliminated: the whole log span + ELIM
        assert!((o.hp_cost(3.0, 5.0) - (4f64.ln() / (19f64.ln() - 18f64.ln()) + 20.0)).abs() < 1e-9);
        assert!((o.hp_cost(3.0, 3.0) - (4f64.ln() / (19f64.ln() - 18f64.ln()) + 20.0)).abs() < 1e-9);
    }

    #[test]
    fn layers_are_normalised_per_round_with_floor_and_cap() {
        let o = cfg();
        assert_eq!(o.mu_of(3), 2.0, "μ 1 floored at 2");
        assert_eq!(o.mu_of(9), 50.0);
        assert_eq!(o.mu_of(12), 2.0, "a round not in the table: the floor");
        // R9, no leak, 18 LP: 60 layers → 2 × 60/100 = 1.2
        let v = o.value(9, &[0.0, 0.0, 50.0, 7.0, 4.0], 6.0, 18.0, None, 10.0, 0.0);
        assert!((v - 1.2).abs() < 1e-12, "{}", v);
        // capped at 1.5 → 3
        let v = o.value(9, &[0.0, 0.0, 500.0, 0.0, 0.0], 0.0, 18.0, None, 10.0, 0.0);
        assert!((v - 3.0).abs() < 1e-12, "{}", v);
        // R3 (μ floored): 2 layers → 2 × 2/4 = 1
        assert!((o.value(3, &[0.0, 0.0, 2.0, 0.0, 0.0], 0.0, 18.0, None, 10.0, 0.0) - 1.0).abs() < 1e-12);
    }

    #[test]
    fn leaks_step_lp_and_unite_terms() {
        let o = cfg();
        let hp = |lp: f64, l: f64| o.hp_cost(lp, l);
        // solo: 2 counted leaks at 18 LP → loss min(cap, 2) = 2, step 1
        let v = o.value(9, &[2.0, 2.0, 0.0, 0.0, 0.0], 0.0, 18.0, None, 10.0, 0.0);
        assert!((v - (-1.0 - hp(18.0, 2.0))).abs() < 1e-12, "{}", v);
        // solo: 14 leaks are capped at 10 LP
        let v = o.value(9, &[10.0, 14.0, 0.0, 0.0, 0.0], 0.0, 18.0, None, 10.0, 0.0);
        assert!((v - (-1.0 - hp(18.0, 10.0))).abs() < 1e-12);
        // co-op: 3 leaks, the 联防 stopped all of them → no LP lost, the step stays
        let v = o.value(9, &[3.0, 3.0, 0.0, 0.0, 0.0], 0.0, 18.0, Some(0.0), 10.0, 0.0);
        assert!((v + 1.0).abs() < 1e-12);
        // co-op helper: 4 enemies through the 联防 field → −γ·4
        let v = o.value(9, &[0.0, 0.0, 0.0, 0.0, 0.0], 0.0, 18.0, Some(0.0), 10.0, 4.0);
        assert!((v + 1.0).abs() < 1e-12);
        // the old objective
        let old = ObjCfg::from_req(None, 0.5).unwrap();
        assert!((old.value(9, &[2.0, 2.0, 10.0, 100.0, 2.0], 4.0, 18.0, None, 10.0, 3.0) - (-2.0 + 8.0 + 0.1)).abs() < 1e-12);
    }
}

//! The 联防 ECON_LAYOUT_UNITE compares layouts by (crate::search): every living teammate lets all elites of the round's wave through (enemy rank ELITE, no others, no
//! leader), and the seat, whose own battle was perfect, goes on against them alone, with its operators as that battle left them (HP, SP, down). What the teammates
//! field is not looked at.
use super::*;

pub struct Elites { leaked: Vec<Value>, mates: usize }
impl Elites {
    /// None: no living teammate, or no elite in the wave
    pub fn new(g: &Game, mates: usize) -> Option<Elites> {
        let d = g.d;
        let w = crate::teach::normal_wave(d, &g.setup, g.round);
        let mates = mates.min(SEATS - 1);
        let mut leaked = vec![];
        for s in &w.spawns {
            let key = s["enemyKey"].as_str().unwrap_or("");
            let Some(rec) = crate::waves::enemy(d, key) else { continue };
            if rec.get("rank").and_then(|x| x.as_str()) != Some("ELITE") || rec.get("tokenOnly") == Some(&json!(true)) || s.get("tag").and_then(|x| x.as_str()) == Some("boss") || s.get("countInTotal") == Some(&json!(false)) { continue; }
            for _ in 0..s["count"].as_i64().unwrap_or(1).max(1) {
                leaked.push(json!({ "enemyKey": key, "mods": s["mods"], "lpr": rec.get("stats").and_then(|x| x.get("lpr")).cloned().unwrap_or(json!(1)), "tag": s.get("tag").cloned().unwrap_or(Value::Null), "bounty": Value::Null }));
            }
        }
        if mates == 0 || leaked.is_empty() { return None; }
        let leaked = (1..=mates).flat_map(|i| leaked.iter().map(move |l| { let mut l = l.clone(); l["sourcePlayerId"] = json!(pid(i)); l })).collect();
        Some(Elites { leaked, mates })
    }
    pub fn mates(&self) -> usize { self.mates }
    /// the enemies sent into the field
    pub fn sent(&self) -> usize { self.leaked.len() }
    /// `g` after the seat's own battle, `pp` that battle's result → how many get through; None: the field did not run
    pub fn fight(&self, g: Game, pp: Value, seed: u32, sim: &SimCtx) -> Option<f64> {
        let mut seats = vec![g];
        for _ in 1..SEATS { let mut o = cap_clone(&seats[0]); o.alive = false; seats.push(o); }
        let plan = UnitePlan { helpers: vec![0], leakers: (1..=self.mates).collect(), leaked: self.leaked.clone(), not_reentered: vec![] };
        let mut c = Coop { seats, holder: 0, views: vec![vec![]; SEATS], view_at: 0 };
        let u = run_unite_s(&mut c, sim, &plan, &[Some(pp), None, None, None], Some(seed));
        if u.is_null() { return None; }
        Some(unite_survivors(&plan, &u).iter().sum())
    }
}

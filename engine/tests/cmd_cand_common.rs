// shared by tests/cmd_cand_*.rs: the econ candidates of a round-3 prep seat of each ported band, and a 小贾斯汀 seat's
// command candidate through its use and cooldown. Returns None when the data is missing.
use stronghold_rs::data::Data;
use stronghold_rs::econ::cands::{Act, Cand, EnumExtra, T_CMD};
use stronghold_rs::econ::gains::Gains;
use stronghold_rs::econ::tabs::Tabs;
use stronghold_rs::game::{Game, Phase};

pub struct Env { pub d: &'static Data, pub tabs: &'static Tabs, pub gains: &'static Gains }
pub fn load() -> Option<Env> {
    if std::env::var("ECON_VERSION").is_err() { std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1"); }
    let dir = stronghold_rs::data::version_dir();
    if !std::path::Path::new(&dir).exists() { eprintln!("skip: no data at {}", dir); return None; }
    let d: &'static Data = Box::leak(Box::new(Data::load(&dir, "mode_single_20")));
    Some(Env { d, tabs: Box::leak(Box::new(Tabs::load(d))), gains: Box::leak(Box::new(Gains::load(d))) })
}
pub fn prep(e: &Env, band: &str, seed: u32) -> Game<'static> {
    let mut g = Game::new(e.d, seed);
    g.round = 3; g.phase = Phase::Prep; g.ready = false; g.alive = true; g.bond_choice = None;
    g.band_id = Some(band.to_string());
    g.sync_command();
    g
}
pub fn econ(e: &Env, g: &mut Game) -> Vec<Cand> {
    let ctx = g.cctx(e.tabs);
    g.enumerate_econ(e.tabs, e.gains, &ctx, &EnumExtra { froze: false, fielded: &[], benched: &[], linked: &[] })
}
pub fn cmd_cands(e: &Env, g: &mut Game) -> Vec<Cand> {
    econ(e, g).into_iter().filter(|c| c.act == Act::Command || c.t == T_CMD).collect()
}

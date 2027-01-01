//! Optional solo training starts. The JSON describes a prep after its income and
//! draft, not a save file. No buy, layer-gain or round-start effects are replayed.
use crate::game::{Dir, Game, Kind, Phase, Slot};
use serde::Deserialize;
use std::{collections::BTreeMap, sync::OnceLock};

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Unit {
    chess_id: String,
    row: i32,
    col: i32,
    dir: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Scenario {
    pub round: i64,
    pub seed: u32,
    lp: i64,
    funds: u32,
    shop_level: i64,
    upgrade_price: Option<u32>,
    #[serde(default)]
    free_refreshes: u32,
    shop: Option<Vec<Option<String>>>,
    #[serde(default)]
    layers: BTreeMap<String, u32>,
    #[serde(default)]
    board: Vec<Unit>,
    #[serde(default)]
    hand: Vec<String>,
}

pub fn fixed() -> Option<&'static Scenario> {
    static FIXED: OnceLock<Option<Scenario>> = OnceLock::new();
    FIXED
        .get_or_init(|| {
            let path = std::env::var_os("SH_SCENARIO").filter(|p| !p.is_empty())?;
            let bytes =
                std::fs::read(&path).unwrap_or_else(|e| panic!("SH_SCENARIO {path:?}: {e}"));
            Some(
                serde_json::from_slice(bytes.strip_prefix(&[239, 187, 191]).unwrap_or(&bytes))
                    .unwrap_or_else(|e| panic!("SH_SCENARIO {path:?}: {e}")),
            )
        })
        .as_ref()
}

pub fn extreme_steps() -> Option<usize> {
    static CAP: OnceLock<Option<usize>> = OnceLock::new();
    *CAP.get_or_init(|| {
        if std::env::var("SH_EXTREME_STACK").as_deref() != Ok("1") {
            return None;
        }
        let cap: usize = std::env::var("SH_EXTREME_STEPS")
            .unwrap_or_else(|_| "1000".into())
            .parse()
            .expect("SH_EXTREME_STEPS must be an integer");
        assert!(
            (1..=10000).contains(&cap),
            "SH_EXTREME_STEPS must be in 1..=10000"
        );
        Some(cap)
    })
}

fn chess(g: &Game, id: &str) -> Result<u16, String> {
    let c = g.d.cid(id).ok_or_else(|| format!("unknown chess {id}"))?;
    let b = g.d.base_chess(c);
    if g.banned_chess.contains(&b)
        || g.diy_unfilled(c)
        || g.chess_excluded(c)
        || !g.d.visible_chess.contains(&b)
    {
        return Err(format!("unavailable chess {id}"));
    }
    Ok(c)
}

fn add_unit(g: &mut Game, id: &str) -> Result<u32, String> {
    let c = chess(g, id)?;
    let b = g.d.base_chess(c);
    if g.completes_chess_merge(c) {
        return Err(format!("use the merged id for {id}"));
    }
    let i = g.hand_slot(Kind::Chess).ok_or("hand full")?;
    let need = if g.d.ch(c).is_golden {
        g.d.golden_copies()
    } else {
        1
    };
    let mut p = g.new_piece(Kind::Chess, c);
    p.pool_copies = g.pool_take(b, need as f64, false);
    if p.pool_copies != need {
        return Err(format!("insufficient pool for {id}"));
    }
    let uid = p.uid;
    g.hand[i] = Some(p);
    Ok(uid)
}

impl Scenario {
    pub fn apply(&self, g: &mut Game) -> Result<(), String> {
        let d = g.d;
        if !(1..=d.boss_round()).contains(&self.round)
            || g.round != self.round
            || !(1..=d.max_shop_level()).contains(&self.shop_level)
            || (self.lp <= 0 && extreme_steps().is_none())
        {
            return Err("invalid round, shopLevel or lp".into());
        }
        g.phase = Phase::Prep;
        g.preps_ended = self.round - 1;
        g.lp = self.lp as f64;
        g.funds = self.funds as f64;
        g.shop.level = self.shop_level;
        g.shop.upgrade_price = self
            .upgrade_price
            .map(f64::from)
            .or_else(|| d.upgrade_base(self.shop_level))
            .unwrap_or_default();
        g.shop.free_refreshes = self.free_refreshes.into();
        g.sync_command();
        for (id, &n) in &self.layers {
            let b = d.bid(id).ok_or_else(|| format!("unknown bond {id}"))?;
            if d.no_layers(b)
                || g.disabled_bonds.contains(&b)
                || g.static_inactive_bonds.contains(&b)
                || n as f64 > crate::player::BOND_LAYER_CAP
            {
                return Err(format!("disabled bond or invalid layers for {id}"));
            }
            g.set_layers(b, n as f64);
        }
        g.recompute();
        for u in &self.board {
            let dir = Dir::parse(&u.dir).ok_or_else(|| format!("invalid dir {}", u.dir))?;
            if g.board.get((u.row, u.col)).is_some() {
                return Err("occupied cell".into());
            }
            let uid = add_unit(g, &u.chess_id)?;
            g.move_to_board(uid, u.row, u.col, dir)
                .map_err(|e| format!("{} ({},{}): {e}", u.chess_id, u.row, u.col))?;
        }
        for id in &self.hand {
            add_unit(g, id)?;
        }
        g.rc = Default::default();
        g.recompute();
        if let Some(shop) = &self.shop {
            let (nc, ni) = d.shop_slots(self.shop_level);
            if shop.len() > (nc + ni) as usize {
                return Err("too many shop slots".into());
            }
            g.shop.layout = Some((nc as usize, ni as usize));
            g.shop.slots = vec![None; (nc + ni) as usize];
            for (i, id) in shop.iter().enumerate() {
                let Some(id) = id else { continue };
                let (kind, id, base_price) = if i < nc as usize {
                    let c = chess(g, id)?;
                    (Kind::Chess, c, d.chess_price(c))
                } else {
                    let it = d.iid(id).ok_or_else(|| format!("unknown item {id}"))?;
                    (Kind::Item, it, d.item_price(it))
                };
                g.shop.slots[i] = Some(Slot {
                    kind,
                    id,
                    base_price,
                    frozen: false,
                    sold: false,
                });
            }
        } else {
            g.roll_shop_inner(false, false);
        }
        g.begin_command_prep();
        g.recompute();
        Ok(())
    }
}

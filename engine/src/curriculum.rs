//! Explicit training bans override the sampled briefing, including core group choice.
//! The mode's own inactive list still applies. Do not sample extra minor bans.
use crate::{
    data::{BId, Data},
    game::Game,
    pool::{banned_chess_for_bonds, SharedPool},
};

pub fn resolve(d: &Data, only: Option<&str>, bans: Option<&str>) -> Result<Option<Vec<BId>>, String> {
    let lookup = |s: &str| {
        let s = s.trim();
        let mut ids = d.bond_ids.iter().copied().filter(|&b| {
            let row = d.bond(b);
            !s.is_empty() && (row.id == s || row.name == s)
        });
        match (ids.next(), ids.next()) {
            (Some(id), None) => Ok(id),
            _ => Err(format!("unknown or ambiguous bond {s:?}")),
        }
    };
    let mut disabled = match (only, bans) {
        (None, None) => return Ok(None),
        (Some(_), Some(_)) => return Err("choose either SH_ONLY_CORE or SH_BOND_BANS".into()),
        (Some(core), None) => {
            let keep = lookup(core)?;
            if !d.bond(keep).is_core || d.mode_inactive_bonds.contains(&keep) {
                return Err(format!("inactive or non-core bond {core}"));
            }
            d.bond_ids
                .iter()
                .copied()
                .filter(|&b| b != keep && d.bond(b).is_core)
                .collect()
        }
        (None, Some(list)) => {
            let mut v = Vec::new();
            if list.trim() != "none" {
                for part in list.split([',', '，']) {
                    let b = lookup(part)?;
                    if v.contains(&b) {
                        return Err(format!("duplicate ban {part}"));
                    }
                    v.push(b);
                }
            }
            v
        }
    };
    disabled.sort_by(|&a, &b| crate::data::js_str_cmp(&d.bond(a).id, &d.bond(b).id));
    Ok(Some(disabled))
}

pub fn install(g: &mut Game<'_>, disabled: Vec<BId>) {
    g.bond_choice = None;
    g.strict_bans = true;
    g.disabled_bonds = disabled;
    g.banned_chess = banned_chess_for_bonds(g.d, &g.disabled_bonds, &g.static_inactive_bonds);
    g.pool = SharedPool::new(g.d, &g.banned_chess);
}

pub fn from_env(g: &mut Game<'_>) -> bool {
    let key = |var| std::env::var(var).ok().filter(|s| !s.trim().is_empty());
    match resolve(g.d, key("SH_ONLY_CORE").as_deref(), key("SH_BOND_BANS").as_deref())
        .unwrap_or_else(|e| panic!("invalid curriculum: {e}"))
    {
        Some(list) => {
            install(g, list);
            true
        }
        None => false,
    }
}

/// A JSON array, indexed by seed (independent of thread count and batching).
/// Each row may choose a strategy and a precise set of bans together.
pub fn episode(g: &mut Game<'_>, seed: u32, default_band: &str) -> (String, bool) {
    use serde_json::Value;
    use std::sync::OnceLock;
    static ROWS: OnceLock<Option<Vec<Value>>> = OnceLock::new();
    let Some(rows) = ROWS.get_or_init(|| {
        let path = std::env::var("SH_CURRICULUM").ok().filter(|s| !s.is_empty())?;
        let rows: Vec<Value> = serde_json::from_slice(&std::fs::read(&path).expect("read SH_CURRICULUM"))
            .expect("SH_CURRICULUM must contain a JSON array");
        assert!(!rows.is_empty(), "empty SH_CURRICULUM");
        assert!(
            ["SH_ONLY_CORE", "SH_BOND_BANS"]
                .iter()
                .all(|k| std::env::var(k).unwrap_or_default().is_empty()),
            "SH_CURRICULUM conflicts with explicit bans"
        );
        Some(rows)
    }) else {
        return (default_band.into(), from_env(g));
    };
    let row = &rows[seed as usize % rows.len()];
    assert!(
        row.as_object()
            .is_some_and(|m| m.keys().all(|k| matches!(k.as_str(), "band" | "onlyCore" | "bans"))),
        "invalid SH_CURRICULUM row {row}"
    );
    let band = row
        .get("band")
        .map(|x| x.as_str().expect("band must be an id"))
        .unwrap_or(default_band)
        .to_string();
    let only = row.get("onlyCore").map(|x| x.as_str().expect("onlyCore must be an id"));
    let list = row.get("bans").map(|v| {
        let items = v.as_array().expect("bans must be an array");
        if items.is_empty() {
            "none".to_owned()
        } else {
            items
                .iter()
                .map(|x| x.as_str().expect("expected bond id"))
                .collect::<Vec<_>>()
                .join(",")
        }
    });
    let explicit = resolve(g.d, only, list.as_deref()).expect("invalid SH_CURRICULUM bans");
    let fixed = explicit.is_some();
    if let Some(bans) = explicit {
        install(g, bans)
    }
    (band, fixed)
}

pub fn enabled() -> bool {
    static FLAG: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *FLAG.get_or_init(|| std::env::var("SH_STRATEGY_V3").as_deref() == Ok("1"))
}

/// Visible at decision time. No future random result, enemy seed or hidden stock.
/// Unhashed effect ids and unit/slot/tile pointers also allow replaying each candidate.
pub fn observation(
    g: &Game<'_>,
    phase: &str,
    cands: &[crate::econ::cands::Cand],
) -> Option<Box<serde_json::Value>> {
    use crate::econ::cands::Act;
    use serde_json::json;
    if !enabled() {
        return None;
    }
    let command = g.command.as_ref();
    let records: Vec<_> = command
        .into_iter()
        .flat_map(|c| c.records.iter())
        .map(|r| {
            json!({
                "effect":r.effect_id,"cost":r.current_cost,"used":if r.round==g.round{r.used}else{0},
                "total":r.total_used,"cooldown":(r.ready_round-g.round).max(0)
            })
        })
        .collect();
    let actions: Vec<_> = cands
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| match &c.act {
            Act::Command => Some(json!({"index":idx,"effect":crate::command::FUND,"target":{}})),
            Act::CommandAt(e, t) => Some(json!({"index":idx,"effect":e,"target":t.json()})),
            Act::CommandDraft(id, i) => {
                Some(json!({"index":idx,"draft":id,"option":i,"effect":g.command_drafts[0]["cards"][*i]}))
            }
            _ => None,
        })
        .collect();
    let counters: serde_json::Map<_, _> = g
        .counters
        .iter()
        .filter(|(k, _)| k.starts_with("command:"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let gates: Vec<_> = g.rc.extra.iter().filter(|(k, _)| k.starts_with("command:")).collect();
    Some(Box::new(json!({
        "phase":phase,"band":g.band_id,"effect":command.and_then(|c|c.current_effect_id.as_ref()),
        "bans":g.disabled_bonds.iter().map(|&b|&g.d.bond(b).id).collect::<Vec<_>>(),
        "round":g.round,"funds":g.funds,"spent":g.stats.gold,"level":g.shop.level,
        "records":records,"counters":counters,"gates":gates,"marks":g.command_marks,"choices":actions,
        "reason":g.command_skill().and_then(|s|g.command_reason(s)),
        "board":g.board.v.iter().map(|(k,p)|(p.uid,k)).collect::<Vec<_>>(),
        "bench":g.hand.iter().map(|s|s.as_ref().map(|p|p.uid)).collect::<Vec<_>>(),
    })))
}

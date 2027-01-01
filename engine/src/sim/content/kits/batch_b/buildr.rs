//! ver-buildr.js — 青枳 (char_488_buildr): S1 skcom_charge_cost[3] (bot loadout: DP at full SP); trait SOL-X (ATK / DEF
//! while blocking); talent (max HP after `interval` s of a deployment).
use super::mods;
use crate::sim::content::kits::{num, rec_bb, selected_skill_id, skill_rec, talent_bb, toggle_buff, trait_bb, up};
use crate::sim::content::Kit;
use crate::sim::hooks::{Ctx, Owner, SchedRef};
use crate::sim::skills::{SkillCtx, SkillSpec};
use crate::sim::unit::*;
use crate::sim::Battle;
use serde_json::json;
use std::rc::Rc;

const S1: &str = "skcom_charge_cost[3]";

pub fn buildr(b: &mut Battle, u: UId) -> Kit {
    let chess = b.units[u].def.op().raw.clone();
    let sid = selected_skill_id(b, u);
    const S2:&str="skchr_buildr_2";
    if !matches!(sid.as_deref(),Some(S1 | S2)) { todo!("buildr skill {:?}", sid); }
    let t0 = talent_bb(&chess, 0);
    let tb = trait_bb(&chess);
    let (hp, wait) = (num(t0.get("max_hp"), 0.0), num(t0.get("interval"), 0.0));
    let sbb = rec_bb(skill_rec(&chess, S1).as_ref());
    let cost = num(sbb.get("cost"), 0.0);
    let s1 = SkillSpec {
        kind: Some("instant".into()), trigger_rule: Some("SP_FULL".into()),
        on_start: Some(Rc::new(move |bt: &mut Battle, c: &mut SkillCtx| { let o = bt.units[c.unit].owner_id.clone(); bt.add_dp(o.as_deref(), cost); })),
        ..Default::default()
    };
    let bb=rec_bb(skill_rec(&chess,S2).as_ref());
    let s2=SkillSpec {
        kind:Some("duration".into()), trigger_rule:Some("SP_FULL".into()),
        on_start:Some(Rc::new(move |bt,c| {
            let u=c.unit;
            let owner=bt.units[u].owner_id.clone();
            bt.add_dp(owner.as_deref(),num(bb.get("cost"),0.));
            let used=bt.units[u].mem.get("buildrUses").and_then(|x|x.as_u64()).unwrap_or(0);
            bt.units[u].mem.insert("buildrUses".into(),json!(used+1));
            let prefix=if used==0 { "" } else { "buildr_s_2[b]." };
            let val=|k:&str|num(bb.get(&format!("{}{}",prefix,k)),0.);
            let mut boost=BuffSpec::new("buildr:s2");
            boost.mods=Some(mods(&[("atkPct",val("atk")),("defPct",val("def"))]));
            boost.tags=vec!["skill".into()]; boost.source=Some(u);
            bt.add_buff(u,boost);
            if used==0 {return;}
            let skill=bt.units[u].skill.as_mut().unwrap();
            if val("duration")<0. {skill.time_left=f64::INFINITY;}
            let seq=bt.units[u].deploy_seq;
            let cost=val("cost");
            let interval=val("interval");
            if interval>0. {
                bt.every(interval,Rc::new(move |b,sc| {
                    if b.units[u].deploy_seq!=seq || !up(b,u) || !super::skill_on(b,u,S2) {
                        sc.borrow_mut().cancelled=true;return;
                    }
                    b.add_dp(owner.as_deref(),cost);
                }),Owner::Unit(u),false);
            }
        })),
        on_end:Some(Rc::new(|b,c| {b.remove_buff_key(c.unit,"buildr:s2");})),
        ..Default::default()
    };
    let skill = crate::sim::content::kits::select_spec(b, u, None, vec![(S1,s1),(S2,s2)]);
    let (atk, defv) = (num(tb.get("atk"), 0.0), num(tb.get("def"), 0.0));
    Kit {
        skill,
        install: Some(Rc::new(move |bt: &mut Battle, unit: UId| {
            if atk != 0.0 || defv != 0.0 { toggle_buff(bt, unit, "buildr:block", Rc::new(|b2: &mut Battle, x: UId| !b2.units[x].blocking.is_empty()), mods(&[("atkPct", atk), ("defPct", defv)])); }
            bt.on("deploy", Rc::new(move |b2: &mut Battle, c: &mut Ctx| {
                if c.unit != Some(unit) { return; }
                b2.units[unit].mem.insert("buildrUses".into(), json!(0));
                if !(hp > 0.0) || !(wait > 0.0) { return; }
                let seq = b2.units[unit].deploy_seq;
                b2.after(wait, Rc::new(move |b3: &mut Battle, _s: &SchedRef| {
                    if !up(b3, unit) || b3.units[unit].deploy_seq != seq { return; }
                    let mut bs = BuffSpec::new("buildr:hp"); bs.mods = Some(mods(&[("hpPct", hp)])); bs.source = Some(unit); bs.tags = vec!["talent".into()];
                    b3.add_buff(unit, bs);
                }), Owner::Unit(unit), false);
            }), 0.0, Owner::Unit(unit), false);
        })),
        ..Default::default()
    }
}

//! `sh_env serve [threads] [cap]`: the placement generator's stage-2 evaluator (stronghold-rl train/gen/README.md
//! 「阶段 2 接口需求」). A long-running process speaking JSON lines on stdin / stdout, holding a pool of prep-end Game clones.
//!
//!   {"op":"states","n":256,"seed0":S0,"net":"<econ model>","hardban":0.3,"pn":0.4,"boss":"all"[,"greedy":false,"phi":0.5]}
//!       plays economy-policy games from seed0 on exactly as ECON_TEACH=1 does (the teacher's sampling: normal rounds by
//!       pn, every leader round, the Final Assault at a random low LP half the time; no hill-climb, the leader fights use
//!       the vanilla layout) and keeps the prep-end states (boss: all | fa | hc | none). Replies one line per state
//!       {"id", "state"} — `state` = the pdata state (state_of) + "start" (the vanilla layout, summons included) + "match"
//!       {seed, hardBan} (+ "lpSet") — then {"op":"states","done":true,"n","games","next_seed","ms"}.
//!       Options (2026-12-05, placement plan step T2): "real": true plays the match out with real battles (ECON_REAL) and
//!       "gen": true lets the in-process generator (ECON_GEN_RS / ECON_GEN, ECON_REAL_PICK, ECON_GEN_MODE from the env) lay
//!       out every round, as the economy's own training games do; the state is then captured after the generator, so
//!       "start" is its layout. "diy": true lets the net decide the 选择自编 bring (the server needs ECON_DIY=1 and its
//!       data). "lowlp": the share of Final Assaults at a random low LP (default the teacher's ECON_TEACH_LOWLP / 0.5; 0 keeps
//!       the real LP).
//!   {"op":"eval","id":ID,"plans":[plan, …],"seeds":[u32, …]}
//!       every plan (`[[uid,"r,c",dir], …]`: every board piece — operators and summons — exactly once) is checked first
//!       (an illegal one gets err and null results, never a silent fix); each valid plan × seed is one battle exactly as
//!       the teacher's (normal: the normal_opts preview battle; leader: eval_boss with the LP clock and live layers).
//!       Reply {"op":"eval","id","res":[[[5]×seed]×plan],"pos":[…],"v":[…],"err":[null|reason],"ms":[[battle ms]],
//!       "ticks":[[…]],"wall_ms"} — res / pos / v as the teacher's pdata (normal [lp lost, leaks, battle layers, kills,
//!       temp layers], v = mean(−lp + lam·(layers + temp + pos) + 0.001·kills); leader [pool share, killed, seconds,
//!       layers, temp], v = mean(share + 0.2·killed·max(0, 1 − s/900))).
//!       "prepEnd": true (2026-12-05): each plan is applied to a copy of the state and the prep is ended there (onPrepEnd: the
//!       休整期结束时 traits add layers, some positional) before its battles, as the env does before every fight; the plan's
//!       legality is still checked on the state itself, and `pos` is still prep_positional's. Without it the battles start
//!       from the prep-end capture's layers (the evaluator before 2026-12-05).
//!   {"op":"drop","ids":[…]}   {"op":"info"}   {"op":"quit"}
//! Results are deterministic per (state, plan, seed). The battles run on `threads` persistent workers (each with its
//! own battle data, SH_SIMDATA); the pool holds at most `cap` states and refuses more (an OOM under WSL stops the whole
//! distribution). Env as sh_env: ECON_VERSION, SP_REPO / SH_DATA_DIR, SH_SIMDATA, SH_TABLES.
use crate::env::{run_game_cap, Cfg, Shared};
use crate::game::*;
use crate::teach::{self, Plan, TeachCfg, Teacher, WaveJs};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{BufRead, Write};
use std::sync::{mpsc, Arc, Mutex};

/// a Game clone that may cross threads: its only non-Send field, the bot's field-model cache (an Rc), is emptied
pub struct SendGame(pub Game<'static>);
// SAFETY: `fm_cache` (RefCell<Option<(…, Rc<Model>)>>) is the only Rc in a Game; SendGame::of empties it in the thread
// that made the clone, so the moved value shares no Rc with anyone. Everything else is owned data or &'static Data
// (Data is Sync: sh_env already shares it between job threads).
unsafe impl Send for SendGame {}
impl SendGame {
    pub fn of(g: &Game<'static>) -> SendGame { let mut c = g.clone(); *c.fm_cache.get_mut() = None; SendGame(c) }
}

type Job = Box<dyn FnOnce() + Send>;
/// persistent workers (their thread-local battle data stays loaded between calls)
struct Pool { tx: mpsc::Sender<Job>, n: usize }
impl Pool {
    fn new(n: usize) -> Pool {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        for i in 0..n {
            let rx = rx.clone();
            std::thread::Builder::new().name(format!("eval{}", i)).stack_size(64 << 20).spawn(move || loop {
                let job = { let g = rx.lock().unwrap(); g.recv() };
                match job { Ok(j) => j(), Err(_) => break }
            }).unwrap();
        }
        Pool { tx, n }
    }
    /// run the jobs on the workers; results in job order (a panic becomes Err(message))
    fn map<T: Send + 'static>(&self, jobs: Vec<Box<dyn FnOnce() -> T + Send>>) -> Vec<Result<T, String>> {
        let (rtx, rrx) = mpsc::channel::<(usize, Result<T, String>)>();
        let n = jobs.len();
        for (i, j) in jobs.into_iter().enumerate() {
            let rtx = rtx.clone();
            self.tx.send(Box::new(move || {
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(j))
                    .map_err(|e| e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into()));
                let _ = rtx.send((i, r));
            })).unwrap();
        }
        drop(rtx);
        let mut out: Vec<Option<Result<T, String>>> = (0..n).map(|_| None).collect();
        for (i, r) in rrx { out[i] = Some(r); }
        out.into_iter().map(|x| x.unwrap_or_else(|| Err("lost".into()))).collect()
    }
}

/// a prep-end state of the pool: the Game clone, its wave, the kind (None = normal, Some(hidden) = leader round)
struct Entry { g: SendGame, wave: WaveJs, kind: Option<bool> }
/// what a states job sends back for one captured state
struct Captured { g: SendGame, wave: WaveJs, kind: Option<bool>, state: Value }

struct Server { pool: Pool, shared: HashMap<String, &'static Shared>, states: HashMap<u64, Entry>, next_id: u64, cap: usize, teach: TeachCfg }

fn err(op: &str, msg: String) -> Value { json!({ "op": op, "error": msg }) }
fn hard_ban_of(seed: u32, p: f64) -> bool { p > 0.0 && ((seed ^ 0x5bd1_e995).wrapping_mul(2654435761) as f64 / 4294967296.0) < p }
fn rss_mb() -> Option<f64> {
    let s = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: f64 = s.split_whitespace().nth(1)?.parse().ok()?;
    Some((pages * 4096.0 / 1048576.0).round())
}

impl Server {
    fn shared(&mut self, net: &str) -> &'static Shared {
        if let Some(s) = self.shared.get(net) { return s; }
        let s: &'static Shared = Box::leak(Box::new(Shared::load(Some(net))));
        self.shared.insert(net.to_string(), s);
        s
    }

    fn states(&mut self, req: &Value, out: &mut impl Write) -> Value {
        let t0 = std::time::Instant::now();
        let n = req["n"].as_u64().unwrap_or(0) as usize;
        let seed0 = match req["seed0"].as_u64() { Some(s) => s as u32, None => return err("states", "seed0 missing".into()) };
        let net = match req["net"].as_str() { Some(s) if !s.is_empty() => s.to_string(), _ => return err("states", "net missing".into()) };
        let boss = req["boss"].as_str().unwrap_or("all").to_string();
        if !["all", "fa", "hc", "none"].contains(&boss.as_str()) { return err("states", format!("boss must be all | fa | hc | none, not {}", boss)); }
        if self.states.len() + n > self.cap { return err("states", format!("pool full: {} held + {} asked > cap {} (drop some first)", self.states.len(), n, self.cap)); }
        let hard_ban = req["hardban"].as_f64().unwrap_or(0.0);
        let mut tc = self.teach.clone();
        if let Some(p) = req["pn"].as_f64() { tc.pn = p; }
        if let Some(p) = req["lowlp"].as_f64() { tc.boss_low_lp = p; }
        let real = req["real"].as_bool().unwrap_or(false);
        let gen = if req["gen"].as_bool().unwrap_or(false) {
            if !real { return err("states", "gen needs real".into()); }
            match teach::GenCfg::from_env() { Some(g) => Some(g), None => return err("states", "gen: no generator (set ECON_GEN_RS or ECON_GEN)".into()) }
        } else { None };
        let diy = req["diy"].as_bool().unwrap_or(false);
        let cfg = Arc::new(Cfg { greedy: req["greedy"].as_bool().unwrap_or(false), phi: req["phi"].as_f64().unwrap_or(0.5), no_hunt: true, hard_ban,
            salt: req["salt"].as_f64().unwrap_or(0.0), trace: false, teach: Some(tc), teach_battles: false, real, real_scale: 10.0, real_tb: false, pick: None, gen, l14: false, diy, band: crate::env::DEFAULT_BAND.to_string() });
        let sh = self.shared(&net);
        if diy && sh.diy.is_none() { return err("states", "diy: start the server with ECON_DIY=1 (and its 自选 data)".into()); }
        let mut got: Vec<Captured> = vec![];
        let (mut seed, mut games) = (seed0, 0usize);
        let max_games = 64 + n * 4;
        while got.len() < n && games < max_games {
            let batch = self.pool.n.max(1);
            let jobs: Vec<Box<dyn FnOnce() -> Vec<Captured> + Send>> = (0..batch).map(|i| {
                let (cfg, s, boss) = (cfg.clone(), seed + i as u32, boss.clone());
                Box::new(move || {
                    let mut caps: Vec<Captured> = vec![];
                    let mut cb = |g: &Game<'static>, wave: &WaveJs, kind: Option<bool>, lp_set: Option<f64>| {
                        let keep = match kind { None => true, Some(h) => boss == "all" || (boss == "fa" && !h) || (boss == "hc" && h) };
                        if !keep { return; }
                        let sg = SendGame::of(g);
                        let mut st = { let mut c = SendGame::of(g); teach::state_of(&mut c.0, wave, kind.is_some()) };
                        let o = st.as_object_mut().unwrap();
                        o.insert("start".into(), teach::plan_out(&sg.0.board.v.iter().map(|(k, p)| (p.uid, *k, p.dir.unwrap_or(Dir::Right))).collect::<Plan>()));
                        o.insert("match".into(), json!({ "seed": s, "hardBan": hard_ban_of(s, cfg.hard_ban) }));
                        if let Some(v) = lp_set { o.insert("lpSet".into(), teach::jn(v)); }
                        caps.push(Captured { g: sg, wave: wave.clone(), kind, state: st });
                    };
                    let _ = run_game_cap(sh, &cfg, s, None, Some(&mut cb));
                    caps
                }) as Box<dyn FnOnce() -> Vec<Captured> + Send>
            }).collect();
            for r in self.pool.map(jobs) {
                match r { Ok(c) => got.extend(c), Err(e) => return err("states", format!("game failed: {}", e)) }
            }
            seed += batch as u32; games += batch;
        }
        got.truncate(n);
        let k = got.len();
        for c in got {
            let id = self.next_id; self.next_id += 1;
            let _ = writeln!(out, "{}", json!({ "id": id, "state": c.state }));
            self.states.insert(id, Entry { g: c.g, wave: c.wave, kind: c.kind });
        }
        json!({ "op": "states", "done": true, "n": k, "games": games, "next_seed": seed, "pool": self.states.len(), "ms": t0.elapsed().as_millis() as u64 })
    }

    fn eval(&mut self, req: &Value) -> Value {
        let t0 = std::time::Instant::now();
        let id = match req["id"].as_u64() { Some(i) => i, None => return err("eval", "id missing".into()) };
        let seeds: Vec<u32> = match req["seeds"].as_array() {
            Some(a) if !a.is_empty() && a.iter().all(|x| x.as_u64().map(|v| v <= u32::MAX as u64).unwrap_or(false)) => a.iter().map(|x| x.as_u64().unwrap() as u32).collect(),
            _ => return json!({ "op": "eval", "id": id, "error": "seeds must be a non-empty list of u32" }),
        };
        let plans = match req["plans"].as_array() { Some(a) => a.clone(), None => return json!({ "op": "eval", "id": id, "error": "plans missing" }) };
        let entry = match self.states.get(&id) { Some(e) => e, None => return json!({ "op": "eval", "id": id, "error": format!("unknown state {}", id) }) };
        let prep = req["prepEnd"].as_bool().unwrap_or(false);
        // a game with a 自选 bring: its records come from the seat's data view, which lives on the thread that played it
        let _view = crate::diy::ViewGuard::new();
        if let Some(st) = entry.g.0.diy.as_ref() { crate::diy::restore_view(st); }
        let mut base = SendGame(entry.g.0.clone());
        let mut parsed: Vec<Result<Plan, String>> = plans.iter().map(|p| validate_plan(&mut base.0, p)).collect();
        if entry.kind.is_some() { for p in parsed.iter_mut() { if matches!(p, Ok(x) if x.is_empty()) { *p = Err("empty plan".into()); } } }
        let pos: Vec<Option<f64>> = parsed.iter().map(|p| p.as_ref().ok().map(|pl| teach::prep_positional(&base.0, pl))).collect();
        let mut idx: Vec<(usize, usize)> = vec![];
        let mut jobs: Vec<Box<dyn FnOnce() -> ([f64; 5], usize, f64) + Send>> = vec![];
        for (pi, p) in parsed.iter().enumerate() {
            let plan = match p { Ok(x) => x.clone(), Err(_) => continue };
            for (si, &s) in seeds.iter().enumerate() {
                let (g, wave, kind, plan, tc) = (SendGame(entry.g.0.clone()), entry.wave.clone(), entry.kind, plan.clone(), self.teach.clone());
                idx.push((pi, si));
                jobs.push(Box::new(move || {
                    let mut g = g; // move the whole SendGame (a 2021 closure would capture only `g.0`, which is not Send)
                    let _view = crate::diy::ViewGuard::new();
                    if let Some(st) = g.0.diy.as_ref() { crate::diy::restore_view(st); }
                    let sim = crate::env::sim_ctx();
                    let mut t = Teacher::new(tc, true);
                    let tb = std::time::Instant::now();
                    // prepEnd: the plan on the copy, the prep ended there, then the board as it fights
                    let plan = if prep {
                        if !teach::apply_plan(&mut g.0, &teach::plan_out(&plan), 8) { panic!("prepEnd: the plan did not apply"); }
                        crate::fachain::prep_end(&mut g.0);
                        crate::fachain::board_plan(&g.0)
                    } else { plan };
                    let e = match kind {
                        None => Some(t.eval_normal(&mut g.0, &sim, &wave, &plan, &[s])),
                        Some(hidden) => t.eval_boss(&mut g.0, &sim, &wave, &plan, &[s], hidden),
                    };
                    let ms = tb.elapsed().as_secs_f64() * 1000.0;
                    let e = e.expect("no leader rehearsal for this plan");
                    (e.res[0], t.battles.first().map(|b| b.ticks).unwrap_or(0), ms)
                }));
            }
        }
        let results = self.pool.map(jobs);
        let np = plans.len();
        let mut res: Vec<Vec<Option<[f64; 5]>>> = vec![vec![None; seeds.len()]; np];
        let mut ms: Vec<Vec<f64>> = vec![vec![0.0; seeds.len()]; np];
        let mut ticks: Vec<Vec<usize>> = vec![vec![0; seeds.len()]; np];
        let mut errs: Vec<Option<String>> = parsed.iter().map(|p| p.as_ref().err().cloned()).collect();
        for ((pi, si), r) in idx.into_iter().zip(results) {
            match r { Ok((x, t, m)) => { res[pi][si] = Some(x); ticks[pi][si] = t; ms[pi][si] = (m * 100.0).round() / 100.0; }
                      Err(e) => { if errs[pi].is_none() { errs[pi] = Some(format!("battle failed: {}", e)); } } }
        }
        let lam = self.teach.lam;
        let boss = entry.kind.is_some();
        let mut vs: Vec<Value> = vec![];
        let mut res_out: Vec<Value> = vec![];
        for pi in 0..np {
            if errs[pi].is_some() { vs.push(Value::Null); res_out.push(Value::Null); continue; }
            let rows: Vec<[f64; 5]> = res[pi].iter().map(|x| x.unwrap()).collect();
            let p = pos[pi].unwrap_or(0.0);
            let v = if boss { rows.iter().fold(0.0, |a, r| a + r[0] + if r[1] != 0.0 { 0.2 * crate::jsmath::max(0.0, 1.0 - r[2] / 900.0) } else { 0.0 }) }
                    else { rows.iter().fold(0.0, |a, r| a - r[0] + lam * (r[2] + r[4] + p) + 0.001 * r[3]) } / rows.len() as f64;
            vs.push(teach::jn(v));
            res_out.push(Value::Array(rows.iter().map(|r| Value::Array(r.iter().map(|x| teach::jn(*x)).collect())).collect()));
        }
        json!({ "op": "eval", "id": id, "res": res_out, "pos": pos.iter().map(|p| p.map(teach::jn).unwrap_or(Value::Null)).collect::<Vec<_>>(), "v": vs,
                "err": errs, "ms": ms, "ticks": ticks, "wall_ms": (t0.elapsed().as_secs_f64() * 1000.0).round() })
    }
}

/// a plan → the teacher's Plan, or why it is not a legal full layout of this state: every board piece (operator and
/// summon) exactly once, on a field tile, one piece per tile, each where the game lets it stand (placement class /
/// deploy map, 指令 marks, a summon in its summoner's range at the summoner's planned position)
pub fn validate_plan(g: &mut Game<'static>, plan: &Value) -> Result<Plan, String> {
    let rows = plan.as_array().ok_or("plan is not a list")?;
    let board: Vec<(Key, Piece)> = g.board.v.iter().map(|(k, p)| (*k, p.clone())).collect();
    let mut out: Plan = vec![];
    for (i, row) in rows.iter().enumerate() {
        let a = row.as_array().filter(|a| a.len() == 3).ok_or_else(|| format!("row {}: not [uid, \"r,c\", dir]", i))?;
        let uid = a[0].as_u64().filter(|u| *u <= u32::MAX as u64).ok_or_else(|| format!("row {}: uid is not an integer", i))? as u32;
        if !board.iter().any(|(_, p)| p.uid == uid) { return Err(format!("row {}: uid {} is not on the board", i, uid)); }
        if out.iter().any(|x| x.0 == uid) { return Err(format!("row {}: uid {} twice", i, uid)); }
        let ks = a[1].as_str().ok_or_else(|| format!("row {}: tile is not \"r,c\"", i))?;
        let rc: Vec<&str> = ks.split(',').collect();
        let (r, c) = match (rc.len(), rc.first().and_then(|x| x.parse::<i32>().ok()), rc.get(1).and_then(|x| x.parse::<i32>().ok())) {
            (2, Some(r), Some(c)) => (r, c), _ => return Err(format!("row {}: tile {:?} is not \"r,c\"", i, ks)) };
        if !in_field(r, c) { return Err(format!("row {}: uid {} at {},{} is outside the field", i, uid, r, c)); }
        if out.iter().any(|x| x.1 == (r, c)) { return Err(format!("row {}: tile {},{} taken twice", i, r, c)); }
        let dir = a[2].as_str().and_then(Dir::parse).ok_or_else(|| format!("row {}: dir {} is not up / down / left / right", i, a[2]))?;
        out.push((uid, (r, c), dir));
    }
    for (_, p) in &board { if !out.iter().any(|x| x.0 == p.uid) { return Err(format!("uid {} ({}) is missing", p.uid, piece_name(g, p))); } }
    for &(uid, (r, c), _) in &out {
        let p = board.iter().find(|(_, p)| p.uid == uid).unwrap().1.clone();
        let owner = if p.kind == Kind::Token { p.owner_uid.and_then(|o| out.iter().find(|x| x.0 == o).map(|x| (x.1, o, x.2))) } else { None };
        if !g.legal(&p, r, c, owner) { return Err(format!("uid {} ({}) may not stand at {},{}", uid, piece_name(g, &p), r, c)); }
    }
    Ok(out)
}
fn piece_name(g: &Game, p: &Piece) -> String {
    match p.kind { Kind::Chess => g.d.ch(p.id).id.clone(), Kind::Token => g.d.token_ids[p.id as usize].clone(), _ => g.d.it(p.id).id.clone() }
}

/// the server loop (sh_env serve [threads] [cap]; SH_SERVE_THREADS / SH_SERVE_CAP)
pub fn serve(threads: usize, cap: usize) {
    let mut s = Server { pool: Pool::new(threads.max(1)), shared: HashMap::new(), states: HashMap::new(), next_id: 1, cap, teach: TeachCfg::from_env() };
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let _ = writeln!(out, "{}", json!({ "op": "ready", "threads": s.pool.n, "cap": cap, "version": crate::version::version() }));
    let _ = out.flush();
    for line in stdin.lock().lines() {
        let line = match line { Ok(l) => l, Err(_) => break };
        if line.trim().is_empty() { continue; }
        let req: Value = match serde_json::from_str(&line) { Ok(v) => v, Err(e) => { let _ = writeln!(out, "{}", err("?", format!("bad JSON: {}", e))); let _ = out.flush(); continue; } };
        let op = req["op"].as_str().unwrap_or("").to_string();
        let reply = match op.as_str() {
            "states" => s.states(&req, &mut out),
            "eval" => s.eval(&req),
            "drop" => {
                let ids: Vec<u64> = req["ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
                let n = ids.iter().filter(|i| s.states.remove(i).is_some()).count();
                json!({ "op": "drop", "dropped": n, "pool": s.states.len() })
            }
            "info" => json!({ "op": "info", "threads": s.pool.n, "pool": s.states.len(), "cap": s.cap, "version": crate::version::version(),
                              "nets": s.shared.keys().collect::<Vec<_>>(), "rss_mb": rss_mb() }),
            "quit" => { let _ = writeln!(out, "{}", json!({ "op": "quit" })); let _ = out.flush(); break; }
            _ => err(&op, format!("unknown op {:?}", op)),
        };
        let _ = writeln!(out, "{}", reply);
        let _ = out.flush();
    }
}

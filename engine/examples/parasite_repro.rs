// Synthetic normal-wave reproduction. Uses only AlphaArk's built-in simulation data.
use serde_json::json;
use std::rc::Rc;
use stronghold_rs::sim::{content::ekits::remaining_route, defs::SimData, Battle};

fn spawn(b: &mut Battle, key: &str, col: i32, destination: i32) -> usize {
    b.queue_spawn(
        &json!({
            "time": 0, "enemyKey": key,
            "route": {"motion": "WALK", "start": [10,col], "end": [10,destination]}
        }),
        true,
    );
    b.time = b.time.max(b.wave_dispatch_ticks as f64 * b.dt);
    b.process_spawns();
    let id = *b.enemies.last().unwrap();
    assert_eq!(b.units[id].def_id, key);
    b.units[id].x = col as f64;
    b.units[id].y = 10.0;
    id
}

fn main() {
    let data = Rc::new(SimData::load(&std::env::args().nth(1).unwrap()));
    for sources in [1, 2] {
        let mut b = Battle::new(data.clone(), &json!({
            "kind": "normal", "stageId": "act3autochess_m02",
            "players": [{"playerId": "test", "coords": "field", "units": []}]
        }), 1, "test");
        b.start();
        spawn(&mut b, "enemy_9030_acpara", 4, 0);
        if sources == 2 {
            spawn(&mut b, "enemy_9030_acpara", 6, 0);
        }
        let host = spawn(&mut b, "enemy_1000_gopro_2", 5, 2);
        b.step();
        assert!(b.units[host].alive);
        let host_end = remaining_route(&b, host)["end"].clone();
        b.kill(host, None);
        let ends: Vec<_> = b.units.iter().enumerate()
            .filter(|(_, u)| u.alive && u.def_id == "enemy_1221_dzomg")
            .map(|(i, _)| remaining_route(&b, i)["end"].clone()).collect();
        assert_eq!(b.error_count, 0, "{:?}", b.errors);
        println!("{}", json!({"sources": sources, "host_end":host_end,"children":ends.len(),"child_ends":ends}));
    }
}

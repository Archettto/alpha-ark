//! Exercise both elimination paths in fresh processes (flags are latched once).
use serde_json::{json, Value};
use std::path::Path;
use std::process::Command;

#[test]
fn only_practice_may_play_on_with_negative_lp() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let data = root.join("../data/simdata_v3_1_1_diy_p1.json");
    std::env::set_var("ECON_VERSION", "act3autochess@V3_1_1");
    if !data.is_file() || !Path::new(&stronghold_rs::data::version_dir()).exists() {
        eprintln!("skip: requires game data and bundled battle data");
        return;
    }
    let work = std::env::temp_dir().join(format!(
        "stronghold-stack-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir(&work).unwrap();
    let scenario = work.join("low.json");
    std::fs::write(
        &scenario,
        json!({"round":10,"seed":42,"lp":1,"funds":0,"shopLevel":6,
        "layers":{"miraShip":325},"shop":[]})
        .to_string(),
    )
    .unwrap();
    for mode in ["0", "1"] {
        let out = work.join(mode);
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_sh_env"));
        for (key, _) in std::env::vars_os() {
            let name = key.to_string_lossy();
            if name.starts_with("ECON_") || name.starts_with("SH_") {
                cmd.env_remove(key);
            }
        }
        let res = cmd
            .current_dir(root)
            .arg(&out)
            .args(["policy", "1", "42"])
            .arg("uniform")
            .env("SH_STRATEGY_V3", "1")
            .env("SH_DATA_DIR", stronghold_rs::data::version_dir())
            .env("SH_SCENARIO", &scenario)
            .env("SH_SIMDATA", &data)
            .env("SH_TABLES", root.join("tables_v3_1_1.json"))
            .env("SH_LOADOUT", root.join("../data/loadout_v3_1_1.json"))
            .env("ECON_VERSION", "act3autochess@V3_1_1")
            .env("ECON_MORPHFEAT", "1")
            .env("ECON_REAL", "1")
            .env("ECON_POTENTIAL", "1")
            .env("ECON_CULTIVATE", "6=3,*=0")
            .env("SH_EXTREME_STACK", mode)
            .env("SH_STACK_BOND", "miraShip")
            .output()
            .unwrap();
        assert!(
            res.status.success(),
            "{}",
            String::from_utf8_lossy(&res.stderr)
        );
        let file: Value =
            serde_json::from_slice(&std::fs::read(out.join("games.json")).unwrap()).unwrap();
        let game = &file["games"][0];
        assert!(game["err"].is_null());
        let real = &game["real"];
        assert_eq!(real["lp"][0][0], 10);
        if mode == "0" {
            assert_eq!(real["dead"], true);
            assert_eq!(real["round"], 10);
            assert!(real.get("stack").is_none());
        } else {
            assert_eq!(real["round"], 13);
            assert_eq!(real["dead"], false);
            assert!(real["lp"][1][1].as_f64().unwrap() < 0.);
            assert_eq!(
                game["R"].as_f64().unwrap(),
                real["stack"]["layers"].as_f64().unwrap() / 100.
            );
        }
    }
    std::fs::remove_dir_all(work).unwrap();
}

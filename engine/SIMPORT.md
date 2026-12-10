# 阶段 4：server/sim 移植记录

目标：Rust 的 `sim::Battle` 与 JS `new Battle({ resourceNumbers:false, data: DataSource, content:'full', quiet,
...spec, seed, fieldId })` 逐 tick 一致（`tools/simone.mjs` 已验证这样从 spec 重建的 JS 战斗与 Match 里的预演战斗哈希相同）。

## 工具
- 参考：`node tools/jsref.mjs <out> <games> 9300000 <net> 0 4 --battles=1 --version act3autochess@V3_1`
  → `<out>/battles/<seed>.jsonl`（每行一场：r、seed、spec、cap、ticks、hashes[每 tick]、full{每 30 tick}、end、errors、result）。
- `node tools/simone.mjs <file> [--line K] [--dump TICK]`：JS 独立重建并核对哈希；`--dump` 打印某 tick 的完整状态。
- 覆盖率：`NODE_V8_COVERAGE=dir node tools/simone.mjs … --line 0` + `tools/covsum.mjs dir server/sim/ --funcs`。
  第 1 回合最小战斗（seed 9300000 第 0 行）执行 485 个函数、约 4,300 行：`scratch/cov1_funcs.txt`。
- 状态哈希（必须与 Rust 一致）：FNV-1a 32 位，逐个 f64 的 8 个小端字节；顺序 tickCount，然后 `b.units`（创建顺序）
  每个：id、alive、deployed、x、y、hp、skill?.sp ?? -1、buffs.length，然后每个 player 的 dp。

## 架构决定
- def（干员/召唤物/敌人/关卡规范化结果）由 JS 导出成表（`tools/gen_simdata.mjs` → `simdata.json`，带数据 sha），
  键 = (chess id, skillIndex, moduleId, potential) / (token id, owner def id, owner loadout) / enemy key / stage id。
  机器人的装备选择固定（loadout.json），潜能 6、练度 3。这样不用移植 shared/loadoutRecord、potential、standIn、diy。
- 单位：`Vec<Unit>`，下标 = 创建顺序（JS `b.units`）；JS 的 `allyUnits` / `enemies` 是下标列表。
  内容给单位挂的临时字段（`u._foo`）放 `Unit.mem`（字符串键的 JSON 值）。
- 钩子：`on(name, fn, {priority, owner, once})`；列表按优先级降序、同优先级按注册顺序（splice 插入）。处理器
  `Rc<dyn Fn(&mut Battle, &mut Ctx)>`，状态放在闭包捕获的 `Rc<RefCell<…>>`；emit 先复制当前列表做快照，
  跳过 `removed`，`once` 调用后移除；深度上限 32；JS 的 try/catch 吞异常 → Rust 不 panic 的话就是没有异常，
  参考端的 `errors` 必须为 0（不为 0 的战斗先单独看）。
- 事件 ctx：一个带常用可选字段的结构体 + `extra` 字典。
- 数学：只用 + − × ÷ 和 sqrt（与 JS 相同的 IEEE 运算）+ detmath（hypot、roundHalfEven、powi、sin、cos、atan2）；
  Math.round / floor / max / min 按 JS 语义（jsmath.rs 已有）。

## 进度（文件 → Rust 模块）
状态：`src/sim/` 在 lib 里编译；234/260 场（90%）逐 tick 一致（见文末）。`todo!()` 标出没移植的分支（差分测试遇到会 panic 指位置）。
- tools/gen_simdata.mjs → simdata.json（scratch/ 里；Rust `sim::defs::SimData::load`）：def + kitKey（officialKitKey）。
- detmath.js → sim/detmath.rs（完成）
- grid.js → src/grid.rs（扩展完成：flowField 缓存/版本、ignoreObstacles、fieldLength、waypoints、straightClear、tile 查询）
- units.js + buffs.js（makeBuff、aggregateMods、Unit._recalc、isFlying）→ sim/unit.rs（完成；Flags 是位集，未知 flag 会 panic）
- battle/hooks.js → sim/hooks.rs（on/off/offOwner/emit/_safe/after/every/_runScheduled 完成）
- battle/status.js + STATUS 目录 → sim/status.rs（addBuff/removeBuff/_tickBuffs/resistOf/applyStatus 主路径；
  valued 状态、cold→freeze、palsy、attract、fear 还是 todo）
- battle/deploy.js → sim/deploy.rs（_deploy/kill/retreat/_remove/_releaseRemoved/_checkRedeploys/leak/_recordLeak；
  isDown/_layBody 待读 battle/tiles.js；down_on 目前按 body 判断，需核对）
- battle/spawns.js → sim/spawns.rs（_queueSpawn/_processSpawns/_routeFor/_ownerForTile/spawnEnemy/_setHidden/_clampPos/_compactEnemies）
- battle/lifecycle.js → sim/lifecycle.rs（start/step/_checkEnd/_timeout/forceEnd/_finish/_buildResult；digest）
- battle/players.js → sim/mod.rs（_addPlayer/mapTile/_boardTile/mapDir/_createAllyFromInput/_makeAlly/_setupUnit）
- targeting.js + battle/queries.js + battle/blocking.js + body.js（点状身体）→ sim/queries.rs（huge hitArea 是 todo）
- professions.js → sim/professions.rs（Profile 结构；SUB 里无函数的分支 + splashcaster/underminer 的 TUNE；其余 sub 是 todo）
- skills.js → sim/skills.rs（SkillSpec + SkillRuntime：reset/gainSp/normalize/tick/defaultCondition/onAboutToAttack/
  onDamaged/activate/onAttackPerformed/end/attackOverride/targetingOverride；TICK 规则只有 SP_FULL/SEARCH）
- ai.js → sim/ai.rs（全部主路径；fear/attract/portal/boomerang/canAttack/storeEnergy/ally targets 等是 todo）+ normalizeRoute
- attack.js + attack/{helpers,calculation,hit,effects,health,heal,legacy} + battle/combat.js → sim/attack.rs
  （injury 回调、减伤、类型护盾、元素、boss 池、transfer 是 todo）
- projectiles.js → sim/projectiles.rs（完成）
- content/index.js → sim/content/mod.rs（Kit / ProfileOv / install_content 顺序 / setup_unit_kit 按 kitKey）
- content/devices.js → sim/content/devices.rs（活性源石地形 + tick/deploy 钩子；其他地形、风、箱子、炮台、平台是 todo）
- content/traitMods.js：gen_simdata 导出 traitAspd（value/clause/reason/active）；V3_1 里只有 chess_char_1_16_b 的
  「攻击范围内存在2名及以上敌人时」是 active，其余不装 → sim/content/trait_mods.rs（待写）
- 第 1 回合战斗还需要（按执行到的函数，见 scratch/cov1_funcs.txt）：
  content/enemies.js（ensureInstalled 的分派钩子：enemySpawn/hit×3/damaged/beforeAttack/attack/blocked/kill/death/
  beforeStatus/statusApplied/heal/elementBurst/tick/battleEnd）+ enemies/helpers.js（stOf/abOf/attach/dispatch/safe/
  setForm/T）+ archetypes（prisoner/kitPrisoner/kitDeathSpawn/kitEp/kitTimes/before/liberate/spawn）+ regulation same；
  bosses.js install/onSpawn；tokens.js install（钩子 @1757/1763/1779、dockSkillSummons、pieceSource、tokenIdsOf、inert）；
  bonds.js runAll → bonds/core install、addon/battle install+makeState、regulation installExtra/installArcaneExtra（@712：
  每次伤害都触发）；garrisons/battle install；items/battle install（@1347）；bands/battle install + installMapChars +
  amedicVariants、bands/commands installCommandMarks；choices install；extensions installExtensions；support/index 辅助；
  kits：ver-varkis（installMinos/isMinos/pourBarrier/onHit/onStart）+ shared tier1/version/ver-diy borrow/tier4 withDefaults。
  gameData()（bonds/items/garrisons/bands/effects 原始记录）用 econ 的 crate::data::Data（raw）。
- 待读：battle/tiles.js、content/index.js（已读，kit 解析用 kitKey）、content/{tokens,devices,enemies,
  bosses,bonds,garrisons,items,bands,choices}.js 的 install、support/index.js、traitMods.js、generic.js、kits/ops/ver-varkis.js
- 副作用要点：`u.s` 懒重算会按 maxHp 比例改 hp —— 凡 JS 读 `u.s.*` 的地方 Rust 都要调 `s()`（包括 unitInfo / _buildResult /
  _emitRateChanges 这类只为显示的代码）。

## 状态（2026-11-29 深夜）
- 第一场战斗逐 tick 一致（scratch/sb/battles/9300000.jsonl 第 0 行）。
- 技能文件出现频率（260 场里出现的场数）：chess_char_3_21_a 123、char_4027_heyak 114、char_328_cammou 84、
  char_367_swllow 84、char_4098_vvana 79、char_180_amgoat 67、char_4046_ebnhlz 65、chess_char_1_11_a 49、
  char_1027_greyy2 47、chess_char_6_20_a 40、chess_char_3_13_a 38、chess_char_1_12_a 33、chess_char_4_26_a 33、
  chess_char_6_16_a 26、chess_char_6_05_a 25、char_4133_logos 20、char_4055_bgsnow 20 …（共 63 个）。
  kitKey → 文件：chess_char_X_YY_a → kits/ops/chess_char_X_YY-*.js；char_NNNN_code → kits/ops/{ver,op}-code.js。
- 复现：`node tools/gen_simdata.mjs scratch/simdata.json --version act3autochess@V3_1`；
  `node tools/jsref.mjs scratch/sb 20 9300000 <net> 0 4 --battles=1 --version act3autochess@V3_1`；
  `cargo build --release -j 4 --bin sim_check && ./target/release/sim_check scratch/simdata.json scratch/sb/battles [--all]`。

## 状态（2026-11-29，提交 a851ef9）
- 42/260 场逐 tick 一致，其余全部是 todo（无数值分歧）。新增模块：content/garrisons.rs（特质）、content/ekits.rs
  （敌人技能 + archetypes + spawnChildren）、content/kits/{cammou,swllow,frncat,jaksel,frostl,bison,chess1}.rs。
- 已移植：status 的 valued（同名取最高）；tiles.js 倒地；devices 全部地形 + 风场 + 射击台（炮台、地图卡覆盖仍 todo）；
  professions funnel/fastshot/lord/slower；skills 的 ACTIVE_RANGE/CUSTOM_RANGE/TAKE_DAMAGE；addon 盟约只有独行。
- 下一批（贪心顺序）：enemy_1328_cbjedi、char_4031_liesel、items/battle.js、enemy_10083_hlbird（fear）、char_219_meteo、
  enemy_1288_duskls（husk 重生）、enemy_1191_krgrg、char_135_halo、char_4147_mitm、char_4198_christ、char_4041_chnut。

## 状态（2026-11-30）
- 113/260 场逐 tick 一致，其余全是 todo（无数值分歧）。新增模块：sim/summons.rs（spawnToken / redeploy / 战术点 / addDp /
  normalizeToken 内联 def）、content/kits/{vigil,whitw2,pepe,brigid,veen,sntlla,mitm}.rs。
- 已移植：战术家 / 撼地者 / 回环射手职业；萨尔贡、灵巧盟约；两个特质事件；抵抗、寒冷→冻结；回旋镖；若干敌人 kit。

## 状态（2026-11-30 晚，90% 里程碑）
- 234/260 场逐 tick 一致，其余 26 场全是 todo（无数值分歧）。新增：content/kits/ver2.rs（规程/第一期干员一批）、
  ekits.rs 的规程敌人 + 攻击类技能（attack_skill_of / with_turn），enemies.rs 的 attack_turn_skill / cast_now。
- 下一步：领袖战 / 隐秘核心战斗的参考数据（jsref 目前只导出普通预演），以及 teacher2 预演整条路径。

## 状态（2026-11-30 夜，领袖战第一批）
- 领袖 / 隐秘核心：19 / 93 场逐 tick 一致（boss_2 ×9、boss_3 ×6、boss_10 ×4），其余全是 todo，无数值分歧。
  参考：`jsref.mjs --boss` → `<out>/boss/`；对照：`sim_check <simdata> <out>/boss`；JS 独立重放：`tools/bossone.mjs`。
- 普通预演仍 234 / 260。
- 下一批（按场数）：kitMech（boss_11/14）、kitBeast（boss_17）、kitEel（boss_13/16）、kitSpider（boss_12/15）、
  kitQuintus（boss_4）、kitHelm（boss_1/8）、kitLion（boss_6）、kitSpring（boss_9）。

## 状态（2026-11-30 深夜，里程碑 (3)）
- 普通预演 260 / 260、领袖战 / 隐秘核心 93 / 93 逐 tick 一致。
- teacher2 路径（ECON_TEACH）在 Rust 里完整：40 局样本 33 局跑完，pdata.jsonl 逐字节相同；剩 7 局缺 kit（Mon3tr、隐德来希 S3、
  集团军重型火炮、浊心斯卡蒂）。新增模块：content/kits/{t1x,t5x,ver3,op3,t4x}.rs、deploy.rs 的 relocate / move_redeploy。

## 状态（2026-11-30 深夜，里程碑 (4)）
- 普通预演 260/260，领袖战 / 隐秘核心 93/93，逐 tick 一致。
- 覆盖盘点见 `INVENTORY.md`：V3_1 可达内容全部移植。
- 400 局 teacher2 对照：pdata 400/400 逐字节相同。
- 速度：默认参数下 Rust 13.5 s/局，JS 30.0 s/局，单进程；小参数下约 4 倍。
- 新增模块：
  - content/generic.rs、kits/mon3tr.rs、kits/batch_d/{ghost2,lemuen,mlyss,svash2}.rs；
  - misc.rs 的乐队 / 指令 / 机变；
  - garrisons.rs 的 installLate / summonFromBench；
  - tokens.rs 的棋子停靠。

## 状态（2026-11-30 深夜，里程碑 (5)：提速）
- teacher2 默认参数，单进程 8 局：Rust 4.2 s/局（CPU 4.2 s），JS 28.7 s/局（CPU 31.2 s），墙钟快 6.8 倍；内存峰值 0.47 GB 对 0.79 GB。
- 每步优化后：普通预演 260/260、领袖战 93/93，400 局 teacher2 pdata 和 JS 逐字节相同。细节见 NOTES.md 里程碑 (5)。
- `SH_FWD32=1`：经济模型前向用 f32（块 64），普通对局 1000 局 CPU 快 1.34 倍。full6a_best 采样 999/1000 局相同，贪心 1000/1000 相同。
  默认仍是 f64，和 JS 逐位一致。`SH_TPROF=1` 按部分统计耗时。

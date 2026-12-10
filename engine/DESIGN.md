# stronghold-rs：经济环境的 Rust 移植（设计）

目标：把 `stronghold-rl/econ/full/env_full.mjs` 的 policy 模式（训练 rollout 和贪心评估用的那条路径）移植成 Rust，
**逐局、逐步与 JS 版完全一致**（同种子、同网络 → 每个决定、每个候选特征、观测向量、logp、价值、分数都相同），
输出格式与 env_full 相同，`econ/full/rl/ppo_full.py` 不用改。之后再移植战斗模拟（阶段 4）。

参考实现固定在：复刻版 `Stronghold-Protocol` commit `55f528e9`，数据版本 `act3autochess@V3_1`
（`data/versions/act3autochess-v3_1/`），模式 `mode_single_20`，分队 `band_bonus`（复奏）。

## 1. env_full 一局实际走过的代码（V8 覆盖率实测）

测量：`NODE_V8_COVERAGE` 跑 10 局 policy 模式（采样，网络 `full4_init_export`），`tools/covsum.mjs` 统计每个文件
实际执行的行（去掉模块顶层的数据定义）。共执行约 1.55 万行，按类别：

| 类别 | 执行行数 | 主要文件 | 是否移植 |
|---|---|---|---|
| 复刻版对局逻辑 | ~5,200 | `bot.js`（站位 planLayout、resolveTemp、freeHandSlot、bountyKillChance，共 ~750）、`effectsMeta.js`（~490）、`waves.js`（~380）、`match/phases.js`、`gamedata.js`、`Match.js`、`player/acquire.js`、`player/economy.js`、`choices.js`、`builtinMeta.js`、`pool.js`、`bondsMeta.js`、`player/placement.js`、`player/pieces.js`、`player/round.js`、`match/spDraft.js`、`match/prep.js`、`match/combat.js`、`board.js`、`match/settle.js`、`player/items.js`、`bandCommands.js` 等 | 是 |
| 内容的休整期效果（meta） | ~790 | `sim/content/garrisons/meta.js`、`garrisons/regulation.js`、`bonds/regulation.js`、`bonds/addon/meta.js`、`bands/meta.js`、`items/meta.js`、`support/meta.js`、`content/choices.js` | 是（只要 V3_1 数据里出现的） |
| 经济环境自己 | ~1,160 | `score7.mjs`（~280）、`cands.mjs`（~250）、`env_full.mjs`（~230）、`rules.mjs`、`gains.mjs`、`policy.mjs`、`gfexec.mjs` | 是 |
| 共享工具 | ~570 | `shared/protocol.js`（checkLoadout）、`shared/plugins/rules.js`（grantedBondsByMorph）、`shared/constants.js` 等 | 用到的部分 |
| 通信 / 视图 / 计时 | ~700 | `views.js`、`messaging.js`、`clientCombat.js`、`fields.js`、`scheduler.js` 等 | 否（不影响状态） |
| **战斗模拟** | ~7,200 | `server/sim/*`（空战斗：部署、干员 kit 注册、2 秒计时） | **否**，见下 |

10 局里调用次数最多的：`gamedata.own` 131 万次、`chess()` 83 万次、`bondsMeta` 的层数/档位计算 10 万次级、
`SharedItemPool.held` 的 `see` 33 万次（每次 canGain 扫全部棋子）、bot 站位的射程/伤害估计 5 万次级。

### 空战斗不需要战斗模拟

`rules.mjs` 把普通回合的战斗改成：无敌人（`spawns: []`）、2 秒、关闭战斗中加层。战斗仍然在 `server/sim` 里真跑，
但战斗是独立的（`BattleSpec` 是 JSON，种子 `deriveSeed(seed, n:<round>:<seat>)`，不消耗对局的随机流），只通过
`perPlayer` 结果回到对局。130 场空战斗的结果：`killed/total/killedInTotal/leakedInTotal/coins/damageDealt/bossDamage/
healingDone/deaths/resolved/creditedKills` 全为 0，`leaked: []`，`perfect: true`，`layerGains: {}`，没有
`tempLayerGains`；只有 `unitsEnd`（终局 HP/SP）和 `unitStats`（全 0 的统计）随阵容变化，而这两个字段只被联防
（多人）和播报读取。所以 Rust 端用常量结果代替空战斗。这个结论会在 300 局留出种子（贪心 + 采样）的全部战斗上复核
（`tools/jsref.mjs --trace` 记录每场战斗结果）；如果某个阵容让结果变化，再针对它处理。

战斗前的 `onBattleStart` 派发（`Match._normalOpts` 里）属于休整期效果，要移植。领袖回合（R14）在 policy 模式下
`finishPrep` 之后就结束（`done = true`），领袖战不打。

## 2. 一局的流程（policy 模式）

```
new Match(seed)                        rngSetup/Shop/Waves/Draft/Bots/Meta = mulberry32(deriveSeed(seed, name))
  setupMatchWaves(rngSetup)            关卡、阵营、领袖、隐藏领袖
  drawDisabledBonds(rngSetup)          规程单人：核心盟约洗牌分两组 + 抽 5 个附加盟约置灰
  SharedPool / SharedItemPool          卡池（按阶的份数）、装备池
[hardBan 课程：按种子改置灰名单，重建卡池]
m.start() → INFO_CHECK                 bot 选核心组（rules.forceBondGroup = 0 → 重建卡池）
  → BAND_DRAFT                         strategy.pickBand → band_bonus（复奏），起始生命
  → CUSTOM_CHECK（规程有 diyBringLimits） noBotDiy：bot 不带自选
  → BATTLE_CHECK → startRound(1)
每回合 r：
  ROUND_START  r ≠ 14：buildNormalWave(rngWaves)；r = 14：_planBossWaves
               ps.startRound：收入（onIncome）、待发资金、升级价 −1、召唤物补齐、rollShop(keepFrozen)、recompute
               rules 注入：上一场估计叠层（gains.battleGains）、乌萨斯临时层、悬赏发钱（wrs 流）
               dispatch onRoundStart，recompute
  SP_DRAFT     机变回合（gd.spRounds）：抽卡（rngDraft / rngMeta），strategy.pickCard → 策略网络在候选里选
  PREP         beginCommandPrep、checkItemMerges、onPrepStart；bot prep：
               prepBegin：策略循环（≤160 步：枚举候选 → 编码观测 → 前向 → 选 → C.apply）→ layoutOnly
                          （B.planLayoutSteps 排站位、autoLinks、placeLinks）
               prepEnd：  resolveTemp（noHunt）、freeHandSlot、打分 finishPrep（score7）、setReady
               endPrep：onPrepEnd、ps.endPrep（resolveTemp、清店、资金清零）
  COMBAT       _normalOpts：rules 拍快照（snapshot：阵容、激活盟约、链接、悬赏）+ onBattleStart；空战斗 → 常量结果
  SETTLE       扣血（0）、统计、悬赏轮数 −1、onBattleResult、recompute
R14 prepEnd 打分后结束。
```

## 3. 状态和随机数的来源

| 随机源 | 定义 | 用途 |
|---|---|---|
| `rngSetup` | `createRng(deriveSeed(seed,'setup'))`（mulberry32） | 关卡/领袖、置灰盟约 |
| `rngShop` | 同上 `'shop'` | 商店刷新、装备格、合成奖励等 |
| `rngWaves` | `'waves'` | 普通回合的敌人波次（决定 `m.wave`，影响打分里的敌人数和乌萨斯临时层） |
| `rngDraft` | `'draft'` | 机变卡抽取（单人不洗牌顺序） |
| `rngBots` | `'bots'` | 原版 AI 的随机（选核心组等，需核对） |
| `rngMeta` | `'meta'` | 效果引擎的随机（随机给干员/装备/悬赏） |
| `wrs` | 每局 `(imul(seed ^ 0x27d4eb2f, 2246822519) ^ 0x9e3779b9) >>> 0`，LCG | rules 的悬赏发钱 |
| `rs` | `(seed × 2654435761 ^ imul(ECON_SALT, 0x9e3779b1)) >>> 0`，LCG（注意 `rs * 1664525` 是双精度乘法再 `>>> 0`，不是 imul） | 采样模式的动作抽样 |
| 领袖战排列 | `deriveSeed(seed, bossPairSalt)` | R14 配对（单人只有一组） |
| 战斗种子 | `deriveSeed(seed, 'n:r:seat')` | 空战斗（不需要） |

对局状态：`Match`（回合、阶段、波次、卡池、装备池债务、uid 计数、置灰/禁用、领袖）和 `PlayerState`（资金、待发资金、
生命、商店 {等级、升级价、免费刷新、冻结、格子}、手牌 10 格、temp（规程前 5 格是装备区，之后是暂存）、棋盘
`Map('r,c' → piece)`、持久层数 `layers`、计算出的盟约 `bonds`、报价队列、悬赏、效果列表 `effects`、计数器 `counters`、
回合计数 `round`、统计 `stats`、分队指令状态、部署上限加成、地形覆盖），以及环境挂在上面的 `_econAcc`（叠层小数）、
`_econSnap`、`_econLinks`（模型选的目标）、`_econBounty`。

棋子：`{ uid, kind: chess|item|token, id, items[], count, ownerUid, poolCopies, boughtRound, meta, dir }`。

## 4. 必须照搬的 JS 语义（逐位一致的关键）

- **数**：全部 `f64`；资金、价格等整数也按 JS 的 `Math.floor/trunc/round`、`>>> 0`、`Math.imul` 处理。
- **数学函数**：V8 的 `Math.exp/log/log1p` 是 fdlibm 的移植，`Math.hypot` 是 V8 自己的算法；Rust 的 libm 结果可能差
  1 ulp → 自写 `jsmath.rs`（fdlibm），并用 JS 对大量随机输入逐位验证。`toFixed` 是精确十进制、平局取大（不是银行家
  舍入）；输出 JSON 的数字格式按 `Number.prototype.toString`。
- **迭代顺序**：`Map/Set` 按插入顺序；普通对象「整数键升序在前、其余按插入顺序」——数据 JSON 和代码里的对象都要按这个
  规则迭代（`Object.entries(ps.bonds)`、`est.total`、`tierShares` 等）。
- **排序**：V8 的 `Array.prototype.sort` 稳定；无比较器时按 UTF-16 字符串排序。Rust 用稳定排序 + 同样的比较器。
- **Float32**：观测、候选特征、网络权重和各层输出是 `Float32Array`（写入时舍入到 f32）；前向的累加是 f64、按输入下标
  升序（`forwardFast`），f32×f32 的乘积在 f64 里是精确的，所以 Rust 按同样顺序累加就逐位相同；按输出维度做 SIMD 不改变
  每个输出的累加顺序。

## 5. 模块划分（Rust crate `stronghold_rs`）

```
src/jsmath.rs      fdlibm exp/log/log1p、hypot、toFixed、JS 数字格式、imul
src/rng.rs         mulberry32（createRng 的全部方法）、deriveSeed、LCG 流
src/data/          读 V3_1 的 JSON（保持 JS 键顺序）→ 强类型表 + GameData 访问器（chess/item/bond/garrison/band/
                   config/modes/waves/stages/bosses/tokens/choices/effects）；经济用表（cycle_dps2、zones、rates、
                   rates_user、rates_skillref、loadout、vocab）
src/pool.rs        SharedPool、SharedItemPool、drawDisabledBonds、bannedChessForBonds
src/waves.rs       setupMatchWaves、buildNormalWave、buildBossWave
src/bonds.rs       computeBonds（membership、层数、档位）
src/player/        PlayerState：pieces、acquire（合成、奖励报价）、economy（商店、买卖刷新升级冻结）、placement
                   （move、合法性、召唤物）、items（装备）、prep（报价、Ready、resolveTemp）、round（startRound、
                   endPrep、recompute）
src/effects/       效果派发器（effectsMeta 的 dispatch/ctx）+ 处理器：builtinMeta、garrisons（meta + regulation）、
                   bonds regulation / addon meta、band_bonus、items meta、support meta、choices（机变卡）
src/matchflow.rs   Match 构造与阶段（INFO_CHECK … SETTLE）、机变抽卡、悬赏、空战斗常量结果
src/bot.rs         planLayoutSteps（Layout/LayoutPlan）、resolveTemp、freeHandSlot、bountyKillChance、botPickBand
src/econ/          rules（注入叠层、悬赏、快照）、gains、score7、cands（枚举/apply/特征/encodeExtra/encodeBans/
                   autoLinks/placeLinks）、gfexec encode、policy（加载导出网络、forwardFast、sample）
src/env.rs         一局的循环（和 env_full 的 one() 一一对应）
src/bin/sh_env.rs  命令行：参数和输出与 env_full.mjs 相同（games.json + obs.f16 a.i16 … cd.f16），多线程
src/trace.rs       与 tools/jsref.mjs --trace 同格式的逐步记录
```

JS 的 generator（`yield` 切片）在虚拟调度器下一次跑完，单人对局里中间不会插入别的事件，Rust 直接写成普通函数。
字符串 id（干员、装备、盟约）在加载时编号，热路径用整数；需要按字符串排序的地方保留原字符串。

## 6. 差分测试

1. **JS 参考**：`tools/jsref.mjs` 是 env_full policy 模式的副本（去掉 teacher/标注/诊断分支），加 `--trace`：每个决定
   记录完整状态（资金、商店、棋盘、手牌、temp、盟约人数/档位/层数、报价、悬赏、效果、计数器、卡池变化、六条随机流和
   wrs 的内部状态、uid 计数）、候选列表（类型、A/B/I/Y、48 维特征、动作）、观测的非零项、logits、所选动作、logp、价值；
   每回合开始、每场战斗结果、每次打分、站位结果也各记一条。`tools/cmp_out.mjs` 先确认 jsref 和 env_full 的输出逐字节
   相同（已验证：10 局采样相同）。
2. **Rust 重放**：Rust 端按 JS trace 里的动作序列重放（不跑网络），每个事件逐项比对，报告第一处不同（哪一步、哪个字段）。
   这样每个模块可以单独推进：先比随机流和 Match 构造，再比每回合开始的商店，再比候选和特征，再比观测，再比打分。
3. **完整运行**：Rust 用同一个导出网络自己做决定，输出 games.json 和轨迹数组，与 env_full 逐字节比较（`cmp_out.mjs`）。
4. **单元对照**：数学函数（随机输入逐位比较）、RNG、forward（随机状态的 logits）、score7（随机阵容）等单独对照。

里程碑：300 个留出种子（9,300,000 起），同一个导出网络，贪心和采样两种模式，Rust 与 env_full 的输出逐字节相同，
并给出单进程每局耗时对比（JS `ECON_FASTFWD=1` 约 0.44–0.5 秒/局）。

## 7. 阶段 4 计划：战斗模拟（server/sim）

### 用途与收益
- 主要使用者是 `stronghold-rl/exp/teacher2.mjs` 的站位标注（ECON_TEACH=1）：每个标注状态做 BN×S 次普通回合预演
  战斗（`m._normalOpts(ps, { preview, board })` → `m.newBattle` → `step()` 到 rehearsalCap）或领袖回合整场战斗
  （SharedBossPool + LP 时钟）。12 局小搜索（PN=1、BN=2、BB=2、S=1）就花了 91 CPU 秒在 teacher 上；正式参数下这是
  标注的绝对瓶颈。其次是以后把真实战斗接回经济环境。
- 经济环境本身不需要战斗模拟（空战斗结果恒定，阶段 2 已证明）。

### 规模（V8 覆盖率，ECON_TEACH=1、12 局、175 个标注状态）
| 区域 | 执行行数 / 总行数 | 文件 |
|---|---|---|
| 核心（Battle.js、units、buffs、targeting、skills、ai、professions、grid、simdata…） | 3,293 / 7,326 | 20/21 |
| battle/（lifecycle、hooks、spawns、deploy、blocking、status、queries、summons、tiles…） | 1,861 / 3,236 | 16/16 |
| attack/（伤害管线） | 542 / 898 | 8/9 |
| content 其他（tokens、bonds、garrisons、items、bands、devices、bosses、choices、generic、dsl…） | 4,354 / 16,549 | 27/36 |
| content/enemies | 1,607 / 4,696 | 12/13 |
| kits/ops（干员技能） | 4,177 / 38,263 | 56/270（chess 25/129、ver 19/57、op 12/75） |
| kits/shared | 343 / 1,683 | 8/11 |
| 合计 | 16,177 / 72,651 | |

规程（V3_1）的卡池按 charId 取技能文件（`ver-` / `op-`），所以要移植的是卡池实际出现的干员，估计 100–130 个文件；
更多对局会碰到更多。按文件全量移植（不只是执行到的行）估计 2.5–3.5 万行 JS。

### 做法（与阶段 2 相同的差分驱动）
1. **JS 参考与 trace**（`tools/simref.mjs`，只在本目录）：在 ECON_TEACH 对局里包住 `Battle` 构造，记下每场战斗的
   完整输入（`newBattle` 的 opts：seed、kind、round、stageId、rect、timeLimit、players（battleInput）、spawns、routes、
   flags、enemyOverrides、waveId、boss 池数字；data 视图的装备/模组由 players 里的 skillIndex / moduleId 决定），
   以及逐 tick 的摘要（每个单位 id、x、y、hp、sp、buff key 列表、阻挡关系；事件计数；最终 BattleResult），写 jsonl。
   同时记下 `_handlerError` / `_internalError` 计数（JS 吞掉的异常也是语义的一部分，出现时要单独看）。
2. **Rust `sim/` 模块**：先核心（constants、detmath（sin/cos/atan2 = fdlibm，和 jsmath 一样逐位）、rng（复用 mulberry32）、
   grid（扩展现有 grid.rs：A*、障碍、canStand…）、units（属性聚合）、buffs、attack 管线、targeting、body、projectiles、
   skills 运行时、ai、professions、battle/*），再内容：敌人（archetypes + 规程波次里出现的特殊类型 + leaders）、
   generic kit（按技能黑板和中文描述文本规则生成）、干员技能文件按覆盖率出现频率排序逐个移植、bonds / garrisons /
   items 的战斗侧、tokens、devices、bosses。
3. **钩子总线**：JS 的 `on(name, fn, {priority, owner, once})` + 快照迭代 + 深度上限 + 异常隔离。Rust 里处理器用
   `Rc<dyn Fn(&mut Battle, &mut Ctx)>`（状态放在 RefCell 里），emit 时先把当前列表的 Rc 复制成快照再逐个调用，
   保持（优先级降序、同优先级按注册顺序）和 `removed` / `once` 语义。
4. **`sim_check`**：读 simref 的 jsonl，用 Rust 跑同一输入，逐 tick 比摘要，报第一处分歧；然后接到 sh_env 的
   ECON_TEACH 路径（teacher2 的搜索逻辑也要移植，它本身很短）。
5. 顺序：先让「只有普通回合、只用 generic kit 的干员、普通敌人」的战斗逐 tick 一致，再逐步加内容；每加一类内容就
   扩大样本。领袖回合（SharedBossPool、LP 时钟、patches.mjs 的 bossLayers）最后做。

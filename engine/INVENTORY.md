# 战斗内容盘点（数据 → Rust 覆盖）

版本：`act3autochess@V3_1`。日期：2026-11-30。

数据来源：`scratch/simdata.json`（gen_simdata），以及 `Stronghold-Protocol/data/versions/act3autochess-v3_1/*.json`（用来判断可达性）。

覆盖状态分两种检查：
- **动态**：`sim_cov` 把每一项单独放进一场合成战斗，跑满 2400 tick，统计 `todo!`。模式有 `chess`、`default`、`enemy`、`item`、`bond`、`band`、`mark`、`choice`。
- **静态**：把数据里的键和 Rust 的分派表逐个对照。

有 JS 对照的部分，用 `tools/synth_check.sh` 逐 tick 比较。

**图例**：✅ 已移植且对照一致；⬜ 未移植；— 在 V3_1 对局里不可达（只在其它版本的数据里出现）。

## 1. 干员（chess）
共 310 个棋子，每个有一条 loadout 记录，共 143 个 kit 键；另有 310 条 `|default` 记录，用于没有 skillIndex 的单位。

| 项 | 数量 | 状态 |
|---|---|---|
| loadout 记录（bot 用的技能/模组） | 310 | ✅ 310 条（另外 sim_cov `piece` 32 条召唤者 + 棋子，见下）|
| `|default` 记录（默认技能） | 310 | ✅ 310 条|
| 自选位「甄选干员」chess_char_{5,6}_diy{1..6}_{a,b} | 24 | ✅ 没有自选（`diy`）的槽位不成为单位（_createAllyFromInput）；带 `diy` / `standIn` 的输入见 content/generic.rs、gen_simdata `--diy` |
| skillSource `generic`：凛御银灰 chess_char_5_08（kit chess_char_5_14_a） | 2 | ✅ generic.rs + kits/batch_d/svash2.rs |
| 归溟幽灵鲨 chess_char_4_10（kit chess_char_5_13_a） | 2 | ✅ S2（batch_d/ghost2.rs）；synth_check chess / default 4 个模板一致 |
| 蕾缪安 chess_char_6_18（6_01_a）、缪尔赛思 chess_char_6_19（6_11_a） | 4 | ✅ S3（batch_d/lemuen.rs、mlyss.rs；流形 = tokens.rs manifold + ensureReinforcement）；chess / default / piece 4 个模板一致 |
| `|default` 的默认技能：skchr_qiubai_3、pallas_3、mizuki_2、highmo_1、heyak_2、headb2_2、ebnhlz_2、demkni_1、cetsyr_3 | 18 | ✅ synth_check default 4 个模板 18/18 一致 |
| 棋盘召唤物棋子（token piece）的 kit：cgbird 幻影、slent2 夜灯、phatm2 本能的召唤（另有 jesca2 机动盾牌、weedy 蓄水炮、bgsnow 打字机、cathy 防护单元、mlyss 流形） | 3 | ✅ sim_cov `--mode piece`：4 个模板各 24/24 一致；⬜ 伺夜狼群（tokens.js wolfPack，要和 vigil.rs 的狼群状态合并）、robrta / mitm 的通用 token kit（generic.js）、白铁装置（setAllyTarget） |
| 某条记录都没有选到的技能 | — | — 不可达，不移植 |

## 2. 召唤物（tokens）
共 34 种召唤物（96 条记录），其中 22 种有专属 kit。

| 项 | 状态 |
|---|---|
| 专属 kit：小自在、海嗣、耀阳、纸偶、Mon3tr、重构体、援军 / 战术点 等 | ✅（经由召唤者的对照战斗验证） |
| 带技能、走通用 kit 的召唤物 | ✅ content/generic.rs（spec 与 JS genericSkillSpec 逐条对照：tools/gspec_js.mjs vs gspec_rs） |
| 棋盘召唤物棋子 + 部署上限 + 召唤库存（releaseSkillSummon） | ✅ |

## 3. 敌人
共 343 个敌人键，其中 326 个能在 V3_1 数据里找到引用（factions / waves / bosses / choices / effects / stages / config）。

| 项 | 状态 |
|---|---|
| 普通 / 精英敌人 | ✅ 310 个 sim_cov 跑满无 todo；synth_check 对照一致 |
| enemy_1525_blkswb（kitMace）、enemy_1535_wlfmster（kitWolfLord） | ✅ ekits.rs；`synth_check.sh enemy blkswb wlfmster` 4 个模板 × HPMUL 1/5 一致（只能由机变悬赏卡带入） |
| 33 个领袖在普通波次里生成：templateOf 推断模板 | — 只是合成测试的产物，真实对局里领袖只在自己的战场出现（见 4） |

## 4. 领袖（bossKits，33 个键，21 个 kit 函数）
| 项 | 状态 |
|---|---|
| V3_1 可达的 26 个领袖键（16 个 kit：Helm/Blade/Shell/Gun/Spring/Pipe/String/Echo/Armor/Gear/Mech/Lion/Deer/Spider/Eel/Quintus/Beast） | ✅ `scratch/bb` 60 局里 93 个最终攻势 / 隐秘核心战场全部出现过，逐 tick 一致 |
| kitWeb、kitEquip（vtswd/vtshld/vtwand） | ✅ 已移植；V3_1 不可达 |
| kitLucien、lucienCore（csphtm/csphts）、kitTail（dyjsww） | — 不可达，未移植 |
| 两名玩家同场时的领袖镜像 / fairOrder | — teacher2 是单人战场，不会遇到 |

## 5. 装备（items，116 件 EQUIP）
| 项 | 状态 |
|---|---|
| 全部 116 件（按 effectId 分发，含金色版本） | ✅ sim_cov 116/116；50 个模板 × 116 件 + 组合 / 全员携带，全部一致（批次 A） |
| BY_EFFECT 里 V3_1 没有任何装备用到的效果（eff_acarm052/057/…、halfidle_block_fixed_damage、娜仁图亚出借） | — |

## 6. 驻守效果 / 特质（garrisons）
共 334 条，其中 179 条是 IN_BATTLE，涉及 27 个效果键；SERVER_* 那些属于经济侧，阶段 2/3 已移植。

| 项 | 状态 |
|---|---|
| 27 个 IN_BATTLE 效果键 | ✅ 都有安装器；各自持有者的 loadout 记录都已跑过 sim_cov 和对照 |
| switchcharinhand / switchhand_triggergar：从板凳召唤（summonFromBench + installLate） | ✅ 远牙 / 耀骑士临光 × 板凳上的卡西米尔 / 突袭棋子，8 场合成战斗与 JS 一致，召唤确实发生 |
| ADD_BOND「同一行最右边」 | — V3_1 的描述里没有这种 |

## 7. 职业分支（trait / subProfession，64 个）
| 项 | 状态 |
|---|---|
| 61 个 | ✅ |
| fortress、bearer、geek | — 没有棋子或召唤物用到 |

## 8. 盟约（bonds，26 个）
| 项 | 状态 |
|---|---|
| 19 个（含谢拉格、乌萨斯、坚守、助力、突袭、不屈、萨尔贡 …） | ✅ synth_check 对照一致 |
| 核心盟约：egirShip（吞噬 + 6 人复活）、kazimierzShip（_2，含 6 人替补上场 handSwitch）、siracusaShip（_2）、yanShip（_2；attack.rs 补了坏死 necrosis 元素爆发） | ✅ synth_check 对照一致（4 个模板 × 顶阶/低阶/0、30、60、150 层 + 手牌替补变体） |
| 附加盟约 emptyShip（协防）、规程额外盟约 iberiaShip | ✅ synth_check 对照一致 |
| 精准 2 阶沉默 | ✅ 已移植；V3_1 的黑板没有 `silence`，无法和 JS 对照 |
| 谢拉格冷风、奥术 base_damage_scale（第一赛季）、奥术揭示隐匿（只有装备会给友方上 stealth 状态）、bondEffectOverrides（阿戈尔_2 等） | — 阈值、赛季或输入不可达 |

## 9. 乐队 / 指令 / 机变（bands 61 个；effects：BAND_SKILL 81、BUFF_GAIN 31、ENEMY_GAIN 135、ENEMY 40）
| 项 | 状态 |
|---|---|
| 没有战斗部分的乐队（复奏 band_bonus 等，占大多数） | ✅ |
| 有战斗部分的乐队 7 个：阿米娅、大帝、卡莱莎、伊奥莱塔、陈、Touch（换地图）、克莱门莎；另有 eff_band12/17/18/19/22 | ✅ misc.rs（sim_cov `band` 18/18 clean；synth_check 4 个模板全部一致，含 Touch 的 预备干员-医疗 走通用 kit、克莱门莎 + 阿戈尔）；V3_1 数据里没有的 band28/18/31、act2 band12 为 todo |
| 指令标记 commandMarks（含 commandReserves / commandLayerCapBonus） | ✅ misc.rs + sim/mod.rs（sim_cov `mark`） |
| 机变卡的战斗部分（`choice:` playerEffects：自愈、无瑕、火力、锐利、征召、排斥 / 责罚 / 裁决 …） | ✅ misc.rs（sim_cov `choice`：BUFF_GAIN / ENEMY 引用 + ENEMY_GAIN 悬赏刷怪，4 个模板各 180 场一致） |

## 自选 / 补位（玩家自选干员、prototype 补位）
| 项 | 状态 |
|---|---|
| 战斗输入 `diy` / `standIn`（get_diy / get_stand_in，召唤物按 tokenOwner）、regulationBench 的自选分支 | ✅ generic.rs + teach.rs；gen_simdata 导出 `standIns`（134 个）和 `--diy` 指定的自选 def |
| 自选干员 / 补位各自的 op- / standin- kit（如 char_609_acguad、char_608_acpion） | — teacher2 的 bot 席位不会带自选或补位；只有真人对局会出现，未移植 |
| 自选干员 kit：凯尔希（mon3tr.rs）、赤刃明霄陈 char_1050_chen3（chen3.rs）、莫菲丝 char_4152_morphs + 卡尔顿（morphs.rs） | ✅ 默认卡池（diy_pool.json）两人都有；合成战斗（sim_cov `--mode diy`）逐 tick 和 JS 9a46f719 相同，见 NOTES「空弦 S2、自选卡池配置…」；卡池（72 名、70 个 kitKey）里其余 66 个 kitKey 仍未移植（ECON_DIY_POOL=all 带上会 `todo!`） |

## 大样本对照发现并修掉的引擎差异（2026-11-30）
- JS `for (const e of battle.enemies)` 会访问循环中新加入的敌人（例如死亡分裂）；Rust 原来遍历快照。37 处改成按下标的实时遍历（塔露拉 脚印，teach 9300231）。
- JS 改 `unit.profile` 是就地修改，飞行中的投射物命中时读到新值；Rust 换成了新的 Rc。加了 `Profile.pid` 身份：就地修改保留、重新赋值换新（迷迭香 S2 的溅射半径，teach 9300210）。
- 铳的叠层：没有目标的攻击在 JS 是 undefined，不等于初始的 null（teach 9300070）。

## 采集配置下发现的缺口（2026-11-30 夜）
- 「萨科塔之眼」enemy_10084_hlegle（fly.js kitSteal）攻击时偷弹药：目标没有弹药技能时，偷猎手的特质弹药（`t.trait.ammo`）。
  原来是 todo!，在 full6a_best 采样 + ECON_HARDBAN=0.3 + 默认老师参数的 400 局里碰到 1 局（种子 9300055）。
  已补上，这一局和 JS 的 pdata / games.json 逐字节相同。

## 进度
- 每补完一项，就把这里的 ⬜ 改成 ✅，并写明验证方式。
- 大样本 teacher2 对照（400 局）会再发现漏项。发现后补在对应小节。

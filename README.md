# AlphaArk · 卫戍协议 AI

《明日方舟》季节性玩法「卫戍协议：盟约」的强化学习 AI，基于同人复刻版
[Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)。仓库包含两部分：

1. **游戏引擎**（`engine/`）：用 Rust 重写的复刻版规则与战斗模拟，用于训练时快速生成对局。
2. **训练代码与结果**（`training/`、`docs/`、Releases）：注意力经济模型（PPO）、站位生成器、正式测试流程，以及训练好的模型。

**[AlphaArkArch 操作台](https://github.com/Archettto/AlphaArkArch)** 可在 Windows 上将 AlphaArk 模型接入实机，支持自动操作、战斗预测和对局回顾。
操作台会抓取游戏数据包来读取对局信息，介意抓包的玩家可以使用 [ArkHarness](https://github.com/ArkStrongholdRL/ArkHarness) 等基于 OCR 和图像识别的工具。

> [!IMPORTANT]
> - 本项目是**非官方同人作品**，与上海鹰角网络科技有限公司（Hypergryph）、Yostar 及其关联方**没有任何关系**，未获其授权或认可。
> - 《明日方舟》及「卫戍协议」相关的名称、角色、文本与数据，版权归原权利人所有，**不适用**本仓库的任何开源许可证。
> - 仅供学习交流与个人非商业使用，**严禁任何形式的盈利**。
> - 权利人如认为本项目侵犯其权益，请通过 Issue 联系，我们会立即删除相关内容。完整条款见 [NOTICE.md](NOTICE.md)。

English summary: [below](#english).

## 目录结构

| 目录 | 内容 |
|---|---|
| `engine/` | Rust 引擎，主程序 `sh_env`。移植了复刻版的经济规则（休整期、商店、盟约、装备、选择自编）和战斗模拟（`server/sim`），并内置站位生成器和注意力网络的 CPU 推理；也可以把推理交给 GPU 服务。开发时的名字是 stronghold-rs。 |
| `training/` | 训练与评估。`econ/full/attn/` 是注意力经济模型与 PPO 训练；`train/gen/` 是站位生成器（先模仿学习，再用真实战斗做强化学习）；`econ/full/formal/` 是正式测试；`econ/full/*.mjs` 是 JS 参考环境；`demo/` 是网页复刻版上的评估（AI 作为玩家直接在上游复刻版里对局）。开发时的名字是 stronghold-rl，代码注释里出现这两个名字时分别指 `engine/` 和 `training/`。 |
| `data/` | 生成好的运行数据（战斗模拟数据、装备配置、自选池），以及对上游复刻版的补丁和固定版本（`upstream.env`）。 |
| `scripts/` | `fetch_upstream.sh`：把上游复刻版拉到 `third_party/` 并打补丁；`--dev` 拉取不打补丁的上游 dev 分支，供网页复刻版上的评估使用。 |
| `env.sh` | 训练和评估用的对局设置（真实战斗、实机敌人增益、自选只开放 5 阶等）。 |

## 引擎

- **用途**：PPO 每轮要打 1 万局完整对局（15 回合、真实战斗、站位生成器排兵、隐藏核心六个分支），JS 复刻版太慢，所以把对局逻辑和战斗模拟移植成 Rust。
- **速度**：一组正式测试（1000 局，每局到隐藏核心回合时再分出 5 个分支打完）用 10 个线程约 150 秒，用 120 个线程约 25 秒。
- **一致性**：经济规则与 JS 参考环境逐步对照（`engine/tools/` 里的对照工具）；同一个种子、同一个网络，结果逐局可复现，Linux 与 macOS 上的正式测试结果完全相同。
- **难度**：`SH_ENEMY_BUFFS` 按实机「规程 20」每回合的敌人增益设置敌人属性（`training/econ/full/enemy_buffs_single20.json`），复刻版原表在第 13 回合的敌人血量只有实机的约 39%。联合模拟按终极模拟 2026-12-23 平衡补丁后的增益（`enemy_buffs_multi_abyss.json`，见[敌人属性系数（终极模拟）](#敌人属性系数终极模拟联合模拟)）。

## 与复刻版的差异

### 对复刻版的修改

这些改动以补丁形式放在 `data/sp-code.patch` 和 `data/sp-data.patch`，由 `scripts/fetch_upstream.sh` 打到上游的固定版本上。

**战斗 bug 修复**

- **空弦 S2「箭矢·追猎」**：箭矢伤害按释放技能时缓存的攻击力结算（PRTS 备注：弹射弹道始终采用缓存攻击力），不再吃"空中"的 ×1.1，也不再触发伤害来源计算。

**新增内容**

- **规程·序列Ⅰ 12-02 调整**（`act3autochess@V3_1_1`）：数据取自官方数据表，加上版本注册、新干员镜匠和截云的技能、诗怀雅 S2，以及若干数据细节（如乌萨斯突击者队长的阻挡）。
- **狂躁元素损伤**（镜匠需要）：按 PRTS 记载的官方数值实现。
- **莫菲丝的自选技能组**：特质、两个天赋、三个技能和召唤物。
- **回归测试**：V3_1_1 的 256 个场景，包括 14 局机器人对局。
- **实机敌人强度开关**（`SH_ENEMY_BUFFS`）：复刻版服务器也支持同一个开关，用来和引擎逐局对照。
- **装备栏开关**（`SH_ITEM_ROW`）：同上，复刻版服务器也支持，规则见下表。

### 引擎里修正的复刻版 bug

下面这些是上游（dev 分支 8772b8fc）还没有修复的问题，只在引擎里按游戏数据、PC 客户端资源和技能说明修正。**标准构建（`cargo build --release`）把这些修正全部固定打开，不读开关**；要和复刻版或以前的规则对照，用 `cargo build --release --features audit-switches` 编译，开关的用法见下一节的表，关掉就和复刻版一致（注明「没有开关」的几项除外）。

**首领战**（`SH_REAL_FIXES`）

- **鳍（隐藏核心）的雷暴天气**：每 30 秒打我方单位最密集的 3×3 范围（法术伤害 + 神经损伤）。复刻版只打同一格上站着至少两个单位的地方，实际几乎打不到干员。
- **鳍（隐藏核心）的链式攻击**：每多跳一次，伤害再 ×0.75，和复刻版里其他敌人的链式攻击一样。复刻版每一跳都不衰减。
- **鳍（隐藏核心）的充能**：只在连续攻击同一个目标时叠层，换目标从 1 层重新开始。复刻版按目标分别记层，从不清零。
- **鳍（隐藏核心）的攻击途径**：普攻、强化攻击和跳跃都按远程攻击结算，贴身时也一样（`shieldchain`，依据 PC 客户端资源）；普通版的攻击和两版的「离子环波」仍是近战。薇薇安娜的「散华」只挡近战，所以挡不住它，护盾也不消耗。复刻版把贴身的攻击算作近战，带「散华」的干员能整场挡住它而没人受伤。
- **矩兽**：【非命】让自身占用的阻挡数增加（最终攻势 2 → 3），复刻版反而把它设成 1；【明力】的减伤只作用于物理和法术伤害，复刻版连真实伤害也减。
- **刺胄之弹**：爆炸后在 3×3 范围留下持续 10 秒的区域，每秒对区域里的单位造成物理伤害并晕眩。复刻版只对爆炸瞬间站在范围里的单位生效一次。

**普通战和首领战的其他修正**（`SH_REAL_FIXES`，v0.3.1 起；依据游戏数据表和实机对局记录）

- **敌人增益**：敌人召唤或分裂出的单位按自己的排除名单计算增益，不再沿用母体的血量和攻击倍数（`childexcl`）；每个增益相乘后血量和攻击取整（`buffround`）。
- **悬赏「墓碑」**出场时，己方攻击力、防御力、再部署时间和部署费用自然回复速度保持原值。这四项惩罚属于[险路勿近](https://prts.wiki/w/险路勿近)的关卡效果（`tombstone`）。
- **首领血池**：开场血池比复刻版多单份的 1%，向下取整（`poolextra`，35 场实机首领战全部一致）。
- **首领战的时间和结算**：首领战倒计时按每秒 1.5 倍战斗时间走，复刻版是 2 倍（`bossclock`，由实机记录推算）；首领战每秒 20 步（`bossstep`）；每次命中转成单精度再向上取整后扣血池（`hitround`），同一步的命中一起结算（`bossack`）。
- **补上的敌人技能**：残党 / 巫王乐团的圆号手和鼓手（`orchestra`），卢西恩、聆风猎手、破城者、暴走食人花等悬赏敌人（`encounters`）；遮天面包机没被阻挡时每 2.5 秒投一颗炸弹，复刻版里它整场没有伤害（`nsbomb`）。
- **源石虫**：灼热源石虫和炽焰源石虫的攻击动画时长和出手时刻改用游戏数据（`mhslimclip`）；弹速是 5，贴身时也走弹道（`mhslim`）。
- **干员和盟约**：镜匠 2 技能把受到的伤害转成狂躁损伤，记在受击的单位上，不是攻击者（`mirrortarget`）；奥术只降低法术抗性，降到 0 以下不再额外放大法术伤害（`arcaneres`），灼燃等损伤的积累不再触发奥术的追加伤害（`arcanehp`）；鸿雪按仇恨顺序选目标，不优先打自己阻挡的敌人（`snowtarget`）。
- **华法琳的特质**：两个同形态的华法琳朝向同一个干员，只给一份「每场上限 7 层（精锐 14 层）」；一个普通加一个精锐给两份。阿米娅等其他授予的特质仍按人叠加（`wflsame`，依据实机；复刻版按人各给一份）。叠层预测（`lpfeat`）也按这条算；经济环境里给华法琳选对象时，第二个同形态的华法琳会改选另一个干员，旧模型的少数对局因此和以前不同。
- **移动速度**：实机每回合下发的增益里没有急行军（敌人移速 +30%），`solomove` 去掉单人战斗第 3 回合起的 ×1.3，普通波次、首领和首领战中途召唤的单位都一样；回合增益里有急行军时保留。**训练和正式测试不用这一项**（`all,-solomove`），敌人保留 ×1.3，比实机难。这是标准构建里唯一还能切换的规则：`SH_SOLO_MOVE=0` 或 `SH_REAL_FIXES=all,-solomove` 保留 ×1.3，不设时去掉。
- **敌人属性**：数据里写明为 0 的数值不再被换成默认值（`zerostats`）；斩胄之剑、破胄之锤去掉没有定义的常驻免疫（`statusimmune`）；移动速度下限（`speedfloor`）；潜伏者的嘲讽等级不再重复扣减（`stalkertaunt`）。
- **数值精度**：时间步长、敌人技能冷却、伤害减免、攻击间隔和移动改用定点数（`fixedstep`、`skillclock`、`fpdamage`、`fpinterval`、`fpmove`）。
- **联防**（只影响联合模拟）：援助战场里敌人召唤出的单位保留自己的标记，不和波次里的敌人混在一起（`childslot`）。

**选目标、冻结、诱导、层数上限和弹速**（`SH_REAL_FIXES` 第 53–58 项，v0.4.0 之后新增；依据 PC 客户端和实机对局记录；网页复刻版 r130 的层数上限已经是同样的算法，其余几条还没有改）

- **莱塔尼亚的召唤物**：「一个小节」和「一个乐部」在客户端里是友方的敌人单位，嘲讽等级相同时按移动路线剩余的距离排仇恨，不按部署先后，所以敌人先打干员再打它们（`lethhate`）。正在阻挡敌人的单位和嘲讽等级高的单位仍然优先；按攻击力、防御力、距离或阻挡数选人的敌人技能，只在平局时用这个顺序。原来召唤物总是最晚部署，敌人会先打它们。
- **冻结和攻击冷却**：敌人被冻结时攻击冷却继续走，解冻后冷却已经走完的可以马上出手（`freezeclock`）。原来冻结期间冷却停住。冻结以外的晕眩仍然停住冷却，干员的冷却也没有改。
- **圣聆初雪的诱导**：3 技能把敌人拉到她脚下和上下左右这五格里最近、又走得到的一格，不再拉到斜角的格子（`lurecross`）。高台、障碍物、洞和终点不能当落点，所以她站在高台上时脚下那格不算；五格都走不到时不诱导。
- **远程干员和自己阻挡的敌人**：远程位干员只能打攻击范围以内的敌人，自己阻挡的敌人在身后、范围够不到时打不到，默认的技能释放条件也按这个算（`blockrange`）。近战位干员仍然能打到自己阻挡的敌人。
- **驻防特质的层数上限**：提高上限的特质（Mon3tr、凛御银灰、薇薇安娜）先把百分比相加，乘基础上限后只向上取整一次，再加固定数值（`capround`）。原来逐个相乘，每次向下取整。例如华法琳给的 7 层上限，受 30% 加成后是 10 层，原来是 9 层。不打战斗时的叠层估计和站位模型的叠层潜力（`lpfeat`）也按这个算。
- **两种敌人的弹速**：精英集团军重型火炮的炮弹每秒飞 4 格，变异巨岩蛛每秒 12 格，贴身时也要飞到才命中（`arcspeed`）。原来都是每秒 10 格，0.75 格以内直接命中。

**攻击、技能和敌人的时序**（PR #13 新增；依据 PC 客户端的动作资源、技能配置和实机对局记录）

- **干员和召唤物的普攻**：按动作资源里的出手事件延后结算，起手时锁定目标，范围攻击在出手时重新选目标（`strikeclip`，数据在 `engine/src/sim/attack_clips.json`、`attack_rules.json`）。上游 dev 分支后来也加了攻击前摇（r117）。
- **技能起手**：克莱门莎 2 技能、贝洛内 2 技能、黍 3 技能、冻河 3 技能的起手动作期间不攻击、不回技力，起手结束才开始计持续时间（`skillintro`）。
- **攻击的打断和选目标**（`SH_STRIKE_PROFILE`：`clock`、`target`、`control`、`link`、`transition`、`share`）：按动作配置的攻击时钟；技能按配置的时机重新选目标；眩晕、冻结等状态取消还没出手的攻击，冷却照走；溯光星源和塔露拉的链接与伤害分享；技能开始或结束时取消普攻的前摇。
- **「铳」（隐藏核心）**：冲锋时去掉免阻挡（`SH_GUN_BLOCK`）；普攻和冲锋追踪目标，目标失效时重新选（`SH_GUN_TRACE`）；冲锋按两圆接触判定命中，半径 0.35 + 0.25（`SH_GUN_COLLIDERS`）。
- **敌人时序**（`SH_ENEMY_TIMING`）：矩兽死亡后 0.75 秒才结算（`beast_end`），被阻挡时 0.5 秒后触发一次（`beast_block`）；「胄」随行的甲胄弹幕分 8 次结算，每次重新选人（`barrage`）；速射弩手和马特奥的近卫按动作事件出手（`cross`）；「鳍」的雷暴每次只打 1 个单位（`thunder`）；「铳」和「簧」的接触触发、第三个「簧」的十连击分段（`contact`、`combo`）；逐火战士复活后的隐匿顺序（`ember`）。
- **新机制**：渡桥沿用预放的樱桃三号，不再多出一辆车（`mitmpiece`）；罗比菈塔手摆的造型仪给近战干员加防御和护盾（`robrtapiece`）；赏金猎人"骑士"的冲锋（`mmstck`）；搏命养家者的减伤光环（`ubba`）。
- **死亡生成的子体**（没有开关）：每个子体各自延迟 0–0.7 秒出生，位置随机偏移约半格，沿母体剩下的路线走；原来在死亡当帧横排出生。
- **联防超时**（没有开关，只影响联合模拟）：场地超时时，还在排队、没有登场的原始敌人也算进结算。

**叠层特质和抵抗**（这一版新增，没有开关，普通回合和首领战都适用；依据 PC 客户端的增益配置和 200 场实机首领战逐次的叠层记录）

- **击倒范围**：「范围内的敌人被击倒时」触发的特质按干员的基础攻击范围判定，技能扩大或换掉的攻击范围（例如全场治疗）不算。原来用技能期间的攻击范围。
- **周围八格**：「周围八格内的敌人进入眩晕或睡眠时」触发的特质（佩佩）也算和干员站在同一格的敌人。原来中心格被排除。
- **抵抗**：只缩短客户端标记为可抵抗的状态。停顿、沉默、缴械和沉睡不再被缩短，瞌睡改为会被缩短。例如矩兽 80% 的抵抗原来把 0.8 秒的停顿缩成 0.16 秒。
- 重放这批实机首领战，首领战里永久叠层的误差平均每场从 11.1 层降到 6.2 层（移动速度按实机，即 `solomove`）。按 3 个种子多数表决的胜负判断，对上的场次从 197/201 变成 196/201。

**跟进网页复刻版的改动**（PR #20，`SH_REAL_FIXES` 第 41–50 项；来源都是上游 dev 分支的 r120–r128，§ 是上游 `docs/history/0.4.0.md` 的章节。代码里用 `[web rNNN]` 标出）

| 名称 | 改动 | 网页版来源 | 和网页版的差别 |
|---|---|---|---|
| `miraroll` | 【奇迹】：回合开始自动换货时也判定一次「下次刷新免费」。商店冻结或还有免费刷新时不判定，不算主动刷新 | r128，PR #1121，§37.554 | 无 |
| `pool128` | 牌库份数：缪尔赛思 5 → 4（联合模拟 8）；定期存折、投机骰子、人事部记录、驱逐者瓦斯、不退者力场 7 → 5；不退者之盾、天马之盔 7 → 6；天马之枪、动能加速器、汲取者之心 3 → 5 | r127，§37.551 | 无 |
| `dronelock` | 卡达、耶拉 2 技能：浮游单元随本体的攻击派出，目标离场或不能选中时收回，等下一次攻击再派出；每个单元各自累计倍率 | r121，PR #1115，§37.539 | 耶拉的 15 帧起手没有加 |
| `epmedic` | 褐果 1 技能是 28 帧的施放动作，第 14 帧治疗元素损伤最重的人，没有伤员不释放；行医的普通治疗在生命比例相同时先治元素损伤最重的人 | r121，PR #1114、#1116，§37.537–§37.538 | 无 |
| `spore` | 波登可 2 技能：第 21 帧投出，落地后敌人一接触就受伤，之后每秒一次 | r120，PR #1113，§37.535 | 无 |
| `styler` | 罗比菈塔的造型仪只有手摆的才有，25 秒后退场，再过 15 秒花费用和 1 个持有数回场；2 层护盾记在装置上 | r120，PR #1102，§37.536 | 无 |
| `blockclip` | 拉普兰德、霜叶、烈夏阻挡敌人时用近身动作的出手帧 | r123，§37.545 | 只加了本期有的 3 名干员 |
| `castclip` | 复奏、承曦格雷伊、锡人、乌啾、旅骨、温蒂、灵知、W、凛御银灰、引星棘刺、雪猎的瞬发技能有自己的施放动作，效果落在出手帧 | r124，§37.547–§37.548 | 帧数相同；攻击间隔比动作短时，锡人、旅骨、凛御银灰、引星棘刺按切断动作算，网页版 r129 改成了加速 |
| `skilllead` | 45 个持续技能的起手动作放完才能攻击 | r126，§37.550，部分跟进 | 35 个和网页版帧数相同，另外 10 个网页版没有起手限制；网页版连技能效果和持续时间也等起手放完，这里技能效果立即生效 |
| `relief` | 【卡西米尔】6 人、【阿戈尔】第二方向：从整备区接替上场的干员带自己的技能、模组和装备，有这两个盟约的加成，倒下后还能再被接替 | r128，PR #1119，§37.552、§37.555，部分跟进 | 网页版还补上其他盟约和策略的加成 |

另外，场上活着的敌人满 600 只时，不再刷出新的敌人，对局继续（没有开关，和网页版一致）；原来会报错，整局作废。矩兽【非命】的阻挡数（`beast`），上游 r128（PR #1120）也改成了同样的规则。上游 r129（攻击、弹道和引导技能改用客户端时钟）还没有跟进。

这些修正让模拟更接近实机，但还不完全一致：同一批实机对局重放，普通回合的漏怪数和首领战胜负仍有一部分对不上，其中几项（如 `thunder`）在个别对局上还有反例。

**规则修正、选技补全和完整校准**（PR #21，EinNiemand28；依据和逐项说明见 [`engine/CALIBRATION.md`](engine/CALIBRATION.md)）

- **默认生效，没有开关**：绝技折扣后的技力消耗向上取整、至少 1 点；迅捷给的技力可以越过阻回；叙拉古额外真伤不再二次计数；以及一批干员技能、敌人技能、寒冷和冻结的修正。以前会中断战斗的七个选技（薇薇安娜一、迷迭香一等）已补上。要复现这之前的结果，用 PR #20 合并后的提交 `169cec2`。
- **`SH_CALIBRATION=full`**（默认关）：额外调整普通战斗的开场、出怪、移动、阻挡、出手和技力时序，用来对照普通战斗的回放。只读一次，标准构建和 `audit-switches` 构建都可以用；训练和正式测试没有打开它。联防和首领战的地面阻挡仍按默认规则处理。

**经济**（`SH_LIVE_LAYERS`，逐步重放 22 局实机对局的 3074 个休整期操作和 269 次休整期结束时发现）

- **维娜·维多利亚**：按场上【维多利亚】干员的不同阶数计数，再给【维多利亚】【奇迹】各加层。复刻版让每个盟约按自己成员的阶数计数（【奇迹】把复奏、云迹也算进去）。
- **休整期结束时的特质顺序**：按游戏里的棋子顺序结算（先整备区，再从最下面一行起逐行从左到右），夏栎、星源「层数最多的盟约」平局时取这个顺序里先遇到的盟约。复刻版先结算棋盘（从最上面一行起）再结算整备区，平局取盟约编号小的。

### 训练环境与复刻版默认规则的不同

下面每一项都有开关，关掉就和复刻版一致。正式测试（`formal_test.sh`）和训练时都打开，只有 `solomove` 例外（见上一节「移动速度」）。`SH_COCOON_FIX`、`SH_DEV_FIXES`、`SH_REAL_FIXES`、`SH_LIVE_LAYERS` 和时序开关只在 `audit-switches` 构建里起作用，标准构建里固定打开。

| 开关 | 内容 |
|---|---|
| `SH_ENEMY_BUFFS` | **实机敌人强度**：按实机每回合下发的增益计算敌人属性，系数见下表。复刻版「规程 20」的原表弱得多。 |
| `ECON_OFFER_WAIT` | 整备区满时，奖励三选一不再直接丢掉，而是保留到休整期结束，等腾出位置再领，和游戏一致。 |
| `SH_OFFER_LOCK` | 奖励三选一等待领取时，商店栏锁定（不能购买、刷新、升级、冻结），和游戏一致。 |
| `ECON_NO_ITEM_SELL` | 去掉经济环境里"卖装备"这个游戏里没有的操作。 |
| `SH_ITEM_ROW` | 装备只能从整备区和 5 格装备栏装上；排在装备栏之外的装备要等装备栏腾出位置，和游戏一致。 |
| `SH_NO_AUTOSELL` | 整备区满时，休整期结束不再自动卖掉最弱的一张（原来的训练环境沿用复刻版机器人的做法），和游戏一致。 |
| `ECON_DIY_TIERS` | 选择自编只开放 5 阶。 |
| `SH_COCOON_FIX`、`SH_DEV_FIXES=all` | 跟进上游 dev 分支已经修复的问题：茧的闪避只在血量第一次跌破 75% / 50% / 25% 时各触发一次（上游 #1094；原来跌破 75% 后闪避一直不结束），以及另外 28 项修正（敌人技能、盟约、装备、自选干员、商店冻结等，`engine/src/devfix.rs` 逐项列出上游提交）。移动速度仍按第 3 回合起 ×1.3。 |
| `SH_REAL_FIXES=all` | 上一节的全部战斗修正，共 58 项（v0.3.1 发布时是 25 项，PR #12 是 33 项，PR #19 是 40 项，PR #20 是 50 项，v0.4.0 是 52 项）；正式测试默认是 `all,-solomove`；另外，实机敌人强度下首领战中途召唤的单位（刺胄之弹、余音等）按自己的排除名单计算增益，和波次里的敌人一样。可以用 `all,-<名字>` 单独关掉某一项，名字列在 `engine/src/realfix.rs`。在 `audit-switches` 构建里，v0.4.0 发布时的规则加 `-lethhate,-freezeclock,-lurecross,-blockrange,-capround,-arcspeed`；去掉 `wflsame` 和 `shieldchain` 再加 `-wflsame,-shieldchain`，再往前还要去掉 PR #20 的十项（`-miraroll,-dronelock,-blockclip,-castclip,-skilllead,-epmedic,-pool128,-spore,-styler,-relief`），下面几条这十六项都要加上；复现 PR #13 和 v0.3.2 时用 `all,-solomove,-tombstone`，时序开关全开；恢复 PR #12 的规则：`all,-solomove,-mitmpiece,-ubba,-mmstck,-robrtapiece,-skillintro,-strikeclip,-tombstone`，时序开关都不设；v0.3.1 发布时的规则再加 `-nsbomb,-mhslim,-mhslimclip,-mirrortarget,-arcaneres,-arcanehp,-snowtarget`；v0.3.0 发布时的规则：`storm,chaindecay,chargereset,beast,shellzone,summonexcl`。PR #21 的默认修正、死亡生成子体、联防超时、叠层特质和抵抗这几项没有开关，所以结果和当时的引擎不再逐局相同。 |
| `SH_STRIKE_PROFILE=all`、`SH_ENEMY_TIMING=all`、`SH_GUN_BLOCK=1`、`SH_GUN_TRACE=1`、`SH_GUN_COLLIDERS=1` | 上一节的攻击时序、敌人时序和「铳」的修正。只有 `audit-switches` 构建有这些开关，不设就是关；标准构建全部打开。 |
| `SH_SOLO_MOVE` | 标准构建里的移动速度开关：`0` 保留单人战斗第 3 回合起的 ×1.3，普通波次、首领和中途召唤的单位都一样（训练和正式测试的设置），`1` 去掉。不设时看 `SH_REAL_FIXES` 里最后写的是 `solomove` 还是 `-solomove`，都没写就是 `1`。 |
| `SH_LIVE_LAYERS=all` | 上一节的两项经济修正。 |

### 敌人属性系数（规程 20，单人）

实机每回合给敌人叠加的增益是固定的（对照 134 个实机回合，全部一致）；同一回合的增益相乘。表中是普通敌人的血量和攻击倍数：

| 回合 | 这一回合新增的增益 | 实机：血量 / 攻击 | 复刻版原表：血量 / 攻击 |
|---|---|---|---|
| 1 | 攻坚装备XIV（攻 +10%，血 +20%） | ×1.20 / ×1.10 | ×1.20 / ×1.11 |
| 2 | 攻坚装备XIV | ×1.44 / ×1.21 | ×1.44 / ×1.23 |
| 3 | — | ×1.44 / ×1.21 | ×1.44 / ×1.23 |
| 4 | 攻坚装备XIV | ×1.73 / ×1.33 | ×1.44 / ×1.23 |
| 5 | 补给线VI（血 +20%） | ×2.07 / ×1.33 | ×1.44 / ×1.23 |
| 6 | 攻坚装备XIV | ×2.49 / ×1.46 | ×1.73 / ×1.37 |
| 7 | 攻坚装备XXV（血 +20%） | ×2.99 / ×1.46 | ×1.73 / ×1.37 |
| 8 | — | ×2.99 / ×1.46 | ×1.73 / ×1.37 |
| 9 | 攻坚装备XXXVII（血 +25%） | ×3.73 / ×1.46 | ×1.73 / ×1.37 |
| 10 | 攻坚装备LIX（攻 +10%，血 +25%） | ×4.67 / ×1.61 | ×2.07 / ×1.52 |
| 11 | 攻坚装备XIV | ×5.60 / ×1.77 | ×2.49 / ×1.69 |
| 12 | 补给线VI | ×6.72 / ×1.77 | ×2.49 / ×1.69 |
| 13 | 攻坚装备XLVIII（攻 +10%，血 +15%） | ×7.73 / ×1.95 | ×2.99 / ×1.87 |
| 14 突袭 | 攻坚装备XLVIII | ×8.89 / ×2.14 | ×3.58 / ×2.08 |
| 15 隐藏核心 | 补给线（血 +8%） | ×9.60 / ×2.14 | ×3.58 / ×2.08 |

- 每个增益有自己的排除名单：攻坚装备不作用于 5 个事件敌人；补给线、攻坚装备XXXVII 和攻坚装备LIX 的血量部分除了这 5 个，还不作用于 16 个器物类目标。
- 移动速度两边相同（第 3 回合起 ×1.3）。
- 用实机系数重放 99 个实机回合，损失的总生命值是 88，实机是 86；用复刻版原表只有 31。
- 增益列表在 `training/econ/full/enemy_buffs_single20.json`，数值取自游戏数据里的效果定义。

### 敌人属性系数（终极模拟，联合模拟）

2026-12-23 的平衡补丁调整了终极模拟的敌人数值，联合模拟现在用补丁后的增益（`training/econ/full/enemy_buffs_multi_abyss.json`）。表中是普通敌人的倍数，同一回合的增益相乘，攻速相加；15 个回合都和网页复刻版 r127 的「规程 3.1.2」逐项一致：

| 回合 | 这一回合新增的增益 | 血量 / 攻击 | 攻速 | 移速 | 补丁前：血量 / 攻击 |
|---|---|---|---|---|---|
| 1 | 攻坚装备LXVIII（攻 +10%，血 +20%，攻速 +5） | ×1.20 / ×1.10 | +5 | ×1 | ×1.20 / ×1.10 |
| 2 | 攻坚装备XIV（攻 +10%，血 +20%） | ×1.44 / ×1.21 | +5 | ×1 | ×1.44 / ×1.21 |
| 3 | 攻坚装备LXIX（血 +5%，攻速 +5，移速 +15%） | ×1.51 / ×1.21 | +10 | ×1.15 | ×1.56 / ×1.21 |
| 4 | 攻坚装备XIV | ×1.81 / ×1.33 | +10 | ×1.15 | ×1.87 / ×1.33 |
| 5 | 攻坚装备LXI（血 +25%） | ×2.27 / ×1.33 | +10 | ×1.15 | ×2.24 / ×1.33 |
| 6 | 攻坚装备XIV | ×2.72 / ×1.46 | +10 | ×1.15 | ×2.69 / ×1.46 |
| 7 | 攻坚装备LXII（攻 +5%，血 +20%） | ×3.27 / ×1.54 | +10 | ×1.15 | ×3.22 / ×1.46 |
| 8 | 攻坚装备LXX（攻 +5%，血 +15%） | ×3.76 / ×1.61 | +10 | ×1.15 | ×3.48 / ×1.46 |
| 9 | 攻坚装备LXV（血 +20%） | ×4.51 / ×1.61 | +10 | ×1.15 | ×4.35 / ×1.46 |
| 10 | 攻坚装备LXIII（攻 +5%，血 +30%） | ×5.86 / ×1.69 | +10 | ×1.15 | ×5.44 / ×1.61 |
| 11 | 攻坚装备LXVIII | ×7.03 / ×1.86 | +15 | ×1.15 | ×6.53 / ×1.77 |
| 12 | 攻坚装备XXXVII（血 +25%） | ×8.79 / ×1.86 | +15 | ×1.15 | ×7.84 / ×1.77 |
| 13 | 攻坚装备LXXI（攻 +5%，血 +10%） | ×9.67 / ×1.96 | +15 | ×1.15 | ×9.01 / ×1.95 |
| 14 首领战 | 攻坚装备LXXII（攻 +10%，血 +15%） | ×11.12 / ×2.15 | +15 | ×1.15 | ×10.36 / ×2.14 |
| 15 隐藏核心 | 攻坚装备LXV | ×13.34 / ×2.15 | +15 | ×1.15 | ×11.19 / ×2.14 |

- 「补丁前」一栏是补丁前的列表（`training/econ/full/enemy_buffs_multi_abyss_1212.json`），里面没有攻速和移速。引擎以前的移速和攻速按复刻版的表：第 3 回合起移速 ×1.3，首领战（第 14、15 回合）移速 ×1.3、攻速 +30。现在都按列表：第 3 回合起移速 ×1.15，攻速见上表，首领战也一样。
- 新增增益的攻击、攻速、移速部分不作用于 5 个事件敌人，血量部分还不作用于 16 个器物类目标；首领战中途召唤的单位和死亡生成的子体按各自的排除名单。
- 首领共享血池不变（`data/bossrules_mode_multi_abyss.json`），首领的攻击、攻速和移速按本回合的列表。
- 补丁新增的 12 个增益（攻坚装备LXI … LXXII，终极模拟用到其中 9 个）`data/` 里还没有，写在列表文件自己的 `effects` 里；`"motion": "effects"` 表示移速和攻速也从列表取。没有这两个字段的列表行为不变，所以单人（规程 20）不受影响。
- 要复现补丁前的联合模拟：`SH_ENEMY_BUFFS=$PWD/training/econ/full/enemy_buffs_multi_abyss_1212.json`。
- 同一补丁修复了实机远见在首领回合作战中叠的层数不给资金的问题。引擎一直按修复后的规则给资金，不用改（`engine/tests/final_layer_funds.rs`）。

### 一致性

把规则和战斗移植到 Rust 时，与 JS 参考实现逐步对照，除上面的修复外没有发现复刻版本身的错误；对照用的对局两边逐局一致。现在再和 JS 对照，要用 `audit-switches` 构建并关掉各项开关；死亡生成子体的出生方式没有开关，有这类敌人的战斗和 JS 不再逐帧相同。

## 模型输入与训练用开关

**经济模型的输入**（只加输入，不改规则）

| 开关 | 内容 |
|---|---|
| `SH_MAP_FEAT` | **地图输入**：当前地图；下一场战斗场地的可部署格上各种特殊地块（泥沼、活性源石、草丛、加速地板、鼓风机气流等）的数量；每个上场干员脚下的地块，以及气流对它当前朝向的攻击力影响。**v0.3.0 起的模型必须打开**（`SH_MAP_FEAT=1`），v0.2.0 及更早的模型必须关掉。`formal_test.sh` 默认不开。 |
| `ECON_OFFER_FEAT`、`ECON_MERGE_FEAT` | 等待领取的奖励里有什么；拟态物质能让哪个干员合成。`formal_test.sh` 默认打开；v0.2.0 训练时还没有这些输入，用它时要关掉（`=0`），或者先用 `training/econ/full/attn/zero_inputs.py` 把这几列的权重清零。 |

**带叠层方案和换人输入的经济模型**（econ-v0.4.0 起，模型的 `.json` 里有 `"lay"`、`"swap"`）还要打开下面几项，并配站位模型和一张叠层表。正式测试脚本看到这种模型会自己全部设好；直接跑 `sh_env` 时，在 `source env.sh` 之后执行 `source scripts/plan_env.sh "$ECON_GEN_RS" "$LAYER_TAB"`（两个变量是 `env.sh` 给的默认文件，叠层表按模式选单人或联合模拟的那张）。econ-v0.3.2 及更早的模型不需要，也不要打开；除 `wflsame` 的配套改动外（见下），不设这些开关时，对局和以前逐位相同。

| 开关 | 内容 |
|---|---|
| `SH_POOL_FEAT=1` | 输入每个干员在共享牌库里还剩多少份。 |
| `ECON_LAYER_FULL=1` | 盟约层数的输入上限从 300 提高到 999。 |
| `ECON_SWAP=8:8:3` | 整备结束时，模型可以用整备区的干员替换场上的干员，并看到换完以后各盟约的人数和预计层数。一次整备最多换 3 次。 |
| `ECON_LAYOUT_CHOICE=5:0` | 模型在最多 5 种布置里挑一种，它们让不同的盟约多叠层。`:0` 表示挑的时候只看预测。 |
| `ECON_LAYOUT_PLACE=1` | 挑中的方案由站位模型按方案要求的相邻关系重新摆放。 |
| `ECON_LAYOUT_BOSS=1` | 首领回合的整备也挑方案。 |
| `ECON_LAYER_SOLVE=1` | 叠层最多的布置用精确求解（`engine/src/exact.rs`），不用爬山。 |
| `ECON_PREP_SIM=1` | 整备阶段靠站位加的层数（铃兰、塞雷娅等）直接运行特质得出，不用公式估计。 |
| `ECON_FACE_GEAR=1` | 铃兰、塞雷娅没有能叠层的对象时，朝向能给装备、免费刷新或资金的干员。 |
| `ECON_NO_LINK=1` | 经济决策里不再有「朝向谁」这种选择，由叠层方案和站位模型决定。 |
| `ECON_LAYOUT_TRIAL=10:1:0.1` | **试打**，可选，默认关闭，正式测试脚本也不会自己打开。普通回合开打前先用最终布置模拟一场，掉血或叠层明显不够时，再试最多 10 种小改动，换成其中最好的（[说明](engine/PREPFIN.md#试打)）。 |
| `ECON_LAYOUT_SEARCH=80:3:6:16:4`、`ECON_BOSS_SEARCH=32:3:6:12` | **搜索**，可选，默认关闭，正式测试脚本也不会自己打开。用几百场模拟改进普通回合、联合模拟首领回合的布置，比试打更强，也慢得多（[说明](engine/PREPFIN.md#搜索)）。 |
| `ECON_STAKE_TAB`、`ECON_GEN_RS_NORMAL` | 叠层表（单人和联合模拟各一张）；普通回合的站位模型（`ECON_GEN_RS` 只用于首领回合）。用 placement-v0.3.0 时两处填同一个文件。 |

接入实机或别的前端时，用 `sh_env prepfin` 一次完成换人、选方案和站位。前端开发者先看 [`engine/FRONTEND.md`](engine/FRONTEND.md)（要改什么、怎么验收），字段说明见 [`engine/PREPFIN.md`](engine/PREPFIN.md)。

**只在训练时用**（评估和正式测试都不用，`ECON_TRAIN_ONLY` 在评估时去掉它们）

- `SH_HC_BRANCH=random:2`：打到隐藏核心回合时，除了本局的隐藏核心再随机打一个，奖励取两者的平均（正式测试 6 个都打）。
- `SH_STAGE_W`、`SH_ETYPE_W`：难图和难对付的敌人类型出现得更多（训练用 `m09:5,m12:5,m04:2` 和 `REBORN:3,FLY:2,TIMES:2,INVISIBLE:1.5`）。
- `SH_ITEM_W`：拟态物质出现得更多（×3），让模型学会用它。

**禁止装备**由 `SH_EQUIP_BAN` 控制。变量接受逗号分隔的 `装备编号前缀:干员编号前缀`。为复现发布版结果，`env.sh` 默认允许购买投机骰子、禁止装备。设 `SH_EQUIP_BAN=` 后，装备骰子会消费它并触发指令三选一，保留原开局策略。建议同时启用 `ECON_CMD_CAND=1`，以便使用换到的主动指令。原 v0.3.2 和 v0.3.1 的成绩均在禁装下测得，v0.3.1 的 1 万局对照中有 19 局过程不同，结果相同。`SH_REAL_TRACE` 记录 `SH_REAL_FIXES` 各项的触发情况。

**单人策略训练**支持规程 20 的 60 种策略。用 `ECON_BAND` 指定开局，`SH_ONLY_CORE` 保留单个核心并开放小盟约，`SH_BOND_BANS` 指定禁用清单，`SH_CURRICULUM` 可按种子轮换不同配置。参见[单人 PPO 示例与兼容说明](engine/STRATEGIES.md)。

**站位生成器**：placement-v0.2.0 比 v0.1.0 多了三样输入或能力，引擎内置的生成器（`engine/src/gen.rs`、`lpfeat.rs`）和 `serve_gen.py` 都支持：

- **地块类型**（`training/train/terrain.py`）；
- **叠层潜力**（`lpfeat`）：每个靠站位加层的干员（华法琳、阿米娅、凛御银灰、佩佩、Mon3tr）和其他干员相邻时，预计能多加多少盟约层数；
- **召唤物**：干员摆完后，逐个决定整备区里的召唤物上不上场、摆在哪里。目前测下来，召唤物上场对平均成绩没有明显影响。

文件头是 `SHGENRS5` 的站位模型读的是敌人真实会走的路线（`engine/src/ways.rs`：只算本回合真的出现的敌人，飞行敌人按检查点走，地面敌人绕开箱子，首领战用首领场地的行），并且知道两个同形态的华法琳朝向同一个干员只算一份。召唤物先决定上不上场，再选位置；旧模型仍按原来的方式一起比较（`SH_SUMMON_GREEDY=gate` / `joint` 可以强制指定）。

placement-v0.3.0 就是 `SHGENRS5`，首领回合和普通回合共用一个文件。

`SHGENRS4` 和 `SHGENRS5` 的 `.genrs` 都要用支持它们的引擎，旧的 `sh_env` 会拒绝加载；placement-v0.1.0 和 placement-v0.2.0 在新引擎里照常可用。

## 结果

### v0.4.0

经济模型 econ-v0.4.0、站位模型 placement-v0.3.0 和两张叠层表（见 Releases）。每组 10000 局，贪心决策，两列打的是同一批种子，都用 placement-v0.3.0，站位直接用模型的输出；± 是 95% 误差。

| 单人规程 20 | v0.4.0 | v0.3.2 | 差（同局配对） |
|---|---|---|---|
| 6 个隐藏核心的平均通过率（全部对局） | 98.0% | **98.9%** | −0.92 ± 0.28 |
| 6 个隐藏核心全清（全部对局） | 95.5% | **97.2%** | −1.67 ± 0.50 |
| 突袭通过 | 98.9% | **99.4%** | −0.56 ± 0.25 |
| 突袭前阵亡 | 0.9% | **0.3%** | +0.57 ± 0.21 |
| 隐藏核心平均用时（6 个全清的对局） | **24.5 秒** | 26.5 秒 | −2.0 ± 0.2 |

- 单人按实机的敌人移速打（`SH_REAL_FIXES=all`），比正式测试默认的 ×1.3 容易，所以不能和下面 v0.3.2 的表比。每局 6 个隐藏核心都打一遍。
- **单人的通过率 v0.4.0 比 v0.3.2 略低**，只打单人时可以打开试打（见下），或继续用 econ-v0.3.2，配 placement-v0.3.0。
- 经济模型的注意力网络从 3 层加到 6 层（约 178 万参数），但没有测出加层数带来的提升。

**联合模拟的队友都是规则机器人**：我们的模型只打一个座位（复奏），另外三个座位（阿米娅、小贾斯汀、华法琳）由规则机器人打（不在本仓库里）。通过率是全队的，每组 10000 局，同一批种子：

| 四个座位（联合模拟终极模拟，按实机规则） | 隐藏核心通过率 | 突袭通过 | 进入隐藏核心 |
|---|---|---|---|
| 4 个规则机器人 | 0%（10000 局里 0 局） | 0.6 ± 0.2% | 0.1 ± 0.1% |
| v0.3.2 + 3 个规则机器人 | 59.5 ± 1.0% | 90.9 ± 0.6% | 72.0 ± 0.9% |
| **v0.4.0** + 3 个规则机器人 | **71.4 ± 0.9%** | 92.3 ± 0.5% | 81.2 ± 0.8% |
| **v0.4.0，打开试打** + 3 个规则机器人 | **74.5 ± 0.9%** | 94.6 ± 0.4% | 84.7 ± 0.7% |
| **v0.4.0，打开搜索** + 3 个规则机器人 | **83.0 ± 0.7%** | 98.2 ± 0.3% | 89.9 ± 0.6% |

- **v0.4.0 比 v0.3.2 高 11.9 ± 1.1 个点**（隐藏核心，同局配对，都不开试打和搜索），突袭通过高 1.4 ± 0.7，进入隐藏核心高 9.2 ± 1.0。
- 实机规则：全队总层数超过 1200 才能进隐藏核心，首领血量按剩余人数。这也是引擎的默认规则。
- 规则机器人不用模型，按固定规则买卖和排兵；表里的机器人不预演战斗。让它们每次整备先预演 6 场（策略随机），4 个机器人的突袭通过率是 5.0 ± 0.4%，隐藏核心 10000 局里过了 1 局。
- 试打和搜索见下面「打开试打」「打开搜索」；只有模型打的座位试打或搜索。

**打开试打**（`ECON_LAYOUT_TRIAL=10:1:0.1`）以后，v0.4.0 在同样的 10000 局里：

| v0.4.0 | 试打 | 不试打 | 差（同局配对） |
|---|---|---|---|
| 单人：6 个隐藏核心的平均通过率 | **98.8%** | 98.0% | +0.79 ± 0.24 |
| 单人：6 个隐藏核心全清 | **96.4%** | 95.5% | +0.86 ± 0.40 |
| 单人：突袭通过 | **99.5%** | 98.9% | +0.62 ± 0.22 |
| 联合模拟，按实机规则：隐藏核心通过率 | **74.5%** | 71.4% | +3.0 ± 0.8 |
| 联合模拟，按实机规则：突袭通过 | **94.6%** | 92.3% | +2.3 ± 0.5 |

- 单人这时和 v0.3.2 没有可测的差别（平均通过率 −0.12 ± 0.23）。v0.3.2 没有叠层方案输入，不能试打。
- 联合模拟的队友是 3 个规则机器人，它们不试打。

**打开搜索**（`ECON_LAYOUT_SEARCH=80:3:6:16:4 ECON_BOSS_SEARCH=32:3:6:12`，不开试打），10000 局联合模拟：

| v0.4.0，联合模拟终极模拟，按实机规则 | 搜索 | 不搜索 | 差 |
|---|---|---|---|
| 隐藏核心通过率（全部对局） | **83.0%** | 71.4% | +11.6 ± 0.9 |
| 突袭通过 | **98.2%** | 92.3% | +5.9 ± 0.5 |

- 只有模型打的那个座位搜索，队友是 3 个规则机器人（不在本仓库里），所以这张表不能用本仓库复现。
- 很慢：一局平均多用约 5 分钟 CPU 时间。
- 单人没有测过成绩。单人的首领回合没有搜索。

复现单人的两列（在第一行前面加 `ECON_LAYOUT_TRIAL=10:1:0.1` 就是试打那一列）：

```bash
SH_REAL_FIXES=all RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.4.0 v0.4.0 10000
SH_REAL_FIXES=all SH_MAP_FEAT=1 RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.3.2 v0.3.2 10000
```

测完以后引擎加了一条规则：召唤物不能站在射击台上。所以个别对局会和表里不同（抽查 200 局，v0.4.0 有 1 局不同，v0.3.2 没有）；`SH_TOKEN_PLATFORM=1` 关掉这条规则后，抽查的 v0.4.0 300 局（不试打）和 400 局（试打）全部相同。

之后又加了六条战斗规则（`lethhate`、`freezeclock`、`lurecross`、`blockrange`、`capround`、`arcspeed`，见「选目标、冻结、诱导、层数上限和弹速」），这些成绩都是加入之前测的，还没有按新规则重测，结果会有变化。要用测试时的规则，编译时加 `--features audit-switches`，并在 `SH_REAL_FIXES` 里加 `-lethhate,-freezeclock,-lurecross,-blockrange,-capround,-arcspeed`。

### v0.3.2 及更早

模型 v0.3.2（见 Releases）：经济模型 econ-v0.3.2（从 v0.3.1 起在新引擎上续训 77 轮，每轮 1 万局，见「训练范围」）加站位生成器 placement-v0.2.0（和 v0.3.1 相同）。测试条件是单人难度 20（规程 20），实机敌人强度，规则开关用 `formal_test.sh` 的默认（`SH_REAL_FIXES=all,-solomove`，其余全开）加 `SH_MAP_FEAT=1`，`env.sh` 默认的禁止装备投机骰子，盟约自然禁用，由模型自己选组；贪心决策，固定种子，10000 局，每局到隐藏核心回合时 6 个隐藏核心都打一遍。各列用的是同一批种子，标准误 0.1–0.2 个点。

| 指标 | **v0.3.2，现在的规则** | v0.3.1，现在的规则 | v0.3.1，PR #12 的规则 | v0.3.1，发布时的规则 | v0.3.0，v0.3.1 发布时的规则 |
|---|---|---|---|---|---|
| 6 个隐藏核心的平均通过率（全部对局） | **98.1%** | 97.7% | 97.9% | 98.5% | 96.0% |
| 突袭前阵亡 | 1.1% | 1.2% | 0.8% | 0.5% | 1.9% |
| 突袭通过 | 98.7% | 98.6% | 98.9% | 99.3% | 97.6% |
| 打到隐藏核心后，6 个全清 | 98.3% | 97.4% | 96.6% | 97.3% | 95.0% |
| 胄，打到后 | 99.7% | 99.6% | 98.2% | 98.7% | 97.8% |
| 铳，打到后 | 99.1% | 98.8% | 99.6% | 99.6% | — |

- **v0.3.2 比 v0.3.1 好一点**：同一批 1 万局逐局相减，6 个隐藏核心的平均通过率 97.69% → 98.07%（配对 +0.38 ± 0.35，95% 区间），突袭通过 +0.10 ± 0.31，突袭前阵亡 −0.09 ± 0.29（后两项在误差内）。提升来自经济模型：续训时的配对测试（5000 局）里，新经济模型配 placement-v0.2.0 和配续训后的站位生成器一样好，所以站位生成器不变。
- **现在的规则更难一点**：v0.3.1 发布后新增的战斗修正（`SH_REAL_FIXES`，见上文）先让平均通过率降了 0.6 个点（PR #12，同种子配对 −0.59 ± 0.10）；PR #13 的攻击、技能和敌人时序又降了 0.2 个点（−0.23 ± 0.15）。变化主要是突袭前阵亡变多，「铳」变难，「胄」和「鳍」变容易（鳍 98.6% → 99.2%）。这一版的叠层特质和抵抗几乎不影响成绩：和 PR #13 同种子比，平均通过率 97.66% → 97.69%（配对 +0.03 ± 0.04），突袭通过 98.62% → 98.64%，突袭前阵亡不变；首领战里的叠层和用时在多数对局里变了，但 1 万局里只有 27 局的突袭或隐藏核心结果不同。模型没有在这些修正下训练过。v0.3.0（econ-v0.3.0 + placement-v0.1.0）没有在现在的规则下重测。
- **v0.3.1 比 v0.3.0 的提升来自新的站位生成器**。两个经济模型都用 placement-v0.2.0 时，1000 局的成绩没有可测的差别（配对差 −0.2 ± 0.4 个点，v0.3.1 发布时的规则）。
- v0.3.0 发布时的成绩是 96.6%，用的是当时的引擎规则。
- 表里「现在的规则」是 v0.3.2 发布时的引擎。之后的「墓碑」修正（PR #19）、跟进网页复刻版的十项改动（PR #20）、PR #21 的规则修正、`wflsame` 和 `shieldchain` 还没有重新做正式测试，成绩可能有变化。
- v0.3.2 还没有在网页复刻版上用 placement-v0.2.0 测过，下面网页复刻版的成绩是 v0.3.1 的。

**网页复刻版上的成绩**：在未修改的网页复刻版（上游 dev 分支 7c8cb5db，按它自己的规则，不含上面引擎里的修正；敌人血量和攻击与实机一致，移动速度不加成）上，v0.3.1 打 1000 局：突袭前阵亡 0.2%，突袭通过 99.7%，打过本局的隐藏核心 98.8%（95% 置信区间 97.9%–99.3%）。复刻版每局只打本局自己的隐藏核心（上表是 6 个都打）；站位是 placement-v0.2.0 的贪心站位，召唤物不上场。v0.3.0 当时在 8772b8fc 上的成绩是 98.6%，复刻版版本和站位方法都不同。复现方法见[在网页复刻版上复现](#在网页复刻版上复现)。

正式测试的完整规则见 [`training/econ/full/formal/README.md`](training/econ/full/formal/README.md)。

### 训练范围

- **技能是人工指定的**：每个干员固定一个技能和一个模组（`data/loadout_v3_1_1.json`），模型不选技能。
- **v0.3.1 起的配装变化**：空弦固定用 1 技能，霍尔海雅换成另一个模组（`uniequip_003_heyak`），其余不变。
- **策略只训练了「复奏」**：其他策略模型没有见过，直接使用效果没有保证（引擎已移植 6 个策略，见「联合模拟」）。
- **选择自编**：自选池只有莫菲丝和赤刃明霄陈，只开放 5 阶。
- **v0.3.2 的续训**：从 v0.3.1 起续训 77 轮，每轮 1 万局。训练时打单人，但敌人用终极模拟的强度（2026-12-23 平衡补丁前的数值，第 3 回合起移速 ×1.3，首领和隐藏核心血量为规程 20 的 1.5 倍）；当时的引擎有 PR #12 的战斗修正，PR #13 起的攻击 / 技能 / 敌人时序、叠层特质和抵抗没有参加训练。
- **规则是陆续加进训练的**：上面的规则开关和模型输入是在 T5（共 1399 轮）训练途中依次打开的，例如 `SH_REAL_FIXES` 和地图输入都从第 1336 轮起。v0.3.1 续训时已打开 `SH_REAL_FIXES` 的前 20 项，最后 5 项（`bossack`、`fpdamage`、`fpinterval`、`fpmove`、`childslot`）和发布之后新增的修正（`SH_REAL_FIXES` 的 25 项，以及攻击、技能和敌人的时序，叠层特质和抵抗等）都没有参加训练。

## 快速开始

需要 Rust（stable）、Node.js 22+、Python 3.12（numpy；训练还需要 PyTorch）。

```bash
scripts/fetch_upstream.sh                  # 上游复刻版 → third_party/，并打上 data/ 里的补丁
(cd engine && cargo build --release --bin sh_env)
# 从 Releases 下载 econ-v0.4.0、econ-v0.4.0.json、placement-v0.3.0.genrs、layer-table-solo-v0.4.0.json、layer-table-coop-v0.4.0.json 到 models/
RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.4.0 v0.4.0 10000   # 结果在 runs/formal/v0.4.0/
```

用旧模型时要指定旧站位（默认已改成 placement-v0.3.0），v0.3.x 还要加 `SH_MAP_FEAT=1`。v0.3.1 和 v0.3.2 配 placement-v0.2.0：

```bash
GENRS=$PWD/models/placement-v0.2.0.genrs SH_MAP_FEAT=1 RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.3.2 v0.3.2 10000
```

v0.3.0 和更早的配 placement-v0.1.0。v0.2.0 要按它发布时的规则测，要用 `audit-switches` 构建，还要把新开关都关掉（不设 `SH_MAP_FEAT`）。死亡生成子体等几项没有开关（见上表），所以结果和当时不完全相同：

```bash
(cd engine && cargo build --release --features audit-switches --bin sh_env --target-dir target-audit)
SH_BIN=$PWD/engine/target-audit/release/sh_env \
ECON_OFFER_FEAT=0 ECON_MERGE_FEAT=0 SH_ITEM_ROW=0 SH_NO_AUTOSELL=0 SH_OFFER_LOCK=0 SH_COCOON_FIX=0 SH_DEV_FIXES= SH_LIVE_LAYERS= SH_REAL_FIXES= GENRS=$PWD/models/placement-v0.1.0.genrs \
  RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.2.0 v0.2.0 10000
```

JS 参考环境（`training/econ/env.mjs`、`econ/full/env_full.mjs`、`engine/tools/jsref.mjs`）还依赖 [GarrisonFarm](https://github.com/UnknownGlyph/GarrisonFarm) 的 `garrison_sim`：它没有许可证文件，所以不随本仓库分发，用 `scripts/fetch_upstream.sh --garrisonfarm` 从原仓库拉取。`sh_env` 和正式测试不需要它。

## 在网页复刻版上复现

「网页复刻版上的成绩」由 `training/demo/` 测出：AI 作为一名玩家，直接在未修改的上游复刻版里打单人「规程 20」（`mode_single_20`）对局，不经过 `engine/`。经济模型在 JS 里推理（`training/econ/full/attn/attn.mjs`，与 `sh_env` 逐行对应），站位由本地的 `training/train/gen/serve_gen.py` 服务给出（placement-v0.2.0 的贪心站位）。需要 Node.js 22+ 和 [uv](https://docs.astral.sh/uv/)（`serve_gen.py` 由 uv 自动装好 numpy 和 PyTorch；用已经装好这两个包的 Python 时设 `GEN_PY=python3`）。上游不需要 `npm install`。

```bash
scripts/fetch_upstream.sh --dev     # 上游 dev 分支 7c8cb5db，不打补丁 → third_party/Stronghold-Protocol-dev
# 从 Releases 下载 econ-v0.3.1、econ-v0.3.1.json、placement-v0.2.0.pt 到 models/
SH_MAP_FEAT=1 STOP_GEN=1 bash training/demo/upeval.sh models/econ-v0.3.1 v0.3.1 1000 9700000 8
```

- 参数依次是模型、标签、局数、起始种子、并行数。上面的成绩是种子 9,700,000–9,700,999 这 1000 局；每局只由种子决定，并行数不影响结果。8 个并行在一台 Mac Studio 上约 35 分钟。
- 结果在 `runs/upeval/v0.3.1/`：`games.jsonl`（每局一行：地图、领袖、隐藏核心、核心组、每回合 LP、突袭和隐藏核心的胜负与击杀用时、阵容）、`meta.json`（设置）、`run.log`，以及统计 `stats.md` / `stats.json`。
- 站位服务默认用 8881–8883 端口（`GEN_PORTS` 可改），没有在监听时自动启动，`STOP_GEN=1` 在结束时关掉；日志在 `runs/upeval/logs/`。
- 只重算统计：`SP_REPO=third_party/Stronghold-Protocol-dev python3 training/demo/upeval_stats.py runs/upeval/v0.3.1 --label v0.3.1 --md runs/upeval/v0.3.1/stats.md`。
- 用 v0.3.0 当时的方法（生成器出 16 个候选，打分器挑一个）：`GEN_MODE=a GEN_CKPT=models/placement-v0.1.0.pt`，另外需要 placement-scorer-v0.1.0.pt；当时的复刻版是 dev 8772b8fc。
- `placement-scorer-v0.1.0.bin` 是同一个打分器的 `sh_env` 格式：正式测试加上 `ECON_GEN_SCORER=models/placement-scorer-v0.1.0.bin`，引擎里普通回合的站位也由打分器从生成器的候选里挑。

## 联合模拟（终极模拟）

引擎支持 4 人的联合模拟（`ECON_MODE=mode_multi_abyss`，目前只做了终极模拟），代码在 `engine/src/coop.rs`。规则按上游复刻版 0.4.1 的联合模拟移植，上面「引擎里修正的复刻版 bug」和各个规则开关照样对每个座位生效：

- **选策略**时顺序随机，每人可以跳过一次，不能重复。`ECON_COOP_BANDS=<座位0>,<座位1>,<座位2>,<座位3>` 可按座位指定当前模式开放的策略。留空的座位仍默认从复奏、阿米娅、华法琳、小贾斯汀中抽取。`ECON_COOP_DRAFT=<策略>,…` 可自定范围，`all` 包含该模式全部已移植策略。模型还不能自行选择开局策略。
- **杰西卡和变形者集群**：杰西卡在第 4、7、10、13 回合的休整期开始时得到一个寻呼模块，变形者集群在第 5、10、15 回合得到一个变形同构体，都在机变选择之后。规则取自网页版（`preparation_start_gain_chess_from_round`）：变形同构体是固定赠品，共用库存用完也照发；寻呼模块用完就不发。两个策略还**没有训练过的模型**，指定它们时用 `ECON_COOP_NETS` 给网络，否则用主网络打。单人用 `ECON_BAND=band_jesica` / `band_damaztic`。
- **对局**：共享卡池（干员份数 ×2）和机变卡（每次 6 张，轮流选）；每个座位各自作战，之后是**联防**（漏怪的座位由没漏怪的座位最多 2 人援助，按剩下的敌人扣生命）；R14 首领战两两配对，所有战场共享首领血池和全队生命；层数总和超过 1200 才进入隐藏核心（R15 重新配对）。
- **整备轮流进行**：4 个座位的整备操作一步一步交替——每一轮里每个还没结束整备的座位各做一个决定（买、卖、刷新、上场、选奖励、用指令……或结束），座位顺序每轮重新打乱（单独的随机流 `prep-order:<回合>`，不动对局的随机流），所以别人刚买走的干员马上从共享卡池里消失。选择结束（或到 160 步 / 失败 13 次）的座位退出轮转；全部结束后各座位再依次布置站位。`SH_COOP_PREPSEQ=1` 会把每回合的操作顺序写进 `real.coop.prepSeq`。
- **每个策略一个模型**：`ECON_COOP_NETS=band_bonus=<网络>,band_fund=<网络>,band_amiya=<网络>,band_takecare=<网络>`（注意力网络的导出前缀，每个进程只加载一次）让每个座位用自己策略的模型决策；没列出的策略用 `sh_env` 的主网络参数。
- **队友信息**：做决定的座位能看到另外 3 个座位（按座位 i+1、i+2、i+3）的**快照**：场上和整备区的干员（干员 id、最多 3 件装备、是否在场，最多 24 个）、26 个盟约的层数和是否激活、生命、是否存活、调度中心等级、策略、上场人数。快照只在对局开始（选完策略后）、每回合开始（所有座位的回合开始效果和重算之后）和每回合结束（结算后 / 首领战后）拍下，整备中途不更新，所以看不到别人这一回合整备里做了什么。网络里每个队友的干员按 id 和装备的嵌入取平均，加上其他信息的线性映射，三人相加后经 `tm_proj` 加到全局 token 上；`tm_proj` 初始为 0，所以加了这条通路的模型一开始和原模型完全一样（`SH_TOK=1` 的联合模拟输出多两个文件 `tmu.i16`、`tmf.f16`，单人输出不变）。
- **队友的策略**（`SH_TEAM_BANDS=1`，默认关）：队友信息里每个策略占一格。现有模型只见过前 4 个策略，另外两格的权重还是随机初值，所以默认把用杰西卡、变形者集群的队友的策略格留 0，和没移植的策略一样；从头带着这两个策略训练时再打开，训练、评估和使用要一致。
- **奖励**：每个座位的奖励是它自己打隐藏核心的伤害占隐藏核心总血量的比例，`R = ECON_COOP_RW_SCALE（默认 30）× hcDmg`（没进隐藏核心或已出局为 0）；`real.coop.faDmg` 是最终突袭的同样比例，只作记录。
- **训练**：`ppo_attn.py --coop-nets` 同时训练 4 个模型：都从 `econ-v0.3.0.pt` 出发（加上为 0 的队友通路），每轮用 4 个当前模型打一批联合模拟，每个模型只用自己策略那个座位的轨迹做 PPO 更新（优势按策略各自归一化）。每个策略的检查点和导出在 `<运行目录>/<策略>/`（`state.pt`、`cur`、`log.txt`），每轮每个策略打一行日志。`ECON_CMD_CAND=1` 时只给小贾斯汀的模型加指令的类型行（按 `widen_cmd.py` 的规则复制「刷新」那一行），其他策略不会出现这个候选。
- **主动指令**在 `ECON_CMD_CAND=1` 时作为类型 13 的候选交给模型决定。小贾斯汀的私募基金保留原版编码。其他策略按指令规则列出无目标、干员、商店或地块候选。
- **一致性**：首领配对和联防波次与复刻版逐项对拍（`engine/tests/coop_ref.rs`，参考数据由 `engine/tools/coop_ref.mjs` 用复刻版生成）；Rust 前向和 PyTorch 在带队友信息的步上一致（`export.py --check-run` + `sh_env attn-check`）；单人模式的输出和改动前逐字节相同。
- **队友之间的规则**：下面三项复刻版有、引擎原来没有，现在联合模拟里默认打开，各有一个开关，设为 0 关闭（三项都关就是引擎原来的联合模拟规则）；和复刻版逐步对拍一致（`engine/tests/coop_team_card_*.rs`、`coop_beacon_*.rs`、`coop_item_pool_*.rs`）。
  - `SH_COOP_TEAMCARD`：写着「若存在其他队友则他们也获得」的策略卡发给所有存活的队友，原来只给选卡的人。
  - `SH_COOP_BEACON`：信标销毁的干员，在下一回合开始时送给相应盟约人数最多的队友，原来直接消失。
  - `SH_COOP_ITEMPOOL`：四个人共用一份装备库存，原来每人各有一份。
- **首领战的时限**（2026-12-28 起默认打开，两个开关设为 0 可分别关闭）：打满实机 120 秒后，每秒扣全队 1 点生命，和单人一样。`SH_COOP_LEVELCLOCK`：从 120 秒起扣，原来是 150 秒（复刻版给有 AI 队友的队伍多留 30 秒）。`SH_COOP_BOSSCLOCK`：倒计时按每秒 1.5 倍战斗时间走，原来是 2 倍（由实机记录推算，同单人的 `bossclock`）。两项合起来，开始扣生命前的战斗时间从 300 秒变成 180 秒，所以联合模拟的首领战和隐藏核心通过率不能和改动前的直接比。
- **联防和第 7 回合的时限**（2026-12-29 起默认打开，`SH_COOP_UNITECLOCK=0` 关闭）：联防在第 1–2、3–5、6–13 回合分别是实机 40、60、80 秒，原来和同一回合自己的战场一样长；第 7 回合自己的战场是 70 秒，原来是 85 秒。
- **射击台**：召唤物不能放在射击台上，只有干员可以，单人和联合模拟都一样；原来引擎允许。`SH_TOKEN_PLATFORM=1` 恢复原来的做法。
- **站位**：站位生成器 / 打分器按座位各自运行，和单人一样，它的目标里没有联防。
- **暂不支持**：隐藏核心分支训练（`SH_HC_BRANCH`）、其他难度。

```bash
export ECON_MODE=mode_multi_abyss; source env.sh     # 先 export：`ECON_MODE=… source env.sh` 的临时赋值在 source 结束后失效
engine/target/release/sh_env runs/coop policy 100 1 models/econ-v0.3.0        # 每局在 games.json 里写 4 条（每个座位一条）
ECON_GPU_ROLL=1 ECON_ROLL_TMP=1 ECON_ROLL_RM=1 ECON_SAVE_EVERY=5 python training/econ/full/attn/ppo_attn.py --mode multi_abyss --coop-nets models/econ-v0.3.0.pt runs/ppo_coop4 150 800 14   # 每轮 750 局，每个策略 750 条轨迹
```

### 经济模型与站位生成器轮流训练

一块显卡同时放不下两种训练，所以 `scripts/coop_alt.sh` 让两边轮流：站位生成器一段（默认 3.5 小时，`training/train/gen/rl_gen.py`，新的站位得分，七成是联合模拟局面），然后经济模型一段（默认 3.5 小时，`ppo_attn.py --coop-nets`，每轮 800 局），如此交替。每一段都从自己上一段的检查点继续，并使用对方最新的模型：经济模型用生成器上一段导出的 `final.genrs` 摆站位，生成器用经济模型上一段的 4 个网络打联合模拟对局采集局面和评估。

```bash
scripts/coop_alt.sh start          # 后台运行（默认两边各 6 段）；已有生成器段在跑时先等它结束
scripts/coop_alt.sh status         # 当前在哪一段
scripts/coop_alt.sh stop           # 当前这段保存、导出后结束
python3 training/econ/full/attn/coop_watch.py runs/coop_alt --follow   # 两边的指标合在一起看（side 列：gen / econ）
```

在 Windows 的 PowerShell 里直接看：`wsl -d Ubuntu-24.04 -- bash -lc "cd ~/alpha-ark && python3 training/econ/full/attn/coop_watch.py runs/coop_alt --follow"`。环境设置在 `scripts/coop_env.sh`（WSL 里的 Rust、Node、ROCm 版 PyTorch 虚拟环境 `~/rlq/.venv`，以及正式测试的规则开关）。

### 训练监控与内存

- 每轮对局数据（每局约 12.5 MB，400 局约 5 GB）放在内存盘里：`ECON_ROLL_TMP=1`（放到 `/dev/shm/ppo_<运行名>`）配合 `ECON_ROLL_RM=1`（读进训练进程后立刻删除），磁盘上只留日志和检查点。`ECON_SAVE_EVERY=5` 每 5 轮存一次 `state.pt`。`ECON_GPU_ROLL=1` 让训练进程把对局数据直接读进显存，系统内存里只留内存盘那一份（训练进程本身约 2 GB）。`/dev/shm` 的上限是 WSL 内存的一半（`.wslconfig` 的 `memory`，27 GB 时约 13.5 GB），所以每轮 800 局（约 10 GB，3200 条轨迹）：内存峰值约 16 GB，显存约 10 GB 加网络，都留有余量。
- 实时查看：`python training/econ/full/attn/coop_watch.py <运行目录> --follow`，每 15 秒刷新：当前轮次和阶段，每轮（训练对局 roll 和评估 eval）的首领胜率、隐藏核心到达率和通关率、每局联防次数、联防省下的血，每个策略对隐藏核心的平均伤害（占血池比例和血量），以及每个策略最新一行训练日志。数据来自 `<运行目录>/coop_stats.jsonl`。

## 许可证

- **代码**：GPL-3.0-or-later（见 [LICENSE](LICENSE)）。引擎移植自 GPL-3.0-or-later 的 Stronghold-Protocol，属于其衍生作品。
- **模型权重与报告**：CC BY-NC 4.0。
- **游戏数据**（`data/`、`engine/*.json`、`training/econ/**/*.json` 中由官方数据生成或观测得到的数值）：版权归原权利人，不适用以上许可证，见 [NOTICE.md](NOTICE.md)。

## 致谢

- [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)（sganggs 及贡献者）：本项目的规则、数据格式和战斗模拟都来自这个复刻版。
- [GarrisonFarm](https://github.com/UnknownGlyph/GarrisonFarm)：最早的经济环境和观测编码。

## English

Reinforcement-learning AI for *Stronghold Protocol: Alliance*, a seasonal auto-battler / tower-defence mode of Arknights, built on the
fan remake [Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol). **Unofficial fan work, not affiliated with or endorsed
by Hypergryph or Yostar; non-commercial use only.**

- `engine/`: a Rust re-implementation of the remake's economy rules and combat simulation (`sh_env`), used to generate the ~10,000
  full games per PPO iteration; reproducible game by game.
- `training/`: the attention-based economy policy (PPO), the placement generator (imitation, then RL on real battles), the JS reference
  environment and the formal test protocol.
- Rules: every difference from the remake has a switch (off = the remake). The formal test and training turn them on (all but `solomove`: solo enemies, leaders included, keep the ×1.3 move speed from round 3, harder than the real game): real-game
  enemy scaling, the real game's equipment-row / reward-offer / shop-lock / bench rules, upstream's dev-branch fixes (`SH_COCOON_FIX`,
  `SH_DEV_FIXES`), and fixes for remake bugs upstream has not fixed yet (`SH_REAL_FIXES`: 58 fixes, 25 of them in v0.3.1 and 52 in v0.4.0; ten follow the web remake's dev branch, r120–r128, and are marked `[web rNNN]` in the code; two more are `wflsame`, two 华法琳 of one form facing one operator give one copy of the trait, and `shieldchain`, the attacks and jumps of the hidden 鳍 are ranged even at contact, so 薇薇安娜's melee-only shield does not stop them; the six added after v0.4.0 are `lethhate`, enemies shoot operators before the summons of 莱塔尼亚 at equal taunt, `freezeclock`, an enemy's attack cooldown keeps running while it is frozen, `lurecross`, 圣聆初雪 pulls an enemy to the nearest tile it can reach among her own and the four beside it, `blockrange`, operators of a ranged position hit an enemy they block only inside their attack range, `capround`, traits that raise a layer cap add their percentages and round up once, and `arcspeed`, the shells of 集团军重型火炮 and 变异巨岩蛛 fly at 4 and 12 tiles a second; the others come from the game's data tables, the PC client's resources and recorded real matches; attack, skill and enemy timing from the client's action events and the gun charge: `SH_STRIKE_PROFILE`, `SH_ENEMY_TIMING`, `SH_GUN_*`; `SH_LIVE_LAYERS`: two
  bond-layer traits). The standard build fixes the combat rules on and reads only the move-speed switch (`SH_SOLO_MOVE=0` or `-solomove` keeps the ×1.3); the other switches work in a build with `--features audit-switches`. Changes without a switch: the default rule fixes and the seven added skill choices of PR #21 (`engine/CALIBRATION.md`; its opt-in timing profile for ordinary battles is `SH_CALIBRATION=full`, off in training and the formal test), and five older ones: death-spawn children appear one by one with their own delay, co-op assist timeouts count the entrants still in the queue, and three layer-trait / resistance fixes from the client's buff templates (enemy-killed-in-range traits use the base attack range, 周围八格 stun / sleep traits count an enemy on the carrier's tile, resistance shortens only the statuses the client marks as resistable).
- v0.4.0 (econ-v0.4.0 + placement-v0.3.0 + the two layer tables), 10,000 games a side, greedy, the same seeds for both nets, both with placement-v0.3.0, ± = 95%. Solo 规程 20 at the real game's enemy speed (`SH_REAL_FIXES=all`, easier than the formal test's default ×1.3, so not comparable with the v0.3.2 numbers below): mean hidden-core clear rate 98.0% against v0.3.2's 98.9% (−0.92 ± 0.28), Final Assault wins 98.9% / 99.4%: **slightly below v0.3.2 in solo**. The economy net has 6 attention layers instead of 3 (about 1.78 M parameters); no gain from the added layers was measured. Co-op 终极模拟: **the net plays one seat (复奏), its three teammates are rule bots** (not in this repository). Under the real game's rules (more than 1,200 team layers to enter the Hidden Core, leader HP by living players; the engine's default), Hidden Core cleared / Final Assault won: four rule bots 0% (0 of 10,000) / 0.6 ± 0.2%, v0.3.2 with three rule bots 59.5 ± 1.0% / 90.9 ± 0.6%, v0.4.0 with three rule bots 71.4 ± 0.9% / 92.3 ± 0.5% (against v0.3.2 +11.9 ± 1.1 / +1.4 ± 0.7), with the trial on for the net's seat 74.5 ± 0.9% / 94.6 ± 0.4%, with the search instead 83.0 ± 0.7% / 98.2 ± 0.3%. These bots rehearse no battles; with six rehearsals a prep (random strategies), four of them reach 1 of 10,000 / 5.0 ± 0.4%. Since these runs summons may no longer stand on a 射击台, which changes about one solo game in 200 (`SH_TOKEN_PLATFORM=1`: as measured).
- v0.3.2 results (econ-v0.3.2, the economy net trained 77 more iterations of 10,000 games on this engine, + placement-v0.2.0, release assets) on solo difficulty 20 (规程 20), 10,000 games, with those rules and the 投机骰子 ban: 98.1% mean hidden-core clear rate over all six cores and all games, 1.1% eliminated before the Final Assault, 98.7% Final Assault wins; paired against v0.3.1 on the same games +0.38 ± 0.35 points (95%). v0.3.1 with the same rules: 97.7% mean, 1.2% eliminated before the Final Assault, 98.6% Final Assault wins (97.9% under PR #12's rules; PR #13's timing rules cost −0.23 ± 0.15 points, paired; this version's layer-trait and resistance fixes change it by +0.03 ± 0.04). Under the rules of the v0.3.1 release (25 combat fixes), same seeds: v0.3.1 98.5%, v0.3.0 (econ-v0.3.0 + placement-v0.1.0) 96.0% (96.6% under the rules of its own release). The gain comes from the new placement generator: with placement-v0.2.0 the two economy nets do not differ measurably (1,000 paired games, −0.2 ± 0.4 points). Skills are fixed by hand
  per operator; only the 复奏 strategy was trained.
- On the unmodified web remake (upstream dev 7c8cb5db, its own rules: enemy HP / ATK as in the real game, no move-speed bonus, none of the engine fixes above), 1,000 games with v0.3.1: 0.2% eliminated before the Final Assault, 99.7% Final Assault wins, 98.8% of games clear their own hidden core (95% CI 97.9–99.3%), with placement-v0.2.0's greedy layout and no fielded summons. To reproduce: `scripts/fetch_upstream.sh --dev` (upstream dev 7c8cb5db, unmodified), put econ-v0.3.1 (+ .json) and placement-v0.2.0.pt in `models/`, then
  `SH_MAP_FEAT=1 STOP_GEN=1 bash training/demo/upeval.sh models/econ-v0.3.1 v0.3.1 1000 9700000 8` (needs Node.js 22+ and uv; results and `stats.md` in `runs/upeval/v0.3.1/`).
- The v0.3.2 and older results were measured on the engine of the v0.3.2 release; the Tombstone fix (PR #19), the ten rules that follow the web remake (r120–r128), the rule fixes of PR #21, `wflsame` and `shieldchain` came later; the v0.4.0 runs include them. The six rules added after v0.4.0 (`lethhate`, `freezeclock`, `lurecross`, `blockrange`, `capround`, `arcspeed`) are in none of these results.
- v0.3.0, v0.3.1 and v0.3.2 read map inputs and must run with `SH_MAP_FEAT=1`; v0.2.0 and older must run without it. The web-remake result is v0.3.1's; v0.3.2 has not been run there with placement-v0.2.0.
- `env.sh` keeps the release ban on equipping 投机骰子. Set `SH_EQUIP_BAN=` to consume the die and choose one of three
  commands. The opening strategy persists. Use `ECON_CMD_CAND=1` for active commands. For solo training with a fixed
  strategy, one core or a list of banned bonds, see [the training examples](engine/STRATEGIES.md).
- Co-op (联合模拟, 终极模拟 only): `ECON_MODE=mode_multi_abyss` runs a 4-seat match (`engine/src/coop.rs`, ported from
  the remake's 0.4.1 co-op: band draft with one skip, shared pools, 6-card SP draft, 联防, paired boss fields on one pool and the team LP,
  the co-op hidden-core gate), writing one games[] entry per seat. Enemy strength follows the official 终极模拟 buffs after the balance patch of
  2026-12-23 (`training/econ/full/enemy_buffs_multi_abyss.json`: HP ×1.20 … ×13.34 and ATK ×1.10 … ×2.15 from R1 to R15, attack speed +5 / +10 / +15
  from R1 / R3 / R11, move speed ×1.15 from R3, leader fights included, the shared leader pool unchanged); the list before the patch is
  `enemy_buffs_multi_abyss_1212.json`. Solo is unchanged. The default draft still uses 复奏, 阿米娅, 华法琳 and 小贾斯汀.
  `ECON_COOP_BANDS` assigns specific seats. Blank seats draw from the default four unless `ECON_COOP_DRAFT` lists
  others (`all` includes every strategy available in the mode). The teammate input retains its six original slots.
  It only shows 杰西卡 (`band_jesica`) and 变形者集群 (`band_damaztic`) with
  `SH_TEAM_BANDS=1`. The four seats' prep decisions interleave one at a time (order reshuffled every cycle), so a buy leaves the
  shared pool before the next seat's next decision. On by default, =0 turns each off: `SH_COOP_TEAMCARD` (a team card reaches every living
  seat), `SH_COOP_BEACON` (信标 sends the operator it destroys to a teammate), `SH_COOP_ITEMPOOL` (one equipment stock for the four
  seats), `SH_COOP_LEVELCLOCK` (a leader fight costs the team 1 LP a second after 120 s as in the real game, not 150 s), `SH_COOP_BOSSCLOCK` (its clock runs at 1.5 game seconds per real second as in solo, not 2; both since 2026-12-28), `SH_COOP_UNITECLOCK` (联防 ends after 40 / 60 / 80 real seconds in rounds 1–2 / 3–5 / 6–13 and round 7's own field after 70, since 2026-12-29). Summons may not stand on a 射击台, solo and co-op (`SH_TOKEN_PLATFORM=1`: as before). One net per strategy: `ECON_COOP_NETS=band_bonus=<net>,band_fund=<net>,…`. Each seat
  sees its three teammates as snapshotted at the match start, every round start and every round end (never mid-prep): operators on the board
  and in hand (id, items, on board), the 26 bonds' layers and active state, LP, alive, shop level, band, deploy count — a pathway into the
  global token whose output projection starts at zero (co-op `SH_TOK=1` runs add `tmu.i16` / `tmf.f16`). Reward per seat: 30 ×
  (its own damage to the Hidden Core ÷ the core's HP) (`ECON_COOP_RW_SCALE`). Training: `ppo_attn.py --mode multi_abyss --coop-nets
  models/econ-v0.3.0.pt runs/ppo_coop4 150 750 44` trains the four nets at once, each on its own band's seats (per-band checkpoints in
  `<run>/<band>/`).
- Quick start: `scripts/fetch_upstream.sh`, `cargo build --release --bin sh_env` in `engine/`, put the v0.4.0 release assets (economy net, placement-v0.3.0, the two layer tables) in `models/`, then
  `RUNS=A bash training/econ/full/formal/formal_test.sh models/econ-v0.4.0 v0.4.0 10000`. Older economy nets need their placement model named: `GENRS=$PWD/models/placement-v0.2.0.genrs SH_MAP_FEAT=1` for v0.3.1 and v0.3.2, `placement-v0.1.0.genrs` before them.
- Economy nets with the layer-plan and swap inputs (econ-v0.4.0 on; `"lay"` / `"swap"` in the .json): at the end of a prep the net may swap bench operators in (`ECON_SWAP`) and picks one of up to five layouts that
  bring different bonds their layers (`ECON_LAYOUT_CHOICE`), laid out by the placement model (`ECON_LAYOUT_PLACE`). They need a placement model with the header `SHGENRS5`, which reads the
  ways the enemies really take (placement-v0.3.0, for leader and normal rounds alike), and a layer table (solo and co-op have their own). `formal_test.sh` sets every switch by itself; for `sh_env`, `source scripts/plan_env.sh "$ECON_GEN_RS" "$LAYER_TAB"` after `env.sh`. Nets up to econ-v0.3.2 need none of it.
  Optional, off by default: `ECON_LAYOUT_TRIAL=10:1:0.1` tries the final layout of a normal round in a battle of its own and, when it loses LP or layers, up to ten small changes of it
  (10000 matches each: solo six-core mean 98.0 → 98.8%, co-op Hidden Core by the real game's rules with three rule bots 71.4 → 74.5%).
  Also optional and off by default, stronger and far slower: `ECON_LAYOUT_SEARCH=80:3:6:16:4` improves the layout of a normal round by several hundred battles, `ECON_BOSS_SEARCH=32:3:6:12` that of a co-op leader round
  (10000 co-op matches by the real game's rules, three rule bots as teammates, only the net's seat searching: Hidden Core 71.4 → 83.0%; solo not measured). Front ends: `sh_env prepfin <net> <placement>
  <table>` takes the seat's state as one JSON line and answers with the swaps and the final layout ([`engine/FRONTEND.md`](engine/FRONTEND.md): what a front end has to change and how to check it, in Chinese; [`engine/PREPFIN.md`](engine/PREPFIN.md): the fields). With `wflsame` on, a second
  华法琳 of one form is now linked to another operator, so a few matches of older nets differ from before.
- Licences: code GPL-3.0-or-later (a derivative of the GPL remake); model weights and reports CC BY-NC 4.0; game data belongs to its
  rights holders and is not covered by either licence.

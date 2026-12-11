# Stronghold AI · 卫戍协议 AI

《明日方舟》季节性玩法「卫戍协议：盟约」的强化学习 AI，基于同人复刻版
[Stronghold-Protocol](https://github.com/sganggs/Stronghold-Protocol)。仓库包含两部分：

1. **游戏引擎**（`engine/`）：用 Rust 重写的复刻版规则与战斗模拟，用于训练时快速生成对局。
2. **训练代码与结果**（`training/`、`docs/`、Releases）：注意力经济模型（PPO）、站位生成器、正式测试流程，以及训练好的模型。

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
| `training/` | 训练与评估。`econ/full/attn/` 是注意力经济模型与 PPO 训练；`train/gen/` 是站位生成器（先模仿学习，再用真实战斗做强化学习）；`econ/full/formal/` 是正式测试；`econ/full/*.mjs` 是 JS 参考环境。开发时的名字是 stronghold-rl，代码注释里出现这两个名字时分别指 `engine/` 和 `training/`。 |
| `data/` | 生成好的运行数据（战斗模拟数据、装备配置、自选池），以及对上游复刻版的补丁和固定版本（`upstream.env`）。 |
| `scripts/` | `fetch_upstream.sh`：把上游复刻版拉到 `third_party/` 并打补丁。 |
| `env.sh` | 训练和评估用的对局设置（真实战斗、实机敌人增益、自选只开放 5 阶等）。 |

## 引擎

- **用途**：PPO 每轮要打 1 万局完整对局（15 回合、真实战斗、站位生成器排兵、隐藏核心六个分支），JS 复刻版太慢，所以把对局逻辑和战斗模拟移植成 Rust。
- **速度**：一组正式测试（1000 局，每局到隐藏核心回合时再分出 5 个分支打完）在 10 线程的 Mac Studio 上约 150 秒，在 120 线程的服务器上约 25 秒。
- **一致性**：经济规则与 JS 参考环境逐步对照（`engine/tools/` 里的对照工具）；同一个种子、同一个网络，结果逐局可复现，Linux 与 macOS 上的正式测试结果完全相同。
- **难度**：`SH_ENEMY_BUFFS` 按实机「规程 20」每回合的敌人增益设置敌人属性（`training/econ/full/enemy_buffs_single20.json`），复刻版原表在第 13 回合的敌人血量只有实机的约 39%。

## 与复刻版的差异

### 对复刻版的修改

这些改动以补丁形式放在 `data/sp-code.patch` 和 `data/sp-data.patch`，由 `scripts/fetch_upstream.sh` 打到上游的固定版本上。

**战斗 bug 修复**

- **遥 S2「幽隙栖萤」**：自身回血不再触发"治疗 → 伤害 → 吸血"的连锁。原来汲取者之喙 / 之镰的吸血会被反复结算。
- **规程「天马之耀」**：附加攻击不再追加真实伤害，和盟约的天马、伊比利亚骨刺刀一致。原来它和【奥术】的追加攻击会互相触发，直到触发深度上限才停下。
- **空弦 S2「箭矢·追猎」**：箭矢伤害按释放技能时缓存的攻击力结算（PRTS 备注：弹射弹道始终采用缓存攻击力），不再吃"空中"的 ×1.1，也不再触发伤害来源计算。

**新增内容**

- **规程·序列Ⅰ 12-02 调整**（`act3autochess@V3_1_1`）：数据取自官方数据表，加上版本注册、新干员镜匠和截云的技能、诗怀雅 S2，以及若干数据细节（如乌萨斯突击者队长的阻挡）。
- **狂躁元素损伤**（镜匠需要）：按 PRTS 记载的官方数值实现。
- **莫菲丝的自选技能组**：特质、两个天赋、三个技能和召唤物。
- **回归测试**：V3_1_1 的 256 个场景，包括 14 局机器人对局。

### 训练环境与复刻版默认规则的不同

下面每一项都有开关，关掉就和复刻版一致。

| 开关 | 内容 |
|---|---|
| `SH_ENEMY_BUFFS` | **实机敌人强度**：按实机每回合下发的增益计算敌人属性，系数见下表。复刻版「规程 20」的原表弱得多。 |
| `ECON_OFFER_WAIT` | 整备区满时，奖励三选一不再直接丢掉，而是保留到休整期结束，等腾出位置再领，和游戏一致。 |
| `ECON_NO_ITEM_SELL` | 去掉经济环境里"卖装备"这个游戏里没有的操作。 |
| `ECON_DIY_TIERS` | 选择自编只开放 5 阶。 |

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

### 一致性

把规则和战斗移植到 Rust 时，与 JS 参考实现逐步对照，除上面的修复外没有发现复刻版本身的错误；对照用的对局两边逐局一致。

## 结果

模型 v0.1.0（见 Releases）：经济模型加站位生成器，实机敌人强度。正式测试规则见 [`training/econ/full/formal/README.md`](training/econ/full/formal/README.md)：贪心决策，固定种子，每局到隐藏核心回合时 6 个隐藏核心都打；下表每组 10000 局，标准误约 0.2–0.3 个点。

| | A 自然禁用 · 模型选组 | C 关键副盟约多禁 · 模型选组 |
|---|---|---|
| 6 个隐藏核心平均通过率（全部对局） | 95.1% | 93.6% |
| 突袭前阵亡 | 2.1% | 2.9% |
| 打到隐藏核心后，6 个全清 | 91.4% | 88.6% |
| 茧（最难的隐藏核心），打到后 | 92.2% | 89.6% |

### 训练范围

- **技能是人工指定的**：每个干员固定一个技能和一个模组（`data/loadout_v3_1_1.json`），模型不选技能。
- **策略只训练了「复奏」**：其他策略模型没有见过，直接使用效果没有保证。
- **选择自编**：自选池只有莫菲丝和赤刃明霄陈，只开放 5 阶。

## 快速开始

需要 Rust（stable）、Node.js 22+、Python 3.12（numpy；训练还需要 PyTorch）。

```bash
scripts/fetch_upstream.sh                  # 上游复刻版 → third_party/，并打上 data/ 里的补丁
(cd engine && cargo build --release --bin sh_env)
# 从 Releases 下载 econ-v0.1.0、econ-v0.1.0.json、placement-v0.1.0.genrs 到 models/
RUNS="A C" bash training/econ/full/formal/formal_test.sh models/econ-v0.1.0 v0.1.0   # 结果在 runs/formal/v0.1.0/
```

JS 参考环境（`training/econ/env.mjs`、`econ/full/env_full.mjs`、`engine/tools/jsref.mjs`）还依赖 [GarrisonFarm](https://github.com/UnknownGlyph/GarrisonFarm) 的 `garrison_sim`：它没有许可证文件，所以不随本仓库分发，用 `scripts/fetch_upstream.sh --garrisonfarm` 从原仓库拉取。`sh_env` 和正式测试不需要它。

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
- Results above: model v0.1.0 (release assets), formal test groups A and C, 10,000 games each, real-game enemy scaling (per-round
  HP / ATK multipliers in the table above). Skills are fixed by hand per operator; only the 复奏 strategy was trained.
- Quick start: `scripts/fetch_upstream.sh`, `cargo build --release --bin sh_env` in `engine/`, put the v0.1.0 release assets in `models/`, then
  `RUNS="A C" bash training/econ/full/formal/formal_test.sh models/econ-v0.1.0 v0.1.0`.
- Licences: code GPL-3.0-or-later (a derivative of the GPL remake); model weights and reports CC BY-NC 4.0; game data belongs to its
  rights holders and is not covered by either licence.

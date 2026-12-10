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

## 结果

正式测试的规则见 [`training/econ/full/formal/README.md`](training/econ/full/formal/README.md)：三组各 1000 局，贪心决策，固定种子，每局到隐藏核心回合时 6 个隐藏核心都打。

| | A 自然禁用 · 模型选组 | B 关键盟约多禁 · 固定第一组 | C 副盟约多禁 · 模型选组 |
|---|---|---|---|
| 6 个隐藏核心平均通过率（全部对局） | 93.6% | 77.8% | 91.1% |
| 突袭前阵亡 | 3.4% | 7.2% | 4.7% |
| 打到隐藏核心后，6 个全清 | 91.3% | 55.5% | 85.7% |
| 茧（最难的隐藏核心），打到后 | 92.2% | 57.9% | 87.1% |

模型：经济模型 T5 第 481 轮，站位生成器 t2g2；实机敌人增益。在突袭和隐藏核心战前，从生成器的 32 个候选站位里用真实战斗挑选，B 组平均通过率还能再高 4.3 ± 0.4 个点（`FORMAL_GEN_SEARCH=32:4`）。

模型权重会放在 Releases，每个模型附训练设置和正式测试成绩。

## 快速开始

需要 Rust（stable）、Node.js 22+、Python 3.12（numpy；训练还需要 PyTorch）。

```bash
scripts/fetch_upstream.sh                  # 上游复刻版 → third_party/，并打上 data/ 里的补丁
(cd engine && cargo build --release --bin sh_env)
# 从 Releases 下载模型到 models/（例如 t5i481、t5i481.json、t2g2.genrs）
RUNS="A B C" bash training/econ/full/formal/formal_test.sh models/t5i481 t5i481   # 结果在 runs/formal/t5i481/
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
- Results above (formal test, real-game enemy scaling); weights will be published as release assets.
- Quick start: `scripts/fetch_upstream.sh`, `cargo build --release --bin sh_env` in `engine/`, put the released models in `models/`, then
  `RUNS="A B C" bash training/econ/full/formal/formal_test.sh models/<net> <tag>`.
- Licences: code GPL-3.0-or-later (a derivative of the GPL remake); model weights and reports CC BY-NC 4.0; game data belongs to its
  rights holders and is not covered by either licence.

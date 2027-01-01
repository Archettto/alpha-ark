# 单人策略与指定禁用盟约

单人规程 20 可用 60 种开局策略。联合模拟另有信仰搅拌机（`band_protect`）。具体名单按当前模式的数据过滤，[策略 ID 与名称](src/env.rs) 见 `PORTED_BANDS`。默认单人仍用复奏，联合模拟未指定策略时仍从原来的四种中抽取。

有关新观测、固定残局和推理连接，见[训练输入和固定残局](TRAINING_SCENARIOS.md)。

## 用现有单人 PPO 训练

按[快速开始](../README.md#快速开始)准备游戏数据、引擎与站位生成器。训练使用PyTorch 训练检查点，如 `models/econ-v0.3.2.pt`。以下命令从仓库根目录启动，示例输出目录应为空，以免从旧进度续训。

```bash
source env.sh
export ECON_SH_ENV="$SH_BIN" SH_MAP_FEAT=1 ECON_CMD_CAND=1
export ECON_NO_ITEM_SELL=1 ECON_OFFER_WAIT=1 SH_ITEM_ROW=1 ECON_ITEM_DESTROY=0
export ECON_OFFER_FEAT=1 ECON_MERGE_FEAT=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1
export ECON_BAND=band_gain SH_ONLY_CORE=叙拉古 SH_EQUIP_BAN=
ECON_EPOCHS=1 ECON_EVAL_GAMES=4 python training/econ/full/attn/ppo_attn.py \
    models/econ-v0.3.2.pt runs/solo-gain 1 4 2
```

这里用铃兰、只保留叙拉古这个核心，允许装备投机骰子。最后三个参数依次是更新轮数、每轮采样局数和并行数。用 `ECON_BAND=band_random` 训练“追随者们”，用 `band_bond` 训练贾维。更换环境或策略时另选输出目录。示例只检查训练链路，几局训练无法衡量策略水平。

## 选择禁用规则

| 变量 | 效果 |
| --- | --- |
| 全部不设 | 沿用模式抽签、核心组选择和原训练选项 |
| `SH_ONLY_CORE=叙拉古` | 只禁其余九个核心，所有模式允许的小盟约都开放 |
| `SH_BOND_BANS=莱塔尼亚,萨尔贡,精准` | 只禁列出的盟约，允许中文名和 ID 混用 |
| `SH_BOND_BANS=none` | 不追加任何禁用，仍遵守模式固定禁用 |
| `SH_CURRICULUM=/path/to/course.json` | 按种子轮换策略和禁用规则 |

这三个变量互斥。指定禁用时跳过随机补禁和核心组决策，重新计算卡池、盟约激活和加层资格。双核心干员只要还有一个有效核心即可保留，其他小盟约不能让失去全部核心的干员重新入池。未指定禁用的课程行保留正常抽签。

在上面的环境中切换为混合训练，可以先保存下列文件到 `runs/course.json`。每行对应一种开局，用种子对行数取余选择，重复行可以增加抽样占比。`bans` 为空数组表示不追加禁用。

```json
[
  {"band":"band_random","bans":["lethaniaShip","sargonShip","精准"]},
  {"band":"band_gain","onlyCore":"siracusaShip"},
  {"band":"band_bond","bans":[]},
  {"band":"band_bonus"}
]
```

```bash
unset SH_ONLY_CORE SH_BOND_BANS
export SH_CURRICULUM="$PWD/runs/course.json"
ECON_EPOCHS=1 ECON_EVAL_GAMES=4 python training/econ/full/attn/ppo_attn.py \
    models/econ-v0.3.2.pt runs/solo-mix 1 4 2
```

训练和评估都继承当前课程。评估常规对局时清除这三个变量，再指定要评估的开局策略。联合模拟不接受这套单人禁用参数。

## 指令、换指令与旧权重

- `ECON_CMD_CAND=1` 开启主动指令，模型需支持动作类型 13。干员、商店目标使用现有 token 指针，地块使用行列特征。小贾斯汀「私募基金」继续使用原版的动作、费用和空特征。判断依据是当下的指令，所以骰子换入的私募基金也走相同路径。
- `env.sh` 延续发布版的禁装设置。设 `SH_EQUIP_BAN=` 可开放骰子。装备后必须三选一。“追随者们”在每次休整期二选一。选择沿用类型 10，优先于商店和待领奖励，未选完不能结束休整。原策略和初始生命保留，已使用过的指令按效果 ID 保存费用、次数及冷却。
- [PRTS 策略报告](https://prts.wiki/w/卫戍协议·规程/PRTS盟约记录/策略报告) 说明了“追随者们”保留原策略、跳过未解锁的空指令以及部分升级后可以同回合再使用。骰子按复刻版的当前解锁等级生成候选。各指令实际掉率和所有叠加情形仍需实机验证。
- `SH_STRATEGY_V3=1` 用于采样检查。它也会开启主动指令，并额外写出每步的 `strategy.jsonl`，包括开局策略、当前效果、使用记录、禁用、候选目标和所选索引。常规 PPO 可关闭这一项节省磁盘。此文件不会自动进入旧模型。旧模型可在现有输入宽度上更新，无法直接读取文件中的完整指令历史和被动状态。
- 无权重时可在该开关下把 `sh_env` 的网络参数设为 `uniform`，贪心参数设为 0，用于单人均匀采样检查。联合模拟的 `--coop-nets` 仍按原四个模型训练，队友策略特征维持原映射。

### 同类属性加成

[PRTS 的属性基本公式](https://prts.wiki/w/游戏数据基础#属性基本公式)把「直接乘算」各项先相加，合并后再乘基础面板。「最终乘算」逐项相乘。[策略报告](https://prts.wiki/w/卫戍协议·规程/PRTS盟约记录/策略报告)明确给出了阿米娅的类别。罗素条目只列每名精锐的加成，当前沿用[复刻版统御号令](https://github.com/zhewang448/Stronghold-Protocol/blob/main/server/sim/content/bands/battle.js)的同类叠加方式。

例如已有 +50% 同类攻击和生命加成，五种激活盟约的阿米娅再加 40%，合计为 1.90 倍。场上有三名精锐时，罗素让每名精锐再加 30%，合计为 1.80 倍，普通干员保持 1.50 倍。这是两个分开的测试场景。

## 检查

```bash
source env.sh
unset SH_STRATEGY_V3
export ECON_CMD_CAND=1
(cd engine && cargo test --lib --test cmd_cand_on --test cmd_cand_off \
    --test command_stacking --test prep_grant_bands --test coop_prep_grant_bands --test coop_fair)
```

测试需要可读取的 V3_1_1 游戏数据。检查输出里有 `command::strategy_tests`，可以加 `-- --nocapture` 查看 `COMMAND_CHECK` 和 `DICE_CHECK` 的计数。`cmd_cand_off` 检查默认关闭指令时的行为，运行前应取消 `SH_STRATEGY_V3`。

在上面的单人 PPO 环境中，把 `BASE_BIN` 指向改动前的 `sh_env`，用同一导出权重对照原六种策略。脚本对两边都禁装骰子，比较实际候选、token、动作、网络输出和逐轮生命记录，遇到不一致就报告差异。默认每策略 8 局，可用 `--games` 调整。临时目录在当前工作目录中，按策略逐批释放。

```bash
SH_CORE_CHOICE=model python engine/tools/compare_strategies.py \
    "$BASE_BIN" "$SH_BIN" models/econ-v0.3.2 --games 64 --jobs 4
```

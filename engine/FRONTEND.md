# 前端适配说明

写给用这个引擎和模型操作实机、或做对局助手的前端开发者。说明从 econ-v0.3.2 换到 econ-v0.4.0（带叠层方案和换人输入）要改什么、怎么确认改对了。

判断模型属于哪一种：打开经济模型的 `.json`，有 `"lay"` 和 `"swap"` 就是新的，按本文适配；没有就是 v0.3.2 及更早的，原来的用法不变。

## 最少要做的事

1. 把引擎更新到和模型一起发布的版本。自己维护引擎分支的，要合并这一版：旧引擎没有这些输入，也不能加载 `SHGENRS5` 的站位模型。
2. 换上新文件：`econ-v0.4.0` 和它的 `.json`、站位模型 `placement-v0.3.0.genrs`、两张叠层表。
3. 经济决策照旧逐步问模型，但输入有五处变化（见「经济决策」）。用引擎生成输入和推理的，设好开关就行；自己做推理的，要改模型结构。
4. 模型选择「结束」以后，不再自己调用站位，改成把整个状态交给 `sh_env prepfin`，拿回换人和最终布置。
5. 按「怎么确认接对了」走一遍。

只换文件不改代码是不行的：自己推理的会加载失败，用引擎推理的输入对不上，也不会换人和选叠层方案。

## 文件

| 文件 | 用在哪里 | 注意 |
|---|---|---|
| `econ-v0.4.0`、`econ-v0.4.0.json` | 所有经济决策，以及整备收尾里的换人和选方案 | 两个文件放在一起，名字只差 `.json` |
| `placement-v0.3.0.genrs` | 摆放干员和召唤物 | 首领回合和普通回合共用这一个文件。旧的 placement-v0.2.0 不能配新的经济模型 |
| `layer-table-solo-v0.4.0.json`（单人）、`layer-table-coop-v0.4.0.json`（联合模拟） | 预测每种布置能叠多少层 | **两种模式各用各的**，拿错了不会报错，只会选错方案 |

都放在 `models/` 下。`env.sh` 里的其他数据和以前一样，它还会按模式把 `$LAYER_TAB` 设成对应的叠层表。联合模拟要在 `source env.sh` 之前 `export ECON_MODE=mode_multi_abyss`。

## 开关

新模型要的开关不用手抄：

- 在 Rust 里：加载任何模型之前调用 `prepfin::setup(经济模型, 站位, 站位, 叠层表)`，中间两个是首领回合和普通回合的站位模型，填同一个。它读 `.json`，把需要的开关和文件设好，环境里已经设过的不改；`prepfin::missing` 会列出还缺什么。
- 在命令行里：`sh_env prepfin` 自己会设；跑对局用 `source scripts/plan_env.sh "$ECON_GEN_RS" "$LAYER_TAB"`（放在 `source env.sh` 之后，前一个变量默认就是 placement-v0.3.0）。

开关只在第一次用到时读一次，所以必须在加载模型和生成候选之前设好。各个开关的含义见 [README](../README.md) 的表。

下面几个是实机规则，v0.3.x 就需要，和新模型无关。经济决策缺了它们，候选会和实机对不上：

```bash
export SH_ITEM_ROW=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1 ECON_OFFER_WAIT=1 ECON_NO_ITEM_SELL=1
```

## 经济决策

流程没有变：每一步列出候选，模型打分，执行分数最高的，直到选中「结束」。每次整备最多 160 步，失败超过 12 次也停。

### 和 v0.3.2 的不同

| 变化 | 开关 | 说明 |
|---|---|---|
| 盟约层数的上限 | `ECON_LAYER_FULL=1` | 盟约那一行的第 3 列（从 0 数）是层数 ÷ 100，原来最多 3.0，现在最多 9.99。队友输入里的层数也一样 |
| 公共池剩余 | `SH_POOL_FEAT=1` | 新增，每个输入行一个数，见下文 |
| 队友 | 无 | 新增，只有联合模拟才有，见「联合模拟的队友」 |
| 不再选「朝向谁」 | `ECON_NO_LINK=1` | 候选类型 11 不再出现，由整备收尾决定。前端里处理这类操作的代码不会再被调用 |
| 换人和选方案 | `ECON_SWAP`、`ECON_LAYOUT_CHOICE` | 新增候选类型 15（换人）和 14（方案），只出现在整备收尾里，`prepfin` 会处理 |

**公共池剩余**：场上、整备区和溢出队列里的每个干员，以及商店里没卖掉的干员，值是（上限 − 队友持有 − 自己持有）÷ 上限，限制在 0 到 1；其他行是 0。按干员的基础形态计，精锐算 3 份。「队友持有」用最近一次快照，单人时为 0。

**朝向关系**：状态里的 `econLinks` 记录谁朝向谁，它也是经济模型的输入。第一回合给空列表；以后每次 `prepfin` 的回答里都有 `links`，原样存下来，作为下一次请求和下一回合经济决策的 `econLinks`。

### 用引擎推理（Rust）

一步决策：

```rust
use stronghold_rs::{diy::ViewGuard, econ::{attn, cands::{Act, EnumExtra}, encode::St, policy, team}, env::Shared, prepfin, prepjson};

// 启动时做一次
prepfin::setup(net, placement, placement, table);        // 必须在加载模型之前
let sh = Shared::load_mode(Some(net), mode);             // "mode_single_20" 或 "mode_multi_abyss"
let model = sh.attn.as_ref().unwrap();
let missing = prepfin::missing(model.has_swap(), model.has_lay());   // 不为空就停下来
let mut work = attn::AttnWork::default();

// 每一步
let _view = ViewGuard::new();                            // 自选干员的数据只在它存在期间有效
let mut g = prepjson::game(&sh, &state)?;                // 状态的字段见「状态要读准什么」
team::set(mates);                                        // 联合模拟：Some(Arc<Team>)；单人：None
let ctx = g.cctx(&sh.tabs);
let phase = g.prep_phase();                              // "econ" / "offer"（奖励三选一）/ "commandDraft"（指令三选一）
let cands = if phase == "offer" { g.enumerate_offer(&sh.tabs, &ctx) }
            else { g.enumerate_econ(&sh.tabs, &sh.gains, &ctx, &EnumExtra { froze, fielded: &fielded, benched: &benched, linked: &[] }) };
let toks = g.tokens(&sh.tabs, &ctx, &us, phase, score, &cands);      // us: St，本次整备的计数
let (logits, _value) = attn::forward_toks(model, &mut work, &toks, &cands);
let k = policy::sample(&logits, &mut || 0.0, true).0;    // true：取分数最高的
```

- `froze`、`fielded`、`benched` 是这次整备里已经冻结过商店、部署过和撤下过的干员 uid。它们让模型不会来回撤换同一个干员。
- `us` 的 `steps` 每做一步加 1，**选中「结束」的那一步也算**；`refreshes`、`buys`、`sells` 只数成功的。每次整备开始时清零。
- `score` 是阵容评分的四个数：`total`、`dmg`、`surv`、`pen`。整备开始时算一次，每次买、卖、上场、撤下、装备或领奖励之后重算：
  `g.score_lineup(&sh.tabs, &sh.score, g.wave.as_ref().or(g.boss_wave.as_ref()).map(|w| w.enemies()).unwrap_or(0.0))`。
- 状态 JSON 里没有奖励和指令的选项，要自己放进 `g.offers`、`g.command_drafts`。

### 自己推理（PyTorch、onnxruntime 等）

模型结构在 `training/econ/full/attn/model.py`。发布的两个文件可以直接读成 PyTorch 模型：

```python
import json, sys
import numpy as np, torch
sys.path.insert(0, "training/econ/full/attn")
from model import AttnNet

def load(path):
    spec = json.load(open(path + ".json"))
    net = AttnNet(d=spec["d"], layers=spec["layers"], heads=spec["heads"], ffn=spec["ffn"], dyn=spec["dyn"],
                  team="team" in spec, pool=bool(spec.get("pool")), lay=bool(spec.get("lay")), swap=bool(spec.get("swap")))
    data, state, at = np.fromfile(path, "<f4"), {}, 0
    for name, shape in spec["tensors"]:
        n = int(np.prod(shape))
        state[name] = torch.from_numpy(data[at:at + n].reshape(shape).copy()); at += n
    assert at == len(data)
    net.load_state_dict(state)
    return net.eval()
```

层数从 3 变成 6，请从 `.json` 读，不要写死。原有的输入和张量都没变，新增的是：

| 输入 | 形状 | 作用 |
|---|---|---|
| `tp` | 每个输入行 1 个数 | 公共池剩余。行向量加上 `tp × pool_emb[行类型]` |
| `tmu`、`tmf` | 3×24×5 整数、3×64 小数 | 队友。加到第 0 行上（`team_vec`） |
| `ly`、`lyk` | 候选数×144、候选数 | 换人和方案的特征。每个候选都有，`lyk` 是 0 到候选数 − 1 |

三个容易出错的地方：

- **单人时不要传全 0 的队友输入，要整个不传。** 传 0 也会加上一个固定的偏移：抽查 524 次单人决策，有 21 次因此选了别的。
- 换人候选的两个指针（上场的干员、下场的干员）走 `swa`、`swb`，不走原来的指针通道；换人和方案的第 0 个候选还要各加一个常数（`swp_b0`、`lay_b0`）。`model.py` 已经写好，照搬结构的才需要注意。
- `model.py` 按输入是否存在走不同的分支。导出 ONNX 时一张图只记下一种情况，所以有没有队友输入、有没有 `ly` 要分别导出。

`prepfin` 自己带推理，不需要你的运行时。只有想让整备收尾也用自己的推理时，才要用 Rust 接口 `prepfin::finish`，把推理函数传给 `Net.logits`。

## 整备收尾

模型选中「结束」后，盘面还要换人、挑叠层方案、摆放。`prepfin` 一次做完：

```bash
source env.sh
engine/target/release/sh_env prepfin models/econ-v0.4.0 models/placement-v0.3.0.genrs "$LAYER_TAB"
```

进程保持打开，一行请求，一行回答。第一行输出里 `ready` 为 `true` 才能用；为 `false` 时 `missing` 写明缺什么。请求和回答的全部字段见 [PREPFIN.md](PREPFIN.md)。

请求（`…` 是状态的字段）：

```json
{"id": 7, "st": {"round": 8, "band": "band_bonus", …}, "us": {"refreshes": 4, "buys": 5, "sells": 5, "steps": 25}, "tm": {…}}
```

回答：

```json
{"id": 7, "swaps": [[118, 57]], "board": [[65, "10,4", "RIGHT", "chess", "chess_char_4_18_a", null], …], "links": [[93, 65]], "check": {"bonds": [], "cap": 0}, "ms": 52, …}
```

拿到回答以后：

1. **先看 `check`**。`bonds` 不是空的，或 `cap` 不是 0，说明状态读错或漏了，不要照着摆。
2. **执行 `swaps`**：每一对是［上场的 uid，下场的 uid］，按顺序做。场上满员时先撤下再上场。
3. **按 `board` 摆放**。它只给最终位置，不给移动顺序；目标格上有别的棋子时，要自己先腾位置。朝向也要核对，叠层和攻击范围都取决于它。
4. **摆召唤物**。从一叠里拿出来的那个会有新的 uid，用编号和最后一列（召唤者的 uid）找到整备区里的那一叠。前端还不能摆召唤物时，请求里给 `"summons": false`。
5. **存下 `links`**，下次请求带回来。
6. 全部确认以后再按「准备就绪」。

**试打（可选）**：请求里加 `"trial": true`，普通回合会先用最终布置模拟一场，掉血或叠层明显不够时，再试最多 10 种小改动（挪一个棋子或转个朝向），换成其中最好的。上场的干员不变，首领回合不试。回答的格式不变，`lc.tr` 里多一份记录。建议打开，它让成绩更好：同样的 10000 局里，单人 6 个隐藏核心的平均通过率从 98.0 % 升到 98.8 %，联合模拟（队友是 3 个规则机器人，按实机规则）的隐藏核心通过率从 71.4 % 升到 74.5 %。细节见 [PREPFIN.md](PREPFIN.md) 的「试打」。

**搜索（可选）**：请求里加 `"search": true`，会用几百场模拟继续改进布置，普通回合和联合模拟的首领回合都有，单人的首领回合没有。它比试打更强，但一次要几秒到二十几秒，CPU 也会占满几个核。10000 局联合模拟（只有模型的座位搜索，另外三个座位是规则机器人，按实机规则）里，隐藏核心通过率从 71.4 % 升到 83.0 %；单人没有测过成绩。

- `"ms"` 是时限（毫秒），按剩下的整备时间给，留出摆放的时间；时间不够时会少试一些布置。4 个线程时，普通回合给 5000，48 次全部搜索完，27 次改了布置（默认的 15000 是 29 次）；首领回合给 10000，24 次都有结果。
- `ECON_SEARCH_THREADS` 是线程数，默认 4。玩家的电脑同时在跑游戏时，不要用满所有的核。
- 联合模拟的首领回合还要给 `"mates"`，即三名队友的干员、装备、朝向和层数。读不到就不给，这一回合不搜索，别的不受影响。
- 摆放之前先看 `search`：有 `error` 时说明模拟失败，`board` 仍然是搜索之前的布置，可以照常用。
- 上面的成绩是引擎自己的对局：没有时限，首领回合看的是全队的结果。接口有时限，首领回合只看自己的伤害，又多了联防的比较，这几处的成绩没有单独测过。

字段、步骤和用时见 [PREPFIN.md](PREPFIN.md) 的「搜索」。

**坐标**是 `"行,列"`，行 9–12，列 2–10，行号越大越靠上，`UP` 是行号增加的方向。联合模拟的首领战两人一场，引擎总是按左半场给位置；自己在右半场时，列换成 20 − 列，`LEFT` 和 `RIGHT` 对调。

**用时**：不试打时一般不到 0.1 秒，我们测到的最长约 0.8 秒；打开试打，一般不到 0.4 秒，单是试打最长 2.2 秒（服务器 CPU，单线程，同时跑几十个进程）。实机整备有倒计时，建议不试打时给 3 秒超时，试打时给 5 秒，搜索时给 `ms` 加 5 秒。超时、报错或 `check` 不为空时，保留现在的布置，或退回原来的站位流程。

## 状态要读准什么

`st` 是自己这个座位的完整状态，全部字段见 `src/prepjson.rs` 开头。除了 `round`，没给的字段都按空、0 或 null 处理，不会报错，所以漏读不容易发现。

下表是逐项去掉某个字段后，最终布置仍和原来完全相同的比例（360 次联合模拟整备、400 次单人整备；标 * 的单人是 200 次）。数字越低，读错的代价越大。

| 字段 | 内容 | 联合模拟 | 单人 |
|---|---|---|---|
| `stage` | 地图 | 0 % | 0 % |
| `picks`［本回合］ | 本回合的敌人编号：`normal`、`elite`、`key`（特殊敌人） | 7.8 % | 8.8 % |
| `layers` | 各盟约的层数 | 53.9 % | 47.2 % |
| `shop.level` | 商店等级 | 62.5 % | 62.5 %* |
| 棋子的 `it` | 身上的装备 | 68.3 % | 68.0 %* |
| `lp` | 生命值 | 74.2 % | 78.8 % |
| 棋子的 `o` | 召唤物是谁的 | 83.1 % | 72.0 % |
| 棋子的 `br` | 获得这个干员的回合 | 88.6 % | 89.8 % |
| `us` | 本次整备的计数 | 95.0 % | 94.5 % |
| `tm` | 队友 | 95.6 % | – |
| `disabled` | 本局禁用的盟约 | 95.6 % | 94.0 % |
| `shop.slots` | 商店里的商品 | 96.4 % | 95.0 %* |
| 棋子的 `d` | 现在的朝向 | 96.9 % | 95.2 % |
| `econLinks` | 上次回答的 `links` | 96.9 % | 96.2 % |
| 棋子的 `n` | 一叠召唤物的个数 | 97.2 % | 94.0 % |
| `temp` | 装备栏和溢出队列 | 97.2 % | 99.5 % |
| `diy` | 带进来的自选干员 | 97.5 % | 98.2 % |
| `bounties` | 悬赏 | 97.8 % | 97.8 % |
| `shop.upgradePrice` | 升级价格 | 98.6 % | 98.0 %* |
| `banned` | 禁用的干员 | 99.2 % | 98.8 % |
| `capBonus`、`capMin` | 部署上限的加成和下限 | 99.7 % | 99.8 % |

去掉后没有变化（`counters` 在 400 次里变了 1 次）、可以先不管的：`funds`、`pendingFunds`、`uidSeq`、`stats`、`effects`、`counters`、`rc`、`pool`、`sc`、`command`、`staticOff`、`bondCountBonus`、`typeSlots`、`factions`、其他回合的 `picks`、棋子的 `meta`。这只是对整备收尾而言：`funds`、`pool` 等在经济决策里仍然有用。

几点说明：

- `hand` 是整备区，最多 10 格；`temp` 前 5 格是装备栏，后面是溢出队列。
- `picks` 的下标就是回合数，第 0 项给 `null`。
- 首领回合要给 `"boss": true` 和 `bossId`。第 14 回合是最终攻势；第 15 回合是隐藏核心，再加 `"hidden": true` 和 `hiddenBossId`。联合模拟两人一场时加 `"pair": true`。
- `uid` 由前端自己编，同一个棋子整局不变、互不重复即可。装备和一叠召唤物也各要一个。
- 每次都把屏幕上的盟约人数、层数和部署上限填进 `bonds`、`cap`。它们不参与计算，只用来核对，是发现漏读最便宜的办法。

`rng` 不用给。少了它，几个格子同样好时可能选另一个，布置有 5–10 % 会和引擎自己的对局不同，但上场的干员相同。

打开试打时，上表的结论不变。只有四处略有不同：`counters`、`rc` 和棋子的 `meta` 也会影响结果，不过都只有 1 % 左右；`seed` 决定试打用的随机数，实机没有这个数，一局里固定给同一个就行，不给按 0 算（和引擎自己的对局相比，布置不同的比例从 10 % 左右升到 18 % 左右，这是正常的）。

搜索时每个字段的影响没有逐项量过。它按 `st` 模拟整场战斗，状态读错，布置就会朝错的方向改；`seed` 同样固定给一个就行。

## 联合模拟的队友

三名队友按座位顺序排：自己的下一位、再下一位、再下一位。**只在三个时刻更新**：开局选完策略后、每回合开始、每回合结束。整备途中看到队友改了什么，也不要写进去，引擎的对局里模型看不到这些。

`tm` 的四项：

- `u`：3 × 24 × 5 = 360 个整数。每名队友最多 24 个干员，先场上（行号大的在前，同一行列号小的在前）再整备区，每个 5 个数：干员词表编号、三件装备的词表编号（没有为 0）、是否在场（1 / 0）。空位全 0。
- `f`：3 × 64 = 192 个小数。
  - 0–51：26 个盟约各两个数，层数 ÷ 100（最多 9.99）和是否激活（1 / 0）。盟约的顺序是 `src/econ/cands.rs` 的 `BONDS`。
  - 52–55：生命 ÷ 40、是否存活、商店等级 ÷ 6、部署人数 ÷ 10。
  - 56–59：策略是不是复奏、阿米娅、华法琳、小贾斯汀，是的那一位填 1。其他策略全填 0。60–63 固定为 0。
- `held`：`[[干员基础编号, 份数], …]`，三人合计，精锐算 3 份。
- `items`：`[[装备基础编号, 份数], …]`，三人合计，进阶装备算 2 份。四个座位共用一份装备库存。

词表编号是 `training/econ/versions/v3_1_1/full/vocab.json` 里 `chess`、`items` 的下标加 1。已经出局的队友：存活填 0，不列干员。在 Rust 里可以用 `econ::team::snap` 和 `assemble` 生成。

读不到队友时可以整个不给 `tm`，能跑，但模型会少掉队友的信息，不保证水平。

## 实机和引擎不同的地方

- **装备已满**：干员的装备位满了，引擎会替换最早装上的那一件；实机让玩家自己选。前端应当选最早装上的那件，否则状态会和模型以为的不一样。
- **投机骰子**（`chess_item_5_06`）：`env.sh` 默认不给它的装备候选，模型不会去用它，前端跳过即可。
- **射击台**：召唤物不能放在射击台上，只有干员可以。引擎已经按这个规则处理，`board` 里不会出现。
- **技能和模组**：引擎按 `data/loadout_v3_1_1.json` 固定每个干员的技能和模组。实机带了别的，评估就不准。
- **联合模拟的时限**：首领战打满 120 秒后每秒扣全队 1 点生命；联防第 1–2、3–5、6–13 回合的时限是 40、60、80 秒，第 7 回合自己的战场是 70 秒。引擎现在按这些数模拟，前端不用传，做倒计时提示时可以用。

## 怎么确认接对了

**1. 引擎和文件**。先让引擎自己打几局，同时记下每次整备的请求和结果：

```bash
export ECON_MODE=mode_multi_abyss        # 单人改成 mode_single_20
source env.sh
source scripts/plan_env.sh "$ECON_GEN_RS" "$LAYER_TAB"
export SH_ITEM_ROW=1 SH_NO_AUTOSELL=1 SH_OFFER_LOCK=1 ECON_OFFER_WAIT=1 ECON_NO_ITEM_SELL=1
mkdir -p runs/samples
SH_PREP_DUMP=$PWD/runs/samples/prep.jsonl engine/target/release/sh_env runs/samples policy 4 1 $PWD/models/econ-v0.4.0 1 4
```

参数依次是输出目录、`policy`、局数、起始种子、经济模型、`1`（每步取分数最高的）、并行数。`prep.jsonl` 每行是 `{"q": 请求, "a": 对局里的结果}`。

**2. 接口**。用你的程序把每个 `q` 发给 `prepfin`，回答的 `board`、`links` 应当和 `a` 完全相同，`check` 应当是空的。不带程序也能先试：

```python
import json, subprocess, sys                        # python check.py <样例> <经济模型> <站位模型> <叠层表>
rows = [json.loads(l) for l in open(sys.argv[1])]
out = subprocess.run(["engine/target/release/sh_env", "prepfin", *sys.argv[2:5]], input="\n".join(json.dumps(r["q"]) for r in rows) + "\n",
                     capture_output=True, text=True).stdout.splitlines()
print(out[0])
ans = [json.loads(l) for l in out[1:]]
same = sum(a.get("board") == r["a"]["board"] and a.get("links") == r["a"]["links"] and a.get("check") == {"bonds": [], "cap": 0} for a, r in zip(ans, rows))
print(same, "of", len(rows), "the same")
```

要连试打一起核对，录样例和问接口之前都先 `export ECON_LAYOUT_TRIAL=10:1:0.1`。搜索也一样，换成 `export ECON_LAYOUT_SEARCH=24:2:3:6:2`（用小一点的数字，对局才不会太慢），问接口时在请求里加 `"ms": 3600000`。

我们用这一版引擎核对过 3,840 次整备（联合模拟、单人各 1,920 次），另有 930 次开着试打，364 次普通回合同时开着试打和搜索，`board` 和 `links` 全部相同，`check` 全部为空。

**3. 你的状态转换**。把样例里的 `st` 变成你自己的内部状态，再变回来，发给 `prepfin`，结果应当不变。这一步能查出漏掉的字段。

**4. 实机**。先只显示、不操作，跑几局，看这几项：

- [ ] 第一行 `ready` 是 `true`，`mode` 和现在的模式一致
- [ ] 每回合 `check` 都是空的
- [ ] 新获得的干员 `br` 是当前回合
- [ ] `links` 每回合都带回去了
- [ ] 单人没有传 `tm`；联合模拟的 `tm` 在整备途中不变
- [ ] 首领回合给了首领编号，右半场做了镜像
- [ ] 摆完以后屏幕上的位置和朝向与 `board` 一致

## 范围

- 模型只支持「复奏」策略，其他策略能跑，不保证水平。
- 模式只支持规程 20 单人和联合模拟的终极模拟。
- 同一个状态每次得到相同的结果，开不开试打都一样。开搜索时，只要没有碰到时限也一样；碰到时限时，结果和电脑当时的快慢有关。
- 改变引擎规则、叠层表或开关以后，成绩不能和发布的数字直接比较。

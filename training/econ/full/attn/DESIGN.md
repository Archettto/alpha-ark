# Attention economy net — design and plan (2026-12-03)

## Why
- The PPO critic judges a lineup poorly: just before the hidden-core fight (E +119, 285 games) its value correlates 0.54 with
  the fight's result (pool share + 0.5 × remaining time), one rehearsal battle (SH_PROBE) 0.92, both together 0.925.
- Offline critics on the flat 2350-wide observation (20k games): the PPO critic 0.587, the same
  MLP from scratch 0.475, 4× wider 0.463, deeper 0.462 (all overfit after one epoch; a 50k-game rerun is pending).
- The observation loses the per-unit picture: the board is counts per base operator (normal / elite), a 64-slot hashed
  presence and bond states; items only as counts (which operator holds which item is not there); positions and facing are
  not there at all. The hand has 10 slots (bonds, tier, golden, item count, age); the shop 5 slots.

## Tokens (one step = one set, padded to fixed maxima)
| kind | count | content |
|---|---|---|
| global | 1 | the current globals (round, funds, LP, shop level / price, refreshes, counters, deploy cap, …), boss family, extra scalars (phase, score parts, bounties), leader pair, per-chess bans as a multi-hot over the chess vocab |
| unit | ≤ 20 (board ≤ 10 + hand 10) | chess vocab id (embedding; 自选 forms included), golden, tier, copies of its base owned, up to 3 item ids (summed embeddings), where (board / hand), board row and column (embeddings), facing, healer, rounds since bought, 自选 flag, banned |
| shop | 5 | chess or item id, kind, price, affordable, frozen, sold, tier, copies of its base owned, golden owned |
| bond | 26 | bond id embedding, count, active, tier, layers, greyed / live share (encodeBans) |
| item card | ≤ 6 | item id (cards waiting to be equipped) |

Offers, cards and 选择自编 choices stay candidate features (their dyn columns), not tokens.

### Inputs added later (each behind a switch; unset = the tokens as before)
A new input goes into a column every earlier net saw as 0 (an int column with no embedding section, or a float column it
never saw non-zero), so a net trained without it keeps its policy once the input is on: a new embedding section is appended
after the last one (zero rows, `pad_emb`; a resumed run's Adam moments are padded too, `pad_adam`), and the fproj weights of a
new float column are zeroed (`zero_inputs.py` for an exported net, `ECON_ZERO_IN` in ppo_attn.py for a run: fproj column =
token type × 32 + float column).

| switch (date) | token, column | content | net side |
|---|---|---|---|
| — (12-06) | global int 5 | the hidden core from the Hidden Core round on | section 'hcboss' (7) |
| ECON_OFFER_FEAT (12-12) | global float 30 / 31 | a reward offer waiting for room: best open slot's tier / 6, a merge | fproj 30, 31 |
| ECON_MERGE_FEAT (12-12) | unit float 22, item float 7 | a 拟态物质-like item completes this merge / this card does | fproj 54, 135 |
| SH_MAP_FEAT (12-15) | global int 6 | the stage (stronghold-rs tokens.rs STAGES: m01–m06, m09–m12 → 1–10; 0 unknown) | section 'stage' (11) |
| SH_MAP_FEAT (12-15) | global int 7–11 | the special tiles on the deployable cells (board.rs build_deploy_map) of the coming fight's field: every kind k with n > 0 cells, in kind order, as (k − 1) × 15 + min(n, 15) — a bag of (kind, count) | section 'tilecnt' (121), shared by the five columns |
| SH_MAP_FEAT (12-15) | unit float 23–31 (board units) | the special tile under the operator on the coming fight's field: 23–29 kind one-hot (column 22 + k), 30 on a blower's airflow (气流), 31 that airflow's ATK change for the operator's facing (+0.3 with, −0.3 against, 0 across) | fproj 55–63 |

Special tile kinds (fixed ids; the sim's terrain codes): 0 none, 1 沼泽 mire, 2 烟雾 smog, 3 深水 deepsea, 4 活性源石 infection,
5 加速 speedup, 6 草丛 duelGrass, 7 any other special floor (a legend `special` / terrain / tile key not in the lists, so a new
floor type is flagged, not dropped), 8 (counts only) a blower's airflow. Every cell comes from the stage data — the rows, the
`tiles` legend (`terrain`, `special`, `tileKey`, as the battle grid reads them) and the active blowers' `rangeTiles` — on the
field the next fight is on (the normal board, or the boss field's left half in the leader rounds; board.rs field_tile); nothing
is hard-coded. V3_1 / V3_1_1 deployable cells: m04 2 infection, m05 3 airflow (6 airflow cells on the board, 3 deployable),
m06 3 mire, m09 4 grass, m12 3 speedup, the same on the leader field; smog (act2 m03) and deepsea (act1 / act2 m05, act2 m04)
only in older versions. `sh_env map-tiles <out.jsonl>` dumps every stage × field × cell × facing (a reference for
other implementations of these inputs).

The global token has no free float column (0–29 the state, 30 / 31 the offer), so the per-map counts are int columns with an
embedding section, zero at the start like 'stage'. sh_env reads every int column through the exported net's `off` table, so
a net exported without the new sections ignores columns 6–11, and infer_server.py serves such an export with its own table (emb
padded).

Bringing SH_MAP_FEAT into a running PPO run (T5): set SH_MAP_FEAT=1 (sh_env reads it) and append the new fproj
columns to ECON_ZERO_IN with the resume iteration — `;fproj:55,56,57,58,59,60,61,62,63@<iteration of the resume>` — so only
those columns are zeroed in the trained net at that start (the 12-12 parts stay at ECON_ZERO_AT); the reference net gets every
part at every launch. state.pt loads as it is (emb 554 → 684 rows, Adam moments padded with zeros).
Checked 12-15 (T5 i1299 export, T5 i1322 state.pt, the formal test's switches): 200 games with the switch off, map-tok
sh_env = main's byte for byte; on, with fproj 55–63 zeroed, the same decisions / logits / values (the raw net: 37 of 200 games
differ); PyTorch padded + zeroed on the new tokens = main's model on the old ones (500 steps, max |Δ| 0); with random weights on
every new input Rust = PyTorch ≤ 3.6e-5 and a JavaScript port = Rust ≤ 2.8e-5 (15.9k steps, all nine stages, argmax ties only); a CPU resume of
ppo_attn from the real state.pt replays the old net's rollout exactly and trains; infer_server serves old and new exports.

## Network
- Token embeddings → 3 transformer layers (d 128, 4 heads, FFN 512, pre-norm), ~0.8M parameters, ~35M MAC per decision
  (the current MLP ~5M; the forward is 4% of a rollout today, so rollouts slow by ~25%).
- Value: MLP on the global token's output ⊕ mean of the unit tokens.
- Candidates: the current candidate encoding (type, ids a / b / i / y, dyn 92) plus **pointers** — Sell / Field / Bench /
  Link → that unit's token, Equip → the target unit's and the item card's tokens, Buy → the shop token. A candidate's query =
  its own embedding ⊕ the pointed tokens' outputs; one cross-attention over all tokens; MLP → logit.

## Pipeline
1. **Rust token export** (`SH_TOK=1`): per step the tokens (`tok_i.i16` ids, `tok_f.f16` features, token counts), per
   candidate the pointer indices, and the teacher's candidate logits (`lg.f32`, from `decide`), next to the existing files.
   New module `src/econ/tokens.rs` + the step writer; a Python reader and a check that tokens match the game state.
2. **Imitation data**: E +119, sampled, 20–30k games on a CPU cluster (~1 h), extracted to compact files.
3. **Imitation training** (PyTorch): loss = KL(teacher softmax ‖ student) over each step's candidates + value regression on
   the game's final reward. GPU on a desktop machine (16 CPU cores + RX 9070 XT) or cluster CPUs (slower).
4. **Offline gate** (held-out seeds): agreement with E +119's greedy action, KL, and the critic's correlation against the
   PPO critic (0.587 overall, 0.562 at round 15 on the V_E* data) and the probe. Continue only if the critic is clearly
   better.
5. **Rust forward** of the attention net with parity tests against PyTorch (f32, max |Δlogit| small), then a 4000-game
   closed-loop eval (seeds 9,400,000) against E +119's 74.9%.
6. **PPO**: rollouts on CPU (Rust), updates on GPU, overlapped one version apart; the desktop GPU machine is the best single machine, the cluster
   CPU-only is ~20 min per 3000-game iteration.

Placement stays with the generator rl1_final in this version (being ported into Rust in its own session / branch
`gen-rust`); folding placement into the net is a later step.

## Progress (2026-12-04)
- **Step 1 done** (stronghold-rs a5c62a7): `SH_TOK=1` writes tn.u8 / ti.i16 / tf.f16 / cp.i16 / lg.f32 + tok.json; on 200 games
  (48,278 steps, 1.26M pointed candidates) tokens.py finds no mismatch against obs (globals, bonds, shop, hand, deploy),
  candidates (pointers) or logp; obs / a / logp / value are byte-identical with and without SH_TOK (games.json differs only
  in pickMs). ~44 tokens per step (max 53), ~9 KB per sampled step.
- **Step 2 done**: 40,000 sampled E +119 games (seeds 8,000,000+, `attn/T00–T07.npz`, 24 steps per game, all rounds).
- **Step 3 done**: train.py run a1 (1.07M params, 8 epochs, CPU 32 threads, 13.5 min per epoch, 32k train games): test KL
  0.314, argmax agreement 71.9%.
- **Step 4 (gate)**, value correlation with the terminal reward on the same test steps:

  | data | net | all | 8–11 | 12–13 | 14 | 15 | 15 hc part |
  |---|---|---|---|---|---|---|---|
  | a1: T games, all rounds | attention | 0.553 | 0.579 | 0.601 | 0.632 | 0.574 | 0.499 |
  | | PPO value (E +119) | 0.558 | 0.587 | 0.604 | 0.623 | 0.568 | 0.493 |
  | d1: the 50k critic-test games re-played, rounds ≥ 8, split seed % 5 | attention | 0.616 | 0.605 | 0.630 | 0.667 | 0.568 | 0.493 |
  | | PPO value | 0.618 | 0.614 | 0.623 | 0.649 | 0.571 | 0.496 |
  | critic_probe v2 on those games (flat obs) | MLP from scratch | 0.568 | 0.557 | 0.583 | 0.617 | 0.549 | 0.488 |

  At equal data the attention net beats the flat MLP by ~0.05 and matches the PPO critic, which has seen ~10× more games;
  it does not beat it, and round 15 (the hidden-core judgment) stays at ~0.57 for every critic (one rehearsal: 0.66).
  (d1's replay reproduced 45,834 of the 50,000 games exactly; the rest differ by a generator rounding flip on other CPUs.)
- **Step 5 done**: a1 (pure imitation) greedy, 4000 games, seeds 9,400,000: hidden core 72.2% (E +119 74.9%), R 34.11 vs
  34.74, paired ΔR −0.63 ± 0.15 — about E +49–59's level; 4000 games in 4:04 with serve_gen (E +119's MLP ~3:06).
- **Step 5 code done** (stronghold-rs 7281398, 287d756): Rust forward matches PyTorch (|Δlogit| ≤ 1.7e-6 on 300 steps and
  in 3000 in-game steps, e2e_check.py); 3.3 ms per decision on a Xeon Gold 6126 with the AVX2 kernel (the MLP: 0.32 ms).
  With the in-process generator (gen-rust, ~1.0 s per game) the attention forward (~0.8 s per game) roughly doubles a rollout.
- **Step 6 code done** (ppo_attn.py, smoke-tested): a full update over a 3000-game rollout is ~1 h on 32 CPU threads, so
  PPO needs a GPU (or ECON_UPD_FRAC < 1).
- Flat-observation critics with 50k games (critic_probe v2): PPO value 0.617, from scratch 0.568, wide 0.547, deep 0.554,
  E +119 fine-tuned 0.629 — the flat input is the limit. Equal-data check for the attention net: run d1 on the same 50k
  games re-played with tokens (`attn/DT0*.npz`, SPLIT=5, K=16, rounds ≥ 8) against that table.
- **gen-rust merged**: `bin/sh_env_m1` (attention net + in-process generator, ECON_GEN_RS) on 300 E +119 greedy games is
  identical to the generator-only binary with and without SH_TOK (obs / a / logp / value / kc / cd byte-identical); tokens
  check 50k steps, 0 bad; e2e 3000 steps max |Δlogit| 1.3e-5.
- **h1 = imitation of H +89** (the stabilised PPO, 78.5% hidden core): 150,000 sampled H +89 games (seeds 8,100,000+,
  `attn/HD00–HD29.npz`, K 24, 3.6M steps, 39 GB), 8 epochs on a V100 (cluster GPU node, ~8 min per epoch, samples in host RAM, 66 min):
  test KL 0.293, argmax agreement 75.5% (a1 on E +119: 71.9%). Value correlation on the same test steps, attention vs H's
  own critic: all 0.549 vs 0.538, 8+ 0.595 vs 0.582, 14 0.656 vs 0.633, 15 0.638 vs 0.613, 15 hc part 0.559 vs 0.536 —
  higher in every bucket. Greedy 4000 games, seeds 9,400,000: hidden core 78.6% (H +89 78.5%, E +119 74.9%), paired ΔR vs
  H +89 −0.05 ± 0.09, vs E +119 +0.39 ± 0.10: imitation with 150k games reaches the teacher.
- **Step 6 running**: p1 = ppo_attn.py from h1 on a cluster GPU node (lr 3e-5, ent 0.001, KL-to-init 0.002, MB 512, 3000 games per
  iteration, 2000 greedy eval games every 10). Iteration 0: 741 s = rollout 444 s (16 CPU threads; the node's other 8 CPUs
  belong to another job) + update 297 s (V100); kl 0.006, clip 0.077, value loss 0.030. The rollout is the bottleneck;
  a later speedup: start the next rollout with the pre-update net while updating (one update stale, PPO's ratio uses the
  stored behaviour logp) → ~max(rollout, update). Not applied to p1: a restart would give up the GPU slot.
- **p1 iteration 9** (30k games): greedy 4000 games, seeds 9,400,000: hidden core 79.7%, dead 1.05% (H +89: 78.5%, 1.58%;
  h1 78.6%), paired ΔR vs H +89 +0.15 ± 0.08. In-run eval (2000 games, seeds 9,200,000): 80.4% vs H +139 79.2%.
  Iterations steady at ~750 s, kl 0.006, clip 0.075; KL to h1 grows ~0.007 per iteration.
- **Iteration 19** (60k games), greedy 4000, seeds 9,400,000: p1 81.8% (ΔR vs H +89 +0.26 ± 0.09); H2 (the MLP from H +109,
  10k games per iteration, lr 1e-5, 200k games) 80.5% (+0.20 ± 0.08); p1 vs H2 paired +0.06 ± 0.09. Both still rising.
- **Iteration 29**, greedy 4000: p1 82.8% (ΔR vs H +89 +0.35 ± 0.09), H2 80.4% (+0.25 ± 0.08); p1 vs H2 +0.09 ± 0.08 in R,
  +2.4 points of hidden core. p1: entropy 0.90, KL to h1 0.23, kl per iteration still 0.006.
- **Iteration 49**, greedy 4000 (sh_env_m2, the same games as m1): p1 83.0% (ΔR vs H +89 +0.38 ± 0.09), H2 80.8% (+0.24
  ± 0.09); p1 vs H2 +0.14 ± 0.08. p1 has flattened since 29 (82.8% → 83.0%; in-run 84.0% at 39, 82.9% at 49).
  Per-round layers (real.lp's new column, the layers each fight starts with): p1 leads H +89 from round 7, median at the
  Final Assault 815 vs 782; but h1 (imitation only) has 806 with H's clear rate and H2 has H's layers with +2 points, so the
  PPO gains are not total layers. p1 buys more selectively (纯烬艾雅法拉 47% vs 66%, 华法琳 59% vs 70%; 艾雅法拉 90% vs 83%),
  精准 active in 68% of R14 lineups vs 74%.

// Match construction only (no start): the setup event of jsref.mjs for many seeds → <out>/<seed>.jsonl
import fs from 'node:fs';
import { fileURLToPath, pathToFileURL } from 'node:url';
const REPO = process.env.SP_REPO || fileURLToPath(new URL('../../third_party/Stronghold-Protocol', import.meta.url));
const R = (p) => pathToFileURL(`${REPO}/${p}`).href;
await import(R('tools/versions/runtime.mjs'));
const { Match } = await import(R('server/match/Match.js'));
const { VirtualScheduler } = await import(R('server/match/scheduler.js'));
const { getData } = await import(R('server/data.js'));
const data = getData({ log: { warn() {}, error() {}, info() {} } });
const [out, n, s0] = process.argv.slice(2).filter((x, i, a) => x !== '--version' && a[i - 1] !== '--version');
fs.mkdirSync(out, { recursive: true });
for (let i = 0; i < +n; i++) {
  const seed = +s0 + i;
  const m = new Match({ roomCode: 'EF', mode: 'solo', difficulty: 'ABYSS', modeId: 'mode_single_20', seats: [{ seat: 0, playerId: 'ai_0', name: 'AI', isBot: true, connected: true }],
    seed, data, log: { info() {}, debug() {}, warn() {}, error() {} }, scheduler: new VirtualScheduler(), botRehearsal: 0, send: () => true, broadcast: () => {}, onEnd: () => {} });
  fs.writeFileSync(`${out}/${seed}.jsonl`, JSON.stringify({ ev: 'setup', stage: m.stageId, factions: m.factions, boss: m.bossId, hidden: m.hiddenBossId, disabled: m.disabledBonds, staticOff: m.staticInactiveBonds, banned: m.bannedChess, choice: m.bondChoice, rng: [m.rngSetup.state(), m.rngShop.state(), m.rngWaves.state(), m.rngDraft.state(), m.rngBots.state(), m.rngMeta.state()] }) + '\n');
  m.dispose();
}

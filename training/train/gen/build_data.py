# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Dataset of the placement generator: per labelled prep state, the scorer's state encoding (features.encode_state) plus
what generation needs (which pieces to place, their placement class and range grid, the deploy tiles, the route map),
and two target layouts: the built-in one (the record's `start`, the game's own layout = the teacher's start) and the
teacher's best (`best`, the hill-climb's final incumbent). Also the simulated objective of both (mean over every time
the teacher evaluated that plan) and of the best evaluated candidate.

Out: a directory of .npy files (np.load(mmap_mode='r')) + info.json, and eval_raw.jsonl with the raw val/test states
(split by match seed as the scorer: 0 test, 1 val) and the simulated objective of every evaluated plan, for the offline
evaluation (eval_gen.py).

usage: python build_data.py <out dir> <src1> [<src2> ...]   (a src is a .jsonl file or a directory searched for
       *.jsonl and */pdata.jsonl; workers: GEN_WORKERS, default 6)
"""
import os, sys, json, glob, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C   # noqa: E402
Fe = C.Fe
T, G = C.T, C.G
FS = 8 + len(Fe.BOND) + len(Fe.GKEYS); FG = 8 + 3 * len(Fe.BOND); FE = len(Fe.EKEYS)
NT = 32          # deploy-tile tokens per state (the data has at most 24)
PMAX = 12        # pieces to place per state (deploy cap <= 9 in the data)
CHESS_IDS = sorted(Fe.chess)                    # range-grid table rows: 0 = the [[0, 0]] fallback, 1.. = chess ids
RGI = {c: i + 1 for i, c in enumerate(CHESS_IDS)}


def src_of(seed):   # the data versions by seed range (train_scorer_v4.py)
    if seed < 60_000_000: return 1
    if seed < 69_000_000: return 2
    if seed < 70_012_000: return 3
    return 4


def process(path):
    out = dict(sid=[], sf=[], smask=[], gl=[], ecnt=[], stage=[], bossid=[], kind=[], pcls=[], rg=[], tok=[], tokd=[],
               ys=[], ds=[], yb=[], db=[], dm=[], rt=[], meta=[], val=[])
    dms, rts = {}, {}      # local dedupe: key -> local id
    dm_list, rt_list = [], []
    ev = []
    st_ = dict(states=0, skipped=0, widened=0, off_map=0, set_diff=0, tok_off=0, trunc=0)
    for line in open(path):
        try: s = json.loads(line)
        except json.JSONDecodeError: continue
        if 'err' in s or not s.get('cands'): st_['skipped'] += 1; continue
        st = Fe.encode_state(s)
        pieces = st['pieces']; u2s = st['uid2slot']
        if len(s['pieces']) > T: st_['trunc'] += 1
        # deploy tiles (sorted by board index) and their classes
        dmap = sorted((C.tile_index(k), C.T_MELEE if v == 'melee' else C.T_RANGED) for k, v in s['deployMap'])
        assert len(dmap) <= NT, (path, len(dmap))
        dkey = tuple(dmap)
        if dkey not in dms: dms[dkey] = len(dm_list); dm_list.append(dmap)
        tpos = {t: j for j, (t, _) in enumerate(dmap)}; tcls = dict(dmap)
        rkey = s['stage'] + '|' + json.dumps(s['wave'].get('routes'))
        if rkey not in rts: rts[rkey] = len(rt_list); rt_list.append(C.route_map(s['stage'], s['wave'].get('routes')))
        kind = np.zeros(T, np.int8); pcls = np.full(T, C.C_ANY, np.int8); rg = np.zeros(T, np.int16)
        tok = np.full(T, -1, np.int8); tokd = np.zeros(T, np.int8)
        for i, p in enumerate(pieces):
            if p.get('kind'):
                kind[i] = C.K_TOKEN if p.get('at') else C.K_PAD
                if p.get('at'):
                    j = tpos.get(C.tile_index(p['at']))
                    if j is None: st_['tok_off'] += 1
                    else: tok[i] = j; tokd[i] = C.DI.get(p.get('d') or 'RIGHT', 1)
                continue
            kind[i] = C.K_FIELD if p.get('at') else C.K_BENCH
            pcls[i] = C.place_class(p['id']); rg[i] = RGI.get(p['id'], 0)
        # targets: start (built-in) and best (teacher); a fielded set different from start's (v1's bench swaps) -> best unusable
        def target(plan):
            y = np.full(T, -1, np.int8); d = np.zeros(T, np.int8); ok = True
            for u, k, dd in plan:
                i = u2s.get(u)
                if i is None: ok = False; continue
                if pieces[i].get('kind'): continue
                j = tpos.get(C.tile_index(k))
                if j is None: st_['off_map'] += 1; ok = False; continue
                if not C.legal_tile(pcls[i], tcls[dmap[j][0]]): pcls[i] = C.C_ANY; st_['widened'] += 1   # a stand-in / widened melee the rule misses
                y[i] = j; d[i] = C.DI.get(dd or 'RIGHT', 1)
            return y, d, ok
        ys, ds, ok_s = target(s['start'])
        if not ok_s or (kind == C.K_FIELD).sum() != (ys >= 0).sum(): st_['skipped'] += 1; continue
        yb, db, ok_b = target(s['best'])
        same_set = set(np.where(yb >= 0)[0]) == set(np.where(ys >= 0)[0])
        if not same_set: st_['set_diff'] += 1
        best_ok = int(ok_b and same_set)
        nfield = int((kind == C.K_FIELD).sum())
        if nfield > PMAX or nfield == 0: st_['skipped'] += 1; continue
        # simulated objectives of every evaluated plan
        sims = {}
        for c in s['cands']:
            g = C.plan_sig(c['plan'])
            v = C.cand_objective(s['boss'], c['res'], c.get('pos', 0))
            a = sims.setdefault(g, [0.0, 0]); a[0] += v; a[1] += 1
        sims = {g: [a[0] / a[1], a[1]] for g, a in sims.items()}
        gs, gb = C.plan_sig(s['start']), C.plan_sig(s['best'])
        vs = sims.get(gs, [np.nan, 0]); vb = sims.get(gb, [np.nan, 0])
        vmax = max(a[0] for a in sims.values())
        seed = int(s['match']['seed']); split = C.split_of(seed)
        out['sid'].append(st['sid'].astype(np.int16)); out['sf'].append(st['sf'].astype(np.float16)); out['smask'].append(st['smask'].astype(np.uint8))
        out['gl'].append(st['gl'].astype(np.float16)); out['ecnt'].append(st['ecnt'].astype(np.float16))
        out['stage'].append(st['stage']); out['bossid'].append(st['boss_id'])
        out['kind'].append(kind); out['pcls'].append(pcls); out['rg'].append(rg); out['tok'].append(tok); out['tokd'].append(tokd)
        out['ys'].append(ys); out['ds'].append(ds); out['yb'].append(yb); out['db'].append(db)
        out['dm'].append(dms[dkey]); out['rt'].append(rts[rkey])
        out['meta'].append((seed, s['round'], int(s['boss']), int(bool(s.get('hidden'))), src_of(seed), split, best_ok, nfield))
        out['val'].append((vs[0], vb[0], vmax, vs[1], vb[1], len(s['cands'])))
        if split <= 1:
            r = {k: v for k, v in s.items() if k != 'cands'}
            ev.append(json.dumps({'k': len(out['meta']) - 1, 'split': split, 'state': r, 'sims': sims}, separators=(',', ':')))
        st_['states'] += 1
    A = {k: np.array(v) for k, v in out.items()}
    return path, A, dm_list, rt_list, ev, st_


def main():
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    files = []
    for a in sys.argv[2:]:
        files += [a] if a.endswith('.jsonl') else sorted(glob.glob(f'{a}/*.jsonl') + glob.glob(f'{a}/*/pdata.jsonl'))
    print(f'{len(files)} files', flush=True)
    t0 = time.time()
    parts = {}
    DM, DMI, RT, RTI = [], {}, [], {}
    stats = {}
    evf = open(f'{outdir}/eval_raw.jsonl', 'w')
    base = 0
    with Pool(int(os.environ.get('GEN_WORKERS', 6)), maxtasksperchild=4) as pool:
        for path, A, dm_list, rt_list, ev, st_ in pool.imap(process, files):   # in file order: indices stay deterministic
            for k, v in st_.items(): stats[k] = stats.get(k, 0) + v
            if not len(A['meta']): continue
            # global dedupe of deploy maps / route maps
            dmap_ = []
            for m in dm_list:
                key = tuple(m)
                if key not in DMI: DMI[key] = len(DM); DM.append(m)
                dmap_.append(DMI[key])
            dmap_ = np.array(dmap_, np.int32)
            rmap_ = []
            for m in rt_list:
                key = m.tobytes()
                if key not in RTI: RTI[key] = len(RT); RT.append(m.astype(np.float16))
                rmap_.append(RTI[key])
            A['dm'] = dmap_[A['dm']]; A['rt'] = np.array(rmap_, np.int32)[A['rt']]
            parts[path] = A
            for line in ev:
                o = json.loads(line); o['k'] += base; evf.write(json.dumps(o, separators=(',', ':')) + '\n')
            base += len(A['meta'])
            print(f'{time.time()-t0:.0f}s {os.path.relpath(path)}: {len(A["meta"])} states (total {base})', flush=True)
    evf.close()
    keys = list(next(iter(parts.values())).keys())
    for k in keys:
        a = np.concatenate([parts[f][k] for f in files if f in parts])
        if k in ('stage', 'bossid'): a = a.astype(np.int8)
        if k in ('dm',): a = a.astype(np.int16)
        if k == 'meta': a = a.astype(np.int64)
        if k == 'val': a = a.astype(np.float32)
        np.save(f'{outdir}/{k}.npy', a)
        print(k, a.shape, a.dtype, flush=True)
    dm_tiles = np.full((len(DM), NT), -1, np.int16); dm_cls = np.zeros((len(DM), NT), np.int8)
    for i, m in enumerate(DM):
        for j, (t, c) in enumerate(m): dm_tiles[i, j] = t; dm_cls[i, j] = c
    np.save(f'{outdir}/dm_tiles.npy', dm_tiles); np.save(f'{outdir}/dm_cls.npy', dm_cls)
    rt = np.zeros((len(RT), G + 1, 3), np.float16)   # row G: off-board sentinel (zeros)
    for i, m in enumerate(RT): rt[i, :G] = m
    np.save(f'{outdir}/routes.npy', rt)
    K = C.KMAX
    rg_off = np.zeros((len(CHESS_IDS) + 1, K, 2), np.int8); rg_n = np.zeros(len(CHESS_IDS) + 1, np.int8)
    rg_off[0, 0] = (0, 0); rg_n[0] = 1
    for c, i in RGI.items():
        g = C.range_offsets(c); rg_n[i] = len(g)
        for j, (a, b) in enumerate(g): rg_off[i, j] = (a, b)
    np.save(f'{outdir}/rg_off.npy', rg_off); np.save(f'{outdir}/rg_n.npy', rg_n)
    meta = np.load(f'{outdir}/meta.npy')
    info = dict(T=T, NT=NT, PMAX=PMAX, FS=FS, FG=FG, FE=FE, G=G, KMAX=K, NB=len(Fe.BASES) + 1, n_states=int(len(meta)),
                n_deploy_maps=len(DM), n_route_maps=len(RT), chess_ids=CHESS_IDS, stats=stats,
                by_src={int(s): int((meta[:, 4] == s).sum()) for s in np.unique(meta[:, 4])},
                by_split={'test': int((meta[:, 5] == 0).sum()), 'val': int((meta[:, 5] == 1).sum()), 'train': int((meta[:, 5] >= 2).sum())},
                boss=int(meta[:, 2].sum()), best_ok=int(meta[:, 6].sum()),
                files=[os.path.abspath(f) for f in files], sp_repo=Fe.REPO, version_dir=Fe.V, built=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(info, open(f'{outdir}/info.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in info.items() if k not in ('chess_ids', 'files')}, ensure_ascii=False), flush=True)
    print(f'done in {time.time()-t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()

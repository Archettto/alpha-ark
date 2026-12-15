"""Scorer data helpers for the ECON_GEN_LABEL records (2026-12-13, placement plan).

python scorer_data.py hard <in.jsonl> <out.jsonl>
    A record with "hard": 1 (stronghold-rs ECON_GEN_LABEL_HARD: no candidate lost LP, re-fought with a harder buff table) whose
    hard fights tell the candidates apart (LP lost differs) gets each candidate's res replaced by its hres, so the scorer learns
    to rank those states by the harder fight; every other record is copied as it is. Prints the counts.
python scorer_data.py merge <out.npz> <a.npz> [<b.npz> …]
    features.py arrays of several runs into one: s_* stacked, c_state shifted by the states before it, other c_* stacked.
"""
import json, sys
import numpy as np


def hard(src, dst):
    n = h = used = 0
    with open(src) as fi, open(dst, 'w') as fo:
        for line in fi:
            x = json.loads(line); n += 1
            if x.get('hard') and all('hres' in c for c in x['cands']):
                h += 1
                lp = [sum(r[0] for r in c['hres']) / max(1, len(c['hres'])) for c in x['cands']]
                if max(lp) - min(lp) > 1e-9:
                    used += 1
                    for c in x['cands']: c['res'] = c['hres']
            fo.write(json.dumps(x, ensure_ascii=False) + '\n')
    print(f'{src}: {n} records, {h} re-fought, {used} ranked by the hard fight')


def _npz_header(path, key):
    """shape and dtype of one array in an .npz without reading it"""
    import zipfile
    with zipfile.ZipFile(path) as z, z.open(key + '.npy') as f:
        v = np.lib.format.read_magic(f)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0 if v == (1, 0) else np.lib.format.read_array_header_2_0)(f)
    assert not fortran, (path, key)
    return shape, dtype


def merge(out, ins):
    """Streamed into the zip (2026-12-14: the loop's pool merge — base 950k states + rounds — first held every array of every
    input plus the result and passed its 24 GB guard; key by key it still peaked at 19.8 GB): each key is written as one .npy
    whose header carries the total shape, then the inputs' arrays one after another (axis-0 concatenation of C-order arrays
    is their bytes in sequence), so the peak is one input's array of one key."""
    import zipfile
    keys = list(np.load(ins[0]).keys())
    n_states = [_npz_header(p, 's_sid')[0][0] for p in ins]
    n_c = 0
    with zipfile.ZipFile(out, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for k in keys:
            heads = [_npz_header(p, k) for p in ins]
            dt = np.dtype(np.int32) if k == 'c_state' else heads[0][1]
            assert all(h[1] == heads[0][1] and h[0][1:] == heads[0][0][1:] for h in heads), (k, heads)
            shape = (sum(h[0][0] for h in heads),) + tuple(heads[0][0][1:])
            if k == 'c_state': n_c = shape[0]
            with zf.open(k + '.npy', 'w', force_zip64=True) as f:
                np.lib.format.write_array_header_2_0(f, {'descr': np.lib.format.dtype_to_descr(dt), 'fortran_order': False, 'shape': shape})
                off = 0
                for p, n in zip(ins, n_states):
                    with np.load(p) as z: a = z[k]
                    if k == 'c_state': a = (a.astype(np.int64) + off).astype(np.int32); off += n
                    a = np.ascontiguousarray(a.astype(dt, copy=False))
                    f.write(memoryview(a).cast('B')); del a
    print(f'{out}: {sum(n_states)} states, {n_c} candidates from {len(ins)} files')


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'hard': hard(sys.argv[2], sys.argv[3])
    elif len(sys.argv) >= 4 and sys.argv[1] == 'merge': merge(sys.argv[2], sys.argv[3:])   # one input = a copy (the loop's first round)
    else: print(__doc__); sys.exit(2)

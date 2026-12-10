# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy"]
# ///
"""Concatenate feature files from features.py (same data version) into one: s_* rows appended, c_state offset by the
states before it. Written uncompressed (np.savez): the merged file is several GB and zlib would take long.

usage: python merge_feat.py <out.npz> <in1.npz> <in2.npz> ...
"""
import sys
import numpy as np

out, ins = sys.argv[1], sys.argv[2:]
parts = [np.load(f) for f in ins]
keys = parts[0].files
for p, f in zip(parts, ins): assert set(p.files) == set(keys), f
M = {}
off = 0
for k in keys:
    if k == 'c_state':
        arrs = []; off = 0
        for p in parts: arrs.append(p['c_state'].astype(np.int32) + off); off += len(p['s_sid'])
        M[k] = np.concatenate(arrs)
    else:
        arrs = [p[k] for p in parts]
        for a, f in zip(arrs, ins): assert a.shape[1:] == arrs[0].shape[1:] and a.dtype == arrs[0].dtype, (k, f, a.shape, a.dtype, arrs[0].shape, arrs[0].dtype)
        M[k] = np.concatenate(arrs)
    print(k, M[k].shape, M[k].dtype, flush=True)
assert len(M['c_state']) == len(M['c_tile']) and M['c_state'].max() < len(M['s_sid'])
assert np.all(np.diff(M['c_state']) >= 0), 'candidates must stay grouped by state'
np.savez(out, **M)
print(f'merged {len(ins)} files: {len(M["s_sid"])} states, {len(M["c_state"])} candidates -> {out}')

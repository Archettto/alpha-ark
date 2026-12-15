"""Zero the input weights of new input columns in an exported attention net (export.py format: f32 LE tensors in state-dict
order + <net>.json spec), so a net trained without them is unchanged when they are switched on (2026-12-12: ECON_OFFER_FEAT =
the global token's float columns 30 / 31; ECON_MERGE_FEAT = the unit token's column 22 and the item card's column 7). All four
were never non-zero in training (their weights sit at the init scale, ~0.07). 2026-12-15: SH_MAP_FEAT's unit columns 23–31 (the
special tile under a board operator) = "fproj:55,56,57,58,59,60,61,62,63" — every net trained before it (T5 up to its resume with
the switch on); its int inputs (global columns 6–11: the stage, the field's tile counts) need nothing here: a net exported
without the 'stage' / 'tilecnt' sections ignores those columns, and one exported from a padded checkpoint has zero rows there.

python3 zero_inputs.py <net in> <net out> [spec, default "fproj:30,31,54,135"]
  fproj:<c>  columns of fproj.weight (d × NTYPE·TF: token type t, float column k → c = t·32 + k)   ldyn:<c>  ldyn.weight columns
  (parts separated by ';'; a part's '@<iteration>' — ppo_attn.py ECON_ZERO_IN's — is ignored here, so its spec string works as is)
"""
import sys, json, shutil
import numpy as np

src, dst = sys.argv[1], sys.argv[2]
spec_s = sys.argv[3] if len(sys.argv) > 3 else 'fproj:30,31,54,135'
spec = json.load(open(src + '.json'))
w = np.fromfile(src, dtype='<f4').copy()
off = 0; where = {}
for name, shape in spec['tensors']:
    n = int(np.prod(shape)); where[name] = (off, shape); off += n
assert off == w.size, (off, w.size)
for part in filter(None, (p.strip() for p in spec_s.split(';'))):
    name, cols = part.split('@')[0].split(':'); o, shape = where[name + '.weight']
    m = w[o:o + int(np.prod(shape))].reshape(shape)   # rows = out (d), columns = in
    for c in map(int, cols.split(',')):
        print(f'{name}.weight[:, {c}]: max |w| {np.abs(m[:, c]).max():.4f} → 0'); m[:, c] = 0
    w[o:o + m.size] = m.ravel()
w.astype('<f4').tofile(dst); shutil.copy(src + '.json', dst + '.json')

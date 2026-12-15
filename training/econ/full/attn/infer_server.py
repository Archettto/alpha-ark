"""GPU forward server for sh_env's attention net (stronghold-rs src/econ/remote.rs: ECON_INFER_SOCK=<this socket>).

  python infer_server.py <socket path>

sh_env connects once per process and names the net file it plays with (export.py's format: the file its CPU copy loads too);
then it sends batches of decisions (tokens + candidates, each batch every decision its game threads are waiting on) and this
answers each batch with one padded forward on the GPU: every request's value and candidate logits, in the order sent. One
thread per connection (a rollout and an evaluation may overlap); the GPU work of all connections takes turns.

Speed: eager PyTorch spends ~5 ms per batch launching kernels whatever the batch size, so each batch is padded to a bucket
(B: powers of two from 8 to 1024; T: 64 / 128 / 256 tokens; K: 64 / 128 / 192 / 256 candidates) and replays a CUDA graph
captured the first time that bucket comes up: the host packs the padded inputs into one pinned buffer → one copy to the device
→ replay → one copy back. One net instance per net file; a rewritten file (ppo_attn's cur0 / cur1 every iteration) is loaded
into the same instance in place, so its graphs stay valid. Larger shapes run eagerly.

Env: CUDA_VISIBLE_DEVICES picks the GPU. INFER_DTYPE fp32 (default; TF32 off: the CPU forward's numbers up to float rounding)
or bf16 (autocast, as ECON_BF16 training). INFER_GRAPHS=0 eager only. INFER_LOG_EVERY seconds between a connection's stats
lines (default 60; 0 = only at close).

Snapshot ensemble: INFER_ENS=<file listing net files, one per line, '#' comments> → every connection plays the ensemble of
those nets, whatever net it names (sh_env's own CPU copy, which picks the core group with SH_CORE_CHOICE=model, stays the
named net). INFER_ENS_MODE prob (default: logits = log of the members' mean candidate probabilities) or logit (mean logits);
the value is the members' mean. One forward of all members per batch, captured in one CUDA graph.
"""
import json, math, os, socket, struct, sys, threading, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import AttnNet, TI, TF, pad_emb  # noqa: E402

MAGIC_HELLO, MAGIC_OK, MAGIC_BATCH, MAGIC_OUT = 0x53484948, 0x53484F4B, 0x53484242, 0x53484F55
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BF16 = os.environ.get('INFER_DTYPE', 'fp32') == 'bf16' and dev.type == 'cuda'
GRAPHS = os.environ.get('INFER_GRAPHS', '1') == '1' and dev.type == 'cuda'
LOG_EVERY = float(os.environ.get('INFER_LOG_EVERY', 60))
ENS, ENS_MODE = os.environ.get('INFER_ENS', ''), os.environ.get('INFER_ENS_MODE', 'prob')
assert ENS_MODE in ('prob', 'logit'), f'INFER_ENS_MODE {ENS_MODE}'
BB, TB, KB = [8, 16, 32, 64, 128, 256, 512, 1024], [64, 128, 256], [64, 128, 192, 256]
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False; torch.set_float32_matmul_precision('highest')
if hasattr(torch.backends, 'mha'): torch.backends.mha.set_fastpath_enabled(False)   # the nested-tensor fast path syncs (no capture)
_nets, _nets_lock, _gpu = {}, threading.Lock(), threading.Lock()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def bucket(xs, n):
    for x in xs:
        if n <= x: return x
    return None


def read_rust_net(path):
    """export.py's format (f32 LE weights in state-dict order + <path>.json spec) → (spec, state dict on the CPU)"""
    spec = json.load(open(path + '.json'))
    f = np.fromfile(path, '<f4'); sd, o = {}, 0
    for name, shape in spec['tensors']:
        n = int(np.prod(shape)) if len(shape) else 1
        sd[name] = torch.from_numpy(f[o:o + n].copy()).reshape(shape); o += n
    assert o == f.size, f'{path}: {f.size} floats, the spec lists {o}'
    return spec, sd


def load_rust_net(m, spec, sd, path):
    """an exported net into AttnNet m (in place): an export from before the last embedding sections ('stage', SH_MAP_FEAT) has a
    smaller emb table — zero rows pad it, and m takes the export's own section table (its off: −1 where it has no section), so
    the columns it never read stay unread, as in sh_env's CPU forward (attn.rs reads the same table)"""
    m.load_state_dict(pad_emb(dict(sd), m))
    off = torch.tensor(spec['off'], dtype=m.off.dtype)
    assert off.shape == m.off.shape, f'{path}: section table {tuple(off.shape)}, model.py {tuple(m.off.shape)}'
    mine = m.off.cpu()
    assert bool(((off == mine) | (off < 0)).all()), f'{path}: section offsets differ from model.py'
    with torch.no_grad(): m.off.copy_(off.to(m.off.device))


class Net:
    """one net file's AttnNet on the device and its CUDA graphs by bucket"""
    def __init__(self, path):
        self.path, self.key, self.graphs = path, None, {}
        spec, sd = read_rust_net(path)
        self.m = AttnNet(d=spec['d'], layers=spec['layers'], heads=spec['heads'], ffn=spec['ffn'], dyn=spec['dyn'])
        load_rust_net(self.m, spec, sd, path)
        self.m = self.m.to(dev).eval(); self.dyn = self.m.dyn
        self.key = self.file_key()

    def file_key(self):
        st = os.stat(self.path); return (st.st_mtime_ns, st.st_size)

    def refresh(self):
        """the file rewritten since it was read: its weights into the same tensors (the graphs read them in place)"""
        k = self.file_key()
        if k == self.key: return False
        spec, sd = read_rust_net(self.path)
        with torch.no_grad():   # in place (the graphs read these tensors); an older export's smaller emb and section table as at load
            sd = pad_emb(dict(sd), self.m)
            for n, t in self.m.state_dict().items(): t.copy_(sd[n])
            self.m.off.copy_(torch.tensor(spec['off'], dtype=self.m.off.dtype))   # a non-persistent buffer: not in the state dict
        self.key = k
        return True

    def fwd(self, b):
        with torch.autocast('cuda', torch.bfloat16, enabled=BF16):
            lg, v = self.m(b)
        return lg.float(), v.float()

    def graph(self, B, T, K):
        """the bucket's (graph, pinned host views, device buffer, host buffer, output on the device, pinned output)"""
        g = self.graphs.get((B, T, K))
        if g is not None: return g
        D = self.dyn
        lay = [('ti', np.int16, (B, T, TI)), ('tf', np.float16, (B, T, TF)), ('cp', np.int16, (B, K, 2)), ('cA', np.int16, (B, K)),
               ('cB', np.int16, (B, K)), ('cI', np.int16, (B, K)), ('cd', np.float16, (B, K, D)), ('tmask', np.uint8, (B, T)),
               ('ct', np.uint8, (B, K)), ('cY', np.uint8, (B, K)), ('cmask', np.uint8, (B, K))]
        off, o = {}, 0
        for k, dt, sh in lay:
            n = int(np.prod(sh)) * np.dtype(dt).itemsize; off[k] = (o, n, dt, sh); o += -(-n // 64) * 64
        hbuf = torch.zeros(o, dtype=torch.uint8, pin_memory=True); dbuf = torch.zeros(o, dtype=torch.uint8, device=dev)
        hn = hbuf.numpy()
        host = {k: hn[a:a + n].view(dt).reshape(sh) for k, (a, n, dt, sh) in off.items()}
        tdt = {np.int16: torch.int16, np.float16: torch.float16, np.uint8: torch.uint8}
        d = {k: dbuf[a:a + n].view(tdt[dt]).view(sh) for k, (a, n, dt, sh) in off.items()}
        host['tmask'][:, 0] = 1; host['cmask'][:, 0] = 1; host['cp'][:] = -1
        dbuf.copy_(hbuf)

        def run():
            b = dict(ti=d['ti'], tf=d['tf'].float(), tmask=d['tmask'].bool(), ct=d['ct'].long(), cA=d['cA'].long(), cB=d['cB'].long(),
                     cI=d['cI'].long(), cY=d['cY'].long(), cd=d['cd'].float(), cp=d['cp'].long(), cmask=d['cmask'].bool())
            lg, v = self.fwd(b)
            return torch.cat([v, lg.reshape(-1)])
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.inference_mode():
            for _ in range(2): run()
        torch.cuda.current_stream().wait_stream(s)
        gr = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(gr):
            out = run()
        hout = torch.empty(out.shape, dtype=torch.float32, pin_memory=True)
        g = (gr, host, dbuf, hbuf, out, hout)
        self.graphs[(B, T, K)] = g
        return g


class EnsModule(torch.nn.Module):
    """several AttnNets as one: logits = log mean softmax (prob) or mean logits (logit) over the members; value = mean"""
    def __init__(self, ms, mode):
        super().__init__(); self.ms = torch.nn.ModuleList(ms); self.mode = mode; self.dyn = ms[0].dyn

    def forward(self, b):
        outs = [m(b) for m in self.ms]
        lg = torch.stack([o[0].float() for o in outs]); v = torch.stack([o[1].float() for o in outs]).mean(0)
        if self.mode == 'logit': out = lg.mean(0)
        else: out = torch.logsumexp(torch.log_softmax(lg, -1), 0) - math.log(len(self.ms))
        return out.masked_fill(lg[0] < -1e8, -1e9), v   # masked candidates (AttnNet.logits: -1e9) stay masked


class EnsNet(Net):
    """INFER_ENS: the ensemble of the listed net files, served under any net name"""
    def __init__(self, listfile):
        self.path, self.key, self.graphs = listfile, None, {}
        paths = [x.strip() for x in open(listfile) if x.strip() and not x.lstrip().startswith('#')]
        ms = []
        for p in paths:
            spec, sd = read_rust_net(p)
            m = AttnNet(d=spec['d'], layers=spec['layers'], heads=spec['heads'], ffn=spec['ffn'], dyn=spec['dyn'])
            load_rust_net(m, spec, sd, p)
            ms.append(m)
        assert len({m.dyn for m in ms}) == 1, f'{listfile}: members read different dyn widths'
        self.m = EnsModule(ms, ENS_MODE).to(dev).eval(); self.dyn = ms[0].dyn
        log(f'ensemble {listfile}: {len(ms)} nets, {ENS_MODE} mean')

    def refresh(self):
        return False


def get_net(path):
    with _nets_lock:
        if ENS: path = ENS
        n = _nets.get(path)
        if n is None:
            n = _nets[path] = EnsNet(path) if ENS else Net(path)
            while len(_nets) > 4: del _nets[next(iter(_nets))]
        return n


def recv_exact(conn, mv):
    got = 0
    while got < len(mv):
        k = conn.recv_into(mv[got:])
        if k == 0: raise EOFError
        got += k


class Conn:
    def __init__(self, conn):
        self.c = conn; self.cap = 0
        self.nb = self.nr = self.ne = self.ncap = 0; self.t_gpu = self.t_all = 0.0; self.t_last = time.time()

    def buf(self, n):
        if n > self.cap:
            self.cap = max(n, 2 * self.cap, 1 << 20); self.raw = bytearray(self.cap); self.mv = memoryview(self.raw)
        return self.mv[:n]

    def hello(self):
        h = bytearray(8); recv_exact(self.c, memoryview(h))
        magic, n = struct.unpack('<II', h)
        if magic != MAGIC_HELLO: raise ValueError(f'bad hello {magic:#x}')
        p = bytearray(n); recv_exact(self.c, memoryview(p))
        self.path = p.decode()
        try:
            with _gpu:
                self.net = get_net(self.path); fresh = self.net.refresh()
            err = b''
        except Exception as e:   # noqa: BLE001 — the message goes back to sh_env, which stops
            err = f'{self.path}: {e!r}'.encode()
        self.c.sendall(struct.pack('<II', MAGIC_OK, len(err)) + err)
        if err: raise RuntimeError(err.decode())
        log(f'conn: {self.path} ({"bf16" if BF16 else "fp32"}{", weights reloaded" if fresh else ""}, {len(self.net.graphs)} graphs)')

    def batch(self):
        h = bytearray(20)
        try: recv_exact(self.c, memoryview(h))
        except EOFError: return False
        magic, B, NT, NK, DYN = struct.unpack('<IIIII', h)
        if magic != MAGIC_BATCH: raise ValueError(f'bad batch {magic:#x}')
        if DYN != self.net.dyn: raise ValueError(f'{DYN} dyn features, the net reads {self.net.dyn}')
        t0 = time.time()
        sz = [('tn', np.uint16, B), ('kc', np.uint16, B), ('ti', np.int16, NT * TI), ('tf', np.float16, NT * TF), ('cp', np.int16, NK * 2),
              ('cA', np.uint16, NK), ('cB', np.uint16, NK), ('cI', np.uint16, NK), ('cd', np.float16, NK * DYN), ('ct', np.uint8, NK), ('cY', np.uint8, NK)]
        tot = sum(np.dtype(dt).itemsize * n for _, dt, n in sz)
        mv = self.buf(tot); recv_exact(self.c, mv)
        a, o = {}, 0
        for k, dt, n in sz: a[k] = np.frombuffer(mv, dt, n, o); o += np.dtype(dt).itemsize * n
        tn, kc = a['tn'].astype(np.int64), a['kc'].astype(np.int64)
        Tm, Km = int(tn.max()), int(kc.max())
        Bb, Tb, Kb = bucket(BB, B), bucket(TB, Tm), bucket(KB, Km)
        with _gpu:
            t1 = time.time()
            if GRAPHS and Bb and Tb and Kb:
                if (Bb, Tb, Kb) not in self.net.graphs: self.ncap += 1
                gr, hv, dbuf, hbuf, dout, hout = self.net.graph(Bb, Tb, Kb)
                out = self.graphed(a, tn, kc, B, NT, NK, DYN, Bb, Kb, gr, hv, dbuf, hbuf, dout, hout)
            else:
                out = self.eager(a, tn, kc, B, NT, NK, DYN, Tm, Km); self.ne += 1
            t2 = time.time()
        self.c.sendall(struct.pack('<III', MAGIC_OUT, B, NK) + out.astype('<f4', copy=False).tobytes())
        self.nb += 1; self.nr += B; self.t_gpu += t2 - t1; self.t_all += time.time() - t0
        if LOG_EVERY > 0 and time.time() - self.t_last > LOG_EVERY: self.stats(); self.t_last = time.time()
        return True

    @staticmethod
    def scatter(tn, B):
        """(row, column) of each flat item when B requests of tn items each are laid out as rows"""
        rows = np.repeat(np.arange(B), tn); off = np.cumsum(tn) - tn
        return rows, np.arange(int(tn.sum())) - np.repeat(off, tn)

    def graphed(self, a, tn, kc, B, NT, NK, DYN, Bb, Kb, gr, hv, dbuf, hbuf, dout, hout):
        tr, tc = self.scatter(tn, B); kr, kcol = self.scatter(kc, B)
        for k in ('ti', 'tf', 'tmask', 'ct', 'cA', 'cB', 'cI', 'cY', 'cd', 'cmask'): hv[k][:B] = 0
        hv['cp'][:B] = -1
        hv['ti'][tr, tc] = a['ti'].reshape(NT, TI); hv['tf'][tr, tc] = a['tf'].reshape(NT, TF); hv['tmask'][tr, tc] = 1
        hv['cp'][kr, kcol] = a['cp'].reshape(NK, 2); hv['cd'][kr, kcol] = a['cd'].reshape(NK, DYN); hv['cmask'][kr, kcol] = 1
        for k in ('ct', 'cY'): hv[k][kr, kcol] = a[k]
        for k in ('cA', 'cB', 'cI'): hv[k][kr, kcol] = a[k].view(np.int16)
        hv['tmask'][:, 0] = 1; hv['cmask'][:, 0] = 1   # padding rows: one token / candidate each (no all-masked softmax)
        dbuf.copy_(hbuf, non_blocking=True); gr.replay(); hout.copy_(dout, non_blocking=True); torch.cuda.current_stream().synchronize()
        o = hout.numpy()
        lg = o[Bb:].reshape(Bb, Kb)[:B]
        return np.concatenate([o[:B], lg[np.arange(Kb)[None] < kc[:, None]]])

    def eager(self, a, tn, kc, B, NT, NK, DYN, Tm, Km):
        T = lambda x: torch.from_numpy(np.ascontiguousarray(x)).to(dev)
        tr, tc = self.scatter(tn, B); kr, kcol = self.scatter(kc, B)
        z = lambda sh, dt, v=0: torch.full(sh, v, dtype=dt, device=dev)
        ti = z((B, Tm, TI), torch.int16); ti[T(tr), T(tc)] = T(a['ti'].reshape(NT, TI))
        tf = z((B, Tm, TF), torch.float32); tf[T(tr), T(tc)] = T(a['tf'].reshape(NT, TF)).float()
        tm = z((B, Tm), torch.bool, False); tm[T(tr), T(tc)] = True
        km = z((B, Km), torch.bool, False); km[T(kr), T(kcol)] = True
        def cand(x, sh=(), dt=torch.long, v=0):
            t = z((B, Km) + sh, dt, v); t[T(kr), T(kcol)] = T(x).to(dt); return t
        b = dict(ti=ti, tf=tf, tmask=tm, ct=cand(a['ct']), cA=cand(a['cA'].astype(np.int64)), cB=cand(a['cB'].astype(np.int64)),
                 cI=cand(a['cI'].astype(np.int64)), cY=cand(a['cY']), cd=cand(a['cd'].reshape(NK, DYN), (DYN,), torch.float32),
                 cp=cand(a['cp'].reshape(NK, 2), (2,), torch.long, -1), cmask=km)
        with torch.inference_mode():
            lg, v = self.net.fwd(b)
        return torch.cat([v, lg[km]]).cpu().numpy()

    def stats(self):
        if self.nb: log(f'  {self.nb} batches, {self.nr} requests (mean {self.nr / self.nb:.1f}), {1000 * self.t_all / self.nb:.2f} ms/batch '
                        f'({1000 * self.t_gpu / self.nb:.2f} on the GPU side), {self.ncap} captures, {self.ne} eager')


def serve(conn):
    s = Conn(conn)
    try:
        s.hello()
        while s.batch(): pass
    except Exception as e:   # noqa: BLE001 — one connection's failure does not stop the server
        log(f'conn error: {e!r}')
    finally:
        s.stats(); conn.close()


def main():
    path = os.path.abspath(sys.argv[1])
    torch.set_num_threads(2)
    for q in (path, path + '.tmp'):
        if os.path.exists(q): os.remove(q)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); srv.bind(path + '.tmp'); srv.listen(16)
    os.replace(path + '.tmp', path)   # the socket appears only once it accepts (the trainer waits for the file)
    log(f'infer_server on {path}, device {dev}{" " + torch.cuda.get_device_name(dev) if dev.type == "cuda" else ""}, '
        f'{"bf16" if BF16 else "fp32"}, graphs {GRAPHS}')
    while True:
        c, _ = srv.accept()
        threading.Thread(target=serve, args=(c,), daemon=True).start()


if __name__ == '__main__':
    main()

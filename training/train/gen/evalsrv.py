"""Client of the Rust layout evaluator `sh_env serve [threads] [cap]` (stronghold-rs src/serve.rs: JSON lines on
stdin / stdout; ops states / eval / drop / info / quit).

- A reader thread drains stdout into a queue, so every wait has a timeout (`Timeout`) and a dead process is noticed
  (`Dead`); the caller restarts with `restart()`. State ids are tagged with the server generation `gen`: ids from before a
  restart are invalid (the pool died with the process).
- `eval_many` pipelines several eval requests (the server answers them in order, each one a parallel batch of
  plans × seeds on its worker threads) — fewer idle workers between states.
- The pool is counted here as well (`held`), and `states` refuses to ask past the cap.
- stderr goes to a log file; the process runs at `nice` (inherits the caller's scope / memory cap).
"""
import os, json, time, queue, threading, subprocess


class Timeout(Exception): pass
class Dead(Exception): pass


class Evaluator:
    def __init__(self, binary, threads, cap=4000, env=None, log=None, stderr_path=None, nice=0, t_eval=300.0, t_states=900.0, eval_extra=None, states_extra=None):
        self.binary, self.threads, self.cap, self.env = binary, int(threads), int(cap), dict(env or os.environ)
        # fields added to every eval / states request (2026-12-05: prepEnd; real / gen / diy / lowlp — src/serve.rs)
        self.eval_extra, self.states_extra = dict(eval_extra or {}), dict(states_extra or {})
        self.log = log or (lambda *a: None)
        self.stderr_path, self.nice, self.t_eval, self.t_states = stderr_path, int(nice), float(t_eval), float(t_states)
        self.p = None; self.gen = 0; self.held = 0; self.restarts = 0
        self.start()

    def start(self):
        cmd = [self.binary, 'serve', str(self.threads), str(self.cap)]
        if self.nice: cmd = ['nice', '-n', str(self.nice)] + cmd
        err = open(self.stderr_path, 'a') if self.stderr_path else subprocess.DEVNULL
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, text=True, env=self.env, bufsize=1)
        try: open(f'/proc/{self.p.pid}/oom_score_adj', 'w').write('1000')   # under a memory cap the evaluator goes first
        except OSError: pass
        self.q = queue.Queue()
        p, q = self.p, self.q
        def reader():
            for line in p.stdout: q.put(line)
            q.put(None)
        threading.Thread(target=reader, daemon=True).start()
        self.gen += 1; self.held = 0
        r = self._recv(120)
        if r.get('op') != 'ready': raise Dead(f'no ready line: {r}')
        self.ready = r
        self.log(f'evaluator up (generation {self.gen}): {r}')

    def alive(self):
        return self.p is not None and self.p.poll() is None

    def close(self, timeout=20):
        if not self.p: return
        try:
            if self.alive(): self.p.stdin.write('{"op":"quit"}\n'); self.p.stdin.flush(); self.p.wait(timeout=timeout)
        except Exception: pass
        if self.alive():
            self.p.kill()
            try: self.p.wait(timeout=10)
            except Exception: pass
        self.p = None

    def restart(self, why=''):
        self.restarts += 1
        self.log(f'evaluator restart #{self.restarts}: {why}')
        try:
            if self.alive(): self.p.kill(); self.p.wait(timeout=10)
        except Exception: pass
        self.p = None
        time.sleep(2)
        self.start()

    def _send(self, req):
        if not self.alive(): raise Dead('process gone')
        try: self.p.stdin.write(json.dumps(req, separators=(',', ':')) + '\n'); self.p.stdin.flush()
        except (BrokenPipeError, OSError) as e: raise Dead(f'write failed: {e}')

    def _recv(self, timeout):
        try: line = self.q.get(timeout=timeout)
        except queue.Empty: raise Timeout(f'no reply in {timeout:.0f} s')
        if line is None: raise Dead(f'evaluator exited (code {self.p.poll() if self.p else None})')
        return json.loads(line)

    # ---- ops ----
    def states(self, n, seed0, net, hardban=0.3, pn=0.4, boss='all', **kw):
        """→ ([(id, state)], done message). Ids are (gen, id)."""
        if self.held + n > self.cap: raise RuntimeError(f'pool would exceed the cap: {self.held} + {n} > {self.cap}')
        self._send(dict(op='states', n=int(n), seed0=int(seed0), net=net, hardban=hardban, pn=pn, boss=boss, **{**self.states_extra, **kw}))
        out = []
        t_end = time.time() + self.t_states
        while True:
            m = self._recv(max(1.0, t_end - time.time()))
            if 'error' in m: raise RuntimeError(f'states: {m["error"]}')
            if m.get('done'):
                self.held = int(m.get('pool', self.held + len(out)))
                return [((self.gen, i), s) for i, s in out], m
            out.append((m['id'], m['state']))

    def eval_many(self, reqs):
        """reqs: [(id, plans, seeds)] → replies in order (dicts with res / pos / v / err / ms / wall_ms). Requests for ids
        of an older generation are answered with {'error': 'stale'} without asking the server."""
        return self.eval_recv(self.eval_send(reqs))

    def eval_send(self, reqs):
        """the sending half of eval_many (Mux sends to both evaluators before reading either)"""
        sent = []
        for sid, plans, seeds in reqs:
            if sid[0] != self.gen: sent.append(None); continue
            self._send({'op': 'eval', 'id': sid[1], 'plans': plans, 'seeds': [int(x) for x in seeds], **self.eval_extra})
            sent.append(sid)
        return sent

    def eval_recv(self, sent):
        out = []
        for sid in sent:
            if sid is None: out.append({'error': 'stale'}); continue
            m = self._recv(self.t_eval)
            if m.get('id') != sid[1]: raise Dead(f'reply out of order: {m.get("id")} for {sid[1]}')
            out.append(m)
        return out

    def coop_states(self, n, seed0, net, pn=1.0, **kw):
        """联合模拟 positions (a server started with ECON_MODE=mode_multi_abyss; src/serve.rs coop_states) → ([(id, state)], done)"""
        if self.held + n > self.cap: raise RuntimeError(f'pool would exceed the cap: {self.held} + {n} > {self.cap}')
        self._send(dict(op='coop_states', n=int(n), seed0=int(seed0), net=net, pn=pn, **kw))
        out = []
        t_end = time.time() + self.t_states
        while True:
            m = self._recv(max(1.0, t_end - time.time()))
            if 'error' in m: raise RuntimeError(f'coop_states: {m["error"]}')
            if m.get('done'):
                self.held = int(m.get('pool', self.held + len(out)))
                return [((self.gen, i), s) for i, s in out], m
            out.append((m['id'], m['state']))

    def drop(self, ids):
        ids = [i[1] for i in ids if i[0] == self.gen]
        if not ids: return
        self._send({'op': 'drop', 'ids': ids})
        m = self._recv(60)
        self.held = int(m.get('pool', max(0, self.held - len(ids))))

    def info(self):
        self._send({'op': 'info'})
        return self._recv(60)


class Mux:
    """Two evaluators behind one interface (rl_gen --coop-frac, 2026-12-16): 's' the solo one (states), 'c' a co-op one (a
    server with ECON_MODE=mode_multi_abyss: coop_states). Ids are (name, (gen, id)); eval_many sends every request to both
    before reading either, so both run at once; restart() restarts both (the held-out states are rebuilt)."""
    def __init__(self, evs):
        self.evs = dict(evs)

    def valid(self, sid):
        return sid[1][0] == self.evs[sid[0]].gen

    def held(self, name):
        return self.evs[name].held

    def states(self, *a, **kw):
        got, done = self.evs['s'].states(*a, **kw)
        return [(('s', i), s) for i, s in got], done

    def coop_states(self, *a, **kw):
        got, done = self.evs['c'].coop_states(*a, **kw)
        return [(('c', i), s) for i, s in got], done

    def eval_many(self, reqs):
        sent = {}
        for k, ev in self.evs.items():
            sub = [(j, (sid[1], plans, seeds)) for j, (sid, plans, seeds) in enumerate(reqs) if sid[0] == k]
            if sub: sent[k] = ([j for j, _ in sub], ev.eval_send([r for _, r in sub]))
        out = [None] * len(reqs)
        for k, (js, s) in sent.items():
            for j, m in zip(js, self.evs[k].eval_recv(s)): out[j] = m
        return out

    def drop(self, ids):
        for k, ev in self.evs.items():
            sub = [i[1] for i in ids if i[0] == k]
            if sub: ev.drop(sub)

    def info(self):
        return {k: ev.info() for k, ev in self.evs.items()}

    def restart(self, why=''):
        for ev in self.evs.values(): ev.restart(why)

    def close(self):
        for ev in self.evs.values(): ev.close()

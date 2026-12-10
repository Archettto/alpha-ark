"""Latency / throughput of serve_gen.py: replays recorded requests (serve_gen.py --dump) against running servers.
usage: python3 bench_gen.py <requests.jsonl> <port[,port…]> [--n 300] [--conc 1] [--K 16,8,0] [--mode a]
Per setting: requests, wall time, requests / s, client latency mean / p50 / p90 / max (ms), the server's own ms, by round
type, and what was picked (changed, source, fallbacks). Standard library only.
"""
import sys, json, time, argparse, threading, urllib.request
import statistics as S

ap = argparse.ArgumentParser()
ap.add_argument('req'); ap.add_argument('ports')
ap.add_argument('--n', type=int, default=300); ap.add_argument('--conc', type=int, default=1)
ap.add_argument('--K', default='16,8,0'); ap.add_argument('--mode', default='a')
args = ap.parse_args()
ports = [int(p) for p in args.ports.split(',')]
reqs = [json.loads(l) for l in open(args.req)][:args.n]


def post(port, body):
    r = urllib.request.Request(f'http://127.0.0.1:{port}/', data=body, headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(r, timeout=600) as f: return json.loads(f.read())


def pct(a, q): a = sorted(a); return a[min(len(a) - 1, int(q * len(a)))]


for K in [int(k) for k in args.K.split(',')]:
    mode = args.mode if K > 0 or args.mode == 'b' else 'a'
    out = [None] * len(reqs); nxt = [0]; lock = threading.Lock()

    def worker(w):
        while True:
            with lock:
                i = nxt[0]; nxt[0] += 1
            if i >= len(reqs): return
            body = dict(reqs[i]); body['mode'] = mode; body['K'] = K
            t0 = time.perf_counter(); o = post(ports[i % len(ports)], json.dumps(body).encode()); dt = (time.perf_counter() - t0) * 1000
            out[i] = (dt, o, bool(reqs[i]['state'].get('boss')))

    t0 = time.perf_counter()
    th = [threading.Thread(target=worker, args=(w,)) for w in range(args.conc)]
    for t in th: t.start()
    for t in th: t.join()
    wall = time.perf_counter() - t0
    print(f'mode {mode} K {K}: {len(reqs)} requests, {args.conc} clients, {len(ports)} servers: {wall:.1f} s, {len(reqs) / wall:.1f} req/s')
    for name, sel in (('all', lambda b: True), ('normal', lambda b: not b), ('leader', lambda b: b)):
        R = [x for x in out if sel(x[2])]
        if not R: continue
        lat = [x[0] for x in R]; sms = [x[1].get('ms', 0) for x in R]
        src = {}
        for x in R: src[x[1].get('src')] = src.get(x[1].get('src'), 0) + 1
        fb = sum(1 for x in R if x[1].get('fallback'))
        print(f'  {name:6s} n {len(R):4d}  latency mean {S.mean(lat):6.1f}  p50 {pct(lat, .5):6.1f}  p90 {pct(lat, .9):6.1f}  max {max(lat):6.1f} ms'
              f'  server {S.mean(sms):6.1f} ms  changed {sum(1 for x in R if x[1].get("changed")) / len(R) * 100:4.0f}%  src {src}  fallbacks {fb}')

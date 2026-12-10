"""Loads a build_data.py directory onto the device and serves batches for the generator."""
import json, os
import numpy as np
import torch

from model import Tables


class GenData:
    def __init__(s, d, dev, chunk=20000):
        s.dir = d; s.dev = dev
        s.info = json.load(open(f'{d}/info.json'))
        L = lambda k: np.load(f'{d}/{k}.npy', mmap_mode='r')
        s.meta = np.array(L('meta')); s.val = np.array(L('val'))
        s.N = len(s.meta); s.T = s.info['T']
        dm_cls = np.load(f'{d}/dm_cls.npy')
        s.NT = int((dm_cls > 0).sum(1).max())                                  # deploy tiles actually used
        s.P = int(s.meta[:, 7].max())                                          # most pieces to place in one state
        tabs = dict(rg_off=np.load(f'{d}/rg_off.npy'), rg_n=np.load(f'{d}/rg_n.npy'), dm_tiles=np.load(f'{d}/dm_tiles.npy')[:, :s.NT],
                    dm_cls=dm_cls[:, :s.NT], routes=np.load(f'{d}/routes.npy'))
        s.tb = Tables(tabs, dev)
        def up(k, dt):   # mmap -> device in chunks (no full host copy)
            a = L(k); out = torch.empty(a.shape, dtype=dt, device=dev)
            for i in range(0, len(a), chunk): out[i:i + chunk] = torch.as_tensor(np.ascontiguousarray(a[i:i + chunk])).to(dev, dt)
            return out
        s.A = dict(sid=up('sid', torch.int16), sf=up('sf', torch.float16), smask=up('smask', torch.uint8), gl=up('gl', torch.float16),
                   ecnt=up('ecnt', torch.float16), stage=up('stage', torch.int8), bossid=up('bossid', torch.int8), kind=up('kind', torch.int8),
                   pcls=up('pcls', torch.int8), rg=up('rg', torch.int16), tok=up('tok', torch.int8), tokd=up('tokd', torch.int8),
                   ys=up('ys', torch.int8), ds=up('ds', torch.int8), yb=up('yb', torch.int8), db=up('db', torch.int8),
                   dm=up('dm', torch.int16), rt=up('rt', torch.int32))
        # fielded slots per state, padded with T
        kind = s.A['kind'].long()
        isf = kind == 2
        order = torch.where(isf, torch.arange(s.T, device=dev).expand_as(kind), torch.full_like(kind, s.T))
        fsl = order.sort(1).values[:, :s.P]
        s.fsl = fsl.to(torch.int8); s.fval = fsl < s.T

    def split_idx(s, which, best_only=False):
        sp = s.meta[:, 5]
        m = {'train': sp >= 2, 'val': sp == 1, 'test': sp == 0}[which]
        if best_only: m = m & (s.meta[:, 6] == 1)
        return np.where(m)[0]

    def batch(s, idx):
        """idx: LongTensor on the device"""
        A = s.A; T = s.T
        fsl = s.fsl[idx].long(); fval = s.fval[idx]
        pcls = A['pcls'][idx].long(); rg = A['rg'][idx].long()
        ext = lambda x, fill: torch.cat([x, torch.full((x.shape[0], 1), fill, dtype=x.dtype, device=x.device)], 1)
        dm = A['dm'][idx].long()
        tok = A['tok'][idx].long(); kind = A['kind'][idx].long()
        tok_t = torch.where(kind == 3, tok, torch.full_like(tok, -1))
        bt = dict(sid=A['sid'][idx].long(), sf=A['sf'][idx].float(), smask=A['smask'][idx].long(), gl=A['gl'][idx].float(),
                  ecnt=torch.log1p(A['ecnt'][idx].float()), stage=A['stage'][idx].long(), bossid=A['bossid'][idx].long(),
                  kind=kind, pcls=pcls, fsl=fsl, fval=fval,
                  fpcls=torch.gather(ext(pcls, 1), 1, fsl), frg=torch.gather(ext(rg, 0), 1, fsl),
                  tiles=s.tb.dm_tiles[dm], tcls=s.tb.dm_cls[dm], route=s.tb.routes[A['rt'][idx].long()],
                  tok_t=tok_t, tok_d=torch.where(kind == 3, A['tokd'][idx].long(), torch.zeros_like(tok)))
        ys = A['ys'][idx].long()   # built-in layout (for the start-conditioned variant)
        bt['st_t'] = torch.where(kind == 2, ys, torch.full_like(ys, -1)); bt['st_d'] = A['ds'][idx].long()
        return bt

    def targets(s, idx, which):
        A = s.A
        if which == 'start': return A['ys'][idx].long(), A['ds'][idx].long()
        return A['yb'][idx].long(), A['db'][idx].long()

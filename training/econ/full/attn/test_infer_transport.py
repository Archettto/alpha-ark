"""Local transport checks. Set SH_TEST_ENV and SH_TEST_NET to check the full protocol."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE))
import infer_transport as tr


class TransportTests(unittest.TestCase):
    def test_loopback(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, SH_INFER_TCP='1'):
            path = str(Path(tmp) / 'net.sock')
            server, url = tr.listen(path, 2)
            self.assertEqual(tr.endpoint(path), url)
            with server, socket.create_connection(('127.0.0.1', int(url.split(':')[-1])), timeout=5) as client:
                with tr.accept(server) as conn:
                    client.sendall(b'hello')
                    self.assertEqual(conn.recv(5), b'hello')
            with self.assertRaises(ValueError):
                tr.listen('tcp://0.0.0.0:1234', 1)
        with patch.object(tr.os, 'name', 'posix'):
            self.assertEqual(tr.model_path(r'\\?\C:\models\a'), '/mnt/c/models/a')

    def check_training_sample(self, out):
        import numpy as np
        import torch
        from model import AttnNet
        from tokens import Run, check, T_OFFER

        run = Run(str(out), obs=False)
        self.assertEqual((run.meta['roundTraits'], run.meta['offerDetail']), (1, 1))
        bad = check(run)['bad']
        self.assertEqual(bad['ptr'] + bad['ptr_missing'], 0)
        s = next(int(i) for i in np.flatnonzero(run.ct[run.koff[:-1]] == T_OFFER)
                 if run.tf[run.toff[i], 29] > 0 and (run.tf[run.toff[i]:run.toff[i+1], 21] > 0).any())
        ti, tf, cp, _ = run.step(s)
        a, z = run.koff[s:s+2]
        ti, tf, cp = ti.copy(), tf.copy(), cp.copy()
        self.assertTrue(np.all(tf[cp[:, 0], 16] == 1))
        b = {k: torch.tensor(getattr(run, k)[a:z], dtype=torch.long)[None] for k in ('ct', 'cA', 'cB', 'cI')}
        b['cY'] = torch.tensor(np.fromfile(out/'cY.u8', np.uint8)[a:z], dtype=torch.long)[None]
        cd = np.fromfile(out/'cd.f16', np.float16).reshape(run.K, -1)
        b.update(ti=torch.tensor(ti, dtype=torch.long)[None], tf=torch.tensor(tf)[None].requires_grad_(),
                 cp=torch.tensor(cp, dtype=torch.long)[None], cd=torch.tensor(cd[a:z], dtype=torch.float32)[None],
                 tmask=torch.ones((1, len(tf)), dtype=torch.bool), cmask=torch.ones((1, len(cp)), dtype=torch.bool))
        del run
        net = AttnNet(d=32, layers=1, heads=4, ffn=64)
        logits, value = net(b)
        (logits[0, 0] + value.sum()).backward()
        grad = b['tf'].grad[0]
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(abs(grad[0, 29].item()), 0.)
        self.assertGreater(grad[ti[:, 0] == 1, 14:17].abs().sum().item(), 0.)
        self.assertGreater(abs(grad[cp[0, 0], 16].item()), 0.)

    @unittest.skipUnless(os.environ.get('SH_TEST_ENV') and os.environ.get('SH_TEST_NET'),
                         'requires sh_env and an exported solo attention net')
    def test_forward(self):
        import numpy as np
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp)/'infer.sock')
            proc_env = dict(os.environ, SH_INFER_TCP='1', PYTHONUTF8='1', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                            ECON_VERSION='act3autochess@V3_1_1', ECON_MORPHFEAT='1', ECON_BAND='band_random',
                            ECON_CMD_CAND='1', SH_TOK='1', ECON_DIY='0', ECON_REAL='0', SH_EXTREME_STACK='0',
                            SH_TABLES=str(ROOT/'engine/tables_v3_1_1.json'), SH_SCENARIO=str(ROOT/'engine/scenarios/mira325.json'),
                            ECON_TRAIT_FEAT='1', ECON_OFFER_DETAIL='1', SH_MAP_FEAT='1')
            for key in ('ECON_INFER_SOCK', 'SH_CURRICULUM', 'SH_ONLY_CORE', 'SH_BOND_BANS', 'ECON_MODE'):
                proc_env.pop(key, None)
            binary = Path(os.environ['SH_TEST_ENV']).resolve()
            net = Path(os.environ['SH_TEST_NET']).resolve()
            def rollout(name):
                out = Path(tmp)/name
                run = subprocess.run([binary, out, 'policy', '1', '123', net, '1', '1'], env=proc_env,
                                     cwd=ROOT/'engine', timeout=120, stderr=subprocess.PIPE, check=True)
                game = json.loads((out/'games.json').read_bytes())['games'][0]
                self.assertFalse(game.get('err'))
                self.assertGreater(game['n'], 0)
                if name == 'remote': self.assertIn(b'[infer]', run.stderr)
                return out
            local = rollout('local')
            p = subprocess.Popen([sys.executable, '-B', HERE/'infer_server.py', path], env=proc_env)
            try:
                for _ in range(600):
                    if os.path.isfile(path): break
                    self.assertIsNone(p.poll())
                    time.sleep(.1)
                proc_env['ECON_INFER_SOCK'] = Path(path).read_text(encoding='ascii').strip()
                remote = rollout('remote')
                self.assertEqual((local/'a.i16').read_bytes(), (remote/'a.i16').read_bytes())
                for name in ('value.f32', 'lg.f32'):
                    np.testing.assert_allclose(np.fromfile(local/name, np.float32),
                                               np.fromfile(remote/name, np.float32), atol=1e-3, rtol=1e-4)
                self.check_training_sample(remote)
            finally:
                p.terminate()
                p.wait(timeout=10)


if __name__ == '__main__':
    unittest.main()

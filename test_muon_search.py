import ast
import contextlib
import io
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from queues import muon_search as bo


class SearchTest(unittest.TestCase):
    def test_initial_design(self):
        self.assertEqual(bo.INITIAL[0], (.0002, None))
        self.assertEqual(len(bo.INITIAL), 6)
        self.assertEqual(set(bo.INITIAL), {(lr, tau) for lr in (.00005, .0002, .0008)
                                           for tau in (None, 25.)})
        for i, point in enumerate(bo.INITIAL):
            self.assertEqual(bo.suggest(bo.INITIAL[:i], [30]*i), point)

    def test_divergence(self):
        import subprocess
        def fake(run, *args):
            if run.parent.name == 'trial_001':
                run.mkdir()
                (run/'train.log').write_text('RuntimeError: loss is nan at iter 700, stopping\n')
                raise subprocess.CalledProcessError(1, 'train')
        with tempfile.TemporaryDirectory() as tmp, patch.object(bo, 'train', fake), \
                patch.object(bo, 'score', return_value=dict(fid=31, cfg=3)), contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            bo.search(root, root, 6, False)
            self.assertTrue((root/'trial_001/diverged').exists())
            self.assertEqual(len(json.loads((root/'ranking.json').read_text())), 5)

    def test_config(self):
        tree = ast.parse(Path('train_jit.py').read_text())
        defaults = {"dtype": "bfloat16"}  # runtime GPU capability selection
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try:
                    defaults[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call) and getattr(node.value.func, 'id', '') == 'exec':
                break
        for point in bo.INITIAL:
            for branch in (None, Path('constant')):
                cmd = bo.command(Path('run'), Path('data'), point, branch)
                cfg = defaults.copy()
                with patch('sys.argv', cmd[1:]), contextlib.redirect_stdout(io.StringIO()):
                    exec(Path('configurator.py').read_text(), cfg)
                self.assertEqual(cfg['max_updates'], 125100)
                self.assertEqual(cfg['batch_size']*cfg['gradient_accumulation_steps'], 1024)
                self.assertEqual(cfg['muon_adjust_lr'], 'match_rms_adamw')
                self.assertEqual(cfg['blr'], point[0])
                self.assertEqual(cfg['mup_base_width'], 768)
                self.assertTrue(cfg['jit_width_transfer'])
                self.assertTrue(cfg['replay_inputs'])
                self.assertEqual(cfg['grad_clip'], 1.)
                self.assertFalse(cfg['muon_independent'])
                self.assertEqual(cfg['aux_lr_mult'], 1.)
                self.assertEqual((cfg['settle_tol'], cfg['converge_tol']), (0.,0.))
                self.assertAlmostEqual(cfg['blr']*cfg['weight_decay']*bo.PER,
                                       1/point[1] if point[1] else 0.)
                if branch:
                    self.assertEqual(cfg['cooldown_from']+cfg['cooldown_updates'], 125100)

    def test_resume_extend(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(bo, 'train') as train, \
                patch.object(bo, 'score') as score, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            score.side_effect = RuntimeError('preemption')
            with self.assertRaises(RuntimeError):
                bo.search(root, root, 8, False)
            self.assertFalse((root/'trial_002').exists())
            score.side_effect = lambda run, data, e: dict(fid=30+int(run.parent.name[-2:])%3, cfg=3)
            bo.search(root, root, 5, False)
            saved = (root/'trial_005/point.json').read_text()
            bo.search(root, root, 12, False)
            self.assertEqual(train.call_count, 13)
            self.assertEqual(saved, (root/'trial_005/point.json').read_text())
            rows = json.loads((root/'ranking.json').read_text())
            self.assertEqual(len(rows), 12)
            self.assertEqual(rows[0]['scores']['100']['fid'], 30)
            self.assertEqual(len({(r['reference_lr'],r['tau_epochs']) for r in rows}),12)
            with self.assertRaises(RuntimeError):
                bo.search(root, root, 12, True)

    def test_parallel_matches_sequential(self):
        # Fake workers: each trial takes two polls, then writes a score derived from its point.
        def fid(point):
            return 20 + abs(math.log(point[0]/.0004)) + (0 if point[1] is None else math.log(point[1])/10)
        class Worker:
            live = set()
            peak = 0
            def __init__(self, cmd, **kw):
                self.slot = Path(cmd[cmd.index('--root')+1])/f'trial_{int(cmd[cmd.index("--slot")+1]):03d}'
                self.polls = 0
                Worker.live.add(self.slot)
                Worker.peak = max(Worker.peak, len(Worker.live))
            def poll(self):
                self.polls += 1
                if self.polls < 2:
                    return None
                point = json.loads((self.slot/'point.json').read_text())
                if self.slot.name == 'trial_003':
                    (self.slot/'diverged').write_text('nan')
                else:
                    (self.slot/'result.json').write_text(json.dumps({'100': dict(fid=fid(point), cfg=3)}))
                Worker.live.discard(self.slot)
                self.returncode = 0
                return 0
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            seq, par = Path(tmp)/'seq', Path(tmp)/'par'
            def fake_slot(slot, data, point, cooldown):
                if slot.name == 'trial_003':
                    (slot/'diverged').write_text('nan')
                    return 'diverged'
                values = {'100': dict(fid=fid(point), cfg=3)}
                (slot/'result.json').write_text(json.dumps(values))
                return values
            with patch.object(bo, 'run_slot', fake_slot):
                bo.search(seq, seq, 9, False)
            par.mkdir()
            with patch.object(bo.subprocess, 'Popen', Worker), patch.object(bo.time, 'sleep', lambda s: None):
                bo.dispatch(par, par, 9, False, 2)
            self.assertEqual(Worker.peak, 2)
            for i in range(1, 10):
                self.assertEqual((seq/f'trial_{i:03d}/point.json').read_text(),
                                 (par/f'trial_{i:03d}/point.json').read_text())
            self.assertEqual((seq/'ranking.json').read_text(), (par/'ranking.json').read_text())

    def test_adapts(self):
        a = bo.suggest(bo.INITIAL, [12,22,30,40,26,34])
        b = bo.suggest(bo.INITIAL, [40,30,22,12,26,34])
        self.assertNotEqual(a,b)
        self.assertEqual(a,bo.suggest(bo.INITIAL, [12,22,30,40,26,34]))


if __name__ == '__main__':
    unittest.main()

"""CPU tests for launch arguments, retries, EMA exports and scoring."""
import ast
import csv
import contextlib
import io
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from queues import jit_regression as q


def parsed(cmd):
    # Use the real configurator with trainer defaults, without importing the GPU trainer.
    source = Path(cmd[1]).read_text().split('config_keys =')[0]
    ns = {'os':os, 'torch': SimpleNamespace(cuda=SimpleNamespace(is_available=lambda:False))}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            try:
                val=ast.literal_eval(node.value)
            except (ValueError,TypeError):
                if node.targets[0].id not in ('dtype','data_root'):
                    continue
                val=eval(compile(ast.Expression(node.value),'', 'eval'),ns)
            ns[node.targets[0].id]=val
    with patch.object(sys,'argv',cmd[1:]), contextlib.redirect_stdout(io.StringIO()):
        exec(Path('configurator.py').read_text(), ns)
    return ns


class RegressionTests(unittest.TestCase):
    def test_arms(self):
        for arm,(size,patch_size,kv,opt,_) in q.ARMS.items():
            c=parsed(q.train_args(arm,Path('data'),Path('run'))+q.flags(init_from='resume'))
            self.assertEqual(c['patch_size'],patch_size)
            self.assertEqual(c['batch_size']*c['gradient_accumulation_steps'],1024)
            self.assertEqual(c['blr']*c['aux_lr_mult'],.0002)
            self.assertEqual(c['mup_base_width'],0)
            self.assertEqual(c['optimizer_type'],opt)
            self.assertEqual(c['kv_prefix_len']>0,kv)
            self.assertEqual(c['in_context_len']>0,not kv)
            for ema in q.EMAS:
                e=parsed(q.eval_args(Path(arm),'data',43785,ema,'out'))
                self.assertEqual(e['final_num_images'],10000)
                self.assertEqual(e['phema_std']>0,ema.startswith('power'))

    def test_restart_and_widen(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)
            args=SimpleNamespace(root=root,data_root=root,execute=True)
            run=root/'adam_kv'
            data=root/'in1k_128'
            (data/'val').mkdir(parents=True)
            (data/'val/meta.json').touch()
            (data/'meta.json').write_text(json.dumps(dict(n=1281167,img_size=128,num_classes=1000)))
            calls=[]
            def job(cmd,log):
                calls.append(cmd)
                if cmd[1]=='train_jit.py':
                    if len(calls)==1:
                        (run/'ckpt.pt').touch()
                        raise InterruptedError()
                    self.assertIn('--init_from=resume',cmd)
                    for e in q.EPOCHS:
                        for stem in ('ckpt','fixed_9996','fixed_9998'):
                            (run/f'{stem}_{e*1251}.pt').touch()
                    (run/'config.json').write_text(json.dumps(dict(resolved=dict(
                        iters_per_epoch=1251,max_iters=81315,effective_batch_size=1024,
                        img_size=128,fwd_gflops=11.87))))
                    return
                grid={'3.0':13,'5.0':12}
                if '--cfg_search=10' in cmd:
                    grid['9.0']=14
                (log.parent/'eval_test.json').write_text(json.dumps(dict(fid=grid,best_fid_cfg=5.,
                    final={'seed':1,'num_images':10000,'5.0':{'fid':11.}})))
            with patch.object(q,'run_job',job), patch.object(q.shutil,'disk_usage',return_value=SimpleNamespace(free=100*2**30)):
                with self.assertRaises(InterruptedError):
                    q.arm_jobs('adam_kv',args)
                q.arm_jobs('adam_kv',args)
                q.arm_jobs('adam_kv',args)
            self.assertEqual(len(calls),2+2*len(q.EPOCHS)*len(q.EMAS))
            with (run/'scaling.csv').open() as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),24)
            self.assertEqual(float(rows[-1]['alpha_since_20']),0.)
            with self.assertRaises(RuntimeError):
                q.claim(run,['changed'])

    def test_ema_files(self):
        import torch
        from jit_common import ema_state_dicts
        # Run the actual checkpoint writer in isolation from training/data initialization.
        fn=next(n for n in ast.parse(Path('train_jit.py').read_text()).body
                if isinstance(n,ast.FunctionDef) and n.name=='save_checkpoint')
        with TemporaryDirectory() as out_dir:
            model=torch.nn.Linear(4,4)
            model.ema_params1=[torch.ones_like(p) for p in model.parameters()]
            model.ema_params2=[torch.full_like(p,2.) for p in model.parameters()]
            extra=[torch.full_like(p,3.) for p in model.parameters()]
            env=dict(torch=torch,os=os,time=__import__('time'),ema_state_dicts=ema_state_dicts,
                     denoiser=model,denoiser_args={},projector=None,masker=None,loss_weighter=None,
                     disp_balancer=None,optimizer=torch.optim.AdamW(model.parameters()),iter_num=20,
                     iters_per_epoch=1,best_fid=0.,config={},wandb_run_id='',train_seconds=0.,
                     phema=None,extra_ema=extra,fixed_exports={20},out_dir=out_dir,keep_iters=0,
                     keep_at=set(),keep_ckpt_at_eval=True,eval_iters=5,max_iters=65)
            exec(compile(ast.Module([fn],type_ignores=[]),'train_jit.py','exec'),env)
            env['save_checkpoint']()
            for i,tag in enumerate(['ckpt','fixed_9996','fixed_9998'],1):
                w=torch.load(Path(out_dir)/f'{tag}_20.pt',weights_only=True)['model_ema1']
                self.assertTrue((w['weight']==i).all())
            saved=torch.load(Path(out_dir)/'ckpt.pt',weights_only=True)
            self.assertTrue((saved['fixed_ema_9998'][0]==3).all())


if __name__=='__main__':
    unittest.main()

"""CPU regressions for the paired tokenizer study."""
import ast
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import dito_benchmark as bench
import dito_sampling
from queues import dito_class
from dito_model import DiTo, DITO_SIZES


class StudyTest(unittest.TestCase):
    def test_balanced(self):
        y = np.arange(60)%5
        a,b = bench.balanced(y,5,10,0),bench.balanced(y,5,50,10)
        self.assertFalse(set(a)&set(b))
        np.testing.assert_array_equal(np.bincount(y[b]),10)
        with self.assertRaises(ValueError):
            bench.balanced(y,5,55,10)

    def test_budget(self):
        for budget in (50,100):
            for cond in (False,True):
                for mode, steps, cfg in bench.variants(cond,budget,[1.5,2.,5.]):
                    self.assertEqual(bench.decoder_nfe(steps,cfg),budget)
        calls = []
        def net(x,t,y):
            calls.append(len(y))
            self.assertEqual(len(x),len(t))
            if len(y)==4:
                self.assertEqual(y.tolist(),[0,1,2,2])
            return torch.zeros_like(x)
        x = torch.rand(2,4,2,2)
        for g in (1.,4.):
            calls.clear()
            out = dito_sampling.integrate(net,x,torch.arange(2),2,50,g,(.1,1.))
            self.assertEqual(sum(calls)//2,bench.generator_nfe(50,g,(.1,1.)))
            self.assertTrue(torch.equal(x,out))

    def test_independent_selection(self):
        candidates = [dict(phase='select',mode='guided',metric='gFID',generator_cfg=g,fid=f)
                      for g,f in ((2,12),(4,13),(7,14))]
        candidates.append(dict(candidates[-1],phase='test',fid=1))
        picks = bench.choose(candidates,4)
        self.assertEqual(picks['guided','fixed']['generator_cfg'],4)
        self.assertEqual(picks['guided','joint']['generator_cfg'],2)

    def test_paired_resume(self):
        class Dataset:
            def __len__(self):
                return 31
            def get(self,idx,flip,rng):
                return np.stack((idx,rng.integers(0,2,len(idx))))
        batches = lambda: dito_sampling.PairedBatches(Dataset(),0,6,None)
        whole = batches()
        for step in range(18):
            np.testing.assert_array_equal(whole(step), batches()(step))

    def test_loader(self):
        with tempfile.TemporaryDirectory() as d, patch.dict(DITO_SIZES,tiny=dict(enc_ch=32,c0=32,c1=32,c2=32)):
            path = Path(d)/'model.pt'
            for classes in (0,3):
                model = DiTo('tiny',16,num_classes=classes)
                ck = dict(model=model.state_dict(),size='tiny',img_size=16,decode_steps=2,
                          zaug_p=.1,train_pflops=1.,train_gflops_per_image=1.,iter_num=1,
                          train_images=3,train_frac=1.)
                if classes:
                    ck.update(num_classes=classes,class_drop_prob=.1)
                torch.save(ck,path)
                loaded = bench.load_vae('dito:'+str(path),'cpu')
                self.assertEqual(loaded.dito_classes,classes)
                self.assertEqual(loaded.training,False)
                self.assertEqual(set(loaded.state_dict()),set(ck['model']))

    def test_queue_flags(self):
        jobs = list(dito_class.plan(Path('/example'),Path('/data/in1k_128'),'S',300270,80,50))
        self.assertEqual(len(jobs),7)
        for arm,stage,cmd,target in jobs:
            if stage not in ('tokenizer','dit'):
                continue
            src = Path(cmd[1]).read_text().split('config_keys =')[0]
            config = dict(dtype='bfloat16')
            for node in ast.parse(src).body:
                if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                    try:
                        config[node.targets[0].id] = ast.literal_eval(node.value)
                    except (ValueError,TypeError):
                        pass
            with patch('sys.argv',cmd[1:]),contextlib.redirect_stdout(io.StringIO()):
                exec(Path('configurator.py').read_text(),config)
            self.assertEqual(config['optimizer_type'],'adamw')
            self.assertEqual(config['warmup_updates'],0)
            self.assertEqual((config['beta1'],config['beta2']),(.9,.999))
            if stage=='dit':
                self.assertEqual(config['batch_size'],256)
                self.assertEqual(config['blr']*config['batch_size']/1024,1e-4)
                self.assertEqual(config['mup_base_width'],0)
                self.assertEqual(config['weight_decay'],0.)
                self.assertEqual(config['vae'],f'dito:/example/{arm}/tokenizer/ckpt_300270.pt')
                self.assertEqual(config['epochs'],80)
                self.assertTrue(config['paired_latent'])
            else:
                self.assertEqual((config['batch_size'],config['lr'],config['weight_decay']),(64,1e-4,.01))
                self.assertEqual(config['class_cond'],arm=='class')
                self.assertEqual(config['max_updates'],300270)
                self.assertEqual(300000 % config['eval_every'],0)


if __name__=='__main__':
    unittest.main()

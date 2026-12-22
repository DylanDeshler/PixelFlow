"""Exercise the real loader, JiT loss and restart indexing on a small synthetic run."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from torch import nn

from data_jit import EpochSampler, MemmapImages, Prefetcher, TrainingStreams, to_model_input
from denoiser import Denoiser


class Probe(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(2.0))

    def forward(self, z, t, labels):
        self.inputs = (z.detach().clone(), t.clone(), labels.clone())
        return z*self.weight


def model(device):
    d = Denoiser.__new__(Denoiser)
    nn.Module.__init__(d)
    d.net = Probe()
    d.num_classes = 1000
    d.P_mean, d.P_std, d.P_std_right = -.8, .8, .8
    d.noise_scale, d.t_eps, d.label_drop_prob = 1., .05, .1
    return d.to(device)


def segment(data, start, stop, state, accum, depth, device):
    batch = 4
    per = len(data)//(batch*accum)
    sampler = EpochSampler(len(data), batch, seed=42, replay_accumulation=accum)
    if start:
        sampler.seek(start//per, start%per*batch*accum)
    loader = Prefetcher(data, sampler, device, workers=2, depth=depth) if depth else None
    streams = TrainingStreams(42, device)
    # Use the actual trainer's consumer, including the asynchronous loader branch.
    source = Path('train_jit.py').read_text()
    fetch = source[source.index('def get_batch('):source.index('phase_acc, phase_clock =')]
    env = dict(input_streams=streams, prefetcher=loader, sampler=sampler, device=device,
               torch=torch, data=data, ex_slot=None, to_model_input=to_model_input, replay_inputs=True)
    exec(fetch, env)
    get_batch = env['get_batch']
    d = model(device)
    opt = torch.optim.AdamW(d.parameters(), lr=.01)
    if state:
        d.load_state_dict(state[0])
        opt.load_state_dict(state[1])
    trace = []
    x, y = get_batch(start*accum)
    for step in range(start, stop):
        opt.zero_grad()
        for micro in range(accum):
            i = step*accum+micro
            loss = d(x, y, streams=streams.diffusion(i))
            trace.append((x.clone(), y.clone(), *d.net.inputs, loss.detach()))
            x, y = get_batch(i+1)
            (loss/accum).backward()
        nn.utils.clip_grad_norm_(d.parameters(), 1.)
        opt.step()
    return trace, copy.deepcopy((d.state_dict(),opt.state_dict()))


class ReplayTest(unittest.TestCase):
    def check_resume(self, device):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            # 29 rows leave 5 unused at accumulation=2, including one full microbatch.
            (p/'meta.json').write_text(json.dumps(dict(n=29,img_size=8,num_classes=1000)))
            np.arange(29*8*8*3).astype('uint8').tofile(p/'images.u8')
            np.save(p/'labels.npy', np.arange(29))
            data = MemmapImages(folder)
            for accum in (1,2):
                per = len(data)//(4*accum)
                end = 2*per+2
                baseline, final = segment(data,0,end,None,accum,3,device)
                state, trace, start = None, [], 0
                for stop, depth in [(1,0),(per,2),(per+1,0),(end,1)]:
                    torch.rand(123, device=device)  # unrelated initialization/eval draws
                    part, state = segment(data,start,stop,state,accum,depth,device)
                    trace.extend(part)
                    start = stop
                torch.testing.assert_close(trace,baseline,rtol=0,atol=0)
                torch.testing.assert_close(state,final,rtol=0,atol=0)
                self.assertTrue(any((row[4]==1000).any() for row in trace))

    def test_cpu(self):
        self.check_resume('cpu')

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA is optional')
    def test_cuda(self):
        self.check_resume('cuda')

    def test_streams(self):
        s = TrainingStreams(0,'cpu')
        before = torch.get_rng_state()
        x = [torch.rand(10,generator=s.at(k,77)) for k in ('flip','label','noise','time')]
        self.assertEqual(len({tuple(row.tolist()) for row in x}),4)
        self.assertTrue(torch.equal(x[0],torch.rand(10,generator=s.at('flip',77))))
        self.assertFalse(torch.equal(x[0],torch.rand(10,generator=s.at('flip',78))))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))


if __name__ == '__main__':
    unittest.main()

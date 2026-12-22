"""Build real JiT blocks and exercise the trainer's optimizer construction on CPU."""
import contextlib
import io
import math
from pathlib import Path
import unittest

import torch
from model_jit import JiT
from jit_optim import make_adamw
from muon import Muon, CombinedOptimizer
import jit_width
from queues.muon_search import INITIAL, PER


def build(net, lr, wd):
    # The trainer is a script that loads ImageNet on import. Run its optimizer
    # section verbatim with the same parameter names as the training wrapper.
    trainer = Path('train_jit.py').read_text()
    section = trainer[trainer.index('trainable = list(denoiser.named_parameters())'):trainer.index('# init these up here')]
    wrapper = torch.nn.Module()
    wrapper.net = net
    env = dict(globals(), denoiser=wrapper, arch={'bottleneck_dim':128}, lr=lr, weight_decay=wd,
               projector=None, masker=None, loss_weighter=None, optimizer_type='muon',
               muon_split_fused=True, muon_adaln=True, is_pixeldit=False, skip_pathway=False,
               adaln_single=False, gated_bottleneck=False, attn_res_adaln=False, tail_blocks=0,
               no_decay=[], decay=[], aux_lr_mult=1., mup_base_width=768, mup_muon='spectral',
               mup_base_bottleneck=0, jit_width_transfer=True, loss_weight_lr_mult=1.,
               beta1=.9, beta2=.95, device_type='cpu', muon_adjust_lr='match_rms_adamw',
               muon_momentum=.95, muon_ns_steps=5, muon_independent=False)
    with contextlib.redirect_stdout(io.StringIO()):
        exec(section, env)
    return env['muon'], env['adamw']


class WidthTest(unittest.TestCase):
    def test_real_groups(self):
        torch.manual_seed(192)
        for w in (192,384,768,1024):
            # Full W192, one representative block and all outside groups for larger widths.
            net = JiT(input_size=128, hidden_size=w, num_heads=w//64, depth=12 if w == 192 else 1,
                      in_context_start=4 if w == 192 else 0, in_context_len=0, kv_prefix_len=32,
                      kv_prefix_class_tokens=True)
            t = net.t_embedder.mlp[2].weight.detach().clone()
            x = net.x_embedder.proj2.weight.detach().clone()
            jit_width.initialize(net)
            torch.testing.assert_close(net.t_embedder.mlp[2].weight, t*math.sqrt(768/w))
            torch.testing.assert_close(net.x_embedder.proj2.weight, x*math.sqrt((128+w)/896))
            for lr, tau in INITIAL:
                wd = 1/(lr*tau*PER) if tau else 0.
                m, a = build(net, lr, wd)
                rows = jit_width.audit(net, m, a, lr, wd)['groups']
                self.assertEqual(set(rows), {n for n,p in net.named_parameters() if p.requires_grad})
                for name, row in rows.items():
                    rate = lr
                    if name.startswith('blocks.') and len(row['shape']) == 2:
                        rate *= math.sqrt(768/w)
                    elif name in ('t_embedder.mlp.2.weight','final_layer.linear.weight',
                                  'final_layer.adaLN_modulation.1.weight'):
                        rate *= 768/w
                    self.assertAlmostEqual(row['peak_lr'], rate)
                    self.assertAlmostEqual(row['wd']*rate, lr*wd if len(row['shape']) > 1 else 0.)
                self.assertEqual(rows['blocks.0.adaLN_modulation.1.weight']['split'], 6)
                self.assertEqual(rows['blocks.0.attn.qkv.weight']['split'], 3)
                self.assertEqual(rows['blocks.0.mlp.w12.weight']['split'], 2)
            if w == 192:
                # Step both optimizers and replay the exact state transfer used on resume.
                for p in net.parameters():
                    if p.requires_grad:
                        p.grad = torch.randn_like(p)
                opt = CombinedOptimizer([m,a])
                opt.step()
                fresh = CombinedOptimizer(list(build(net, lr, wd)))
                fresh.load_state_dict(opt.state_dict())
                self.assertEqual(jit_width.audit(net, *fresh.optimizers, lr, wd)['groups'], rows)
                del fresh, opt
            a.param_groups[0]['peak_lr'] *= 2
            with self.assertRaises(ValueError):
                jit_width.audit(net, m, a, lr, wd)
            del m, a, net


if __name__ == '__main__':
    unittest.main()

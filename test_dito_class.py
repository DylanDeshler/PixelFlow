"""CPU checks with the full DiTo block topology at reduced width."""
import unittest
from unittest.mock import patch

import torch

from dito_model import DITO_SIZES, DiTo


class DiToClassTest(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        self.addCleanup(torch.set_rng_state, torch.get_rng_state())
        torch.manual_seed(123)
        self.x = torch.randn(2, 3, 16, 16)
        self.y = torch.tensor([0, 2])
        self.noise = torch.randn_like(self.x)

    def model(self, classes=3, drop=0.1):
        torch.manual_seed(47)
        tiny = dict(enc_ch=32, c0=32, c1=32, c2=32)
        with patch.dict(DITO_SIZES, tiny=tiny):
            return DiTo('tiny', 16, zaug_p=0.5, num_classes=classes, class_drop_prob=drop)

    def test_legacy_and_matched_streams(self):
        base = self.model(0)
        legacy = base.state_dict()
        self.assertFalse(any('embed_class' in k for k in legacy))
        self.model(0).load_state_dict(legacy, strict=True)
        cond = self.model()
        shared = cond.state_dict()
        self.assertEqual(set(shared) - set(legacy), {'renderer.embed_class.weight'})
        for k in legacy:
            self.assertTrue(torch.equal(legacy[k], shared[k]), k)
        with torch.no_grad():
            self.assertTrue(torch.equal(base.encode(self.x), cond.encode(self.x)))
            self.assertEqual(base.decode(base.encode(self.x), self.noise, 1).shape, self.x.shape)

        def capture(classes):
            model = self.model(classes)
            seen = []
            def record(module, args, kwargs):
                seen.extend([args[0], kwargs['t'], kwargs['z_dec']])
            model.renderer.register_forward_pre_hook(record, with_kwargs=True)
            with torch.no_grad():
                for _ in range(3):
                    model.loss(self.x, self.y if classes else None)
            return seen + [torch.get_rng_state()]
        for a, b in zip(capture(0), capture(3)):
            self.assertTrue(torch.equal(a, b))

    def test_gradients_and_dropout(self):
        for drop, active in [(0., [0, 2]), (1., [3])]:
            model = self.model(drop=drop)
            loss, per_image, t = model.loss(self.x, self.y)
            self.assertEqual(t.shape, (2,))
            self.assertFalse(per_image.requires_grad)
            loss.backward()
            grad = model.renderer.embed_class.weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertEqual(grad.abs().sum(1).nonzero().flatten().tolist(), active)
            self.assertGreater(model.encoder[0].conv_in.weight.grad.abs().sum(), 0)
        model.eval()
        observed = []
        model.renderer.embed_class.register_forward_pre_hook(lambda m, args: observed.append(args[0]))
        model.loss(self.x, self.y)
        self.assertTrue(torch.equal(observed[0], self.y))

    @torch.no_grad()
    def test_cfg(self):
        model = self.model(drop=1.).eval()
        z = model.encode(self.x)
        calls = []
        def record(module, args, kwargs):
            calls.append((args[0], kwargs['t'], kwargs['z_dec'], kwargs['labels']))
        model.renderer.register_forward_pre_hook(record, with_kwargs=True)
        def sample(scale, labels=self.y):
            calls.clear()
            return model.decode(z, self.noise, 1, labels=labels, class_cfg=scale)
        null = sample(0)
        self.assertEqual([len(c[0]) for c in calls], [2])
        self.assertTrue(torch.equal(null, sample(1, None)))
        self.assertTrue(torch.equal(null, sample(1, torch.full_like(self.y, 3))))
        cond = sample(1)
        self.assertEqual([len(c[0]) for c in calls], [2])
        self.assertFalse(torch.equal(null, cond))
        guided = sample(2.5)
        self.assertEqual([len(c[0]) for c in calls], [4])
        for tensor in calls[0][:3]:
            self.assertTrue(torch.equal(*tensor.chunk(2)))
        self.assertTrue(torch.equal(calls[0][2][:2], z))
        self.assertEqual(calls[0][3].tolist(), [3, 3, 0, 2])
        torch.testing.assert_close(guided, null + 2.5 * (cond - null), atol=2e-5, rtol=2e-5)


if __name__ == '__main__':
    unittest.main()

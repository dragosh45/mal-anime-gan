import json
from pathlib import Path
import tempfile
import unittest

import torch

from anime_data import prepare
from check_splits import check
from pilot import setup, update
from style_gan import style_state
from test_data import fixture
from train_baseline import train
from train_style import check_endpoints
from verify_style import feature_maps, style_sensitivity


class StyleTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(28)

    def test_matched_input_stream(self):
        _, old_d, _, _ = setup()
        rng = torch.get_rng_state()
        torch.manual_seed(28)
        _, new_d, _, _ = style_state()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        for p, q in zip(old_d.parameters(), new_d.parameters(), strict=True):
            self.assertTrue(torch.equal(p, q))

    def test_mapping_and_control(self):
        g = style_state()[0].eval()
        z = torch.randn(4, 32, 1, 1)
        rng = torch.get_rng_state()
        center = g.mean_style()
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        self.assertLess(check_endpoints(g, z), 1e-5)
        w = g.styles(z)
        for psi in (0.4, 0.7):
            torch.testing.assert_close(g.styles(z, psi, center)-center, psi*(w-center))
        for psi in (-1, 1.1, float('nan')):
            with self.assertRaises(ValueError):
                g(z, psi, center)
        with self.assertRaises(ValueError):
            g(z, 0.5)
        rgb = g(z)
        self.assertEqual(rgb.shape, (4,3,64,64))
        self.assertTrue((rgb.abs() <= 1).all())
        torch.testing.assert_close(g(z[:1]), rgb[:1], atol=1e-5, rtol=1e-5)

    def test_training_reaches_all_styles_and_constant(self):
        state = style_state()
        g,d,_,_ = state
        before = {name:p.detach().clone() for name,p in g.named_parameters()}
        old_d = d[0].weight.detach().clone()
        update(state, torch.rand(4,3,64,64)*2-1)
        for name,p in g.named_parameters():
            self.assertFalse(torch.equal(before[name],p), name)
        self.assertFalse(torch.equal(old_d,d[0].weight))
        self.assertTrue(all(p.grad is None and p.requires_grad for p in d.parameters()))

    def test_layer_diagnostics(self):
        g = style_state()[0].eval()
        z = torch.randn(16, 32, 1, 1)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            feature_maps(g, z, out)
            trace = json.loads((out/'trace.json').read_text())
            self.assertEqual([x['side'] for x in trace['layers']], [4,8,16,32,64])
            summary = style_sensitivity(g,z,g.mean_style(),out)
            for part in ('early', 'late'):
                self.assertGreater(summary[part]['mean'], 0)
                self.assertEqual(len(summary[part]['per_input']), 16)
                self.assertTrue((out/f'mean-{part}.png').is_file())

    def test_resume_and_model_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'fixture.zip'
            fixture(archive)
            prepare(archive, root)
            check(archive, root)
            train(archive, root, root/'full', 2, style_factory=style_state)
            train(archive, root, root/'split', 1, style_factory=style_state)
            with self.assertRaises(ValueError):
                train(archive, root, root/'split', 2, resume=True)
            train(archive, root, root/'split', 2, resume=True, style_factory=style_state)
            for name in ('losses-02.json', 'epoch-02.png'):
                self.assertEqual((root/'full'/name).read_bytes(), (root/'split'/name).read_bytes())

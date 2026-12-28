import unittest

import torch

from diagnose_quality import measure, translations


class QualityDiagnosticsTest(unittest.TestCase):
    def test_constant_pair(self):
        black = torch.zeros(1,3,64,64)
        pair = torch.cat((black,black + 255))
        values = measure(pair)
        self.assertEqual(values['pair_RGB'], 255)
        self.assertEqual(values['pair_8x8_RGB'], 255)
        self.assertEqual(values['pair_centered_8x8_RGB'], 0)
        self.assertEqual(values['parity_range'], 0)
        self.assertEqual(values['adjacent_RGB'], 0)
        with self.assertRaises(ValueError):
            measure(black)

    def test_checkerboard(self):
        ids = torch.arange(64)
        checks = ((ids[:,None] + ids[None,:]) % 2).float() * 255
        batch = checks.expand(2,3,64,64)
        values = measure(batch)
        self.assertEqual(values['parity_range'], 255)
        self.assertEqual(values['adjacent_RGB'], 255)
        self.assertEqual(values['pair_RGB'], 0)
        probe = translations(lambda x: x[:,0,10,10],batch)
        self.assertGreater(probe['shift_1']['mean_absolute_change'], 0.4)
        self.assertEqual(probe['shift_2']['mean_absolute_change'], 0)

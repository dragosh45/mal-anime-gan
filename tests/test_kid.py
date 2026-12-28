import unittest
import torch

from kid import kid_value, kid_summary, subset_plan, feature_spread


class KIDTests(unittest.TestCase):
    def test_explicit_polynomial_sums(self):
        x = [[0., 2.], [1., 3.], [2., -2.]]
        y = [[1., 1.], [2., 2.], [-1., 3.]]
        def k(a, b):
            return (1 + (a[0]*b[0]+a[1]*b[1])/2)**3
        def term(a):
            return sum(k(u, v) for i, u in enumerate(a) for j, v in enumerate(a) if i != j)/6
        expected = term(x)+term(y)-2*sum(k(u,v) for u in x for v in y)/9
        self.assertAlmostEqual(expected, kid_value(torch.tensor(y), torch.tensor(x)).item(), places=11)

    def test_finite_sample_can_be_negative(self):
        x = torch.tensor([[0.],[1.]])
        self.assertEqual(kid_value(x, x).item(), -3.5)
        self.assertEqual(kid_value(torch.zeros_like(x), torch.ones_like(x)).item(), 7.)

    def test_fixed_subsets(self):
        plan = subset_plan(1000, 9)
        self.assertTrue(torch.equal(plan, subset_plan(1000, 9)))
        self.assertFalse(torch.equal(plan[:,0], plan[:,1]))
        f = torch.ones(1000, 2)
        stats = kid_summary(f, f, plan)
        self.assertEqual((stats['kid'], stats['pair_distance'], stats['subset_sd']), (0.,0.,0.))
        plan[3,1,1] = plan[3,1,0]
        with self.assertRaises(ValueError):
            kid_summary(f, f, plan)
        with self.assertRaises(ValueError):
            subset_plan(99, 9)

    def test_unit_length_and_pairing(self):
        self.assertAlmostEqual(feature_spread(torch.tensor([[0.,2.],[3.,0.],[0.,4.],[0.,1.]])), 2**-.5)
        with self.assertRaises(ValueError):
            feature_spread(torch.ones(3, 2))

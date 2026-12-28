from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from anime_data import prepare, fingerprint
from check_splits import check
from evaluate_quality import mmd2, pair_distance, compare_copies
from perceptual import Perceptual
from pilot import update
from test_data import fixture
from train_baseline import baseline_state, train
from train_quality import Translations, translate


class InterventionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(28)
        torch.set_num_threads(1)

    def test_translation_matches_crops_and_backprop(self):
        x = torch.randn(23,3,64,64,requires_grad=True)
        rng = torch.get_rng_state()
        transform = Translations().options(4)['transform']
        y = transform(x)
        reference = torch.randint(0,5,(2,23),generator=torch.Generator().manual_seed(28004))
        pad = F.pad(x,(2,)*4,mode='reflect')
        expected = torch.stack([im[:,t:t+64,l:l+64] for im,(t,l) in zip(pad,reference.T)])
        self.assertTrue(torch.equal(y,expected))
        self.assertFalse(torch.equal(y,transform(x)))
        self.assertTrue(torch.equal(rng,torch.get_rng_state()))
        y.sum().backward()
        self.assertEqual(x.grad.sum().item(),x.numel())
        self.assertTrue(torch.equal(translate(x,torch.Generator(),0),x))

    def test_frozen_features(self):
        rng = torch.get_rng_state()
        p = Perceptual(1.6)
        self.assertTrue(torch.equal(torch.get_rng_state(),rng))
        real = torch.rand(8,3,64,64,requires_grad=True)
        fake = torch.rand_like(real,requires_grad=True)
        before = {k:v.clone() for k,v in p.encoder.state_dict().items()}
        # Float32 reductions can differ between the no-grad and autograd paths.
        self.assertLess(float(p.penalty(real,real).detach()),1e-6)
        self.assertLess(float(p.penalty(real,real.flip(0)).detach()),1e-5)
        p.penalty(real,fake).backward()
        self.assertIsNone(real.grad)
        self.assertGreater(fake.grad.abs().mean().item(),0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in p.encoder.parameters()))
        self.assertTrue(all(torch.equal(t,before[k]) for k,t in p.encoder.state_dict().items()))
        with self.assertRaises(ValueError):
            Perceptual(float('nan'))

    def test_p_only_changes_generator_update(self):
        batch = torch.randn(8,3,64,64)
        torch.manual_seed(28)
        base = baseline_state(True)
        baseline_losses = update(base,batch)
        for trial in (Perceptual(1.6),Translations()):
            torch.manual_seed(28)
            state = baseline_state(True)
            before = [[p.detach().clone() for p in m.parameters()] for m in state[:2]]
            losses = update(state,batch,**trial.options(1))
            for i in [0,1]:
                self.assertTrue(any(not torch.equal(p,q) for p,q in zip(state[i].parameters(),before[i])))
            self.assertTrue(all(p.grad is None and p.requires_grad for p in state[1].parameters()))
            if trial.name == 'P':
                self.assertEqual([losses[0],losses[2]],baseline_losses)
                self.assertAlmostEqual(losses[1],sum(losses[2:]),places=6)
                self.assertTrue(all(torch.equal(p,q) for p,q in zip(base[1].parameters(),state[1].parameters())))
                self.assertTrue(any(not torch.equal(p,q) for p,q in zip(base[0].parameters(),state[0].parameters())))

    def test_recovery_and_mismatched_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root/'fixture.zip'
            fixture(archive)
            prepare(archive,root)
            check(archive,root)
            for trial in (Perceptual(1.6),Translations()):
                full, restart = root/(trial.name+'full'),root/(trial.name+'restart')
                def run(out,n,resume=False,model=trial):
                    train(archive,root,out,n,normalize=True,trial=model,resume=resume)
                run(full,2)
                run(restart,1)
                with self.assertRaises(ValueError):
                    run(restart,2,True,Perceptual(1.4))
                run(restart,2,True)
                for file in ('epoch-02.png','losses-02.json'):
                    self.assertEqual((full/file).read_bytes(),(restart/file).read_bytes())

    def test_metrics_and_copy_control(self):
        repeated = torch.tensor([[1.,0.]]).repeat(4,1)
        orthogonal = repeated.flip(1)
        self.assertEqual(pair_distance(repeated),0)
        self.assertEqual(mmd2(repeated,repeated),0)
        self.assertEqual(mmd2(repeated,orthogonal),14)
        with self.assertRaises(ValueError):
            mmd2(repeated[:1],orthogonal)
        batch = torch.stack([torch.zeros(3,64,64),torch.ones(3,64,64)*255])
        bank = F.avg_pool2d(batch.flip(0),4).flatten(1)
        counts, ids = compare_copies(batch,bank,{fingerprint(batch[0].byte().permute(1,2,0).numpy())})
        self.assertEqual(counts['exact_training_matches'],1)
        self.assertEqual(ids.tolist(),[1,0])
        self.assertEqual(counts['nearest_16x16_rmse'],[0.,0.])

from pathlib import Path
import tempfile
import unittest

import torch

from anime_data import prepare
from check_splits import check
from evaluate_quality import column_alternation
from pilot import update
from test_data import fixture
from train_baseline import baseline_state
from train_quality import Translations
from train_resize import fit_resize, run_folder
from verify_resize import probe_head, check_epoch


class ResizeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_paired_initialization_and_gradients(self):
        for seed in (28,128):
            torch.manual_seed(seed)
            g,d,*_ = baseline_state(True)
            initial = torch.get_rng_state()
            torch.manual_seed(seed)
            state = baseline_state(True,resize=True)
            h,other,opt,_ = state
            self.assertTrue(torch.equal(initial,torch.get_rng_state()))
            for left,right in ((g[:-2],h[:-3]),(d,other)):
                self.assertEqual(list(left.state_dict()),list(right.state_dict()))
                for a,b in zip(left.state_dict().values(),right.state_dict().values(),strict=True):
                    self.assertTrue(torch.equal(a,b))
            self.assertEqual(sum(p.numel() for p in h.parameters()),76355)
            self.assertEqual({id(p) for p in h.parameters()},
                             {id(p) for group in opt.param_groups for p in group["params"]})
            self.assertEqual(h(torch.randn(3,32,1,1)).shape,(3,3,64,64))
            before = h[-2].weight.detach().clone()
            update(state,torch.randn(3,3,64,64),**Translations(seed).options(1))
            self.assertFalse(torch.equal(before,h[-2].weight))
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.parameters()))

    def test_column_signal_and_flat_probe(self):
        x = torch.zeros(2,3,64,64)
        x[:,:,:,1::2] = 18
        self.assertEqual(column_alternation(x),18)
        self.assertEqual(column_alternation(x.transpose(2,3)),0)
        x[:,:,4:-4,4:-4] = 2
        self.assertEqual(column_alternation(x),0)
        torch.manual_seed(28)
        z=torch.randn(32,32,1,1)
        with tempfile.TemporaryDirectory() as tmp:
            for resize in (False,True):
                g = baseline_state(True,resize)[0].eval()
                values = probe_head(g,resize,z,Path(tmp))
                if resize:
                    self.assertEqual(values['grid'],0)
                    self.assertEqual(values['columns'],0)
                    self.assertEqual(len({tuple(pixel) for row in values['patch_rgb'] for pixel in row}),1)
                else:
                    self.assertGreater(values['grid'],0)

    def test_resume_and_model_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            data=root/"fixture.zip"
            fixture(data)
            prepare(data,root)
            check(data,root)
            for name in ("R","C-R"):
                def run(dir,n,resume=False,seed=128):
                    return fit_resize(data,root,root/dir,name,seed,resume=resume,epochs=n)
                run('full',2)
                run('resume',1)
                run('resume',2,True)
                a,b=(run_folder(root/x,name,128) for x in ('full','resume'))
                for file in ("epoch-02.png","losses-02.json"):
                    self.assertEqual((a/file).read_bytes(),(b/file).read_bytes())
                # A changed configuration must fail even if pointed at an existing run.
                from train_baseline import train
                with self.assertRaises(ValueError):
                    train(data,root,b,epochs=3,resume=True,normalize=True,seed=28,resize=True)
                with self.assertRaises(ValueError):
                    train(data,root,b,epochs=3,resume=True,normalize=True,seed=128)
            with self.assertRaises(ValueError):
                run_folder(root,"B",128)

    def test_audit_rejects_tampered_loss(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            row=dict(epoch=1,updates=426,examples=13623,order_sha256="hash",mean_D=0.5,mean_G=1.)
            losses=[[32,0.5,1.]]*425+[[23,0.5,1.]]
            (folder/"losses-01.json").write_text(json.dumps(losses))
            check_epoch(folder,row,"hash",1)
            with self.assertRaises(ValueError):
                check_epoch(folder,row,"wrong",1)
            losses[-1][1]=0.51
            (folder/"losses-01.json").write_text(json.dumps(losses))
            with self.assertRaises(ValueError):
                check_epoch(folder,row,"hash",1)

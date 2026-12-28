from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

import final_eval as ev


class FinalEvaluationTests(unittest.TestCase):
    def test_inventory(self):
        rows = list(ev.final_conditions(Path("root")))
        self.assertEqual(len(rows),15)
        self.assertEqual(len({r[1] for r in rows}),13)
        self.assertEqual([r[2] for r in rows if r[4] == 60],["C","C"])
        self.assertEqual([r[5] for r in rows if r[2]=="B"],[1.,.7,.4])
        self.assertEqual(len({r[1] for r in rows if r[2]=="B"}),1)
        self.assertEqual(len({r[0] for r in rows}),15)

    def test_specific_draws(self):
        self.assertEqual(len(set(ev.FINAL_SEEDS.values())),6)
        a,b = [ev.fixed_noise(ev.FINAL_SEEDS[k]) for k in ("noise","pilot_noise")]
        self.assertFalse(torch.equal(a,b))
        self.assertEqual(a.shape,(1000,32,1,1))
        self.assertEqual(ev.tensor_hash(a), ev.tensor_hash(ev.fixed_noise(ev.FINAL_SEEDS["noise"])))

    def test_guard_after_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            out=Path(tmp)
            (out/"locked.json").write_text("{}")
            (out/"pilot.json").write_text("{}")
            with self.assertRaises(FileExistsError):
                ev.validate_kid(None,None,None,out,"cpu")
            with patch.object(ev,"final_plan",return_value={}):
                with self.assertRaises(ValueError):
                    ev.check_lock(None,None,None,out,"cpu")

    def test_exclude_changed_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"test.csv").write_text("different")
            with self.assertRaisesRegex(ValueError,"manifest"):
                ev.reference_images(None,root,"test",100)
            with self.assertRaises(ValueError):
                ev.reference_images(None,root,"train",100)

    def test_mismatch_and_overwrite_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/"scores.json").write_text("original")
            with patch.object(ev,"check_lock",return_value="x"):
                with self.assertRaises(FileExistsError):
                    ev.score_final(None,None,None,root,"cpu")
            self.assertEqual((root/"scores.json").read_text(),"original")
            def source(key, sig):
                return {"conditions":{key: {"checkpoint_sha256":sig}}}
            with self.assertRaises(ValueError):
                ev.previous_endpoints(source("C","one"),source("C-28","two"),{})

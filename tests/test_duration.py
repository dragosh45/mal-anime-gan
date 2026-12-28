"""Small CPU fixtures for the 30 → 60 continuation and audit checks."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import torch

from anime_data import prepare
from check_splits import check
from test_data import fixture
from train_baseline import baseline_state, digest
from train_duration import branch_folder, continue_c, prepare_branch
from train_resize import fit_resize, run_folder
from verify_duration import check_adam


class DurationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "fixture.zip"
        fixture(self.data)
        prepare(self.data, self.root)
        check(self.data, self.root)
        self.seed = 128
        self.src = run_folder(self.root, "C", self.seed)
        self.dest = branch_folder(self.root, self.seed)
        with contextlib.redirect_stdout(io.StringIO()):
            fit_resize(self.data, self.root, self.root, "C", self.seed)
        self.sha = digest(self.src / "epoch-30.pt")

    def test_equal_to_uninterrupted_run(self):
        with contextlib.redirect_stdout(io.StringIO()):
            fit_resize(self.data, self.root, self.root/"continuous", "C", self.seed, epochs=60)
            history = continue_c(self.data, self.root, self.root, self.seed, self.sha)
        full = run_folder(self.root/"continuous", "C", self.seed)
        self.assertEqual(len(history), 60)
        self.assertEqual(history[:30], json.loads((self.src/"history.json").read_text()))
        self.assertEqual(digest(self.src/"latest.pt"), self.sha)
        self.assertFalse((self.src/"epoch-31.png").exists())
        for epoch in range(31,61):
            for file in (f"losses-{epoch}.json", f"epoch-{epoch}.png"):
                self.assertEqual(digest(self.dest/file), digest(full/file))
        cfg = json.loads((self.src/"config.json").read_text())
        a,b = [torch.load(d/"epoch-60.pt", weights_only=True) for d in (full, self.dest)]
        self.assertTrue(torch.equal(a["rng"], b["rng"]))
        self.assertTrue(torch.equal(a["fixed"], b["fixed"]))
        for left,right in zip(a["states"][:2],b["states"][:2],strict=True):
            for k in left:
                self.assertTrue(torch.equal(left[k], right[k]))
        for opt,s in zip(baseline_state(True)[2:],b["states"][2:],strict=True):
            opt.load_state_dict(s)
            check_adam(opt, 60, cfg)  # Fixture has one batch per epoch.
            with self.assertRaises(ValueError):
                check_adam(opt, 59, cfg)
        self.assertEqual(continue_c(self.data,self.root,self.root,self.seed,self.sha,True), history)

    def test_reject_wrong_parent_and_unrequested_overwrite(self):
        with self.assertRaises(ValueError):
            prepare_branch(self.root, self.seed, "bad hash")
        self.assertFalse(self.dest.exists())
        prepare_branch(self.root, self.seed, self.sha)
        self.assertEqual(digest(self.dest/"latest.pt"), self.sha)
        with self.assertRaises(FileExistsError):
            prepare_branch(self.root, self.seed, self.sha)
        (self.dest/"parent.json").write_text("{}")
        with self.assertRaises(ValueError):
            prepare_branch(self.root, self.seed, self.sha, resume=True)
        self.assertEqual(digest(self.src/"epoch-30.pt"), self.sha)

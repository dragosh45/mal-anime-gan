import csv
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image

from anime_data import TrainingImages, prepare


def fixture(path, reverse=False):
    with ZipFile(path, "w") as z:
        for i in (reversed(range(40)) if reverse else range(40)):
            buf = BytesIO()
            pixels = np.zeros((12, 10, 3), dtype=np.uint8)
            pixels[:, :, 0] = 255
            pixels[:, :, 1] = np.random.default_rng(i).integers(0, 256, (12, 10))
            Image.fromarray(pixels).save(buf, "PNG")
            z.writestr(f"images/{i}.png", buf.getvalue())
            if i == 10:
                z.writestr("copy.png", buf.getvalue())
        z.writestr("broken.jpg", b"broken")
        z.writestr("README.txt", "fixture")


class DataTest(unittest.TestCase):
    def test_pipeline(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "test.zip"
            fixture(archive)
            summary = prepare(archive, root)
            self.assertEqual(summary["status"], dict(keep=40, duplicate=1, corrupt=1, other=1))
            self.assertEqual(summary["splits"], dict(train=32, validation=4, test=4))
            def membership():
                with (root / "audit.csv").open() as f:
                    return {(r["sha256"], r["split"]) for r in csv.DictReader(f) if r["sha256"]}
            first = membership()
            self.assertEqual(len(first), 40)
            ds = TrainingImages(archive, root)
            self.addCleanup(ds.zip.close)
            self.assertEqual(len(ds), 32)
            x = ds[0]
            self.assertEqual(tuple(x.shape), (3, 64, 64))
            self.assertEqual((x[0].min().item(), x[2].max().item()), (1, -1))
            ds.rows[0]["sha256"] = "wrong"
            with self.assertRaises(ValueError):
                ds[0]
            ds.zip.close()
            fixture(archive, reverse=True)
            prepare(archive, root)
            self.assertEqual(first, membership())

    def test_pilot_resume(self):
        from pilot import run
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "test.zip"
            fixture(archive)
            prepare(archive, root)
            result = run(archive, root, root, steps=2, warmup=1)
            self.assertTrue(result["next_step_matches"])

    def test_equal_visual_hash_stays_in_one_split(self):
        from check_splits import check
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "test.zip"
            fixture(archive)
            with ZipFile(archive, "a") as z:
                for color in ("red", "green", "blue"):
                    buf = BytesIO()
                    Image.new("RGB", (64, 64), color).save(buf, "PNG")
                    z.writestr(color + ".png", buf.getvalue())
            prepare(archive, root)
            report = check(archive, root)
            self.assertEqual(report["unique"], 43)
            self.assertEqual(report["dhash_collision_groups"], 1)
            self.assertEqual(report["cross_split_candidates"], 0)

    def test_epoch_recovery_and_normalization(self):
        import json
        import torch
        from check_splits import check
        from train_baseline import train, baseline_state, snapshot
        from verify_baseline import pixel_spread
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / 'test.zip'
            fixture(archive)
            with ZipFile(archive, 'a') as z:
                for i in range(5):
                    buf = BytesIO()
                    pixels = np.random.default_rng(i).integers(0, 256, (16,16,3), dtype=np.uint8)
                    Image.fromarray(pixels).save(buf, 'PNG')
                    z.writestr(f'extra-{i}.png', buf.getvalue())
            prepare(archive, root)
            check(archive, root)
            for bn in (False, True):
                out = root/str(bn)
                resumed = root/('resume'+str(bn))
                train(archive, root, out, 2, normalize=bn)
                train(archive, root, resumed, 1, normalize=bn)
                train(archive, root, resumed, 2, resume=True, normalize=bn)
                for name in ('losses-02.json','epoch-02.png'):
                    self.assertEqual((out/name).read_bytes(), (resumed/name).read_bytes())
                values = json.loads((out/'losses-02.json').read_text())
                self.assertEqual([x[0] for x in values], [32,4])
                with self.assertRaises(ValueError):
                    train(archive, root, out, 3, resume=True, normalize=not bn)
                with self.assertRaises(FileExistsError):
                    train(archive, root, out, 3, normalize=bn)
            g = baseline_state(True)[0]
            before = {k:v.clone() for k,v in g.state_dict().items()}
            snapshot(g, torch.randn(16,32,1,1), root/'example.png')
            self.assertTrue(g.training)
            self.assertTrue(all(torch.equal(v, before[k]) for k,v in g.state_dict().items()))
            self.assertEqual(pixel_spread(torch.tensor([[-1.], [1.]])), 255)
            self.assertEqual(pixel_spread(torch.zeros(16,3,2,2)), 0)

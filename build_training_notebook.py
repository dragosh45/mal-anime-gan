"""Build Notebook 03 from source and run its review cells against local checkpoints."""
import base64
import contextlib
import io
import json
from pathlib import Path

cells = []


def add(name, source, code=False):
    cell = dict(id=name, cell_type='code' if code else 'markdown',
                metadata={}, source=source.strip().splitlines(True))
    if code:
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def inline(name):
    lines = Path(name).read_text().split('if __name__ ==')[0].splitlines()
    return '\n'.join(line for line in lines if not line.startswith(
        ('from anime_data import', 'from pilot import', 'from train_baseline import')))


add('intro', """# MAL Project 28 · 30 epochs with two baseline generators
This AI-assisted development notebook compares the original pilot architecture with an exploratory follow-up. Both use a convolutional discriminator. The follow-up adds batch normalization to the generator's hidden layers. The style model is separate future work.

1. The saved outputs below come from local checkpoint verification. Open them to inspect generated samples without training.
2. To reproduce from scratch, use Python 3.12, PyTorch 2.15.0, Pillow 13.0.0 and NumPy 2.5.4. Download [Soumik Rakshit, Anime Faces v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) to the ZIP location in the configuration cell. The alternate listing credits [Mckinsey666](https://github.com/Mckinsey666/Anime-Face-Dataset), Getchu and the [anime face detector](https://github.com/nagadomi/lbpcascade_animeface). Its license is unknown. Keep training images and run files private.
3. Choose `retrain` and an empty working directory to run both arms. Use `resume` after an interrupted epoch. Run all cells in order. The loader caches about 639 MiB of training pixels. The two runs may take over 20 minutes on CPU. `review` needs the two completed run directories.
""")
add('settings', '''from pathlib import Path
mode = "review"  # review, retrain or resume
base = Path("..") if Path.cwd().name == "notebooks" else Path(".")
archive = base / "data/anime-faces-v1.zip"
manifests = base / "data/notebook-03"
runs = base / ("runs" if mode == "review" else "runs/notebook-03")
assert mode in ("review", "retrain", "resume")''', True)
add('data',inline('anime_data.py'),True)
add('split-check', inline('check_splits.py'),True)
add('prepare', '''if mode != "review":
    summary = prepare(archive, manifests)
    print(summary, check(archive, manifests))
    assert summary["archive_sha256"] == "b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23"''',True)
add('method', """## Training
Each round uses 32 drawings and 32 generated images, or 23 of each in the final batch. D learns the source labels. Then G learns through the updated D. Both models start from seed 28. After observing the first run's repetitive early textures we added the second arm. Sampling uses evaluation mode so fixed grids do not change normalization statistics.""")
add('models',inline('pilot.py').split('def run(')[0],True)
add('training',inline('train_baseline.py'),True)
add('experiment', '''if mode != "review":
    for folder, bn in [("baseline-30", False), ("baseline-bn-30", True)]:
        out = runs / folder
        train(archive, manifests, out, epochs=30, normalize=bn,
              resume=mode == "resume" and (out / "latest.pt").exists())''',True)
add('checks',inline('verify_baseline.py'),True)
add('results', '''exports = runs / "notebook-review"
report = verify(runs, exports)
for name, row in report.items():
    print(name, row["updates"], "updates,", row["training_examples"], "training images seen including repeats")
    print("Epoch     D loss     G loss    Mean RGB difference")
    history = json.loads((exports/name/"history.json").read_text())
    for epoch in MILESTONES:
        h = history[epoch-1]
        print(f"{epoch:5} {h['mean_D']:10.4f} {h['mean_G']:10.4f} {row['mean_pairwise_RGB_difference'][epoch]:15.2f}")''',True)
add('samples', '''for name in report:
    for file in ("epoch-01", "epoch-05", "epoch-10", "epoch-15", "epoch-20", "epoch-30", "fresh-29"):
        print(name, file)
        display(Image.open(exports/name/(file+".png")))''', True)
add('limits', """## Reading the evidence
Compare positions across the fixed grids. The last grid uses new latent inputs from seed 29. Each square is one generated image. RGB difference averages absolute channel differences over all 120 unordered pairs of 16 images, on a 0–255 scale. Noise can increase it. It cannot measure realism, prove originality or establish semantic diversity. No validation or test performance is reported. The second arm was prompted by the first arm's behavior. Treat this as one exploratory training seed.""")
doc = dict(nbformat=4, nbformat_minor=5, cells=cells,
           metadata=dict(kernelspec=dict(name='python3', display_name='Python 3', language='python')))


def execute():
    env = {'__name__': '__main__'}
    count = 0
    for cell in cells:
        if cell['cell_type'] != 'code':
            continue
        count += 1
        cell['execution_count'] = count
        outputs = cell['outputs']
        stream = io.StringIO()

        def flush():
            if stream.tell():
                outputs.append(dict(output_type='stream', name='stdout', text=stream.getvalue()))
                stream.seek(0)
                stream.truncate()

        def show(im):
            flush()
            buf = io.BytesIO()
            im.save(buf, 'PNG')
            outputs.append(dict(output_type='display_data', metadata={},
                                data={'image/png':base64.b64encode(buf.getvalue()).decode()}))

        env['display'] = show
        with contextlib.redirect_stdout(stream):
            exec(compile(''.join(cell['source']), cell['id'], 'exec'), env)
        flush()


if __name__ == '__main__':
    execute()
    Path('notebooks/03_baseline_training.ipynb').write_text(json.dumps(doc, indent=1)+'\n')

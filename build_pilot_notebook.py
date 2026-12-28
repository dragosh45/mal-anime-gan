"""Generate an independent notebook from the tested pilot functions."""
import json
from pathlib import Path

cells = []


def add(name, source, code=False):
    cell = dict(id=name, cell_type="code" if code else "markdown", metadata={},
                source=source.strip().splitlines(True))
    if code:
        cell.update(outputs=[], execution_count=None)
    cells.append(cell)


def module(name):
    lines = Path(name).read_text().split('if __name__ == "__main__":')[0].splitlines()
    return "\n".join(line for line in lines if not line.startswith("from anime_data import"))


add("intro", """# MAL Project 28 · Real-data pilot A
AI-assisted development notebook. This tests runtime and recovery. No claims about face quality.

1. Use Python 3.12 with torch 2.15.0, Pillow 13.0.0 and numpy 2.5.4 (local versions).
2. Download [Soumik Rakshit, Anime Faces, v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) and set the ZIP path below. The brief's URL denied access. This alternate source credits [Mckinsey666](https://github.com/Mckinsey666/Anime-Face-Dataset), Getchu and [lbpcascade_animeface](https://github.com/nagadomi/lbpcascade_animeface). Kaggle lists the license as unknown. Keep training images private.
3. Run all cells in order. Only training data enters optimization. The last cell displays generated outputs only. Output files include a private reference grid and checkpoint.
""")
add("load", module("anime_data.py"), True)
add("verify", module("check_splits.py"), True)
add("audit", """archive = Path("data/anime-faces-v1.zip")
manifests = Path("data/notebook-manifests")
output = Path("runs/notebook-pilot")
summary = prepare(archive, manifests)
report = check(archive, manifests)
print(summary, report)
assert report["cross_split_candidates"] == 0
assert report["unique"] == summary["status"]["keep"]""", True)
add("method", """## Baseline
The generator expands 32 Gaussian inputs to 64 × 64 RGB. D receives one image and returns a logit. Compare the detach operation during D's update with the frozen D weights during G's update. The 100 timed steps include loading, decoding and both optimizer steps. Five warmup steps precede timing.""")
add("baseline", module("pilot.py"), True)
add("execute", """result = run(archive, manifests, output)
print(result)
for name in ("before.png", "after.png"):
    print(name)
    display(Image.open(output / name))""", True)
add("limits", """## Interpretation
Check the fixed-input grids for repetition and recognizable features. A successful replay confirms recovery of the next update in this runtime. It cannot establish image quality or sufficient training. The perceptual hash test only catches exact signature matches.""")
doc = dict(nbformat=4, nbformat_minor=5, cells=cells,
           metadata=dict(kernelspec=dict(name="python3", display_name="Python 3", language="python")))
Path("notebooks/02_baseline_pilot.ipynb").write_text(json.dumps(doc, indent=1)+"\n")

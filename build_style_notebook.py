"""Build Notebook 04 using the shared data and training cells from Notebook 03."""
import json
from pathlib import Path

from build_training_notebook import add, cells, doc, execute, inline


def source(name):
    return '\n'.join(line for line in inline(name).splitlines() if not line.startswith(
        ('from style_gan import', 'from train_style import', 'from verify_baseline import')))


# Retain the single definitions of the archive, split audit, optimizer and epoch loop.
saved = {cell['id']: ''.join(cell['source']) for cell in cells}
cells.clear()
add('intro', """# MAL Project 28 · Testing a style-based generator
This AI-assisted development notebook compares **A-BN** with **B**, a compact generator inspired by [Karras, Laine and Aila (2019)](https://arxiv.org/abs/1812.04948). Both see the same training drawings in the same order. B changes several architectural choices together. Only the truncation sweep holds the generator weights fixed.

1. Read the saved outputs for the local results. To run from scratch select `retrain` below. Use Python 3.12 with PyTorch 2.15.0, Pillow 13.0.0 and NumPy 2.5.4. No repository imports are needed.
2. Download [Soumik Rakshit, Anime Faces v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) to the ZIP location in the settings cell. This alternate listing credits Mckinsey666, Getchu and the anime face detector. The license is unknown. Keep the archive, training images and checkpoints private.
3. Run all cells in order. Allow about 639 MiB for cached pixels plus model and runtime memory. The two CPU runs take tens of minutes. Use `resume` after an interrupted epoch. The default `review` reads completed local checkpoints from runs/baseline-bn-30 and runs/style-30.
""")
add('settings',saved['settings'].replace('notebook-03','notebook-04'),True)
for name in ('data','split-check','prepare'):
    add(name,saved[name],True)
add('method', """## Hold the training procedure fixed
D receives drawings (label 1) and generated images (label 0). G receives 32 random numbers. During its update, G learns through D with target 1. D stays fixed during this step. Both runs use seed 28 and 30 epochs with 426 rounds per epoch. Choose the last checkpoint before inspecting the outputs.""")
for name in ('models','training'):
    add(name,saved[name],True)
add('style-description', """## Change how the generator uses its input
B maps the random input to a 32-value style. Starting from a learned 4 × 4 tensor, five blocks transform the features. Each block uses its own linear layer to turn the same style into a gain and offset for each channel. Instance normalization uses one channel of one sample at a time. The final layer converts eight channels to RGB. This compact experiment omits progressive growing and extra noise inputs.""")
add('style',source('style_gan.py'),True)
add('experiment', '''if mode != "review":
    for folder, bn, factory in [("baseline-bn-30", True, None), ("style-30", False, style_state)]:
        out = runs / folder
        train(archive, manifests, out, epochs=30, normalize=bn, style_factory=factory,
              resume=mode == "resume" and (out / "latest.pt").exists())''',True)
add('audit', source('verify_baseline.py').split('def verify(')[0] + '\n' +
    source('train_style.py')[source('train_style.py').index('def check_endpoints'):] + '\n' +
    source('verify_style.py'),True)
add('results', '''exports = runs / "notebook-style-review"
report = verify_style(runs, exports)
print(report["updates"], "rounds per run,", report["training_examples"], "training examples including repeats")
for name in ("baseline-bn-30", "style-30"):
    print(name, "  epoch    mean D loss    mean G loss")
    h = json.loads((runs/name/"history.json").read_text())
    for epoch in MILESTONES:
        print(f"{epoch:21} {h[epoch-1]['mean_D']:14.4f} {h[epoch-1]['mean_G']:14.4f}")''',True)
add('progress', '''for epoch in MILESTONES:
    print("Epoch",epoch,"  A-BN (left) and B (right) · same 16 inputs")
    sheet = Image.new("RGB",(520,256),"white")
    for x,folder in [(0,runs/"baseline-bn-30"),(264,exports)]:
        sheet.paste(Image.open(folder/f"epoch-{epoch:02}.png"),(x,0))
    display(sheet)''',True)
add('layer-review', """## Trace one output
The maps show channel zero after the activation in each block for fixed input zero. Mid-grey means zero. Bright and dark indicate positive and negative values on one shared scale. The channel can represent different features at each stage. The last image uses all eight final channels.""")
add('layers', '''trace = json.loads((exports/"trace.json").read_text())
print("Shared absolute scale limit", trace["symmetric_limit"])
for layer in trace["layers"]:
    print(layer["side"], "×", layer["side"], "gain", round(layer["gain"],3), "shift", round(layer["shift"],3))
    display(Image.open(exports/f"map-{layer['side']}.png"))
display(Image.open(exports/"first.png"))''', True)
add('sensitivity-note', """## Measure the contribution of the two groups of blocks
Replace the style by the mean in just the early or just the late blocks. Compare each image with its own original using the same input. Larger changes show more sensitivity in this experiment. They do not prove an effect on sharpness.""")
add('sensitivity', """display(Image.open(exports/'epoch-30.png'))
for group, metrics in report['style_sensitivity'].items():
    print('Use mean at', metrics['sides'], '· mean absolute RGB change', round(metrics['mean'],2))
    display(Image.open(exports/f'mean-{group}.png'))""", True)
add('truncation', """## Sample without retraining
Average 10,000 independent styles (seed 2801). Keep a fraction ψ of each style's displacement from that mean. Compare the same tile across grids. ψ = 1 recovers the original output. ψ = 0 makes every input use the mean style.""")
add('sweep', '''for label, file in [("1.0","epoch-30"), ("0.7","psi-07"), ("0.4","psi-04"), ("0.0","psi-00"), ("Fresh inputs, seed 29, ψ = 1","fresh-29")]:
    print(label)
    display(Image.open(exports/(file+".png")))
print("Mean absolute RGB difference on 120 pairs (0–255)")
for group, row in report["truncation_RGB_difference"].items():
    print(group, {k:round(v,3) for k,v in row.items()})''',True)
add('limits', """## Interpretation
Compare the first and last checkpoints for repeated layouts, changes in hair and eyes, and visible artifacts. The mean RGB difference can increase with noise. It cannot establish realism or identity diversity. The second grid of inputs changes the random numbers at inference only. All evidence comes from one training seed. Held-out scoring and copying checks are separate work.""")
if __name__ == '__main__':
    execute()
    Path('notebooks/04_style_generator.ipynb').write_text(json.dumps(doc, indent=1)+'\n')

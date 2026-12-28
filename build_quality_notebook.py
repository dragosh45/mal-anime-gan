"""One standalone development notebook for all five generators and validation."""
import json
from pathlib import Path
from build_training_notebook import add, cells, doc, execute, inline


def portable(name):
    lines = inline(name+".py").splitlines()
    local = ("style_gan","train_style","train_quality","diagnose_quality","verify_baseline","perceptual")
    return "\n".join(line for line in lines if not line.startswith(
        tuple(f"from {mod} import" for mod in local)))


cells.clear()
add("intro","""# MAL 28 · Generating anime faces
**Experiment.** At the same number of updates, can we improve visible facial structure while retaining variety? We compare the original generator (A), batch normalization (A-BN), a compact style model (B), translations (C) and perceptual feature matching (P). The later trials respond to earlier failures. This is exploratory work with one training seed.

**Reproduction instructions**

1. Read the stored outputs without running the cells, or create a Python 3.12 environment. Install `torch==2.15.0 torchvision==0.29.2 numpy==2.5.4 pillow==13.0.0` and Jupyter. The measured runs used CPU and one thread. Use the same builds for exact local comparisons.
2. Place [Soumik Rakshit’s Anime Faces v1](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) in `data/anime-faces-v1.zip` or change the path below. The course URL was inaccessible. This alternate listing credits Mckinsey666, Getchu and the anime face detector. Equivalence is unconfirmed. Keep the source archive, private reference examples and run directories local. Torchvision fetches two ImageNet checkpoints on first use unless already cached. We check the file hashes.
3. Select **retrain** in the settings cell in an empty working directory. Run all cells in order. All project source used below is embedded. The grouped split includes test.csv with member indices and hashes for recovering the reserved images from the same ZIP. The split audit checks separation. The model comparison uses validation only. Each run caches about 639 MiB of training pixels plus working memory. Allow multiple gigabytes of free memory and roughly two hours on a comparable CPU.
4. To continue after interruption choose **resume** and rerun from the start. Only completed epochs are restored. To verify the original local runs select **review**, using the existing grouped data and all five run folders. Review regenerates figures from the saved model weights. Training times will vary.
5. The final sections show the uncurated output grids, quantitative comparisons and limitations. The report and the public submission require the student's own review and contribution statement. This development notebook was prepared with AI assistance.
""")
add("settings",'''from pathlib import Path
import sys, torch, torchvision, numpy, PIL
mode = "review"  # retrain, resume or review
base = Path("..") if Path.cwd().name == "notebooks" else Path(".")
archive = base/"data/anime-faces-v1.zip"
manifests = base/"data"/("grouped" if mode=="review" else "notebook-05")
runs = base/"runs" if mode=="review" else base/"runs/notebook-05"
exports = runs/"review-05"
assert mode in ("retrain","resume","review")
print(sys.version, torch.__version__, torchvision.__version__, numpy.__version__, PIL.__version__)''',True)
add("split-note","""## 1 · Images and split
Decode RGB, resize to 64 × 64 and remove exact duplicates. Split whole perceptual hash groups with seed 28. Grouping cannot detect every visually similar drawing. Each training example becomes a 3 × 64 × 64 tensor in [−1, 1].""")
add('loader',portable('anime_data'),True)
add('audit-split',portable('check_splits'),True)
add('prepare-data','''if mode != "review":
    prepare(archive,manifests)
    check(archive,manifests)
info = json.loads((manifests/"summary.json").read_text())
assert info["archive_sha256"]=="b50c3f2e1bbad0d119f8c5748a0d01138cb56152fb8997ce5c8b139129bf3c23"
print(info)
print(json.loads((manifests/"checks.json").read_text()))''',True)
add('baseline-note',"""## 2 · Two networks and one alternating update
G creates images from random values. D learns from dataset drawings (1) and detached generated images (0). G then learns through the updated, frozen D with target 1. We track the two losses separately. The baseline uses transposed convolutions. A-BN adds batch normalization before each hidden ReLU. D has the same architecture in all runs.""")
add("updates",portable("pilot").split("def run(")[0],True)
add("training",portable("train_baseline"),True)
add('style-note',"""## 3 · Style at five resolutions
B maps z to w. Each block projects w to channel adjustments and offsets. Moving w toward its average changes the output without retraining. We hold the weights fixed across ψ = 1, 0.7, 0.4 and 0. The zero endpoint is a control. This compact design omits noise injection and progressive growing.""")
add("style",portable("style_gan"),True)
add("endpoints","def check_endpoints"+portable("train_style").split("def check_endpoints")[1],True)
add("quality-note","""## 4 · Two separate changes to A-BN
**C** translates each real and generated image before D scores it. Reflected borders keep the image size fixed. The same shifted fake is scored again on G's turn. The independent stream preserves the matched training order and latent draws. Generated grids are always unshifted.

**P** uses no translations. On 64 × 64 inputs it compares the batch and spatial channel means and standard deviations at MobileNetV3 Small blocks 0, 1 and 3. We average the absolute discrepancies and add them to G's adversarial loss with weight 1.6. Gradients flow through the frozen encoder only on the generated side. No generated portrait is paired with an arbitrary real one.""")
add("translations",portable("train_quality").split("def quality_run(")[0],True)
add("features",portable("perceptual"),True)
add("weight-pilot",portable("calibrate_quality"),True)
add('run-note',"""## 5 · Run all five models
The reference is A-BN. The endpoint is epoch 30 for every model. The same 13,623 drawings contribute to 426 rounds per epoch. Every full batch has 32 examples and the last batch has 23. The calibration uses a disposable copy of the epoch 5 reference and eight training batches. Half the median ratio of gradient norms gives the coefficient after rounding. Keep the reported weight fixed across reproductions.""")
add('run','''def fit(folder, **kwargs):
    out = runs/folder
    if mode != "review":
        train(archive,manifests,out,epochs=30,resume=mode=="resume" and (out/"latest.pt").exists(),**kwargs)
    print(folder,json.loads((out/"config.json").read_text()))

fit("baseline-30")
fit("baseline-bn-30",normalize=True)
fit("style-30",style_factory=style_state)
fit("quality-C-30",normalize=True,trial=Translations())
calibration = calibrate(archive,manifests,runs/"baseline-bn-30/epoch-05.pt")
print("Gradient ratio",calibration["median_ratio"],"suggested weight",calibration["weight"])
fit("quality-P-30",normalize=True,trial=Perceptual(1.6))''',True)
add("audit-note","""## 6 · Reproduce the training evidence
Verify the epoch counts, last batches, loss averages, checkpoint grids, fixed latent inputs and random states. Each grid must match its original run. C and P are independent trials. For P we show the adversarial and weighted feature penalties separately.""")
add("diagnostics",portable("diagnose_quality").split("@torch.inference_mode()")[0],True)
add("baseline-check",portable("verify_baseline"),True)
add("style-check",portable("verify_style"),True)
add("quality-check",portable("verify_quality"),True)
add("results",'''base_results = verify(runs,exports/"baseline")
style_results = verify_style(runs,exports/"style")
trials = verify_quality(runs,exports/"quality")
folders = {"A":exports/"baseline/A", "A-BN":exports/"baseline/A-BN","B":exports/"style",
           "C":exports/"quality/C","P":exports/"quality/P"}
print("Model   Rounds    Seconds      D loss   G adversarial   Extra term")
for name, record in {**base_results,"B":style_results,**trials}.items():
    row = read_log(folders[name],"history.json")[-1]
    print(f"{name:6} {record['updates']:7} {record['training_seconds']:10.1f} {row['mean_D']:11.4f} "
          f"{row.get('mean_adversarial',row['mean_G']):15.4f} {row.get('mean_weighted_feature',0):12.4f}")''',True)
add("grids",'''def compare(paths):
    sheet = Image.new("RGB",(len(paths)*262-6,256),"white")
    for i,path in enumerate(paths):
        with Image.open(path) as im:
            sheet.paste(im,(i*262,0))
    display(sheet)

for epoch in MILESTONES:
    print("Epoch",epoch,"    A-BN   |   C translations   |   P perceptual")
    compare([folders[name]/f"epoch-{epoch:02}.png" for name in ("A-BN","C","P")])
print("Epoch 30    A   |   A-BN   |   B")
compare([folders[name]/"epoch-30.png" for name in ("A","A-BN","B")])
print("B    ψ = 1    |    0.7    |    0.4    |    0")
compare([folders["B"]/file for file in ("epoch-30.png","psi-07.png","psi-04.png","psi-00.png")])
print("Changing only some blocks in B    original   |   early mean   |   late mean")
compare([folders["B"]/file for file in ("epoch-30.png","mean-early.png","mean-late.png")])
print(style_results["truncation_RGB_difference"])''',True)
add("eval-note","""## 7 · Validation on new inputs
Compare 512 generated images per condition against 512 validation drawings. Use the same input indices throughout. A separate ImageNet encoder, EfficientNet-B0, supplies pooled unit-length features. We estimate the squared maximum mean discrepancy with the kernel (1 + dot product)³. Lower suggests a closer match in this feature space. The unbiased estimator can be slightly negative. This is an exploratory measure, distinct from Inception KID. Pair distance averages 256 Euclidean distances across disjoint pairs. Noise can increase it. Check real-versus-real and repeated-image controls before interpreting scores.

The unweighted feature gap checks P’s own objective on 16 validation batches. We also recompute MMD² for eight disjoint groups of 64 as a descriptive sensitivity check. Their variation only reflects the sampled inputs, with one trained network per model.

The two-pixel pattern measurement groups interior pixels by row and column parity, then averages the range of those four means per channel and image. We also check exact matches against training pixel hashes and find the nearest training example for each of the first 16 outputs using 16 × 16 RGB averages. These limited checks cannot prove originality.""")
add("validation-code",portable("evaluate_quality"),True)
add("validation-results",'''review = evaluate(archive,manifests,runs,exports/"validation")
print("Condition      MMD²      Pair distance    Grid pattern   Feature gap  Exact copies")
for name,row in review["conditions"].items():
    print(f"{name:10} {row['mmd2']:9.4f} {row['pair_distance']:15.3f} {row['parity_range']:15.2f} {row['feature_gap']:14.3f} {row['exact_training_matches']:12}")
base_scores = review["conditions"]["A-BN"]["subset_mmd2"]
for key in ("C","P"):
    changes = [round(y-x,3) for x,y in zip(base_scores,review["conditions"][key]["subset_mmd2"],strict=True)]
    print(key,"MMD² minus A-BN on eight groups of 64",changes)
print("First 16 fresh inputs   A-BN   |   C   |   P")
compare([exports/"validation"/(name+".png") for name in ("A-BN","C","P")])''',True)
add("limits","""## 8 · Interpretation and sources
A-BN showed more variation than B. Truncation narrowed the range of colors without removing visible streaks. For the recorded seed, C produced clearer outlines in the displayed grids. MMD² fell from 4.038 in A-BN to 3.164 in C. Pair distance fell from 0.923 to 0.890. A one-pixel shift still changed C’s D score by 8.44 percentage points on generated images. The shift test does not explain the visual change. P reduced the unweighted gap from 0.161 to 0.086 but still lost eyes and contours. Its MMD² was 3.838. Both trials had lower MMD² than A-BN in all eight groups. This checks sensitivity to inputs within one run. We favor C for further testing. No exact matches were found against training pixels, which cannot exclude copying under transformations. One training seed and a natural-image encoder limit generalization. The reserved test set has not been scored.

- [Goodfellow et al., GAN](https://arxiv.org/abs/1406.2661), [Radford et al., DCGAN](https://arxiv.org/abs/1511.06434) and [Karras et al., StyleGAN](https://arxiv.org/abs/1812.04948)
- [Zhao et al., differentiable augmentation](https://arxiv.org/abs/2006.10738), [Johnson et al., perceptual losses](https://cs.stanford.edu/people/jcjohns/eccv16/) and [dos Santos et al., feature matching](https://openaccess.thecvf.com/content_ICCV_2019/papers/dos_Santos_Learning_Implicit_Generative_Models_by_Matching_Perceptual_Features_ICCV_2019_paper.pdf)
- [Gretton et al., kernel two-sample test](https://www.jmlr.org/papers/v13/gretton12a.html), [Torchvision MobileNetV3 Small](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.mobilenet_v3_small.html) and [EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html)
""")

if __name__=="__main__":
    execute()
    Path("notebooks/05_quality_experiments.ipynb").write_text(json.dumps(doc,indent=1)+"\n")

"""Consolidate the earlier project and the two-seed output-layer experiment."""
import json
from pathlib import Path

from build_quality_notebook import add, cells, doc, execute, portable


def amend(cell_id, replacements):
    item = next(c for c in cells if c["id"] == cell_id)
    body = "".join(item["source"])
    for before, after in replacements:
        if before not in body:
            raise ValueError(f"{cell_id} changed, check the instructions")
        body = body.replace(before,after)
    item["source"] = body.splitlines(True)


def resize_source(module):
    return "\n".join(line for line in portable(module).splitlines()
                     if not line.startswith(("from train_resize import", "from evaluate_quality import")))


amend("intro", [
    ("This is exploratory work with one training seed.",
     "Sections 1–8 cover the initial seed. Sections 9–12 isolate the final layer in G, with and without translations. We repeat those four configurations at a second seed. All findings use validation only."),
    ("roughly two hours","several hours for 11 sequential training runs"),
    ("all five run folders","all 11 run folders")])
amend("settings",[("notebook-05","notebook-06"),("review-05","review-06")])
amend("limits",[("## 8 · Interpretation and sources","## 8 · Initial findings and sources")])

add("resize-design","""## 9 · Isolate the last generator layer
The first C run still showed vertical streaks. A 4 × 4 stride-2 transposed convolution has even interior overlap, yet neighboring output positions can depend on different learned weights. We test the [resize-convolution idea of Odena, Dumoulin and Olah](https://distill.pub/2016/deconv-checkerboard/).

Each generator reaches eight 32 × 32 feature maps. The replacement repeats every value in a 2 × 2 square and applies a learned 3 × 3 convolution, stride 1 and padding 1, to produce three color channels. Tanh stays in place. The number of generator parameters falls from 76,523 to 76,355. The old and new output layers are different operations with different initial weights. All shared layers start identically within a seed.

| Last layer | No shifts | Random shifts before D |
|---|---|---|
| Transposed convolution | A-BN | C |
| Resize then convolution | R | C-R |

A-BN → R and C → C-R isolate the output change. A-BN → C and R → C-R isolate translations. Keep the same data split, Adam, 30 epochs and evaluation draws. Training seeds 28 and 128 each set the initialization, image ordering and latent stream. Translations use a separate stream seeded with 1000 × training seed + epoch. Reuse the two matching seed-28 runs from section 5.""")
add("resize-functions",resize_source("train_resize"),True)
add("resize-run",'''for training_seed in SEEDS:
    for arm in ARMS:
        path = run_folder(runs,arm,training_seed)
        if mode != "review" and not (training_seed==28 and arm in ("A-BN","C")):
            fit_resize(archive,manifests,runs,arm,training_seed,
                       resume=mode=="resume" and (path/"latest.pt").exists())
        print(arm, training_seed, path.name)''',True)
add("resize-checks", """## 10 · Verify the runs and inspect the output layer
Recreate each training permutation and latent stream, check all batch means, and regenerate each scheduled grid from its checkpoint. For 32 common validation inputs, replace each of the eight feature maps just before the last stage with its spatial mean. With a constant input, any alternating interior output must arise in that last stage. The border is excluded. This isolates a possible mechanism. It cannot explain every visible streak.

Use the same 512 inputs and validation reference as before. The additional column check takes the absolute difference between the average of even and odd columns in each interior row. Average over rows, channels and images. A lower value means less two-pixel alternation. Wide streaks and collapsed outputs can also give small values.""")
add("resize-audit",resize_source("verify_resize"),True)
add("resize-review",'''paired_dir = exports/"resize"
repeat_runs, repeated = study_resize(archive,manifests,runs,paired_dir)
for arm in ("A-BN","C"):
    original = review["conditions"][arm]
    assert all(repeated["conditions"][arm+"-28"][k] == v for k,v in original.items())
print("All previous A-BN and C measurements matched.")''',True)
add("resize-visuals","""## 11 · Compare uncurated images
The columns show A-BN, C, R and C-R. Fixed training grids use the same positions across columns within each seed. The 512 validation input vectors are identical across both seeds. The final grids show the first 16 without selection.""")
add("resize-grids",'''for training_seed in SEEDS:
    names = [f"{arm}-{training_seed}" for arm in ARMS]
    print("Training seed",training_seed, "    A-BN   |   C   |   R   |   C-R")
    for epoch in MILESTONES:
        print("Epoch",epoch)
        compare([paired_dir/n/f"epoch-{epoch:02}.png" for n in names])
    print("Fresh validation inputs     A-BN   |   C   |   R   |   C-R")
    compare([paired_dir/"validation"/(n+".png") for n in names])''',True)
add("resize-table",'''print("Model     Parameters  Updates   MMD²    Pair distance   Grid    Columns   Flat grid   Exact copies")
for key, data in repeat_runs.items():
    row = repeated["conditions"][key]
    print(f"{key:10} {data['generator_parameters']:8} {data['updates']:9} {row['mmd2']:7.3f} "
          f"{row['pair_distance']:12.3f} {row['parity_range']:9.2f} {row['column_alternation']:9.2f} "
          f"{data['probe']['grid']:10.2f} {row['exact_training_matches']:11}")
print("Drawings",repeated["reference"])
for training_seed in SEEDS:
    print("Seed",training_seed)
    for left,right in [("A-BN","C"), ("A-BN","R"), ("C","C-R"), ("R","C-R")]:
        a,b = [repeated["conditions"][f"{name}-{training_seed}"] for name in (left,right)]
        print(left,"→",right,{k: round(b[k]-a[k],4) for k in ("mmd2","pair_distance","column_alternation")})''',True)
add("resize-probe",'''for key in ("C-28","C-R-28"):
    print(key,"   Mean hidden activation   |   Actual output   |   Output with flat input")
    display_names = ["hidden","portrait","flat"]
    sheet = Image.new("RGB",(3*160+12,160),"white")
    for i,stem in enumerate(display_names):
        with Image.open(paired_dir/key/(stem+".png")) as im:
            sheet.paste(im.convert("RGB").resize((160,160), Image.Resampling.NEAREST),(i*166,0))
    display(sheet)
    print("Center 2 × 2 RGB values for the flat input",repeat_runs[key]["probe"]["patch_rgb"])''',True)
add("resize-limits","""## 12 · Interpretation
Read the paired differences separately for each seed. A reduction in alternating columns measures a specific artifact and cannot certify a recognizable or original face. The activation map averages the eight channels and rescales each map to its own minimum and maximum. Only spatial patterns can be compared across maps. The probe changes the input to the final layer in evaluation mode. The comparison uses two seeds, one data split and a natural-image encoder. Independent review and the reserved test evaluation remain pending.""")

if __name__ == "__main__":
    execute()
    observations = []
    data = json.loads(Path("runs/review-06/resize/validation/validation.json").read_text())
    for seed in (28,128):
        current = data["conditions"]
        lines = []
        for left,right in (("A-BN","C"), ("A-BN","R"), ("C","C-R")):
            a,b = (current[f"{arm}-{seed}"] for arm in (left,right))
            pct = 100*(b["mmd2"]/a["mmd2"]-1)
            lines.append(f"{left} → {right} {pct:+.1f}%")
        observations.append(f"- Seed {seed} · " + " · ".join(lines))
    add("recorded-results","### Relative change in MMD² for the recorded checkpoints\n"
        "A negative value indicates a closer match in this feature space. Compare these figures with the uncurated grids and the within-set distances above. The percentages describe changes in a statistic. They cannot be interpreted as percentage changes in perceived quality.\n\n" +
        "\n".join(observations))
    Path("notebooks/06_resize_and_replication.ipynb").write_text(json.dumps(doc,indent=1)+"\n")

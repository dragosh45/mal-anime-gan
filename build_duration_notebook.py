"""Build the combined standalone project notebook with the duration comparison."""
import json
from pathlib import Path

from build_resize_notebook import add, amend, cells, doc, execute, resize_source


def duration_source(name):
    return "\n".join(line for line in resize_source(name).splitlines()
                     if not line.startswith(("from train_duration import", "from verify_resize import")))


amend("intro", [
    ("All findings use validation only.", "Sections 13–16 continue both C runs to epoch 60 in separate folders. Only training duration changes. We use validation for all model comparisons and reserve the test split."),
    ("11 sequential training runs", "11 sequential training runs and two 30-epoch continuations"),
    ("all 11 run folders", "the original 11 run folders and both C continuations")])
amend("settings", [("notebook-06", "notebook-07"), ("review-06", "review-07")])

add("duration-design", """## 13 · Give C more training time

The shifted model C produced recognizable faces with imperfect eyes and vertical streaks. The earlier comparison varied the output layer. Here we keep C's architecture fixed. For each training seed, compare the state after 30 passes through 13,623 drawings with the state after another 30 passes. The matched comparison above stays at epoch 30.

1. Copy the verified epoch-30 checkpoint into a new folder for that seed.
2. Restore both networks, including normalization buffers, both Adam optimizers, the fixed preview inputs and the CPU random stream. The translation stream uses the original seed and the current epoch.
3. Continue at epoch 31 and stop at 60. Each pass has 425 batches of 32 and a last batch of 23. One batch updates D once and G once.
4. Keep both runs even if their results disagree. Compare the same 512 inputs at both endpoints. The 16 monitoring inputs within each run stay fixed throughout training.

We keep the epoch-31 checkpoint to verify the first resumed pass through the data. No new drawing labels or examples are introduced.""")
add("duration-functions", duration_source("train_duration"), True)
add("duration-run", '''for seed in SEEDS:
    folder = branch_folder(runs,seed)
    if mode != "review":
        continue_c(archive, manifests, runs, seed, repeat_runs[f"C-{seed}"]["checkpoint_sha256"],
                   resume=mode=="resume" and folder.exists())
    print(folder.name, "last epoch", read_artifact(folder/"history.json")[-1]["epoch"])''', True)
add("duration-method", """## 14 · Verify the continuation

Reconstruct the shuffle order and latent draws for all 60 epochs. Verify the optimizer step counts, saved states, batch sizes, weighted losses and the grids at epochs 30, 31, 40, 50 and 60. Recalculate both epoch-30 rows and the reference controls with the same evaluator. The first 16 portraits of each grid stay in generation order. Private training images and neighbor indices remain outside the notebook outputs.""")
add("duration-checks", duration_source("verify_duration"), True)
add("duration-validation", '''duration_dir = exports/"duration"
duration_runs, duration_val = study_duration(archive, manifests, runs, duration_dir, paired_dir)
for name, record in duration_runs.items():
    print(name, record["examples"], "training examples counted with repeats,",
          record["updates"], "updates per network,", record["extra_updates"], "additional updates per network")''', True)

add("duration-visuals", """## 15 · Follow the same inputs

Read a grid position across a row. The first row for each seed shows the fixed monitoring examples at epochs 30, 40, 50 and 60. The second row shows the first 16 of 512 common validation inputs at 30 and 60. Check whether eye outlines remain separate from hair and whether streaks or repeated poses persist. Each tile is one generated 64 × 64 portrait.

The last row shows one example at both endpoints. The grayscale view averages the eight final 32 × 32 hidden feature maps before RGB synthesis. Each view is scaled independently, so compare spatial patterns only. The flat-input control replaces each map by its own mean. Any resulting interior pattern can arise from the final layer even with constant inputs.""")
add("duration-images", '''for name in duration_runs:
    print(name, "training monitor     30   |   40   |   50   |   60")
    compare([duration_dir/name/f"epoch-{e}.png" for e in (30,40,50,60)])
    print(name, "validation inputs    30   |   60")
    compare([duration_dir/"validation"/f"{name}-e{e}.png" for e in (30,60)])
    print("Mean hidden map   |   generated image   |   flat-input control")
    print("Top row = epoch 30, bottom row = epoch 60")
    strip = Image.new("RGB",(3*160+12,2*160+6),"white")
    for j,e in enumerate((30,60)):
        layer = duration_dir/name/f"layer-{e}"
        for i,stem in enumerate(("hidden","portrait","flat")):
            with Image.open(layer/(stem+".png")) as im:
                strip.paste(im.convert("RGB").resize((160,160),Image.Resampling.NEAREST),(166*i,166*j))
    display(strip)''', True)

add("duration-read", """## 16 · Assess quality and variety together

Lower MMD² means the generated collection resembles the validation drawings more closely in the encoder's features. Compare it with the uncurated faces. Column alternation measures a narrow two-pixel pattern. It can miss broader streaks. Pair distance and coarse layout differences describe variation and can be affected by noise. The closest training-image distance is the minimum over the first 16 generated portraits at a reduced resolution. Exact matches are counted on all 512 images. These checks cannot exclude copying under transformations.

Report both training seeds separately. The validation split has informed earlier experiments. This comparison cannot predict how other runs would behave, and the earlier student ratings covered epoch 30 only.""")
add("duration-table", '''rows = duration_val["conditions"]
print("Run          MMD²    Pair distance   Columns   Layout   Closest   Exact   D loss    G loss")
for name in duration_runs:
    history = read_artifact(duration_dir/name/"history.json")
    for e in (30,60):
        key = f"{name}-e{e}"
        row, h = rows[key],history[e-1]
        print(f"{key:11} {row['mmd2']:6.3f} {row['pair_distance']:13.3f} {row['column_alternation']:9.2f} "
              f"{row['pair_centered_8x8_RGB']:8.2f} {min(row['nearest_16x16_rmse']):9.2f} "
              f"{row['exact_training_matches']:7} {h['mean_D']:8.3f} {h['mean_G']:9.3f}")
    a,b = [rows[f"{name}-e{e}"] for e in (30,60)]
    print("Change from 30 to 60 in percent", {k: round(100*(b[k]/a[k]-1),2)
          for k in ("mmd2","pair_distance","column_alternation","pair_centered_8x8_RGB")})
print("Validation drawings",duration_val["reference"])''', True)


def add_recorded_interpretation():
    val = json.loads(Path("runs/review-07/duration/validation/validation.json").read_text())
    rows = val["conditions"]
    lines = []
    for seed in (28,128):
        before, after = [rows[f"C-{seed}-e{e}"] for e in (30,60)]
        metrics = []
        for field in ("mmd2","column_alternation","pair_distance","pair_centered_8x8_RGB"):
            metrics.append(f"{100*(after[field]/before[field]-1):+.2f}%")
        lines.append("| " + str(seed) + " | " + " | ".join(metrics) + " |")
    add("duration-findings", """### Reading the recorded validation results

Relative changes from epoch 30 to 60 in the saved run. Negative values in the first two columns indicate a smaller discrepancy or a weaker two-pixel pattern.

| Seed | Feature MMD² | Column alternation | Pair distance | Layout difference |
|---|---:|---:|---:|---:|
""" + "\n".join(lines) + """

The feature distribution moved closer to the drawings in both runs. Inspect the second portrait in row two at seed 128 and the bottom-left portrait at seed 28. Eye outlines became easier to read in the former, while the latter lost facial structure. The stripe measurement moved in opposite directions and coarse layout variation decreased. Feature distances alone cannot establish semantic variety. Keep epoch 30 as the common training budget for comparing architectures and report the 60-epoch extension separately. The held-out images remain reserved.""")


if __name__ == "__main__":
    execute()
    add_recorded_interpretation()
    Path("notebooks/07_training_duration.ipynb").write_text(json.dumps(doc, indent=1) + "\n")

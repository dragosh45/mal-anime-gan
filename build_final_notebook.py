"""Generate and execute the combined notebook, reviewing the original score artifact."""
import json
from pathlib import Path
from build_duration_notebook import add, amend, cells, doc, duration_source, execute


def final_source(name):
    lines = duration_source(name).splitlines()
    return "\n".join(line for line in lines if not line.startswith(("from kid import", "from final_eval import")))


amend("intro", [
    ("We use validation for all model comparisons and reserve the test split.",
     "Sections 17–20 report the locked test comparison of all 15 conditions. Earlier sections describe validation in chronological order."),
    ("two ImageNet checkpoints", "three ImageNet checkpoints"),
    ("The model comparison uses validation only.", "Use the validation pilot before locking the final comparison."),
    ("both C continuations. Review regenerates figures from the saved model weights.",
     "both C continuations, the recorded results/final folder and local runs/final-private feature cache. Review checks the recorded test statistics from cached features without rescoring test images. The original final feature extraction used Apple MPS. CPU extraction also works and may take much longer. Small numerical differences are possible across devices.")])
amend("settings",[("notebook-07","notebook-08"),("review-07","review-08")])
amend("limits",[("The reserved test set has not been scored.", "At this stage we used validation only.")])
amend("resize-limits",[("Independent review and the reserved test evaluation remain pending.",
                         "The final evaluation follows in section 17.")])
add("final-design", """## 17 · Compare the frozen generators on held-out drawings

Training changed the weights. Validation helped us design comparisons. For this last experiment we fixed the checkpoints, configurations, random inputs and reference sampling before scoring. Each generator draws 1,000 portraits from the same 1,000 fresh noise vectors. A reference image never enters G. A fixed [Inception v3](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.inception_v3.html) turns each generated portrait and each of 1,000 unseen test drawings into 2,048 numbers. D is no longer involved.

**Distribution match.** We implemented [Kernel Inception Distance (KID)](https://arxiv.org/abs/1801.01401) using Torchvision ImageNet V1 features, so compare values only within this pipeline. Use the same RGB conversion for both groups. Apply the official bilinear resize to 342, center crop to 299 and normalization, then the model's input transform. For raw pooled features use the kernel (1 + dot product / 2048)³. For each group exclude self-pairs, then subtract twice the mean over all cross-group pairs. We report the raw mean and sample SD over 50 paired draws of 100 per group. These subsets can overlap. Their spread describes sensitivity to sampling within one experiment.

**Variation and copying.** Compare 500 consecutive pairs of unit-length features. Look at 8 × 8 layout variation and alternating columns alongside the complete grids. Check all 1,000 outputs against training RGB hashes and look up nearest training examples for the first 16 at 16 × 16 resolution. These checks miss some transformations. Only generated images are displayed.""")
for module in ("kid","final_eval","verify_final"):
    add("held-"+module.replace("_","-"),final_source(module).split("def final_cli(")[0],True)
add("final-pilot-note","""## 18 · Validate and lock before scoring

The validation pilot uses two groups of 700 drawings, a repeated drawing and 1,000 new samples from C. The lock binds 13 checkpoints, all three B sampling strengths, the input seeds, weights and the subset order. A second Codex reviewer checked the original implementation, split, gradients and measurement. This is an automated review. No human sign-off is implied.

When reproducing the entire study in a new directory, inspect the pilot first. The lock cell verifies endpoint digests against this run's earlier measurements. On resume, earlier measurements and the lock must still agree. The original review path never reruns test inference.""")
add("final-pilot",'''final_dir = base/"results/final" if mode == "review" else exports/"final"
recorded = (final_dir/"locked.json").exists()
backend = read_artifact(final_dir/"locked.json")["feature_device"] if recorded else (
    "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
if mode != "review" and not recorded:
    validate_kid(archive, manifests, runs, final_dir, backend)
pilot_stats = read_artifact(final_dir/"pilot.json")
for key in ("real","repeated","C_28"):
    print(key,"validation KID",pilot_stats[key]["kid"],"pair distance",pilot_stats[key]["pair_distance"])
print("CPU feature check, maximum absolute difference",pilot_stats["cpu_max_abs"])''',True)
add("final-freeze",'''previous = previous_endpoints(review, repeated, duration_val)
if mode != "review" and not recorded:
    lock_final(archive, manifests, runs, final_dir, backend, previous)
locked = read_artifact(final_dir/"locked.json")
assert previous == {k:v["checkpoint_sha256"] for k,v in locked["conditions"].items()}
print("Lock",check_lock(archive, manifests, runs, final_dir, backend))
print(locked["seeds"], locked["feature_device"], locked["sha256"])''', True)
add("final-score-note","""## 19 · Score once and check the arithmetic

A fresh run scores the fixed groups once and saves features privately. A separate NumPy calculation rechecks all 850 subset estimates and the paired distances. The drawing control compares validation with test for the same sample size. The constant control repeats one validation image 1,000 times. Its feature distance is zero. Lower KID alone cannot establish that the outputs differ.""")
add("final-score",'''if mode != "review" and not (final_dir/"scores.json").exists():
    score_final(archive, manifests, runs, final_dir, backend)
final_report = verify_final_outputs(runs, final_dir)
if mode != "review":
    write_summary(final_dir, final_report)
print("Test reference", final_report["reference"])
for control in ("validation_control","repeat_control"):
    row = final_report[control]
    print(control, "KID", row["kid"], "subset SD", row["subset_sd"], "pair distance", row["pair_distance"])
print("Run           KID      SD     Pair   Stripes   Layout  Closest  Exact   G params   Steps  Train min")
for key,row in final_report["conditions"].items():
    print(f"{key:12} {row['kid']:.5f} {row['subset_sd']:.5f} {row['pair_distance']:.4f} "
          f"{row['column_alternation']:7.2f} {row['pair_centered_8x8_RGB']:8.2f} "
          f"{min(row['nearest_16x16_rmse']):8.2f} {row['exact_training_matches']:5d} "
          f"{row['generator_parameters']:10d} {row['updates']:7d} {row['training_seconds']/60:7.1f}")''',True)
add("final-grids-note","""## 20 · Read across each row

The first 16 generated portraits are in input order. Each tile is one image. The B rows use one checkpoint. A-BN, C, R and C-R share a training budget. The last row shows the two separate duration comparisons. Compare a fixed input across sampling settings or saved epochs. The same vector can have different meanings in independently trained models.""")
add("final-grids",'''for names in (("A-28","A-BN-28","P-28"), ("B-28","B-0.7-28","B-0.4-28"),
              ("A-BN-28","C-28","R-28","C-R-28"), ("A-BN-128","C-128","R-128","C-R-128"),
              ("C-28","C-28-e60","C-128","C-128-e60")):
    print("   |   ".join(names))
    compare([final_dir/(name+".png") for name in names])
for seed in (28,128):
    a,b = [final_report["conditions"][f"C-{seed}"+suffix] for suffix in ("","-e60")]
    print("C duration, seed",seed,"percent change", {k:round(100*(b[k]/a[k]-1),1)
          for k in ("kid","pair_distance","column_alternation","pair_centered_8x8_RGB")})''',True)
add("final-reading","""### Findings from the recorded run

At seed 28, B produced less varied faces than A-BN. Pulling styles closer to their average reduced variation further and raised KID. Training with translations lowered KID in all four matched comparisons. At 30 epochs, C-R had the lowest mean KID at both seeds. Its advantage over C was small at seed 28. The earlier preferences cover a different sample.

C at 60 epochs had a smaller feature discrepancy than C at 30 at both seeds, with weaker coarse layout variation and mixed effects on striping. The extra training doubled the update budget and only C received it. These rankings describe the tested models on one split. No claim follows about which model would win at equal longer training, other runs or human preference. Inception uses natural-image features and may overlook defects in eyes and hair. Exact pixel matching and a reduced-resolution screen cannot prove originality.""")
if __name__ == "__main__":
    execute()
    Path("notebooks/MAL_28_Anime_Character_Generation.ipynb").write_text(json.dumps(doc,indent=1)+"\n")

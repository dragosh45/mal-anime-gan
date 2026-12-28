# MAL Project 28 — Generating Anime Faces with Convolutional GANs

**Author:** Dragoș-Nicolae Preda  
**Program:** MSc Applied Artificial Intelligence in Mechatronics and Robotics (AAIMR), Year 1, Semester 1 (2026–2027)  
**Course:** Multi-Agent Learning / Deep Learning (MAL) — Faculty of Automation, Computers and Electronics, University of Craiova  
**Assigned Topic:** Project 28 (§6.4) — *Anime Character Generation*

---

## Official Submission Deliverables

| Deliverable | File | Description |
|---|---|---|
| **Technical Report (PDF)** | [deliverables/MAL_28_Report_FINAL.pdf](deliverables/MAL_28_Report_FINAL.pdf) | 29-page research report (≤ 5,000 prose words): introduction, GAN methodology, software design, deduplicated dataset audit, controlled experiments, and references. |
| **Executed Notebook** | [MAL_28_Anime_Character_Generation.ipynb](MAL_28_Anime_Character_Generation.ipynb) | Self-contained computational notebook with complete source code, Kaggle dataset retrieval instructions, and recorded evaluation outputs across all runs. |
| **Workshop Presentation** | [deliverables/MAL_28_Workshop.pptx](deliverables/MAL_28_Workshop.pptx) · [PDF](deliverables/MAL_28_Workshop.pdf) | 11-slide, 15-minute presentation summarizing architecture ablations, held-out KID evaluation, and limitations. |

---

## Overview & Held-Out Test Results

We train compact 64 × 64 convolutional GANs (`z ∈ R^32 → RGB 64 × 64`) on **13,623 deduplicated training drawings** (grouped split preventing near-duplicate leakage across train/validation/test) under a matched 30-epoch budget (`12,780` update pairs per network on identical shuffles), comparing:
- **`A` / `A-BN`**: DCGAN baseline without and with generator Batch Normalization
- **`B`**: Compact StyleGAN-inspired modulation with truncation (`ψ ∈ {1.0, 0.7, 0.4}`)
- **`C`**: Small random translation shifts applied before Discriminator `D`
- **`P`**: Unpaired frozen-MobileNet perceptual feature matching
- **`R` / `C-R`**: Replacing the final transposed convolution with nearest-neighbor upsampling + `3 × 3` convolution (without and with shifts)
- **`C-60`**: Extending Model `C` from epoch 30 to epoch 60 (`25,560` updates) across two seeds (`28`, `128`)

### Final Held-Out Evaluation (`1,000` common random inputs vs. `1,000` unseen test drawings)

Full metrics: [results/final/summary.csv](results/final/summary.csv) · Visual grid: [results/final/comparison.png](results/final/comparison.png)

| Condition | Model | Seed | Epochs | KID ↓ (lower is better) | Pair Distance | Column Alternation ↓ | Exact Train Matches |
|---|---|---:|---:|---:|---:|---:|---:|
| `A-28` | Baseline (no BN) | 28 | 30 | `0.3561` | `0.689` | `20.12` | `0` |
| `A-BN-28` / `128` | Baseline + BN | 28 / 128 | 30 | `0.2857` / `0.2911` | `0.766` / `0.770` | `8.84` / `7.59` | `0` |
| `B-28` (`ψ=1.0`) | Style-modulated | 28 | 30 | `0.4188` | `0.479` | `5.01` | `0` |
| `P-28` | Perceptual penalty | 28 | 30 | `0.2695` | `0.759` | `7.39` | `0` |
| `R-28` / `128` | Resize-conv | 28 / 128 | 30 | `0.2725` / `0.2671` | `0.732` / `0.740` | `3.03` / `3.04` | `0` |
| `C-28` / `128` | Shifts before D | 28 / 128 | 30 | `0.2240` / `0.2460` | `0.740` / `0.729` | `8.12` / `6.91` | `0` |
| **`C-R-28` / `128`** | **Shifts + Resize-conv** | **28 / 128** | **30** | **`0.2192` / `0.2170`** | `0.728` / `0.722` | **`3.34` / `3.43`** | **`0`** |
| **`C-28-e60` / `128-e60`** | **Shifts (extended)** | **28 / 128** | **60** | **`0.1716` / `0.1797`** | `0.727` / `0.731` | `5.71` / `7.06` | **`0`** |

**Key findings:**
1. At a matched 30-epoch budget, **`C-R`** achieved the lowest held-out KID on both seeds (`0.2192` and `0.2170`) while cutting periodic column-alternation artifacts by **50–58%** compared to transposed-convolution output layers.
2. Continuing Model **`C`** from epoch 30 to 60 reduced held-out KID by **23.4%** (seed 28) and **26.9%** (seed 128), with **`0` exact training-set matches** out of `1,000` generated samples.

![Final Model Comparison Grid](results/final/comparison.png)

---

## Reproducibility & Quickstart

Raw dataset drawings and trained checkpoints (`*.pt`) are **not** redistributed in this repository.

### 1. Environment & Unit Tests
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 2. Retrieve Dataset & Create Leakage-Free Grouped Splits
Download [Anime Faces v1 (Kaggle — Soumik Rakshit)](https://www.kaggle.com/datasets/soumikrakshit/anime-faces/versions/1) into `data/anime-faces-v1.zip`, then build and audit the grouped splits:

```bash
mkdir -p data
curl -fL 'https://api.kaggle.com/v1/datasets/download/soumikrakshit/anime-faces?datasetVersionNumber=1' -o data/anime-faces-v1.zip
python anime_data.py data/anime-faces-v1.zip data/grouped
python check_splits.py data/anime-faces-v1.zip data/grouped
```

### 3. Reproduce via Notebook or CLI
- **Notebook:** Open [MAL_28_Anime_Character_Generation.ipynb](MAL_28_Anime_Character_Generation.ipynb) in Jupyter or Google Colab (supports both fast **review** mode on saved outputs and full **retrain** mode from the dataset archive).
- **CLI scripts:** `train_baseline.py`, `train_style.py`, `train_quality.py`, `train_resize.py`, `train_duration.py`, and `final_eval.py` reproduce every table and figure in the report.

---

## Repository Structure

```text
MAL_28_Anime_Character_Generation.ipynb   Self-contained executed submission notebook
deliverables/                             Final PDF report (29p) & 15-min Workshop slides (PPTX/PDF)
results/final/                            Held-out test summary (summary.csv, locked.json, comparison grids)
*.py                                      Modular PyTorch data, training, evaluation, and verification scripts
tests/                                    Automated unit tests (data splits, GAN updates, KID, resize, duration)
requirements.txt                          Pinned Python dependencies
```

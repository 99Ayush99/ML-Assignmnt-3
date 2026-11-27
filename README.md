# Machine Learning Assignment 3 — CIFAR-10 Empirical Study (Q1–Q4 Bonus)

- **Author:** Ayush Pundir
- **Roll Number:** `M26CSE001`
- **Deterministic Random Seed:** `26001` *(all numeric characters of roll number in order)*
- **Repository:** <https://github.com/99Ayush99/ML-Assignmnt-3>
- **Report:** [`report/ML_Assignment3_Report.pdf`](report/ML_Assignment3_Report.pdf) (CVPR two-column format, ≤ 10 pages excluding references) + LaTeX source [`report/main.tex`](report/main.tex)

---

## Key Official Test-Set Results Summary

| Question | Experiment / Model | Params / Dim | Official Test Result |
| :--- | :--- | :---: | :--- |
| **Q1(a)** | `MLP-Plain` (ReLU, no BN/Dropout, WD=0) | 391,940 | **53.03%** acc (final train–val gap +30.8 pp) |
| **Q1(a)** | `MLP-Reg` (BN + GELU + Dropout 0.25 + WD=1e-3) | 392,440 | **55.85%** acc (gap shrunk to +7.0 pp; reused in Q2a) |
| **Q1(a)** | `MLP-DeepRes` (5-layer residual MLP) | 391,714 | **55.94%** acc (+0.09 pp over `MLP-Reg`) |
| **Q1(a)** | `MLP-Reg-Aug` (`MLP-Reg` + Crop/Flip) | 392,440 | **54.84%** acc (underfits without translation equivariance) |
| **Q1(b)** | `MLP-Mem` (40% corrupted train labels, 50 ep) | 1,707,274 | Early-stopped (ep 5): **45.81%** vs. Final (ep 50): **33.98%** (noise mem. 10.1% → 87.3%) |
| **Q2(a)** | `CNN-Fair` vs. reused `MLP-Reg` (Clean) | 390,190 vs. 392,440 | **80.51%** vs. **55.85%** (**+24.66 pp**; ECE 0.124 vs. 0.028) |
| **Q2(b)** | `CNN-Fair` vs. `MLP-Reg` (Pixel-Permuted $\pi_{1024}$) | 390,190 vs. 392,440 | **46.85%** (−33.66 pp) vs. **55.71%** (invariant) |
| **Q2(c)** | `CNN-Fair` vs. `MLP-Reg` (8×8 Patch-Shuffled $\pi_{16}$) | 390,190 vs. 392,440 | **67.81%** (62.3% spatial recovery, ECE **0.215**) vs. **56.02%** |
| **Q3(a)** | Clean ConvAEs (`d=32`, `128`, `512`★) | 147K–153K | Selected `AE-512`★: Test MSE **0.002597** (**25.86 dB**) |
| **Q3(b)** | Fixed Clean `CNN-Fair` under Gaussian Noise ($\sigma=0.15$) | Reused Q2a CNN | Corrupted: **24.20%** → Clean-AE: **47.41%** → Label-Free `DAE-512`: **49.41%** (23.86 dB) |
| **Q3(c)** | Frozen Encoder Linear Probes (C tuned on val) | `d=32/128/512` | `AE-32`: **32.49%**, `AE-128`: **40.23%**, `AE-512`: **46.87%**, `DAE-512` (clean in): **46.98%** (24.87 dB) |
| **Q4(a)** | SVM `C × Kernel` Sweep on fixed 96-d `CNN-Fair` features | 10k train / 96-d | Selected **RBF (`C=10`)**: Val **81.22%** (10.1% SV) → Test **80.25%** |
| **Q4(b)** | Top-3 Difficult Test Pairs (OvO boundary inspection) | 96-d | `cat–dog` (279 err), `bird–cat` (111 err), `bird–deer` (109 err) |
| **Q4(c)** | Unsupervised Clustering (zero labels in fit/select) | 96-d | Selected `spherical_kmeans` (`K=10`): Test **ARI = 0.6226**, **NMI = 0.6379** |

---

## Repository Structure

```text
ML-Assignmnt-3/
├── configs/
│   └── experiment_config.json         # Complete hyperparameter, split, and sweep specification
├── data/
│   ├── README.md                      # Dataset & split integrity documentation
│   └── splits/
│       ├── cifar10_split_seed26001.json  # Exact 45,000 train / 5,000 val indices + train mean/std + Q2 permutations
│       ├── cifar10_split_seed26001.npz   # NumPy binary of splits & spatial permutations
│       └── q4_svm_subset_seed26001.json  # Pre-fixed 10,000 stratified Q4 training subset (1,000/class)
├── src/
│   ├── utils.py                       # Seeding, parameter counts, ECE/confidence/entropy metrics
│   ├── data_setup.py                  # Official CIFAR-10 download, stratified split (seed=26001), spatial transforms
│   ├── models.py                      # MLPPlain, MLPReg, MLPDeepRes, MLPMem, CNNFair, ConvAutoencoder
│   ├── run_q1.py                      # Q1(a) controlled MLP comparison + Q1(b) memorisation trajectory
│   ├── run_q2.py                      # Q2(a)-(c) fair CNN vs MLP, pixel permutation, 8x8 patch shuffling, calibration
│   ├── run_q3.py                      # Q3(a)-(c) 3 bottleneck AEs, Gaussian DAE + fixed CNN eval, frozen linear probes
│   └── run_q4.py                      # Q4(a)-(c) SVM C x kernel sweep, SVs/near-boundary pairs, unsupervised clustering
├── scripts/
│   ├── generate_figures.py            # Generates all 9 publication-quality 300-DPI PNG & vector PDF figures
│   ├── build_report.py                # Builds CVPR 2-column PDF (report/ML_Assignment3_Report.pdf) & LaTeX (report/main.tex)
│   └── verify_deliverables.py         # Automated verification of splits, JSON logs, figures, and report page limit
├── results/
│   ├── q1_results.json                # Complete Q1 per-epoch histories, milestones, param counts, test metrics
│   ├── q2_results.json                # Complete Q2 test metrics, 15-bin reliability curves, ECE, confusion matrices
│   ├── q3_results.json                # Complete Q3 AE/DAE curves, test MSE/PSNR, downstream acc, probe sweeps
│   └── q4_results.json                # Complete Q4 15-SVM sweep, boundary scores, clustering ARI/NMI/contingency
├── figures/                           # All 9 generated figures (PNG + PDF)
├── report/
│   ├── ML_Assignment3_Report.pdf      # Final CVPR two-column PDF report (<= 10 pages excl. references)
│   ├── main.tex                       # CVPR two-column LaTeX source
│   └── references.bib                 # BibTeX references
├── requirements.txt                   # Exact pip freeze of tested Python 3.12 environment
├── environment.yml                    # Conda environment specification
└── reproduce_all.sh                   # One-command full pipeline reproduction script
```

---

## Exact Reproduction Commands

### 1. Environment Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Full End-to-End Reproduction

```bash
bash reproduce_all.sh
```

Or run each stage individually:

```bash
# Step 0: Verify/create deterministic stratified split (seed=26001) & Q4 10k subset
python -m src.data_setup

# Step 1: Q1 — MLP Diagnostic Comparison & Structure-Before-Memorisation
TORCH_DEVICE=cpu python -u -m src.run_q1

# Step 2: Q2 — Fair CNN vs MLP, Pixel-Permuted, and 8x8 Patch-Shuffled + Calibration/Error Analysis
python -u -m src.run_q2

# Step 3: Q3 — 3 Bottleneck ConvAEs, Denoising AE + Fixed Q2 CNN Eval, Frozen Linear Probes
TORCH_DEVICE=cpu python -u -m src.run_q3

# Step 4: Q4 (Bonus) — SVM C x Kernel Sweep, SVs/Boundary Pairs, and Unsupervised Clustering
TORCH_DEVICE=cpu python -u -m src.run_q4

# Step 5: Regenerate all 9 CVPR figures from saved JSON logs
PYTHONPATH=. python -u scripts/generate_figures.py

# Step 6: Rebuild CVPR two-column PDF & LaTeX report + run automated deliverable verification
PYTHONPATH=. python -u scripts/build_report.py
PYTHONPATH=. python -u scripts/verify_deliverables.py
```

### 3. Rebuilding Only Figures & Report from Logged Results

Because all experiment logs (`results/q*.json`) and saved splits (`data/splits/`) are included in the repository, figures and the CVPR report can be rebuilt in seconds without retraining:

```bash
PYTHONPATH=. python -u scripts/generate_figures.py
PYTHONPATH=. python -u scripts/build_report.py
```

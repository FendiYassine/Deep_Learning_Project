# How much of a pre-trained encoder do you actually need to fine-tune?

A data-efficiency study of transfer-learning strategies on BANKING77 — cross-checked on two
independent runs, one per group member, on different hardware (Apple Silicon / MPS and an
NVIDIA GPU / CUDA).

Aziz Khalsi, Yassine Fendi, Isslemou Maouloud
DSTI, Applied MSc in Data Science & AI, Deep Learning with Python (2026)

**Repository:** https://github.com/FendiYassine/Deep_Learning_Project

---

## Contents

| file | what it is |
|---|---|
| `Deep_learning.pdf` | the technical project summary, read this first — covers both runs |
| `report_merged.tex` | LaTeX source of the summary above |
| `notebook_CUDA.ipynb` | full pipeline (EDA, preprocessing, training, evaluation, error analysis) as run on an NVIDIA GPU. Outputs are saved, so it reads without re-running |
| `notebook_MPS.ipynb` | the same pipeline, unmodified, as run on an Apple M2 (MPS) |
| `requirements.txt` | pinned dependencies (both notebooks) |
| `results/CUDA/` | every number quoted for the CUDA run, as CSV |
| `results/MPS/` | every number quoted for the MPS run, as CSV |
| `results/MPS/exp_b_discarded_first_pass.csv` | a first pass of the grid at learning rate 3e-4, discarded after it diverged on one seed (42, macro-F1 0.030); kept as the evidence behind that note in the report. No CUDA equivalent — that pass was never repeated on CUDA, see the report's Hyperparameter tuning / Limitations |
| `figures/CUDA/`, `figures/MPS/` | the five figures used in the report, one set per run |
| `Deep Learning Group Work Distribution.docx` | who did what |

Model weights are not included, as the project brief asks.

## Running it

Each notebook is self-contained; pick the one matching your machine (either runs anywhere,
this just changes which backend actually gets used).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebook_CUDA.ipynb   # or notebook_MPS.ipynb
```

The dataset (~4 MB) downloads automatically from the Hugging Face Hub on first run; no
account or token is needed.

### Hardware

Both notebooks pick their device automatically (CUDA if present, then Apple MPS, then CPU),
so either one runs unchanged on Windows, Linux or macOS — `notebook_CUDA.ipynb` and
`notebook_MPS.ipynb` are the same code, just executed on two different machines. Nothing in
them is device-specific except one documented workaround: MPS cannot do dropout inside the
fused attention kernel, so on that backend the model is loaded with eager attention.

Expect roughly:

| device | full re-run |
|---|---|
| Apple M2 (MPS) | ~2.5 h (our run: 580 GPU-minutes total) |
| recent NVIDIA GPU | 20 to 45 min (our run: 45.1 GPU-minutes total) |
| CPU only | many hours, see below |

### Not re-running the training

Completed results are cached in `results/CUDA/` and `results/MPS/` respectively. On a fresh
run each notebook loads its own CSVs instead of retraining, so it executes top to bottom in
about a minute and still reproduces every table and figure. The error analysis loads its
saved test predictions the same way, so none of it needs the model checkpoints. This is what
makes it practical to open on a laptop without a GPU.

To force genuine retraining, delete the relevant `results/CUDA/` or `results/MPS/` folder, or
set `FORCE_RERUN = True` in section 0 of the corresponding notebook.

## Reproducibility notes

- Seeds (13, 42, 97) control head initialisation, batch order and which examples land in
  each few-shot subset. The train/validation split uses its own fixed seed and never moves.
  Both runs use the same seeds — see the report for how much (or little) that guarantees
  once you change hardware.
- The official test split is used exactly once, in section 8 of each notebook, after all
  model selection.
- `results/CUDA/run_config.json` and `results/MPS/run_config.json` each record the library
  versions, device and chosen hyperparameters of the run that produced that folder's numbers.
- The dataset is loaded from `legacy-datasets/banking77` rather than `PolyAI/banking77`.
  The original repository still ships a Python loading script, which `datasets` v3+ refuses
  to execute; the mirror is plain parquet with identical contents.
- The two runs agree on every hyperparameter choice (same learning rates selected on both
  devices) but disagree on which strategy nominally wins at full training-set size
  (`full` on MPS, `top2` on CUDA, by well under 0.01 macro-F1 either way) — see
  `Deep_learning.pdf`, section "Held-out test set", for why we read that as a result rather
  than a bug.

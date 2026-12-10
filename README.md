# ToxCysity

Predicting **disulfide bond connectivity** in toxin proteins from sequence alone.

Given a protein sequence, the task is to decide which pairs of cysteines are
joined by a disulfide bond. A protein with 8 cysteines has 28 candidate pairs
and 105 possible bond patterns; one with 14 cysteines has over 135,000. The
model scores every candidate pair, then a maximum-weight matching turns those
scores into a pattern in which each cysteine takes part in at most one bond.

## Headline result

On a **family-disjoint test set** (no toxin family shared with training), the
full model recovers the complete disulfide pattern for **42.9%** of proteins,
against **14.8%** for a standard GCN link-prediction baseline. AUPRC improves
from 0.189 to 0.549.

The same comparison on a random split reads 32.6% → 81.8%, but that split
leaks: 219 toxin families appear in both train and test, and the baseline is
largely recognising families rather than learning disulfide chemistry. The
family split is the honest one. See *Known limitations* below.

## Setup

The system Python is Python 2. Use the conda environment:

```bash
conda env create -f toxcysity_env.yml     # first time
conda activate toxcysity
```

All commands below assume that environment is active. If you invoke the
interpreter by full path instead, it lives at
`~/miniconda3/envs/toxcysity/bin/python`.

Input data is `data/dsb_dataset.tsv`, produced by `code/clean_data.ipynb`.
Each row is a sequence plus its bonded cysteine pairs as 0-based residue
indices.

## Reproducing everything

Runs are CPU-only. Wall-clock times are for 10 threads on the login node.

```bash
# 1. Full ablation, both splits (~2 h total). Writes results/<variant>_<split>_s19.json
python experiments/run.py v0 v1 v2 v3 v4 v4ng --threads 10
python experiments/run.py v0 v1 v2 v3 v4 v4ng --split family --threads 10

# 2. Test-set evaluation for the two headline models (~40 min)
python experiments/run.py v0 v4 --test --threads 10
python experiments/run.py v0 v4 --split family --test --threads 10

# 3. Figures -> figures/*.pdf and *.png  (seconds; reads JSONs only)
python scripts/make_figures.py

# 4. LaTeX tables -> tables/*.tex        (seconds; reads JSONs only)
python scripts/collect_results.py
```

Steps 3 and 4 do no training. They read the JSONs on disk, so figures and
tables can always be rebuilt without re-running models.

Useful flags: `--epochs N`, `--seeds 19 7 1234` (prints mean ± std),
`--select-on {auprc,f1}`, `--threads N`.

## Model variants

Each stage adds one mechanism to the previous one. `v4ng` is a control that
removes the geometry features from the full model, to separate the
contribution of hand-built features from that of architecture.

| key | name | what it adds |
|---|---|---|
| `v0` | `v0_baseline` | 3× GCN over peptide-bond edges, one-hot residues. Receptive field ±3 residues |
| `v1` | `v1_geometry` | Nine pair-geometry scalars (separation, cysteines between, etc.) |
| `v2` | `v2_positional` | Positional node features (residue index, cysteine rank) |
| `v3` | `v3_deep_chain` | Skip edges at offsets 2 and 3, 6 residual layers |
| `v4` | `v4_full` | Cysteine-clique attention and global context. Full model |
| `v4ng` | `v4_no_geometry` | `v4` minus the geometry scalars |

The motivating diagnosis: the baseline's ±3-residue receptive field can reach
only **0.28%** of true bonds, whose median span is 17 residues
(`figures/fig1_receptive_field.pdf`).

## Repository layout

```
src/
  config.py      Config dataclass; VARIANTS maps v0..v4ng to configs
  data.py        TSV loading; random and family-grouped splitting
  graphs.py      Sequence -> PyG graph (chain edges, skip edges, candidate pairs)
  models.py      Encoder variants and the pair scorer
  train.py       Training loop, early model selection on validation AUPRC
  metrics.py     AUPRC, threshold sweeps, matching decode, per-bond-count breakdown
experiments/
  run.py         CLI entry point; prints a markdown summary table
scripts/
  make_figures.py      All paper figures
  collect_results.py   All paper tables, as booktabs LaTeX
  inspect_raw.py       Dataset sanity checks
results/                 Runs including test-set metrics (v0, v4)
results_val_ablation/    One consistent validation set, all six variants
figures/                 PDF (for LaTeX) and PNG (for viewing)
tables/                  *.tex, require \usepackage{booktabs}
```

## Evaluation notes

**Two splits.** `--split random` splits proteins at random and leaks family
membership. `--split family` holds out whole toxin families, so validation,
test, and training share none. Report the family split.

**Matching decode.** Thresholding pair scores independently can give a
cysteine two bonds. `metrics.py` instead runs maximum-weight matching per
protein, enforcing at most one bond per cysteine. This is worth roughly +0.16
to +0.22 F1 at no parameter cost, and is how `matched` and
`exact_protein_acc` are computed.

**Which metric to quote.** Use **AUPRC** and **exact-pattern accuracy**. Do
*not* quote pair-level classification accuracy: only ~9% of candidate pairs
are real bonds, so predicting "no bond" everywhere scores 90.3% on the family
test fold, against 90.5% for the full model. That number makes a real result
look like noise.

**Ceiling.** `matching_ceiling` in each JSON gives the exact-pattern accuracy
the decoder could reach with perfect scores (~0.993–0.998). Exact-pattern
accuracy should be read against that, not against 1.0.

## Known limitations

- **Single seed.** Every number comes from one run (seed 19). No variance is
  reported.
- **Unstable family-split estimate.** Validation and test are two disjoint
  family folds and disagree substantially: the full model scores AUPRC 0.753
  on one and 0.549 on the other. The cause is composition, not training noise
  — the model fails almost entirely on 5–6 bond proteins (0.7% exact on the
  137 six-bond test proteins), and those are 6.5% of one fold and 24% of the
  other (`figures/fig6_bond_count_family.pdf`). K-fold family cross-validation
  would be needed to tighten this.
- **Run-to-run drift.** CPU reduction order varies with thread count, so
  reruns of an identical config differ by about ±0.015 AUPRC. `results/` and
  `results_val_ablation/` are therefore separate run sets and should not be
  mixed inside one table.
- **No checkpoints.** `train.py` keeps the best weights in memory, evaluates,
  and discards them. Any new post-hoc analysis requires retraining.
- **Epoch cap.** v1, v2 and v3 were still improving at the 50-epoch cap, so
  their ablation rows are lower bounds.
- **No evolutionary or structural input.** No MSAs, no protein language model
  embeddings, no 3D structure. Published methods that use them should be
  expected to score higher.

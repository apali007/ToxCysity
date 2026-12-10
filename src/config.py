"""Paths, constants, and the experiment configuration object.

Everything that distinguishes one ablation run from another lives in `Config`.
Adding a row to the report's ablation table = adding one entry to VARIANTS.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path

# --- paths -------------------------------------------------------------------
# Resolved from THIS file's location, so imports work regardless of the cwd
# (notebooks run from code/, scripts from the repo root).
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR    = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"

RAW_DATASET = DATA_DIR / "uniprotkb_taxonomy_id_33208_AND_cc_tiss_2026_12_04.tsv"
DSB_DATASET = DATA_DIR / "dsb_dataset.tsv"

# --- residue alphabet --------------------------------------------------------
# clean_data.ipynb drops every sequence with a non-standard letter, so these
# 20 columns are exhaustive -- no catch-all "other" column needed.
AMINO_ACIDS   = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX     = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
N_AMINO_ACIDS = len(AMINO_ACIDS)
CYS_COL       = AA_TO_IDX["C"]

PE_DIM   = 16   # sinusoidal positional-encoding channels (Stage 2)
GEOM_DIM = 9    # pair geometry features (Stage 1); keep in sync with models.py


@dataclass
class Config:
    """One experiment. Defaults reproduce the original main.ipynb baseline."""
    name:  str = "v0_baseline"
    notes: str = ""

    # --- data ---
    dataset:   Path  = DSB_DATASET
    seed:      int   = 19
    test_frac: float = 0.15
    val_frac:  float = 0.15     # fraction of the WHOLE dataset, not of train_val
    # "random" reproduces the notebook. "family" groups by UniProt protein
    # family so homologous toxins cannot straddle the split.
    split:     str   = "random"

    # --- node features (Stage 2) ---
    # "onehot" -> 20-dim residue identity only (baseline)
    # "full"   -> + sinusoidal PE, relative position, log length, is-cysteine
    features: str = "onehot"

    # --- graph topology (Stage 4) ---
    # Extra chain edges i <-> i+off.  () = peptide bonds only (baseline).
    # (2, 3) triples each message-passing layer's receptive field.
    skip_offsets: tuple[int, ...] = ()

    # --- chain encoder ---
    hidden:       int   = 64
    chain_layers: int   = 3
    dropout:      float = 0.2
    residual:     bool  = False  # Stage 4: needed past ~4 layers or it over-smooths

    # --- cysteine attention (Stage 3) ---
    cys_attention: bool = False
    cys_layers:    int  = 2
    cys_heads:     int  = 4

    # --- pair scorer ---
    pair_geometry:  bool = False  # Stage 1: separation / topology features
    global_context: bool = False  # Stage 3: concat mean-pooled protein vector

    # --- optimisation ---
    epochs:     int   = 50
    batch_size: int   = 32
    lr:         float = 1e-3
    # Which metric defines the "best" epoch. "auprc" is threshold-free and the
    # honest choice at 1:10 imbalance; use "f1" for parity with the notebook.
    select_on:  str   = "auprc"

    def tag(self):
        """Filename-safe identifier for this run's results JSON."""
        return f"{self.name}_{self.split}_s{self.seed}"

    def to_dict(self):
        d = asdict(self)
        d["dataset"] = str(self.dataset)   # Path isn't JSON-serialisable
        return d


# --- the ablation table ------------------------------------------------------
# Each variant adds exactly ONE idea on top of the previous one, so the
# per-stage contribution reads straight off the results table.
VARIANTS: dict[str, Config] = {
    "v0": Config(
        name="v0_baseline",
        notes="3x GCN over peptide-bond chain, one-hot residues. Receptive "
              "field +/-3 residues; median true bond spans 17.",
    ),
    "v1": Config(
        name="v1_geometry", notes="Stage 1: + pair geometry features.",
        pair_geometry=True,
    ),
    "v2": Config(
        name="v2_positional", notes="Stage 2: + positional node features.",
        pair_geometry=True, features="full",
    ),
    "v3": Config(
        name="v3_deep_chain", notes="Stage 4: + skip edges, 6 residual layers.",
        pair_geometry=True, features="full",
        skip_offsets=(2, 3), chain_layers=6, residual=True,
    ),
    "v4": Config(
        name="v4_full",
        notes="Stage 3: + cysteine-clique attention and global context. Full model.",
        pair_geometry=True, features="full",
        skip_offsets=(2, 3), chain_layers=6, residual=True,
        cys_attention=True, global_context=True,
    ),
    # Control: the full model minus the cheap geometry features. Tells us how
    # much the attention mechanism earns on its own -- worth knowing before we
    # credit the GNN for gains that came from 9 hand-made scalars.
    "v4ng": Config(
        name="v4_no_geometry", notes="Control: v4 minus pair geometry.",
        pair_geometry=False, features="full",
        skip_offsets=(2, 3), chain_layers=6, residual=True,
        cys_attention=True, global_context=True,
    ),
}
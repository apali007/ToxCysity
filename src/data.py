"""Dataset loading, train/val/test splitting, class balance."""
from __future__ import annotations
import ast, random
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .config import Config, DSB_DATASET, RAW_DATASET


def set_seed(seed: int):
    """Seed every RNG that affects a run: weight init, DataLoader shuffling,
    and the split itself. The notebook only seeded torch, which leaves
    train_test_split (numpy) free to vary -- so two variants could differ
    because of the split rather than the architecture."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path=DSB_DATASET) -> pd.DataFrame:
    """Read the cleaned TSV. `pairs` round-trips through the file as a string
    like "[(37, 98), ...]", so it needs literal_eval on the way back in."""
    df = pd.read_csv(path, sep="\t", dtype={"Entry": str})
    df["pairs"] = [ast.literal_eval(p) for p in df["pairs"]]
    return df


def load_families(df: pd.DataFrame) -> pd.Series:
    """UniProt 'Protein families' for each row of df, aligned to df.index.

    clean_data.ipynb discards this column, so we read it back out of the raw
    export. Filled for ~95.6% of the dataset across 448 families. The
    remaining ~4.4% get their OWN singleton group -- lumping them under one
    "unknown" label would create a ~265-member pseudo-family that could
    dominate a single fold and defeat the point of grouping.
    """
    raw = pd.read_csv(RAW_DATASET, sep="\t", usecols=["Entry", "Protein families"])
    # left merge preserves df's row order; Entry is unique in UniProt
    fam = df[["Entry"]].merge(raw, on="Entry", how="left")["Protein families"]
    fam.index = df.index
    solo = pd.Series([f"__solo_{k}" for k in range(len(fam))], index=fam.index)
    return fam.mask(fam.isna(), solo)


def split_dataset(df: pd.DataFrame, cfg: Config):
    """70/15/15.

    cfg.split == "random": reproduces the notebook. Toxin families contain
    near-identical sequences, so homologues leak across folds and every metric
    is optimistic (20 exact-duplicate sequences are shared between train and
    test alone). cfg.split == "family": no protein family appears in more than
    one fold -- harder and far more honest. Report both.
    """
    if cfg.split == "random":
        train_val, test = train_test_split(
            df, test_size=cfg.test_frac, random_state=cfg.seed)
        # val_frac is a fraction of the WHOLE dataset, so rescale it relative
        # to train_val, which is only (1 - test_frac) of the original.
        train, val = train_test_split(
            train_val, test_size=cfg.val_frac / (1 - cfg.test_frac),
            random_state=cfg.seed)
        return train, val, test

    if cfg.split != "family":
        raise ValueError(f"unknown split: {cfg.split!r}")

    groups = load_families(df)
    # GroupShuffleSplit keeps every member of a group on the same side. Fold
    # sizes come out approximate, because whole families move as units.
    gss = GroupShuffleSplit(n_splits=1, test_size=cfg.test_frac,
                            random_state=cfg.seed)
    tv_idx, te_idx = next(gss.split(df, groups=groups))
    train_val, test = df.iloc[tv_idx], df.iloc[te_idx]

    gss2 = GroupShuffleSplit(n_splits=1,
                             test_size=cfg.val_frac / (1 - cfg.test_frac),
                             random_state=cfg.seed)
    tr_idx, va_idx = next(gss2.split(train_val, groups=groups.iloc[tv_idx]))
    return train_val.iloc[tr_idx], train_val.iloc[va_idx], test


def split_report(df: pd.DataFrame, cfg: Config):
    """Leakage audit -> a table for the report's Results section."""
    train, val, test = split_dataset(df, cfg)
    fam = load_families(df)
    f = lambda part: set(fam.loc[part.index])
    s = lambda part: set(part["Sequence"])
    return {
        "split": cfg.split,
        "n_train": len(train), "n_val": len(val), "n_test": len(test),
        "families_shared_train_test": len(f(train) & f(test)),
        "families_shared_train_val":  len(f(train) & f(val)),
        "dup_seqs_shared_train_test": len(s(train) & s(test)),
        "dup_seqs_shared_train_val":  len(s(train) & s(val)),
    }


def pos_weight(df: pd.DataFrame) -> torch.Tensor:
    """negatives / positives over all candidate cysteine pairs.

    TRAIN split only -- deriving it from val/test would leak label statistics.
    Feeds BCEWithLogitsLoss(pos_weight=...).
    """
    n_pos = sum(len(p) for p in df["pairs"])
    n_all = sum(c * (c - 1) // 2 for c in df["Sequence"].str.count("C"))
    return torch.tensor(float(n_all - n_pos) / max(n_pos, 1))

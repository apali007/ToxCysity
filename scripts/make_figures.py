#!/usr/bin/env python
"""Build the paper figures from the saved result JSONs.

Reads only files on disk -- no model training, no GPU. Writes PDF (vector, for
LaTeX \\includegraphics) and PNG (for quick eyeballing) side by side.

Ablation figures read `results_val_ablation/`, which is one internally
consistent set of validation runs. Test-set figures read `results/`. Mixing the
two in a single panel would put numbers from different runs next to each other,
and reruns drift by ~0.015 AUPRC (CPU reduction order varies with thread count),
so each figure stays inside one set.

Usage:
    python scripts/make_figures.py [--outdir figures]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# --- palette -----------------------------------------------------------------
# Slots 1-3 of the dataviz reference palette, unchanged. That file documents
# all-pairs validation for these three (worst CVD dE 12.6, normal-vision 23.0 on
# the light surface). Every figure also carries marker shape, line style, or
# hatch, so identity never rests on hue alone -- which is what keeps these
# readable in a grayscale print of the paper.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_SOFT, GRID = "#191919", "#666666", "#d8d8d8"

SPLIT_STYLE = {
    "random": dict(color=BLUE,   marker="o", ls="-",  hatch="",   label="Random split"),
    "family": dict(color=ORANGE, marker="s", ls="--", hatch="//", label="Family split"),
}

VARIANTS = [
    ("v0_baseline",    "V0\nbaseline"),
    ("v1_geometry",    "V1\n+geometry"),
    ("v2_positional",  "V2\n+positional"),
    ("v3_deep_chain",  "V3\n+deep chain"),
    ("v4_full",        "V4\nfull"),
    ("v4_no_geometry", "V4\n$-$geometry"),
]
# Six lines need six hues; lines use the adjacent pairlist, which the reference
# palette validates across all eight slots. Marker + dash carry it in grayscale.
LINE_COLORS = [BLUE, ORANGE, AQUA, "#f2a600", "#6a4ce2", "#ec4647"]
LINE_MARKERS = ["o", "s", "^", "D", "v", "P"]
LINE_DASHES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1))]


def style():
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "font.size": 14,
        "axes.titlesize": 15,
        "axes.labelsize": 15,
        "xtick.labelsize": 13,
        "ytick.labelsize": 13,
        "legend.fontsize": 13,
        "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "lines.linewidth": 2.0,
        "lines.markersize": 7,
    })


def save(fig, outdir: Path, name: str):
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png")


def load(d: Path, variant: str, split: str) -> dict | None:
    p = d / f"{variant}_{split}_s19.json"
    return json.loads(p.read_text()) if p.exists() else None


def auprc(rec: dict, which="val_full") -> float:
    return rec[which]["independent"]["auprc"]


# --- Figure 1: the diagnosed bottleneck --------------------------------------
def fig_receptive_field(outdir: Path):
    """Why the baseline cannot work: true bonds span far more sequence than a
    3-layer chain GCN can see."""
    from src.data import load_dataset

    df = load_dataset()
    sep = np.array([abs(j - i) for prs in df["pairs"] for i, j in prs])
    rf = 3  # 3 GCN layers over peptide-bond edges = +/-3 residues

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    bins = np.logspace(0, np.log10(max(sep.max(), 10)) + 0.05, 46)
    ax.hist(sep, bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
    ax.set_xscale("log")

    ax.axvspan(1, rf, color=INK_SOFT, alpha=0.22, zorder=0)
    ax.axvline(rf, color=INK, ls="--", lw=2)

    frac = float((sep <= rf).mean())
    ax.annotate(
        f"baseline receptive field\n($\\pm${rf} residues): {frac:.1%} of bonds",
        xy=(rf, ax.get_ylim()[1] * 0.80), xytext=(rf * 2.6, ax.get_ylim()[1] * 0.80),
        arrowprops=dict(arrowstyle="->", color=INK, lw=1.8),
        va="center", fontsize=13, color=INK,
    )
    ax.axvline(np.median(sep), color=AQUA, ls="-.", lw=2.2)
    ax.annotate(f"median span\n{int(np.median(sep))} residues",
                xy=(np.median(sep), ax.get_ylim()[1] * 0.42),
                xytext=(np.median(sep) * 1.5, ax.get_ylim()[1] * 0.42),
                arrowprops=dict(arrowstyle="->", color=AQUA, lw=1.8),
                va="center", fontsize=13, color=INK)

    ax.set_xlabel("Sequence separation of bonded cysteines (residues, log scale)")
    ax.set_ylabel("Number of disulfide bonds")
    ax.set_title("Disulfide bond span vs. the baseline's receptive field")
    save(fig, outdir, "fig1_receptive_field")
    return frac


# --- Figure 2: ablation ------------------------------------------------------
def fig_ablation(outdir: Path, src: Path):
    """AUPRC for each variant on both splits, with the positive-class base rate
    marked -- the floor a trivial ranker would sit at."""
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    x = np.arange(len(VARIANTS))
    w = 0.38
    bases = {}

    for k, (split, st) in enumerate(SPLIT_STYLE.items()):
        vals, base = [], None
        for v, _ in VARIANTS:
            r = load(src, v, split)
            vals.append(auprc(r) if r else np.nan)
            if r and base is None:
                base = r["val_full"]["n_pos"] / r["val_full"]["n_pairs"]
        ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=st["color"],
               hatch=st["hatch"], edgecolor="white", linewidth=1.4,
               label=st["label"], zorder=3)
        for xi, val in zip(x + (k - 0.5) * (w + 0.02), vals):
            if not np.isnan(val):
                ax.text(xi, val + 0.018, f"{val:.3f}", ha="center",
                        fontsize=11, color=INK, zorder=4)
        if base is not None:
            bases[split] = base
            ax.axhline(base, color=st["color"], ls=":", lw=1.8, zorder=2)

    # Base-rate labels live in the left margin, clear of every bar. The two
    # rates sit only 0.026 apart, so one goes above its line and one below.
    ax.set_xlim(-1.45, len(VARIANTS) - 0.45)
    va = {"random": ("bottom", 0.006), "family": ("top", -0.006)}
    for split, base in bases.items():
        align, dy = va[split]
        ax.text(-1.40, base + dy, f"base rate {base:.3f}", ha="left",
                va=align, fontsize=10.5, color=SPLIT_STYLE[split]["color"])

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in VARIANTS], fontsize=12)
    ax.set_ylabel("AUPRC (validation)")
    ax.set_ylim(0, 1.04)
    ax.set_title("Pair-ranking quality by variant and evaluation split")
    ax.legend(loc="upper left", bbox_to_anchor=(0.00, 1.0))
    save(fig, outdir, "fig2_ablation_auprc")


# --- Figure 3: precision-recall ---------------------------------------------
def fig_pr(outdir: Path, src: Path):
    """Baseline vs. full model on both splits. The gap between a split's two
    curves is the model's contribution; the gap between splits is leakage."""
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    combos = [("v0_baseline", "random", 0), ("v4_full", "random", 1),
              ("v0_baseline", "family", 2), ("v4_full", "family", 3)]
    styles = {
        ("v0_baseline", "random"): dict(color=BLUE, ls="--", marker="o"),
        ("v4_full", "random"):     dict(color=BLUE, ls="-",  marker="s"),
        ("v0_baseline", "family"): dict(color=ORANGE, ls="--", marker="o"),
        ("v4_full", "family"):     dict(color=ORANGE, ls="-",  marker="s"),
    }
    names = {"v0_baseline": "V0 baseline", "v4_full": "V4 full"}

    for variant, split, _ in combos:
        r = load(src, variant, split)
        if not r:
            continue
        pr = r["val_full"]["pr_curve"]
        rc, pc = np.asarray(pr["recall"]), np.asarray(pr["precision"])
        st = styles[(variant, split)]
        idx = np.linspace(0, len(rc) - 1, 9).astype(int)  # sparse markers
        ax.plot(rc, pc, color=st["color"], ls=st["ls"], lw=2.2,
                label=f"{names[variant]}, {split} (AUPRC {auprc(r):.3f})",
                zorder=3)
        ax.plot(rc[idx], pc[idx], color=st["color"], ls="none",
                marker=st["marker"], ms=8, markeredgecolor="white",
                markeredgewidth=1.2, zorder=4)

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.02)
    ax.set_title("Precision-recall for disulfide pair classification")
    # Below the axes: all four curves crowd the top-right, and an inset legend
    # lands on top of them.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2,
              fontsize=11, columnspacing=1.4, handlelength=2.6)
    save(fig, outdir, "fig3_pr_curves")


# --- Figure 4: exact-protein accuracy ---------------------------------------
def fig_exact(outdir: Path, src: Path):
    """The strict metric: fraction of proteins whose entire bond pattern is
    recovered, against the matching-decoder ceiling."""
    fig, ax = plt.subplots(figsize=(10.2, 5.2))
    x = np.arange(len(VARIANTS))
    w = 0.38
    ceil = None
    ax.set_xlim(-0.75, len(VARIANTS) - 0.25)

    for k, (split, st) in enumerate(SPLIT_STYLE.items()):
        vals = []
        for v, _ in VARIANTS:
            r = load(src, v, split)
            vals.append(r["val_full"]["matched"]["exact_protein_acc"] if r else np.nan)
            if r:
                ceil = r["val_full"]["matching_ceiling"]["exact_protein_ceiling"]
        ax.bar(x + (k - 0.5) * (w + 0.02), vals, w, color=st["color"],
               hatch=st["hatch"], edgecolor="white", linewidth=1.4,
               label=st["label"], zorder=3)
        for xi, val in zip(x + (k - 0.5) * (w + 0.02), vals):
            if not np.isnan(val):
                ax.text(xi, val + 0.018, f"{val:.2f}", ha="center",
                        fontsize=11, color=INK, zorder=4)

    if ceil:
        ax.axhline(ceil, color=INK, ls="-.", lw=2, zorder=2)
        # Right edge: the legend owns the upper left.
        ax.text(0.985, ceil - 0.05, f"decoder ceiling {ceil:.3f}", ha="right",
                transform=ax.get_yaxis_transform(), fontsize=11.5, color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels([lab for _, lab in VARIANTS], fontsize=12)
    ax.set_ylabel("Proteins fully correct (validation)")
    ax.set_ylim(0, 1.08)
    ax.set_title("Exact disulfide-pattern recovery after maximum-weight matching")
    # Below the axes: the ceiling line runs the full width near y=1 and clips
    # any inset legend.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2,
              fontsize=12.5, columnspacing=2.0)
    save(fig, outdir, "fig4_exact_protein")


# --- Figure 5: training curves ----------------------------------------------
def fig_training(outdir: Path, src: Path, split="family"):
    """Validation AUPRC per epoch. Shows which variants had converged by the
    50-epoch cap and which were still climbing."""
    fig, ax = plt.subplots(figsize=(7.6, 4.8))
    for i, (v, lab) in enumerate(VARIANTS):
        r = load(src, v, split)
        if not r:
            continue
        hist = r["history"]
        ep = [h["epoch"] for h in hist]
        au = [h["auprc"] for h in hist]
        ax.plot(ep, au, color=LINE_COLORS[i], ls=LINE_DASHES[i], lw=2.1,
                label=lab.replace("\n", " "), zorder=3)
        mk = [j for j in range(0, len(ep), 7)]
        ax.plot([ep[j] for j in mk], [au[j] for j in mk], ls="none",
                marker=LINE_MARKERS[i], ms=7.5, color=LINE_COLORS[i],
                markeredgecolor="white", markeredgewidth=1.1, zorder=4)
        ax.plot(r["best_epoch"], max(au), marker="*", ms=15,
                color=LINE_COLORS[i], markeredgecolor="white",
                markeredgewidth=1.2, zorder=5)

    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"AUPRC ({split} split, validation)")
    ax.set_title("Validation AUPRC during training ($\\star$ = best epoch)")
    # Below the axes: six curves fan across the panel and an inset legend
    # always lands on at least one of them.
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=3,
              fontsize=11.5, columnspacing=1.5, handlelength=2.6)
    save(fig, outdir, f"fig5_training_{split}")


# --- Figure 6: difficulty breakdown -----------------------------------------
def fig_bond_count(outdir: Path, src: Path, split="family"):
    """Exact-pattern accuracy against how many bonds a protein has. Only
    available for runs that stored `matched_by_bond_count`."""
    r = load(src, "v4_full", split)
    if not r or "matched_by_bond_count" not in r.get("val_full", {}):
        print(f"  skip fig6 ({split}): no bond-count data yet")
        return

    sets = [("val_full", "Validation", BLUE, ""), ("test_full", "Test", ORANGE, "//")]
    bcs = {k: r[k]["matched_by_bond_count"] for k, *_ in sets if k in r}
    keys = sorted({int(k) for bc in bcs.values() for k in bc})
    keys = [k for k in keys
            if max(bcs[s].get(str(k), {}).get("n_proteins", 0) for s in bcs) >= 20]

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    w = 0.38
    x = np.arange(len(keys))
    for j, (key, lab, col, hat) in enumerate(sets):
        if key not in bcs:
            continue
        bc = bcs[key]
        acc = [bc.get(str(k), {}).get("exact_acc", np.nan) for k in keys]
        ns = [bc.get(str(k), {}).get("n_proteins", 0) for k in keys]
        pos = x + (j - 0.5) * (w + 0.02)
        ax.bar(pos, acc, w, color=col, hatch=hat, edgecolor="white",
               linewidth=1.4, label=lab, zorder=3)
        for xi, a, ni in zip(pos, acc, ns):
            if ni:
                ax.text(xi, (0 if np.isnan(a) else a) + 0.02, f"{ni}",
                        ha="center", fontsize=10, color=INK_SOFT, zorder=4)

    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in keys])
    ax.set_xlabel("Disulfide bonds in the protein (bar labels = no. of proteins)")
    ax.set_ylabel("Proteins fully correct")
    ax.set_ylim(0, 1.12)
    ax.set_title("V4 exact-pattern recovery by difficulty, family split")
    ax.legend(loc="upper right", ncol=2)
    save(fig, outdir, f"fig6_bond_count_{split}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default="figures")
    ap.add_argument("--ablation-src", default="results_val_ablation",
                    help="the internally consistent validation set")
    ap.add_argument("--test-src", default="results")
    args = ap.parse_args()

    outdir = ROOT / args.outdir
    outdir.mkdir(exist_ok=True)
    abl = ROOT / args.ablation_src
    tst = ROOT / args.test_src
    style()

    print(f"figures -> {outdir}")
    frac = fig_receptive_field(outdir)
    fig_ablation(outdir, abl)
    fig_pr(outdir, abl)
    fig_exact(outdir, abl)
    fig_training(outdir, abl, "family")
    fig_training(outdir, abl, "random")
    fig_bond_count(outdir, tst, "family")
    print(f"\nbonds inside the baseline's +/-3 receptive field: {frac:.4%}")


if __name__ == "__main__":
    main()

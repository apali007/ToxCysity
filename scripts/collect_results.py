#!/usr/bin/env python
"""Emit the paper's result tables straight from the result JSONs.

Writes booktabs LaTeX into `tables/` (one file per table, ready to \\input)
and prints a plain-text rendering of the same numbers for eyeballing. Nothing
is retyped by hand, so the paper cannot drift from the JSONs.

Which directory feeds which table matters:

  * The ablation table reads `results_val_ablation/` -- one internally
    consistent set of validation runs for all six variants.
  * The headline and bond-count tables read `results/`, the runs that carry
    `test_full`.

They are kept apart on purpose. Reruns drift by ~0.015 AUPRC (CPU reduction
order varies with thread count), so numbers from different runs should never
share a table.

LaTeX preamble needs:  \\usepackage{booktabs}

Usage:
    python scripts/collect_results.py                # write tables/ + print
    python scripts/collect_results.py --text-only    # just print
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

VARIANTS = [
    ("v0_baseline",    r"V0 baseline",        "V0 baseline"),
    ("v1_geometry",    r"V1 \ +geometry",     "V1 +geometry"),
    ("v2_positional",  r"V2 \ +positional",   "V2 +positional"),
    ("v3_deep_chain",  r"V3 \ +deep chain",   "V3 +deep chain"),
    ("v4_full",        r"V4 \ full",          "V4 full"),
    ("v4_no_geometry", r"V4 \ $-$geometry",   "V4 -geometry"),
]
SPLITS = [("random", "Random"), ("family", "Family")]


def load(d: Path, variant: str, split: str) -> dict | None:
    p = d / f"{variant}_{split}_s19.json"
    return json.loads(p.read_text()) if p.exists() else None


def pair_accuracy(m: dict, n_pos: int, n_pairs: int) -> float:
    """Recovered from precision/recall; the JSONs store no confusion matrix."""
    tp = m["recall"] * n_pos
    fp = (tp / m["precision"] - tp) if m["precision"] > 0 else 0.0
    fn = n_pos - tp
    return (tp + (n_pairs - tp - fp - fn)) / n_pairs


def fmt(v, nd=3):
    return "--" if v is None else f"{v:.{nd}f}"


def write(path: Path, body: str):
    path.write_text(body)
    print(f"  wrote {path.relative_to(ROOT)}")


# --- Table 1: ablation (validation) -----------------------------------------
def table_ablation(src: Path, out: Path | None):
    rows = []
    for key, tex, txt in VARIANTS:
        cells = []
        for split, _ in SPLITS:
            r = load(src, key, split)
            if r:
                f = r["val_full"]
                cells += [f["independent"]["auprc"], f["matched"]["f1"],
                          f["matched"]["exact_protein_acc"]]
            else:
                cells += [None, None, None]
        rows.append((tex, txt, cells))

    print("\n=== Table 1: ablation (validation) ===")
    print(f"{'variant':16s} " + " ".join(f"{c:>8s}" for c in
          ("rAUPRC", "rmF1", "rExact", "fAUPRC", "fmF1", "fExact")))
    for _, txt, c in rows:
        print(f"{txt:16s} " + " ".join(f"{fmt(v):>8s}" for v in c))

    if out is None:
        return
    L = [
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Ablation over model variants, evaluated on the validation",
        r"  set. Each stage adds one mechanism to the one above it; V4$-$geometry",
        r"  removes the nine geometry scalars from the full model. AUPRC is",
        r"  threshold-free; matched F1 and exact-pattern accuracy follow",
        r"  maximum-weight matching. The V0 and V4 rows are an independent",
        r"  rerun of the models in Table~\ref{tab:headline}; the two tables agree",
        r"  to within 0.02, the run-to-run drift induced by non-deterministic CPU",
        r"  reduction order. Figures quote this table's run set.}",
        r"  \label{tab:ablation}",
        r"  \begin{tabular}{lcccccc}", r"    \toprule",
        r"    & \multicolumn{3}{c}{Random split} & \multicolumn{3}{c}{Family split} \\",
        r"    \cmidrule(lr){2-4} \cmidrule(lr){5-7}",
        r"    Variant & AUPRC & Matched F1 & Exact & AUPRC & Matched F1 & Exact \\",
        r"    \midrule",
    ]
    for tex, _, c in rows:
        L.append(f"    {tex} & " + " & ".join(fmt(v) for v in c) + r" \\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    write(out / "tab_ablation.tex", "\n".join(L))


# --- Table 2: headline, validation vs test ----------------------------------
def table_headline(src: Path, out: Path | None):
    rows = []
    for split, sname in SPLITS:
        for key, _, txt in [v for v in VARIANTS if v[0] in
                            ("v0_baseline", "v4_full")]:
            r = load(src, key, split)
            if not r:
                continue
            v, t = r.get("val_full"), r.get("test_full")
            rows.append((sname, txt, [
                v["independent"]["auprc"] if v else None,
                t["independent"]["auprc"] if t else None,
                t["matched"]["f1"] if t else None,
                v["matched"]["exact_protein_acc"] if v else None,
                t["matched"]["exact_protein_acc"] if t else None,
            ]))

    print("\n=== Table 2: headline (validation vs test) ===")
    print(f"{'split':8s} {'model':14s} " + " ".join(f"{c:>9s}" for c in
          ("AUPRC_val", "AUPRC_tst", "mF1_tst", "Exact_val", "Exact_tst")))
    for s, m, c in rows:
        print(f"{s:8s} {m:14s} " + " ".join(f"{fmt(v):>9s}" for v in c))

    if out is None:
        return
    L = [
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Baseline and full model on both evaluation splits. The",
        r"  family split holds out whole toxin families, so its test fold shares",
        r"  no family with training or validation. Validation and test are",
        r"  reported together because, under the family split, they form two",
        r"  disjoint family folds and their spread reflects family composition",
        r"  (Fig.~\ref{fig:bondcount}).}",
        r"  \label{tab:headline}",
        r"  \begin{tabular}{llccccc}", r"    \toprule",
        r"    & & \multicolumn{2}{c}{AUPRC} & Matched F1 & \multicolumn{2}{c}{Exact pattern} \\",
        r"    \cmidrule(lr){3-4} \cmidrule(lr){5-5} \cmidrule(lr){6-7}",
        r"    Split & Model & Val & Test & Test & Val & Test \\",
        r"    \midrule",
    ]
    prev = None
    for s, m, c in rows:
        if prev is not None and s != prev:
            L.append(r"    \midrule")
        L.append(f"    {s if s != prev else ''} & {m} & "
                 + " & ".join(fmt(v) for v in c) + r" \\")
        prev = s
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    write(out / "tab_headline.tex", "\n".join(L))


# --- Table 3: difficulty breakdown ------------------------------------------
def table_bond_count(src: Path, out: Path | None, split="family", min_n=20):
    r = load(src, "v4_full", split)
    if not r:
        return
    sets = [(k, lab) for k, lab in (("val_full", "Val"), ("test_full", "Test"))
            if k in r and "matched_by_bond_count" in r[k]]
    if not sets:
        return
    bcs = {lab: r[k]["matched_by_bond_count"] for k, lab in sets}
    keys = sorted({int(k) for bc in bcs.values() for k in bc})
    keys = [k for k in keys
            if max(bc.get(str(k), {}).get("n_proteins", 0)
                   for bc in bcs.values()) >= min_n]

    print(f"\n=== Table 3: V4 exact accuracy by bond count ({split}) ===")
    hdr = " ".join(f"{lab+'_n':>7s} {lab+'_acc':>8s}" for lab in bcs)
    print(f"{'bonds':>5s} {hdr}")
    for k in keys:
        cells = []
        for lab, bc in bcs.items():
            b = bc.get(str(k))
            cells.append(f"{b['n_proteins']:7d} {b['exact_acc']:8.3f}"
                         if b else f"{'--':>7s} {'--':>8s}")
        print(f"{k:5d} " + " ".join(cells))

    if out is None:
        return
    cols = "c" * (2 * len(bcs))
    L = [
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Exact-pattern recovery of the full model by the number of",
        r"  disulfide bonds in the protein, on the two disjoint family folds.",
        r"  Buckets with fewer than " + str(min_n) + r" proteins in both folds are",
        r"  omitted. The model fails almost completely on 5--6 bond proteins,",
        r"  which make up a far larger share of the test fold than of validation;",
        r"  this accounts for the gap between the two folds in",
        r"  Table~\ref{tab:headline}.}",
        r"  \label{tab:bondcount}",
        rf"  \begin{{tabular}}{{l{cols}}}", r"    \toprule",
        "    Bonds & " + " & ".join(
            rf"\multicolumn{{2}}{{c}}{{{lab}}}" for lab in bcs) + r" \\",
        "    " + " ".join(rf"\cmidrule(lr){{{2+2*i}-{3+2*i}}}"
                          for i in range(len(bcs))),
        "    & " + " & ".join("$n$ & Exact" for _ in bcs) + r" \\",
        r"    \midrule",
    ]
    for k in keys:
        cells = []
        for bc in bcs.values():
            b = bc.get(str(k))
            cells += [str(b["n_proteins"]), fmt(b["exact_acc"])] if b else ["--", "--"]
        L.append(f"    {k} & " + " & ".join(cells) + r" \\")
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    write(out / "tab_bond_count.tex", "\n".join(L))


# --- Table 4: split statistics ----------------------------------------------
def table_splits(src: Path, out: Path | None):
    rows = []
    for split, sname in SPLITS:
        r = load(src, "v4_full", split)
        if not r:
            continue
        for key, lab in (("val_full", "Validation"), ("test_full", "Test")):
            f = r.get(key)
            if not f:
                continue
            rows.append((sname, lab, r[f"n_{'val' if key[:3]=='val' else 'test'}"],
                         f["n_pairs"], f["n_pos"], f["n_pos"] / f["n_pairs"],
                         f["matching_ceiling"]["exact_protein_ceiling"]))

    print("\n=== Table 4: split statistics ===")
    print(f"{'split':8s} {'fold':11s} {'prot':>6s} {'pairs':>8s} {'pos':>7s} "
          f"{'base':>7s} {'ceiling':>8s}")
    for s, lab, npr, npa, npo, base, ceil in rows:
        print(f"{s:8s} {lab:11s} {npr:6d} {npa:8d} {npo:7d} {base:7.4f} {ceil:8.4f}")
    print(f"\n   train proteins: "
          + ", ".join(f"{sn}={load(src,'v4_full',sp)['n_train']}"
                      for sp, sn in SPLITS if load(src, 'v4_full', sp)))

    if out is None:
        return
    L = [
        r"\begin{table}[t]", r"  \centering",
        r"  \caption{Evaluation folds. \emph{Pairs} counts all candidate",
        r"  cysteine pairs, \emph{Pos.} those that are truly bonded, and",
        r"  \emph{Base rate} their ratio -- the precision a trivial ranker",
        r"  attains. \emph{Ceiling} is the exact-pattern accuracy attainable by",
        r"  the maximum-weight matching decoder given perfect scores.}",
        r"  \label{tab:splits}",
        r"  \begin{tabular}{llrrrcc}", r"    \toprule",
        r"    Split & Fold & Proteins & Pairs & Pos. & Base rate & Ceiling \\",
        r"    \midrule",
    ]
    prev = None
    for s, lab, npr, npa, npo, base, ceil in rows:
        if prev is not None and s != prev:
            L.append(r"    \midrule")
        L.append(f"    {s if s != prev else ''} & {lab} & {npr} & {npa} & "
                 f"{npo} & {fmt(base, 4)} & {fmt(ceil, 4)} " + r"\\")
        prev = s
    L += [r"    \bottomrule", r"  \end{tabular}", r"\end{table}", ""]
    write(out / "tab_splits.tex", "\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ablation-src", default="results_val_ablation")
    ap.add_argument("--test-src", default="results")
    ap.add_argument("--outdir", default="tables")
    ap.add_argument("--text-only", action="store_true")
    args = ap.parse_args()

    abl, tst = ROOT / args.ablation_src, ROOT / args.test_src
    out = None
    if not args.text_only:
        out = ROOT / args.outdir
        out.mkdir(exist_ok=True)
        print(f"tables -> {out}")

    table_ablation(abl, out)
    table_headline(tst, out)
    table_bond_count(tst, out)
    table_splits(tst, out)
    print("\nAblation reads results_val_ablation/ (consistent set); "
          "headline reads results/ (runs with test_full).")


if __name__ == "__main__":
    main()

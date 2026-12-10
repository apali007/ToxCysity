"""Evaluation.

Two views of the same predictions:

  independent -- threshold each candidate pair on its own (what the notebook
                 did). Cheap, so it runs every epoch.
  matched     -- enforce the biological constraint that each cysteine takes
                 part in at most ONE bond, via maximum-weight matching per
                 protein. ~900 matching calls, so it runs once on the final
                 model.

Headline metric is AUPRC, not F1 at threshold 0: training uses pos_weight=10,
which deliberately pushes the model to over-predict, so a fixed threshold
measures calibration more than ranking quality.
"""
from __future__ import annotations
import networkx as nx
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve


@torch.no_grad()
def predict(model, loader, device):
    """-> dict of flat numpy arrays, one entry per candidate pair.

    `prot` is a dataset-wide protein id, needed to group pairs for matching;
    it comes from batch.batch[i] plus a running offset across batches.
    `rank_i`/`rank_j` are the cysteines' ordinal positions within their own
    protein, which act as stable per-protein node ids.
    """
    model.eval()
    scores, labels, prot, rank_i, rank_j = [], [], [], [], []
    offset = 0
    for batch in loader:
        batch = batch.to(device)
        i, j = batch.pair_index
        scores.append(model(batch).cpu())
        labels.append(batch.pair_label.cpu())
        prot.append(batch.batch[i].cpu() + offset)
        rank_i.append(batch.cys_rank[i].cpu())
        rank_j.append(batch.cys_rank[j].cpu())
        offset += batch.num_graphs
    cat = lambda xs: torch.cat(xs).numpy()
    return {"scores": cat(scores), "labels": cat(labels),
            "prot": cat(prot).astype(np.int64),
            "rank_i": cat(rank_i).astype(np.int64),
            "rank_j": cat(rank_j).astype(np.int64)}


def prf1(scores, labels, threshold=0.0):
    pred = (scores > threshold).astype(np.float64)
    tp = float((pred * labels).sum())
    fp = float((pred * (1 - labels)).sum())
    fn = float(((1 - pred) * labels).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def best_threshold_f1(scores, labels, n_steps=200):
    """Max F1 over a threshold sweep. Separates 'can the model rank?' from
    'is the decision boundary in the right place?'."""
    lo, hi = float(scores.min()), float(scores.max())
    best = (0.0, lo)
    for t in np.linspace(lo, hi, n_steps):
        f1 = prf1(scores, labels, t)[2]
        if f1 > best[0]:
            best = (f1, float(t))
    return best


def evaluate(model, loader, device):
    """Per-epoch metrics. No matching -- this runs 50 times per experiment."""
    out = predict(model, loader, device)
    s, y = out["scores"], out["labels"]
    p, r, f1 = prf1(s, y)
    f1_best, thr_best = best_threshold_f1(s, y)
    return {"precision": p, "recall": r, "f1": f1,
            "auprc": float(average_precision_score(y, s)),
            "f1_best": f1_best, "threshold_best": thr_best,
            "n_pairs": int(y.size), "n_pos": int(y.sum())}


def matching_metrics(out, threshold=0.0):
    """Decode with the one-bond-per-cysteine constraint.

    Per protein, build a graph on its cysteines with edge weight
    (score - threshold) and take the maximum-weight matching.
    Negative-weight edges are excluded automatically, so `threshold` still
    controls how confident we insist on being -- but a cysteine can now never
    win two bonds, which unconstrained thresholding allows.

    Also reports per-protein EXACT accuracy: the fraction of proteins whose
    entire bonding pattern was recovered. That is what the disulfide
    literature reports, and a much harder bar than pair F1 -- 4 of 5 bonds
    correct in a protein scores zero.
    """
    tp = fp = fn = 0
    exact = n_prot = 0
    # sort once, then scan contiguous runs of equal protein id; looping
    # np.unique over the whole array would be O(n_proteins * n_pairs)
    order = np.argsort(out["prot"], kind="stable")
    prot = out["prot"][order]
    s, y = out["scores"][order], out["labels"][order]
    ri, rj = out["rank_i"][order], out["rank_j"][order]

    bounds = np.flatnonzero(np.diff(prot)) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(prot)]):
        g = nx.Graph()
        for k in range(lo, hi):
            w = float(s[k]) - threshold
            if w > 0:
                g.add_edge(int(ri[k]), int(rj[k]), weight=w)
        pred = {tuple(sorted(e)) for e in nx.max_weight_matching(g)}
        true = {tuple(sorted((int(ri[k]), int(rj[k]))))
                for k in range(lo, hi) if y[k] > 0}
        tp += len(pred & true)
        fp += len(pred - true)
        fn += len(true - pred)
        exact += int(pred == true)
        n_prot += 1

    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r,
            "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "exact_protein_acc": exact / max(n_prot, 1),
            "n_proteins": n_prot, "threshold": threshold}


def matching_by_bond_count(out, threshold=0.0):
    """Exact-pattern accuracy bucketed by how many bonds a protein has.

    The standard way this task is reported, and necessary context: a protein
    with 1 bond is nearly free, while one with 7 bonds has >135,000 possible
    pairings. A single averaged accuracy hides that spread.
    """
    order = np.argsort(out["prot"], kind="stable")
    prot, s, y = out["prot"][order], out["scores"][order], out["labels"][order]
    ri, rj = out["rank_i"][order], out["rank_j"][order]

    buckets = {}
    bounds = np.flatnonzero(np.diff(prot)) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(prot)]):
        g = nx.Graph()
        for k in range(lo, hi):
            w = float(s[k]) - threshold
            if w > 0:
                g.add_edge(int(ri[k]), int(rj[k]), weight=w)
        pred = {tuple(sorted(e)) for e in nx.max_weight_matching(g)}
        true = {tuple(sorted((int(ri[k]), int(rj[k]))))
                for k in range(lo, hi) if y[k] > 0}
        b = buckets.setdefault(len(true), {"n_proteins": 0, "exact": 0,
                                           "tp": 0, "n_true": 0, "n_pred": 0})
        b["n_proteins"] += 1
        b["exact"] += int(pred == true)
        b["tp"] += len(pred & true)
        b["n_true"] += len(true)
        b["n_pred"] += len(pred)

    for b in buckets.values():
        b["exact_acc"] = b["exact"] / b["n_proteins"]
        b["bond_recall"] = b["tp"] / max(b["n_true"], 1)
        b["bond_precision"] = b["tp"] / max(b["n_pred"], 1)
    # str keys so this survives a JSON round-trip
    return {str(k): buckets[k] for k in sorted(buckets)}


def matching_ceiling(out):
    """Best scores any matching-based decoder could possibly achieve here.

    ~0.6% of proteins carry UniProt *alternative* disulfide annotations, where
    one cysteine appears in two mutually exclusive bonds (e.g. O93523 has both
    404..433 and 404..423, different conformers). A matching can never output
    two bonds sharing a cysteine, so those labels are unreachable by
    construction -- not a model failure.

    Measured on the real splits this ceiling is 0.993-0.999, so it is a
    footnote rather than a problem. Reported so matched recall can be read
    against what is actually attainable.
    """
    tp = tot = exact = n_prot = 0
    order = np.argsort(out["prot"], kind="stable")
    prot, y = out["prot"][order], out["labels"][order]
    ri, rj = out["rank_i"][order], out["rank_j"][order]
    bounds = np.flatnonzero(np.diff(prot)) + 1
    for lo, hi in zip(np.r_[0, bounds], np.r_[bounds, len(prot)]):
        true = {tuple(sorted((int(ri[k]), int(rj[k]))))
                for k in range(lo, hi) if y[k] > 0}
        g = nx.Graph()
        for a, b in true:
            g.add_edge(a, b, weight=1.0)
        best = {tuple(sorted(e)) for e in nx.max_weight_matching(g)}
        tp += len(best)
        tot += len(true)
        exact += int(best == true)
        n_prot += 1
    return {"recall_ceiling": tp / max(tot, 1),
            "exact_protein_ceiling": exact / max(n_prot, 1)}


def evaluate_full(model, loader, device, matching_thresholds=None):
    """Final-model evaluation: independent + matched, plus a PR curve to plot.

    The matching threshold is tuned on whatever loader you pass. Tune it on
    VAL, then pass the winning value through to the test set via
    `matching_thresholds=[chosen]` -- never let the sweep touch test.
    """
    out = predict(model, loader, device)
    s, y = out["scores"], out["labels"]
    p, r, f1 = prf1(s, y)
    f1_best, thr_best = best_threshold_f1(s, y)

    sweep_at = matching_thresholds or (-1.0, -0.5, 0.0, 0.5, 1.0)
    matched = [matching_metrics(out, t) for t in sweep_at]
    best_matched = max(matched, key=lambda m: m["f1"])

    prec_c, rec_c, _ = precision_recall_curve(y, s)
    step = max(len(prec_c) // 500, 1)   # keep the JSON small, still plots smooth
    return {
        "independent": {"precision": p, "recall": r, "f1": f1,
                        "auprc": float(average_precision_score(y, s)),
                        "f1_best": f1_best, "threshold_best": thr_best},
        "matched": best_matched,
        "matched_sweep": matched,
        "matched_by_bond_count": matching_by_bond_count(
            out, best_matched["threshold"]),
        "matching_ceiling": matching_ceiling(out),
        "pr_curve": {"precision": prec_c[::step].tolist(),
                     "recall": rec_c[::step].tolist()},
        "n_pairs": int(y.size), "n_pos": int(y.sum()),
    }

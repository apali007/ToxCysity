"""Training loop. One call = one row of the ablation table.

Writes results/<name>_<split>_s<seed>.json holding the full config, metrics,
and per-epoch history -- enough to rebuild every figure without retraining.

CAVEAT worth repeating in the report: the best epoch is selected on val, and
the matching threshold is also tuned on val, so val is doing double duty and
its numbers are mildly optimistic. Quote the TEST metrics as final.
"""
from __future__ import annotations
import json, time
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from .config import Config, RESULTS_DIR
from .data import load_dataset, split_dataset, pos_weight, set_seed
from .graphs import build_graphs, num_node_features
from .metrics import evaluate, evaluate_full
from .models import ToxCysity


def get_device():
    # The dragon login node's NVIDIA driver is too old for this torch build,
    # so this resolves to CPU there. Harmless on a GPU/slurm node.
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run(cfg: Config, device=None, verbose=True, eval_test=False):
    device = device or get_device()
    # Seed before the split, so every variant sees the same proteins.
    set_seed(cfg.seed)

    df = load_dataset(cfg.dataset)
    train_df, val_df, test_df = split_dataset(df, cfg)
    tr, va, te = (build_graphs(d, cfg) for d in (train_df, val_df, test_df))

    train_loader = DataLoader(tr, batch_size=cfg.batch_size, shuffle=True)
    val_loader   = DataLoader(va, batch_size=cfg.batch_size)
    test_loader  = DataLoader(te, batch_size=cfg.batch_size)

    # Re-seed so weight init doesn't depend on how much RNG graph building used.
    set_seed(cfg.seed)
    model = ToxCysity(cfg, in_dim=num_node_features(cfg)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    # pos_weight from TRAIN ONLY -- val/test statistics would be a leak.
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight(train_df).to(device))

    history, best_score, best_state, best_epoch = [], -1.0, None, -1
    t0 = time.time()

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        total_loss, n_batches = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(batch), batch.pair_label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        m = evaluate(model, val_loader, device)
        m["epoch"] = epoch
        m["train_loss"] = total_loss / max(n_batches, 1)
        history.append(m)
        if verbose:
            print(f"  epoch {epoch:3d} loss {m['train_loss']:.4f} "
                  f"P {m['precision']:.3f} R {m['recall']:.3f} "
                  f"F1 {m['f1']:.3f} F1* {m['f1_best']:.3f} "
                  f"AUPRC {m['auprc']:.3f}", flush=True)

        if m[cfg.select_on] > best_score:
            best_score, best_epoch = m[cfg.select_on], epoch
            best_state = {k: v.detach().clone()
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)

    val_full = evaluate_full(model, val_loader, device)
    result = {"config": cfg.to_dict(),
              "n_params": sum(p.numel() for p in model.parameters()),
              "n_train": len(tr), "n_val": len(va), "n_test": len(te),
              "best_epoch": best_epoch,
              "val": history[best_epoch - 1],
              "val_full": val_full,
              "history": history,
              "seconds": round(time.time() - t0, 1)}

    # Only touch the test set when explicitly asked -- once, on the final
    # model, never during development. The matching threshold chosen on val
    # is carried over rather than re-tuned, so test stays untouched by tuning.
    if eval_test:
        result["test_full"] = evaluate_full(
            model, test_loader, device,
            matching_thresholds=[val_full["matched"]["threshold"]])

    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{cfg.tag()}.json").write_text(json.dumps(result, indent=2))
    if verbose:
        print(f"  best val {cfg.select_on} {best_score:.3f} @ epoch {best_epoch}"
              f"  -> results/{cfg.tag()}.json")
    return model, result

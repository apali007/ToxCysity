"""Protein sequence -> PyG graph.

One node per residue:
  x            20-dim one-hot, optionally + positional channels (Stage 2)
  edge_index   i <-> i+1   (peptide bonds)
  skip_index   i <-> i+off for off in cfg.skip_offsets (Stage 4)
  pair_index   every candidate cysteine pair (i, j), i < j
  pair_label   1.0 if that pair is an annotated disulfide bond

See reference_notes/build_graph().txt for the original walk-through.

BATCHING GOTCHA: PyG offsets any attribute whose key contains "index" by the
running node count. That is *why* pair_index works across a batch. Keep the
"index" suffix on pair_index / skip_index / cys_index or batching breaks
silently -- wrong answers, no error. res_pos / cys_rank are per-node and just
concatenate; seq_len / n_cys are shape [1] so they concatenate per-graph.
"""
from __future__ import annotations
from itertools import combinations
import numpy as np
import torch
from torch_geometric.data import Data

from .config import Config, AA_TO_IDX, N_AMINO_ACIDS, CYS_COL, PE_DIM


def sinusoidal_pe(n: int, dim: int = PE_DIM) -> torch.Tensor:
    """Transformer-style positional encoding over residue index (Stage 2).

    Multi-scale on purpose: low-frequency channels encode coarse position in
    the protein, high-frequency ones encode local offset. That is what lets
    the encoder tell "two residues apart" from "two hundred apart".
    """
    pos  = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    i    = torch.arange(dim // 2, dtype=torch.float32)
    freq = torch.exp(-np.log(10000.0) * (2 * i / dim))
    ang  = pos * freq
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


def num_node_features(cfg: Config) -> int:
    """Encoder input dimension. Must stay in sync with build_node_features."""
    if cfg.features == "onehot":
        return N_AMINO_ACIDS
    return N_AMINO_ACIDS + PE_DIM + 3        # + rel_pos, log_len, is_cys


def build_node_features(seq: str, cfg: Config) -> torch.Tensor:
    n = len(seq)
    onehot = torch.zeros(n, N_AMINO_ACIDS)
    for pos, aa in enumerate(seq):
        onehot[pos, AA_TO_IDX[aa]] = 1.0

    # "onehot" reproduces the baseline exactly -- keeps the ablation honest.
    if cfg.features == "onehot":
        return onehot

    rel_pos = (torch.arange(n, dtype=torch.float32) / max(n - 1, 1)).unsqueeze(1)
    log_len = torch.full((n, 1), float(np.log1p(n)))     # same on every node
    is_cys  = onehot[:, CYS_COL:CYS_COL + 1]             # "I am a candidate"
    return torch.cat([onehot, sinusoidal_pe(n), rel_pos, log_len, is_cys], dim=1)


def chain_edges(n: int, offsets) -> torch.Tensor:
    """Undirected edges between residues `off` apart, for each off in offsets.

    offsets=[1] gives the peptide-bond backbone. Stage 4 adds (2, 3), which
    triples each message-passing layer's receptive field at no extra depth.
    """
    cols = []
    for off in offsets:
        if n > off:
            src = torch.arange(0, n - off)
            dst = torch.arange(off, n)
            cols.append(torch.stack([src, dst]))
            cols.append(torch.stack([dst, src]))         # both directions
    if not cols:
        return torch.zeros(2, 0, dtype=torch.long)       # always shape 2xE
    return torch.cat(cols, dim=1)


def build_graph(seq: str, bonded_pairs, cfg: Config) -> Data:
    n = len(seq)
    x = build_node_features(seq, cfg)
    edge_index = chain_edges(n, [1])                     # peptide bonds
    skip_index = chain_edges(n, cfg.skip_offsets)        # empty for baseline

    cys = [i for i, aa in enumerate(seq) if aa == "C"]
    candidates = list(combinations(cys, 2))              # i < j, always sorted
    cys_index = torch.tensor(cys, dtype=torch.long)
    pair_index = (torch.tensor(candidates, dtype=torch.long).t().contiguous()
                  if candidates else torch.zeros(2, 0, dtype=torch.long))

    # sorted() so labels match combinations()' ordering convention
    bonded = {tuple(sorted(p)) for p in bonded_pairs}
    pair_label = torch.tensor(
        [1.0 if p in bonded else 0.0 for p in candidates], dtype=torch.float32)

    # --- per-node scalars the pair scorer reads back (Stage 1) ---
    # After batching, node ids are offset, so "position within my own protein"
    # cannot be recovered from the node id. Store it explicitly.
    res_pos = torch.arange(n, dtype=torch.float32)
    # cys_rank[k] = which cysteine this is, counting from the N-terminus.
    # Makes "how many cysteines lie between i and j" an O(1) subtraction, and
    # doubles as a stable per-protein node id for matching-based decoding.
    cys_rank = torch.zeros(n, dtype=torch.float32)
    if len(cys):
        cys_rank[cys_index] = torch.arange(len(cys), dtype=torch.float32)

    return Data(x=x, edge_index=edge_index, skip_index=skip_index,
                pair_index=pair_index, pair_label=pair_label,
                cys_index=cys_index, res_pos=res_pos, cys_rank=cys_rank,
                seq_len=torch.tensor([float(n)]),
                n_cys=torch.tensor([float(len(cys))]))


def build_graphs(df, cfg: Config) -> list[Data]:
    return [build_graph(s, p, cfg) for s, p in zip(df["Sequence"], df["pairs"])]

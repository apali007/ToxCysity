"""Encoder / scorer / full model.

With the default Config this is exactly the original notebook architecture:
3x GCNConv over the peptide-bond chain, then a symmetric MLP over the two
cysteine embeddings. Every addition is gated by a Config flag so each
ablation row is a config change, never a code edit.
"""
from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, TransformerConv, global_mean_pool

from .config import Config, GEOM_DIM


def pair_geometry(data, i, j, batch) -> torch.Tensor:
    """Stage 1: explicit features of the candidate pair (i, j).

    Everything is scale-normalised so a 30-residue conotoxin and a
    1600-residue metalloproteinase present comparable magnitudes to the MLP.

    Motivation: P(bond) by separation bucket runs 0.009 -> 0.174 across the
    dataset, a 19x dynamic range from a single scalar the baseline
    architecture cannot compute at all (one-hot features carry no position).
    """
    # batch[i] = which graph node i belongs to -> look up that protein's
    # length and cysteine count.
    L  = data.seq_len[batch[i]]
    nc = data.n_cys[batch[i]].clamp(min=1)
    sep = (data.res_pos[j] - data.res_pos[i]).abs()
    n_between = (data.cys_rank[j] - data.cys_rank[i]).abs() - 1
    return torch.stack([
        torch.log1p(sep),                    # loop length, log-scaled
        sep / L,                             # loop length as fraction of protein
        data.res_pos[i] / L,                 # where each partner sits; termini
        data.res_pos[j] / L,                 #   differ (signal peptides)
        torch.log1p(n_between.clamp(min=0)), # cysteines enclosed -> pattern class
        data.cys_rank[i] / nc,               # ordinal cysteine position,
        data.cys_rank[j] / nc,               #   normalised (1st of 8 vs 7th of 8)
        torch.log1p(L),                      # protein size
        nc / 10.0,                           # how many competitors exist
    ], dim=1)


class ChainEncoder(nn.Module):
    """Residue chain -> local context vector per residue."""

    def __init__(self, cfg: Config, in_dim: int):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        if cfg.residual:
            # Project to `hidden` once up front so every later layer is
            # hidden->hidden and the residual add is dimensionally legal.
            self.inp = nn.Linear(in_dim, h)
            dims = [h] * (cfg.chain_layers + 1)
            self.norms = nn.ModuleList(
                nn.LayerNorm(h) for _ in range(cfg.chain_layers))
        else:
            self.inp = None
            dims = [in_dim] + [h] * cfg.chain_layers
            self.norms = None
        self.convs = nn.ModuleList(
            GCNConv(dims[k], dims[k + 1]) for k in range(cfg.chain_layers))

    def forward(self, x, edge_index):
        if self.inp is None:
            # Baseline path: plain stacked GCN, no residual, no norm.
            for conv in self.convs:
                x = F.relu(conv(x, edge_index))
                x = F.dropout(x, p=self.cfg.dropout, training=self.training)
            return x

        # Stage 4 path: residual + LayerNorm. Not optional at 6 layers --
        # plain GCN stacked that deep on a near-1D chain over-smooths and
        # every residue converges to the same vector.
        h = self.inp(x)
        for conv, norm in zip(self.convs, self.norms):
            out = F.relu(conv(h, edge_index))
            out = F.dropout(out, p=self.cfg.dropout, training=self.training)
            h = norm(h + out)
        return h


class CysAttention(nn.Module):
    """Stage 3: attention over the per-protein cysteine clique.

    Disulfide assignment is a MATCHING problem: whether i bonds j depends on
    who else is free. If j is a better partner for k, then i-j should lose.
    Independent per-pair scoring cannot express that; attention over all
    cysteines in a protein can. It also puts every candidate partner one hop
    away instead of ~17 residues.

    Attention rather than GCNConv on purpose: making all cysteines mutually
    adjacent risks homogenising them, so each one must learn *which* partners
    to weight instead of averaging over all of them.

    Cheap: mean 8.4 cysteines/protein (~35 clique edges) against 119 residues.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        h, heads = cfg.hidden, cfg.cys_heads
        # out_channels * heads == hidden keeps the residual add legal
        self.layers = nn.ModuleList(
            TransformerConv(h, h // heads, heads=heads, dropout=cfg.dropout)
            for _ in range(cfg.cys_layers))
        self.norms = nn.ModuleList(
            nn.LayerNorm(h) for _ in range(cfg.cys_layers))

    def forward(self, h_cys, cys_edge_index):
        for conv, norm in zip(self.layers, self.norms):
            h_cys = norm(h_cys + conv(h_cys, cys_edge_index))
        return h_cys


class PairScorer(nn.Module):
    """Two cysteine vectors (+ optional extras) -> one logit."""

    def __init__(self, cfg: Config):
        super().__init__()
        in_dim = cfg.hidden * 3                  # sum / |diff| / product
        if cfg.pair_geometry:
            in_dim += GEOM_DIM                   # Stage 1
        if cfg.global_context:
            in_dim += cfg.hidden                 # Stage 3
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(cfg.dropout),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 1))

    def forward(self, h_i, h_j, geom=None, g=None):
        # sum / |diff| / product are all symmetric in (i, j): a disulfide bond
        # is undirected, so the score must not depend on pair ordering.
        parts = [h_i + h_j, (h_i - h_j).abs(), h_i * h_j]
        if geom is not None:
            parts.append(geom)
        if g is not None:
            parts.append(g)
        return self.mlp(torch.cat(parts, dim=-1)).squeeze(-1)


class ToxCysity(nn.Module):
    def __init__(self, cfg: Config, in_dim: int):
        super().__init__()
        self.cfg = cfg
        self.chain = ChainEncoder(cfg, in_dim)
        self.cys_attn = CysAttention(cfg) if cfg.cys_attention else None
        self.scorer = PairScorer(cfg)

    def forward(self, data):
        # skip_index is empty for the baseline, so this is a no-op there.
        edge_index = torch.cat([data.edge_index, data.skip_index], dim=1)
        h = self.chain(data.x, edge_index)

        i, j = data.pair_index                   # GLOBAL node ids, batch-offset
        batch = getattr(data, "batch", None)
        if batch is None:                        # single unbatched graph
            batch = torch.zeros(data.num_nodes, dtype=torch.long, device=h.device)

        h_i, h_j = h[i], h[j]

        if self.cys_attn is not None:
            # Remap global node ids -> rows of the cysteine-only tensor, since
            # after attention the embeddings live in their own numbering.
            inv = torch.full((data.num_nodes,), -1, dtype=torch.long,
                             device=h.device)
            inv[data.cys_index] = torch.arange(data.cys_index.numel(),
                                               device=h.device)
            ci, cj = inv[i], inv[j]
            # pair_index already enumerates every cysteine pair WITHIN a
            # protein, so symmetrising it IS the clique edge list -- and
            # because the ids were batch-offset upstream, no edge can connect
            # two different proteins.
            cys_ei = torch.cat([torch.stack([ci, cj]),
                                torch.stack([cj, ci])], dim=1)
            h_cys = self.cys_attn(h[data.cys_index], cys_ei)
            h_i, h_j = h_cys[ci], h_cys[cj]

        geom = pair_geometry(data, i, j, batch) if self.cfg.pair_geometry else None
        # Toxin family is a strong prior on disulfide pattern; a mean-pooled
        # protein vector is a cheap proxy for family identity.
        g = global_mean_pool(h, batch)[batch[i]] if self.cfg.global_context else None
        return self.scorer(h_i, h_j, geom, g)

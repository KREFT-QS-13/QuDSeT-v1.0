import math

import torch
import torch.nn as nn

from src.models.img_encoder import initialize_weights
from src.models.attention import MAB

def _build_mlp(in_dim, hidden, out_dim=1, dropout=0.0):
    layers, d = [], in_dim
    for hdim in hidden:
        layers += [nn.Linear(d, hdim), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        d = hdim
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class MatrixDecoder(nn.Module):
    """Query-based decoder producing an (M, N, N) physical-parameter matrix."""

    def __init__(
        self,
        d,
        z_dim,
        pe_dim,
        decoder_hidden,
        decoder_mode,
        symmetric_offdiag,
        num_attention_heads,
        attn_dropout,
        dropout,
        has_diagonal: bool = True,
    ):
        super().__init__()
        self.decoder_mode = decoder_mode
        self.symmetric_offdiag = symmetric_offdiag
        self.has_diagonal = has_diagonal

        if decoder_mode == "cross_attention":
            self.edge_query_proj = nn.Linear(2 * pe_dim, d)
            self.edge_cross = MAB(d, d, d, num_attention_heads, dropout=attn_dropout)
            edge_in_dim = d + 2 * pe_dim
            if has_diagonal:
                self.node_query_proj = nn.Linear(pe_dim, d)
                self.node_cross = MAB(d, d, d, num_attention_heads, dropout=attn_dropout)
                node_in_dim = d + pe_dim
        else:
            edge_in_dim = z_dim + 2 * pe_dim
            if has_diagonal:
                node_in_dim = z_dim + pe_dim

        self.edge_mlp = _build_mlp(edge_in_dim, list(decoder_hidden), 1, dropout)
        self.node_mlp = (
            _build_mlp(node_in_dim, list(decoder_hidden), 1, dropout)
            if has_diagonal else None
        )

    def forward(self, z_flat, h, pe, N, mask=None):
        M, device = z_flat.shape[0], z_flat.device

        if self.symmetric_offdiag:
            ii, jj = torch.triu_indices(N, N, offset=1, device=device)
        else:
            idx = torch.arange(N, device=device)
            gi, gj = torch.meshgrid(idx, idx, indexing="ij")
            keep = gi != gj
            ii, jj = gi[keep], gj[keep]

        pe_i, pe_j = pe[:, ii], pe[:, jj]
        P = ii.shape[0]

        if self.decoder_mode == "cross_attention":
            edge_q = self.edge_query_proj(torch.cat([pe_i, pe_j], -1))
            r_edge, _ = self.edge_cross(edge_q, h, key_mask=mask)
            k_off = self.edge_mlp(torch.cat([r_edge, pe_i, pe_j], -1)).squeeze(-1)

            if self.has_diagonal:
                r_node, _ = self.node_cross(self.node_query_proj(pe), h, key_mask=mask)
                k_diag = self.node_mlp(torch.cat([r_node, pe], -1)).squeeze(-1)
        else:
            z_edge = z_flat.unsqueeze(1).expand(-1, P, -1)
            k_off = self.edge_mlp(torch.cat([z_edge, pe_i, pe_j], -1)).squeeze(-1)

            if self.has_diagonal:
                z_node = z_flat.unsqueeze(1).expand(-1, N, -1)
                k_diag = self.node_mlp(torch.cat([z_node, pe], -1)).squeeze(-1)

        K = torch.zeros(M, N, N, device=device, dtype=k_off.dtype)
        if self.has_diagonal:
            diag = torch.arange(N, device=device)
            K[:, diag, diag] = k_diag
        K[:, ii, jj] = k_off

        if self.symmetric_offdiag:
            K[:, jj, ii] = k_off

        return K

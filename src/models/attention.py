import torch
import torch.nn as nn
import math

from src.models.img_encoder import initialize_weights

class MAB(nn.Module):
    """ Multihead Attention Block: MAB(Q,K,V) = LN(H + FFN(H)), H = LN(Q + MultiHead(Q,K,V)).
    key_mask: (M, Nk) with True=valid, False=pad. res_proj lets dim_q differ from dim_out."""

    def __init__(self, dim_q, dim_kv, dim_out, num_heads=4, ffn_expand=4, dropout=0.1):
        super().__init__()
        assert dim_out % num_heads == 0, "dim_out must be divisible by num_heads"
        self.num_heads, self.dim_out, self.head_dim = num_heads, dim_out, dim_out // num_heads

        self.q_proj = nn.Linear(dim_q, dim_out)
        self.k_proj = nn.Linear(dim_kv, dim_out)
        self.v_proj = nn.Linear(dim_kv, dim_out)
        self.out_proj = nn.Linear(dim_out, dim_out)
        self.res_proj = nn.Identity() if dim_q == dim_out else nn.Linear(dim_q, dim_out)

        self.ln1, self.ln2 = nn.LayerNorm(dim_out), nn.LayerNorm(dim_out)
        ffn_dim = ffn_expand * dim_out
        self.ffn = nn.Sequential(
            nn.Linear(dim_out, ffn_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim_out),
        )

        self.attn_dropout, self.ffn_dropout = nn.Dropout(dropout), nn.Dropout(dropout)
        initialize_weights(self, init_type='xavier', bias_init='zeros', skip_pretrained=False)

    def forward(self, q_in, kv_in, key_mask=None):
        M, Nq, _ = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(M, Nq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv_in).view(M, Nk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv_in).view(M, Nk, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2,-1)) / math.sqrt(self.head_dim)
        if key_mask is not None:
            scores = scores.masked_fill(~key_mask[:, None, None, :], float('-inf'))
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(self.attn_dropout(attn), v)
        out = out.transpose(1, 2).contiguous().view(M, Nq, self.dim_out)
        out = self.out_proj(out)

        h = self.ln1(self.res_proj(q_in) + out)
        h = self.ln2(h + self.ffn_dropout(self.ffn(h)))
        return h, attn

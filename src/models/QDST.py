import torch
import torch.nn as nn
import math
from torchvision import models
import torch.nn.functional as F

from src.models.img_encoder import CNN, ResNet, ContextEncoder, initialize_weights, GridPositionalEncoding
from src.models.decoders import MatrixDecoder, _build_mlp
from src.models.attention import MAB


def _is_vector_task(name: str, task_cfg: dict | None = None) -> bool:
    """MLP head on z (not a MatrixDecoder). Matches ``u.is_vector_task``."""
    if task_cfg is not None and task_cfg.get("head") == "mlp":
        return True
    return name == "v_offset"
 
class SimplePoolingAttention(nn.Module):
    """
    Simple Pooling Attention (SPA) module.

    This module applies a simple pooling operation to the input features. 
    Args:
        emb_dim (int): Dimension of the input features
        hidden_dim (int): Dimension of the hidden layer
    """
    def __init__(self, emb_dim, hidden_dim=128):
        super().__init__()

        self.score = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )
        
        # Initialize weights with smaller gain for attention stability
        initialize_weights(self, init_type='small', gain=0.1, bias_init='zeros', skip_pretrained=False)

    def forward(self, x, return_weights=False):
        scores = self.score(x).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        pooled = (weights.unsqueeze(-1) * x).sum(dim=1)
        
        if return_weights:
            return pooled, weights
        return pooled

class PoolingByMultiHeadAttention(nn.Module):
    def __init__(
        self,
        input_dim,
        num_heads: int = 3,
        dropout: float = 0.1,
        ffn_expand: int = 4,
        num_layers: int = 1,
        num_seed_vectors: int = 2,
    ):
        """
        Pooling-by-Multi-Head-Attention (PMA) module with a Transformer-style
        encoder block (self-attention + FFN with residual connections).
        
        Args:
            input_dim (int): Dimension of input features
            num_heads (int): Number of attention heads
            dropout (float): Dropout probability
            ffn_expand (int): Expansion factor for FFN hidden width
            num_layers (int): Number of times to repeat the Transformer block
        """
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = input_dim // num_heads
        assert self.head_dim * num_heads == input_dim, "input_dim must be divisible by num_heads"
        self.num_layers = max(1, int(num_layers))
        # Allow K=0 to disable seeds (useful for ablation / backward-compatible configs).
        self.num_seed_vectors = max(0, int(num_seed_vectors))
        
        # Multi-head attention projections
        self.q_proj = nn.Linear(input_dim, input_dim)
        self.k_proj = nn.Linear(input_dim, input_dim)
        self.v_proj = nn.Linear(input_dim, input_dim)
        self.out_proj = nn.Linear(input_dim, input_dim)
        
        # Transformer-style layer norms
        self.layer_norm1 = nn.LayerNorm(input_dim)
        self.layer_norm2 = nn.LayerNorm(input_dim)
        
        # Feed-forward network (position-wise MLP)
        ffn_dim = ffn_expand * input_dim
        self.ffn = nn.Sequential(
            nn.Linear(input_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, input_dim),
        )
        
        # Dropouts
        self.attn_dropout = nn.Dropout(dropout)
        self.ffn_dropout = nn.Dropout(dropout)
        
        # Temperature parameter for softmax (learnable scaling of logits)
        self.temperature = nn.Parameter(torch.ones(1) * 1.0)
        
        # Learnable PMA-style seed vectors.
        # We prepend these seeds to the branch token sequence so attention can
        # gather global set information and feed it back into branch tokens.
        self.seed_vectors = nn.Parameter(torch.empty(self.num_seed_vectors, input_dim))
        if self.num_seed_vectors > 0:
            nn.init.xavier_uniform_(self.seed_vectors)

        # Initialize weights
        initialize_weights(self, init_type='xavier', bias_init='zeros', skip_pretrained=False)
        
    def forward(self, x, return_weights: bool = False):
        """
        Forward pass of PMA attention with one or more repeated Transformer-style
        encoder blocks over the branch dimension.
        
        Args:
            x (torch.Tensor): Input tensor of shape [batch_size, num_branches, features]
            return_weights (bool): Whether to return attention weights
            
        Returns:
            torch.Tensor: Flattened features of shape [batch_size, num_branches * features]
            torch.Tensor (optional): Attention weights of shape
                                     [batch_size, num_heads, num_branches, num_branches]
        """
        batch_size, num_branches, _ = x.size()
        attn_weights = None

        # Prepend learnable seed tokens for global interaction.
        # This increases the internal token length from B to (B + num_seed_vectors),
        # but we slice back to the original B branch tokens before flattening.
        seeds = self.seed_vectors.unsqueeze(0).expand(batch_size, -1, -1)  # [batch, num_seeds, input_dim]
        x = torch.cat([x, seeds], dim=1)  # [batch, num_branches + num_seeds, input_dim]
        _, num_tokens, _ = x.size()
        
        # Optionally repeat the Transformer block multiple times
        for _ in range(self.num_layers):
            # ---- Self-attention sublayer (Pre-LN) ----
            residual = x
            x_norm = self.layer_norm1(x)
            
            # Project queries, keys, and values
            q = self.q_proj(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
            k = self.k_proj(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
            v = self.v_proj(x_norm).view(batch_size, num_tokens, self.num_heads, self.head_dim)
            
            # Transpose for attention computation
            q = q.transpose(1, 2)  # [batch_size, num_heads, num_branches, head_dim]
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            
            # Scaled dot-product attention logits
            scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
            scores = scores / self.temperature
            
            # Attention weights on the simplex
            attn_weights = torch.softmax(scores, dim=-1)
            attn_output = torch.matmul(attn_weights, v)  # [batch_size, num_heads, num_branches, head_dim]
            
            # Combine heads and project back
            attn_output = attn_output.transpose(1, 2).contiguous()  # [batch_size, num_branches, num_heads, head_dim]
            attn_output = attn_output.view(batch_size, num_tokens, -1)  # [batch_size, num_tokens, input_dim]
            attn_output = self.out_proj(attn_output)
            
            # Residual connection after attention
            x = residual + self.attn_dropout(attn_output)
            
            # ---- Feed-forward sublayer (Pre-LN) ----
            residual_ffn = x
            x_norm_ffn = self.layer_norm2(x)
            ffn_output = self.ffn(x_norm_ffn)
            x = residual_ffn + self.ffn_dropout(ffn_output)
        
        # Flatten over branches so the downstream MLP can see all contextualized embeddings
        # x_branches = x[:, :num_branches, :]
        if self.num_seed_vectors > 0:
            x_branches = x[:, num_branches:, :] # only seed outputs
        else:
            x_branches = x[:, :num_branches, :]

        flattened = x_branches.reshape(batch_size, -1)  # [batch_size, num_branches * input_dim]
        
        if return_weights:
            # Keep interpretability/probing consistent with existing evaluation code:
            # branch-to-branch attention over the original B branch tokens.
            attn_weights = attn_weights[:, :, :num_branches, :num_branches]
            return flattened, attn_weights
        return flattened

class NodePositionalEncoding(nn.Module):
    """Sinusoidal PE. Extrapolates to coordinates never seen during training.
    node_coords: (M, N) for coord_dim=1, or (M, N, coord_dim) for 2D layout."""
    
    def __init__(self, pe_dim=32, coord_dim=1, max_period=1000.0):
        super().__init__()
        assert pe_dim % (2 * coord_dim) == 0, "pe_dim must be divisible by 2*coord_dim"
        self.coord_dim = coord_dim
        n_freq = pe_dim // (2 * coord_dim)
        freqs = torch.exp(-math.log(max_period) * torch.arange(n_freq).float() / max(n_freq, 1))
        self.register_buffer('freqs', freqs)
   
    def forward(self, coords):
        if coords.dim() == 2:
            coords = coords.unsqueeze(-1)                 # (M, N) -> (M, N, 1)
        c = coords.shape[-1]
        if c < self.coord_dim:
            coords = F.pad(coords, (0, self.coord_dim - c))
        elif c > self.coord_dim:
            coords = coords[..., :self.coord_dim]
        ang = coords.unsqueeze(-1) * self.freqs           # (M, N, coord_dim, n_freq)
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return emb.flatten(-2)                            # (M, N, pe_dim)



class SAB(nn.Module):
    """Self-Attention Block: MAB(X, X, X)."""
    def __init__(self, dim, num_heads=4, dropout=0.1):
        super().__init__()
        self.mab = MAB(dim, dim, dim, num_heads, dropout=dropout)
    def forward(self, x, mask=None):
        return self.mab(x, x, key_mask=mask)


class ISAB(nn.Module):
    """Induced SAB (O(B)). H = MAB(I, X, X); out = MAB(X, H, H), with m inducing points."""
    def __init__(self, dim, num_heads=4, num_inducing=16, dropout=0.1):
        super().__init__()
        self.inducing = nn.Parameter(torch.empty(num_inducing, dim))
        nn.init.xavier_uniform_(self.inducing)
        self.mab1 = MAB(dim, dim, dim, num_heads, dropout=dropout)
        self.mab2 = MAB(dim, dim, dim, num_heads, dropout=dropout)
    def forward(self, x, mask=None):
        M = x.shape[0]
        ind = self.inducing.unsqueeze(0).expand(M, -1, -1)
        h, _ = self.mab1(ind, x, key_mask=mask)
        out, attn = self.mab2(x, h)
        return out, attn


class PMA(nn.Module):
    """Pooling by Multihead Attention: k learnable seeds query the set -> (M, k, dim)."""
    def __init__(self, dim, num_heads=4, num_seeds=1, dropout=0.1):
        super().__init__()
        self.num_seeds = num_seeds
        self.seeds = nn.Parameter(torch.empty(num_seeds, dim))
        nn.init.xavier_uniform_(self.seeds)
        self.mab = MAB(dim, dim, dim, num_heads, dropout=dropout)
    def forward(self, x, mask=None):
        M = x.shape[0]
        s = self.seeds.unsqueeze(0).expand(M, -1, -1)
        return self.mab(s, x, key_mask=mask)


# old name: MultiBranchArchitecture, new name: QDST (Quantum Dot Sets Transformer)
class QDST(nn.Module):
    def __init__(
        self,
        name: str = "QDST",
        tasks: dict[str, dict] | None = None,
        # shared CNN encoder
        branch_model: str = "resnet18",
        custom_cnn_layers: list | None = None,
        pretrained: bool = True,
        filters_per_layer: list = [16, 32, 64, 128],
        dropout: float = 0.5,
        # ctx + fusion
        context_vector_size=17,
        context_embedding_dim=64,
        context_hidden_dims=None,
        branch_embedding_dim=256,
        branch_prediction_head=None,
        # set aggregation
        encoder_type="sab",          # 'sab' or 'isab'
        num_sab_layers=2,
        num_attention_heads=4,
        num_inducing=16,
        attn_dropout=0.1,
        # pooling to z
        num_seed_vectors=1,
        # query-based decoder
        pe_mode='sinusoidal',   # 'sinusoidal' | 'linear' | 'raw'
        pe_dim=32,
        coord_dim=1,            # sinusoidal only: spatial dims of node_coords
        input_pe_dim=None,      # linear/raw: last-axis dim of node_coords
        # query-based decoder
        decoder_hidden=(256, 256),
        decoder_mode="pooled",       # 'pooled' (paper) or 'cross_attention' (improvement)
        use_context=True,
        cnn_avgpool_size=(8,8),
    ):
        super().__init__()
        # default task is alpha
        if tasks is None:
            tasks = {"alpha": {"weight": 1.0, "symmetric_offdiag": False}}  
            raise Warning("No tasks provided, using single default task: 'alpha'")      
    
        self.name = name
        self.task_names = list(tasks.keys()) if tasks else []
        self.use_context = use_context
        self.decoder_mode = decoder_mode
        d = branch_embedding_dim

        # shared CNN encoder
        if "cnn" in branch_model.lower():
            if not custom_cnn_layers:
                raise ValueError("custom_cnn_layers is required for a CNN encoder")
            self.encoder = CNN(name="shared_encoder", dropout=dropout,
                            custom_cnn_layers=list(custom_cnn_layers), avgpool_size=cnn_avgpool_size)
        elif "resnet" in branch_model.lower():
                self.encoder = ResNet(name="shared_encoder", base_model=branch_model,
                                    pretrained=pretrained, dropout=dropout,
                                    filters_per_layer=list(filters_per_layer))
        else:
                raise ValueError(f"Unsupported branch_model: {branch_model}")
        image_feature_dim = self.encoder.feature_dim
        self.grid_pe = GridPositionalEncoding(dim=image_feature_dim, max_h=max(cnn_avgpool_size[0], 16), max_w=max(cnn_avgpool_size[1], 16))
            
        # context encoder
        if use_context:
            self.context_encoder = ContextEncoder(
                context_vector_size=context_vector_size,
                context_embedding_dim=context_embedding_dim,
                dropout=dropout, hidden_dims=context_hidden_dims,
            )
            fusion_in = image_feature_dim + context_embedding_dim
        else:
            self.context_encoder = None
            fusion_in = image_feature_dim

        if branch_prediction_head: 
            layers, in_f = [], fusion_in
            for out_f in list(branch_prediction_head):
                layers += [nn.Linear(in_f, out_f), nn.ReLU(inplace=True), nn.Dropout(dropout)]
                in_f = out_f
            if in_f != d:
                layers += [nn.Linear(in_f, d)]
            self.branch_fusion = nn.Sequential(*layers)
        else:
            self.branch_fusion = nn.Sequential(
                nn.Linear(fusion_in, d), nn.LayerNorm(d), nn.ReLU(inplace=True), nn.Dropout(dropout),
                nn.Linear(d, d), nn.LayerNorm(d),
            )
        
        self.encoder_blocks = nn.ModuleList()
        for _ in range(max(1, num_sab_layers)):
            if encoder_type == "isab":
                self.encoder_blocks.append(ISAB(d, num_attention_heads, num_inducing, attn_dropout))
            else:
                self.encoder_blocks.append(SAB(d, num_attention_heads, attn_dropout))
        self.pma = PMA(d, num_attention_heads, num_seed_vectors, attn_dropout)
        z_dim = num_seed_vectors * d

        # Positional encoding — one pos_enc module serves all three modes.
        # The actual pe dimension (_pe_dim) drives the MLP input widths below,
        # keeping those widths independent of N regardless of mode.
        self.pe_mode = pe_mode
        if pe_mode == "sinusoidal":
            self.pos_enc = NodePositionalEncoding(pe_dim=pe_dim, coord_dim=coord_dim)
            _pe_dim = pe_dim
        elif pe_mode == "linear":
            assert input_pe_dim is not None, \
                "Set input_pe_dim to the last-axis size of your node_coords " \
                "(e.g. 2 for (row,col), or k for LapPE with k eigenvectors)."
            self.pos_enc = nn.Linear(input_pe_dim, pe_dim)
            _pe_dim = pe_dim
        elif pe_mode == "raw":
            assert input_pe_dim is not None, \
                "Set input_pe_dim to the last-axis size of your node_coords."
            self.pos_enc = nn.Identity()
            _pe_dim = input_pe_dim          # pe_dim ignored; use coords as-is
        else:
            raise ValueError("pe_mode must be 'sinusoidal', 'linear', or 'raw'")

        matrix_tasks = {
            name: cfg for name, cfg in tasks.items() if not _is_vector_task(name, cfg)
        }
        vector_tasks = {
            name: cfg for name, cfg in tasks.items() if _is_vector_task(name, cfg)
        }
        self.matrix_task_names = list(matrix_tasks)
        self.vector_task_names = list(vector_tasks)

        self.decoders = nn.ModuleDict({
            task_name: MatrixDecoder(
                d,
                z_dim,
                _pe_dim,
                decoder_hidden,
                decoder_mode=decoder_mode,
                symmetric_offdiag=task_cfg["symmetric_offdiag"],
                has_diagonal=task_cfg.get("has_diagonal", True),
                num_attention_heads=num_attention_heads,
                attn_dropout=attn_dropout,
                dropout=dropout,
            )
            for task_name, task_cfg in matrix_tasks.items()
        })

        self.vector_heads = nn.ModuleDict()
        for task_name, task_cfg in vector_tasks.items():
            out_dim = task_cfg.get("output_dim")
            if out_dim is None:
                raise ValueError(
                    f"Vector task {task_name!r} requires output_dim "
                    "(set from data at train time or in the config)."
                )
            self.vector_heads[task_name] = _build_mlp(
                z_dim, list(decoder_hidden), int(out_dim), dropout,
            )
                
        for mod_name, module in self.named_modules():
            if any(s in mod_name for s in ("encoder", "pma", "node_cross", "edge_cross")):
                continue
            if any(s in mod_name for s in ("branch_fusion", "node_mlp", "edge_mlp", "vector_heads")):
                if isinstance(module, nn.Linear):
                    nn.init.kaiming_uniform_(module.weight, mode="fan_in", nonlinearity="relu")
                    if module.bias is not None:
                        nn.init.constant_(module.bias, 0.01)
    
    def encode(self, x, context_vector, node_coords=None, n_dots=None, mask=None):
        M, B = x.shape[0], x.shape[1]

        # (1) CNN -> spatial map
        feat_map = self.encoder(x.reshape(M * B, *x.shape[2:]))
        MB, C, H_p, W_p = feat_map.shape
        P = H_p * W_p

        # (MB, C, H_p, W_p) → (MB, P, C)
        patches = feat_map.flatten(2).transpose(1, 2)

        # (2) Positional encoding (so tokens will be not interchangeable after set attention)
        if P > 1:
            patches = patches + self.grid_pe(H_p, W_p)  # (MB, P, C) + (1, P, C)

        # (3) context + per-measurement fusion
        if self.use_context:
            ctx = self.context_encoder(context_vector)               # (M, B, ctx_dim)
            ctx = ctx.reshape(M*B, 1, -1).expand(-1, P, -1)          # (M*B, P, ctx_dim)

            fused = self.branch_fusion(torch.cat([patches, ctx], dim=-1))  # (M*B, P, d)
        else:
            fused = self.branch_fusion(patches)

        # (4) set = all patches from all cuts
        tokens = fused.reshape(M, B*P, -1)

        if mask is not None:          
            # mask is (M,B) over cuts -> expand to patches
            mask = mask.unsqueeze(-1).expand(-1, -1, P).reshape(M, B*P)

        # (5) set-encoder + PMA
        attn_w, hidden = None, tokens
        for blk in self.encoder_blocks:
            hidden, attn_w = blk(hidden, mask=mask)

        # (6) pool to a fixed-size latent z
        z, _ = self.pma(hidden, mask=mask)                       # (M, k, d)
        z_flat = z.reshape(M, -1)

        # (7) positional encodings for the N target nodes, then query-decode
        if node_coords is None:
            assert n_dots is not None, "Provide node_coords (M,N[,coord_dim]) or n_dots"
            node_coords = torch.arange(n_dots, device=x.device).float().unsqueeze(0).expand(M, n_dots)
        N = node_coords.shape[1]
        pe = self.pos_enc(node_coords)                           # (M, N, pe_dim)

        return hidden, z_flat, pe, N, attn_w
    
    def decode(self, hidden, z_flat, pe, N, mask=None, task=None):
        """Run one task head: MatrixDecoder → (M,N,N), or vector MLP → (M,D)."""
        if task is None:
            if len(self.task_names) != 1:
                raise ValueError(
                    f"task must be specified when model has multiple decoders: {self.task_names}"
                )
            task = self.task_names[0]
        if task in self.vector_heads:
            return self.vector_heads[task](z_flat)
        if task not in self.decoders:
            raise KeyError(f"Unknown task {task!r}. Available tasks: {self.task_names}")
        
        return self.decoders[task](z_flat, hidden, pe, N, mask=mask)

    def forward(self, x, context_vector, node_coords=None, n_dots=None, mask=None, return_attention=False, task=None):
        hidden, z_flat, pe, N, attn_w = self.encode(x, context_vector, node_coords, n_dots, mask)
        
        K = self.decode(hidden, z_flat, pe, N, mask, task)

        return K, attn_w if return_attention else K

    def __str__(self):
        return self.name

"""SparsePlacementBackbone — sub-quadratic drop-in for PlacementBackbone (task N0.2).

Why this exists: `network.PlacementBackbone` uses dense self-attention, O(N^2).
Measured on the project's RTX 3050 6 GB: 12,752 nodes 2.5 s, 70k nodes 71 s
(5.5 GB), 150k hangs; about half of `train_chips` exceed 70k nodes and
`mgc_superblue11_a` has 925,010. Gradient checkpointing fixes memory but not
the O(N^2) compute. This backbone keeps the exact same call signature and
output so it is a drop-in for FlowMatching/Diffusion strategies:

    forward(coords[N,2], node_embeddings[N,D_NODE], global_embedding[D_GLOBAL], t) -> [N,2]

Architecture (every layer, pre-LayerNorm):
  1. LOCAL windowed attention over a spatial ordering. Nodes are sorted by the
     Morton (Z-order) code of their *current* coordinates, so nodes that are
     close in the layout land in the same window; attention runs inside windows
     of `window` nodes, alternating a half-window shift between layers so
     information crosses window borders. Cost O(N * window).
  2. GLOBAL mixing through `num_latents` learned inducing points (Set-Transformer
     ISAB / Perceiver style): latents attend to all nodes, then nodes attend back
     to the latents. Cost O(N * num_latents), so every node still sees the whole
     chip's state.
  3. Feed-forward network.
Graph structure is NOT re-derived here: the encoder embeddings (Section 3.2)
already carry it, exactly as for the dense backbone. Attention uses
`torch.nn.functional.scaled_dot_product_attention`, which on CUDA uses
memory-efficient kernels (no N x N or N x m score matrix is materialised).

The dense backbone stays available and is the reference for small chips;
`build_backbone("dense"|"sparse")` selects. Measured numbers for this module
are recorded in modules/generator/NOTES.md (section "N0.2") after running
`python -m experiments.benchmark_backbone`.
"""

from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from modules.generator.network import (
    HIDDEN_DIM,
    NUM_ATTN_LAYERS,
    NUM_HEADS,
    TIME_EMBED_DIM,
    PlacementBackbone,
    sinusoidal_time_embedding,
)
from shared.schemas.encoder_output import D_GLOBAL, D_NODE

# Measured (RTX 3050 6 GB, see NOTES.md N0.2): without checkpointing the sparse backbone needs ~110 KB/node and ran out of
# memory at 71k nodes, so checkpointing starts far earlier than the dense backbone's 80k threshold.
SPARSE_CHECKPOINT_NODE_THRESHOLD = 20_000
DEFAULT_WINDOW = 256
DEFAULT_NUM_LATENTS = 128
MORTON_BITS = 16


def morton_order(coords: torch.Tensor) -> torch.Tensor:
    """Indices that sort `coords` ([N,2], any range) along a Z-order curve.
    Coordinates are min-max normalised per call (generation starts from N(0,1)
    noise, so they are not confined to [0,1])."""
    c = coords.detach().float()
    lo = c.min(dim=0).values
    hi = c.max(dim=0).values
    scale = (hi - lo).clamp(min=1e-9)
    q = ((c - lo) / scale * ((1 << MORTON_BITS) - 1)).round().to(torch.int64)

    def spread(v: torch.Tensor) -> torch.Tensor:  # interleave zeros between the bits of v (16 -> 32 bits)
        v = (v | (v << 8)) & 0x00FF00FF
        v = (v | (v << 4)) & 0x0F0F0F0F
        v = (v | (v << 2)) & 0x33333333
        v = (v | (v << 1)) & 0x55555555
        return v

    code = spread(q[:, 0]) | (spread(q[:, 1]) << 1)
    return torch.argsort(code, stable=True)


class _Attention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.dh, self.dropout = heads, dim // heads, dropout
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def _split(self, x: torch.Tensor) -> torch.Tensor:  # [B, L, D] -> [B, H, L, dh]
        b, l, _ = x.shape
        return x.view(b, l, self.heads, self.dh).transpose(1, 2)

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None):
        q, k, v = self._split(self.q(q_in)), self._split(self.k(kv_in)), self._split(self.v(kv_in))
        mask = None
        if key_padding_mask is not None:  # [B, Lk] True = keep
            mask = key_padding_mask[:, None, None, :]
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0
        )
        b, h, l, dh = out.shape
        return self.o(out.transpose(1, 2).reshape(b, l, h * dh))


class _SparseLayer(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, window: int, num_latents: int):
        super().__init__()
        self.window = window
        self.norm_local, self.norm_g1, self.norm_g2, self.norm_ff = (nn.LayerNorm(dim) for _ in range(4))
        self.local = _Attention(dim, heads, dropout)
        self.latents = nn.Parameter(torch.randn(num_latents, dim) * 0.02)
        self.gather = _Attention(dim, heads, dropout)  # latents <- nodes
        self.scatter = _Attention(dim, heads, dropout)  # nodes <- latents
        self.ff = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 4, dim))
        self.drop = nn.Dropout(dropout)

    def _windowed(self, x: torch.Tensor, shift: int) -> torch.Tensor:
        n, d = x.shape
        w = self.window
        if shift:
            x = torch.roll(x, shifts=-shift, dims=0)
        pad = (-n) % w
        if pad:
            x = torch.cat([x, x.new_zeros(pad, d)], dim=0)
        blocks = x.view(-1, w, d)
        keep = None
        if pad:
            valid = torch.ones(n + pad, dtype=torch.bool, device=x.device)
            valid[n:] = False
            keep = valid.view(-1, w)
        y = self.local(blocks, blocks, key_padding_mask=keep).reshape(-1, d)[:n]
        if shift:
            y = torch.roll(y, shifts=shift, dims=0)
        return y

    def local_block(self, h: torch.Tensor, shift: int) -> torch.Tensor:
        return h + self.drop(self._windowed(self.norm_local(h), shift))

    def global_block(self, h: torch.Tensor) -> torch.Tensor:
        hn = self.norm_g1(h).unsqueeze(0)  # [1, N, D]
        ctx = self.gather(self.latents.unsqueeze(0), hn)  # [1, m, D]
        return h + self.drop(self.scatter(self.norm_g2(h).unsqueeze(0), ctx).squeeze(0))

    def ff_block(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.drop(self.ff(self.norm_ff(h)))

    def forward(self, h: torch.Tensor, shift: int, checkpoint_blocks: bool = False) -> torch.Tensor:
        """h: [N, D], already Morton-sorted. With checkpoint_blocks=True each sub-block is checkpointed
        separately, so peak memory is one sub-block's activations (not a whole layer's)."""
        if checkpoint_blocks:
            h = checkpoint(self.local_block, h, shift, use_reentrant=False)
            h = checkpoint(self.global_block, h, use_reentrant=False)
            return checkpoint(self.ff_block, h, use_reentrant=False)
        return self.ff_block(self.global_block(self.local_block(h, shift)))


class SparsePlacementBackbone(nn.Module):
    def __init__(
        self,
        hidden_dim: int = HIDDEN_DIM,
        num_layers: int = NUM_ATTN_LAYERS,
        num_heads: int = NUM_HEADS,
        dropout: float = 0.1,
        window: int = DEFAULT_WINDOW,
        num_latents: int = DEFAULT_NUM_LATENTS,
        use_checkpointing: Optional[bool] = None,
    ):
        super().__init__()
        self.use_checkpointing = use_checkpointing
        self.window = window
        self.coord_proj = nn.Linear(2, hidden_dim)
        self.node_cond_proj = nn.Linear(D_NODE, hidden_dim)
        self.global_cond_proj = nn.Linear(D_GLOBAL, hidden_dim)
        self.time_proj = nn.Sequential(nn.Linear(TIME_EMBED_DIM, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        self.layers = nn.ModuleList(
            _SparseLayer(hidden_dim, num_heads, dropout, window, num_latents) for _ in range(num_layers)
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.out_head = nn.Linear(hidden_dim, 2)

    def forward(
        self,
        coords: torch.Tensor,
        node_embeddings: torch.Tensor,
        global_embedding: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        """coords [N,2]; node_embeddings [N,D_NODE]; global_embedding [D_GLOBAL]; t scalar in [0,1]. Returns [N,2]."""
        h = self.coord_proj(coords) + self.node_cond_proj(node_embeddings)
        h = h + self.global_cond_proj(global_embedding).unsqueeze(0)
        h = h + self.time_proj(sinusoidal_time_embedding(t, TIME_EMBED_DIM))

        order = morton_order(coords)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(order.shape[0], device=order.device)
        h = h[order]

        should_checkpoint = (
            coords.shape[0] >= SPARSE_CHECKPOINT_NODE_THRESHOLD if self.use_checkpointing is None else self.use_checkpointing
        ) and self.training
        for i, layer in enumerate(self.layers):
            shift = (i % 2) * (self.window // 2)
            h = layer(h, shift, checkpoint_blocks=should_checkpoint)

        out = self.out_head(self.final_norm(h))
        return out[inverse]


def build_backbone(attention_mode: str = "dense", **kwargs) -> nn.Module:
    """'dense' = the original O(N^2) PlacementBackbone (reference, small chips);
    'sparse' = SparsePlacementBackbone (windowed + inducing points, large chips)."""
    if attention_mode == "dense":
        return PlacementBackbone(**kwargs)
    if attention_mode == "sparse":
        return SparsePlacementBackbone(**kwargs)
    raise ValueError(f"attention_mode must be 'dense' or 'sparse', got {attention_mode!r}")

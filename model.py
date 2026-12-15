"""
MGHA for ogbn-proteins.

Paper correspondence:
  Eq. (5)        Mean-pooled community prototypes
  Eq. (7)-(11)   Node-to-community attention + log-size + distance bias
  Eq. (13)-(16)  Node-conditioned, level-specific hierarchical gating
  Eq. (17)-(21)  Residual attention, FFN and optional additive GCN branch
  Eq. (22)       Multi-label classification logits

Preprocessing computes EXACT original-graph node-to-community distances (Eq. 4),
stored as CPU uint8; only the current attention chunk moves to the GPU.
"""

import math
from typing import Dict, List

import torch
from torch import Tensor, nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch_geometric.nn import GCNConv


class DistanceEncoder(nn.Module):
    """Eq. (9). Index 0 is an actual zero distance, NOT padding."""

    def __init__(self, max_dist: int, hidden_dim: int, num_heads: int):
        super().__init__()
        self.max_dist = max_dist
        # 0...max_dist: finite/truncated; max_dist+1: disconnected.
        self.embedding = nn.Embedding(max_dist + 2, hidden_dim)
        self.bias_proj = nn.Linear(hidden_dim, num_heads)

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.bias_proj.reset_parameters()

    def forward(self, dist: Tensor) -> Tensor:
        # Project tiny lookup table BEFORE indexing: avoid [batch,K,hidden_dim].
        table = self.bias_proj(self.embedding.weight)  # [max_dist+2, heads]
        return F.embedding(
            dist.long().clamp(0, self.max_dist + 1), table
        ).permute(2, 0, 1)  # [heads, batch, K]


class SingleGranularityAttention(nn.Module):
    """Community-aware multihead attention with bounded activation memory."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        max_dist: int,
        attn_dropout: float,
        chunk_size: int,
        checkpoint_attention: bool,
    ):
        super().__init__()
        if hidden_dim % num_heads:
            raise ValueError("hidden_channels must be divisible by num_heads")
        if chunk_size < 1:
            raise ValueError("attn_chunk_size must be positive")

        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = math.sqrt(self.head_dim)
        self.chunk_size = chunk_size
        self.checkpoint_attention = checkpoint_attention

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dist_enc = DistanceEncoder(max_dist, hidden_dim, num_heads)
        self.dropout = nn.Dropout(attn_dropout)

    def reset_parameters(self):
        for layer in (self.q_proj, self.k_proj, self.v_proj, self.out_proj):
            layer.reset_parameters()
        self.dist_enc.reset_parameters()

    def _attend_chunk(
        self,
        query: Tensor,               # [heads, B, head_dim]
        key: Tensor,                 # [heads, K, head_dim]
        value: Tensor,               # [heads, K, head_dim]
        distances: Tensor,           # [B, K], on device
        log_sizes: Tensor,           # [K], on device
    ) -> Tensor:
        # Transfer within the (checkpointed) computation so backward does not
        # have to retain ALL [N,K] distance indices in GPU memory.
        distances = distances.to(
            device=query.device, dtype=torch.long, non_blocking=True
        )
        score = torch.bmm(query, key.transpose(1, 2)) / self.scale
        score = score + self.dist_enc(distances)
        score = score + log_sizes.to(score.dtype).view(1, 1, -1)

        # Softmax in float32 is more stable if AMP is enabled.
        weight = F.softmax(score.float(), dim=-1).to(value.dtype)
        weight = self.dropout(weight)
        out = torch.bmm(weight, value)  # [heads, B, head_dim]
        return out.transpose(0, 1).contiguous().flatten(1)

    def forward(
        self,
        x: Tensor,
        dist_matrix: Tensor,         # [N,K] uint8 on CPU
        comm_feat: Tensor,           # [K,D] on device
        log_sizes: Tensor,           # [K] on device
    ) -> Tensor:
        n, d = x.shape
        k = comm_feat.shape[0]
        if tuple(dist_matrix.shape) != (n, k):
            raise ValueError(
                f"distance shape {tuple(dist_matrix.shape)} != {(n, k)}"
            )

        q = self.q_proj(x).reshape(n, self.num_heads, self.head_dim)
        q = q.transpose(0, 1)  # [H,N,Dh]
        key = self.k_proj(comm_feat).reshape(k, self.num_heads, self.head_dim)
        key = key.transpose(0, 1)
        value = self.v_proj(comm_feat).reshape(k, self.num_heads, self.head_dim)
        value = value.transpose(0, 1)

        outputs = []
        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            d_chunk = dist_matrix[start:stop]  # stays CPU until _attend_chunk
            arguments = (q[:, start:stop], key, value, d_chunk, log_sizes)
            if self.training and self.checkpoint_attention:
                part = checkpoint(
                    self._attend_chunk, *arguments,
                    use_reentrant=False, preserve_rng_state=True,
                )
            else:
                part = self._attend_chunk(*arguments)
            outputs.append(part)
        return self.out_proj(torch.cat(outputs, dim=0))


class DHGGating(nn.Module):
    """Eq. (13)-(16): gate depends on the PREVIOUS node representation."""

    def __init__(self, hidden_dim: int, num_levels: int, gate_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim, gate_dim),
            nn.ReLU(),
            nn.Linear(gate_dim, num_levels),
        )
        self.level_bias = nn.Parameter(torch.zeros(num_levels))

    def reset_parameters(self):
        self.gate[0].reset_parameters()
        self.gate[2].reset_parameters()
        nn.init.zeros_(self.level_bias)

    def forward(self, previous_x: Tensor, level_outputs: List[Tensor]) -> Tensor:
        scores = self.gate(previous_x) + self.level_bias
        weights = F.softmax(scores, dim=-1)  # [N,M]
        levels = torch.stack(level_outputs, dim=1)  # [N,M,D]
        return (levels * weights.unsqueeze(-1)).sum(dim=1)


class MGHALayer(nn.Module):
    """One multi-granularity transformer block with optional local GCN."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_levels: int,
        max_dist: int,
        dropout: float,
        attn_dropout: float,
        chunk_size: int,
        checkpoint_attention: bool,
        use_gcn: bool,
        gate_dim: int,
        ff_dropout: float,
    ):
        super().__init__()
        self.attentions = nn.ModuleList([
            SingleGranularityAttention(
                hidden_dim, num_heads, max_dist, attn_dropout,
                chunk_size, checkpoint_attention,
            )
            for _ in range(num_levels)
        ])
        self.dhg = DHGGating(hidden_dim, num_levels, gate_dim)
        self.attn_output = nn.Linear(hidden_dim, hidden_dim)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.ReLU(),
            nn.Dropout(ff_dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
            nn.Dropout(ff_dropout),
        )
        self.gcn = GCNConv(hidden_dim, hidden_dim, cached=False) if use_gcn else None

    def reset_parameters(self):
        for attn in self.attentions:
            attn.reset_parameters()
        self.dhg.reset_parameters()
        self.attn_output.reset_parameters()
        self.norm1.reset_parameters()
        self.norm2.reset_parameters()
        self.ffn[0].reset_parameters()
        self.ffn[3].reset_parameters()
        if self.gcn is not None:
            self.gcn.reset_parameters()

    @staticmethod
    def aggregate_communities(
        x: Tensor, assignment: Tensor, sizes: Tensor
    ) -> Tensor:
        """Eq. (5); assignment on GPU; sizes are the fixed community counts."""
        num_communities = sizes.numel()
        pooled = x.new_zeros((num_communities, x.size(-1)))
        pooled.index_add_(0, assignment, x)
        return pooled / sizes.to(x.dtype).clamp_min(1).unsqueeze(-1)

    def forward(self, x: Tensor, adj_t, community_data: List[Dict]) -> Tensor:
        if len(community_data) != len(self.attentions):
            raise ValueError("num_levels and community_data length do not match")

        level_outputs = []
        for attn, level in zip(self.attentions, community_data):
            comm_feat = self.aggregate_communities(
                x, level["assignment"], level["sizes"]
            )
            level_outputs.append(
                attn(x, level["dist_matrix"], comm_feat, level["log_sizes"])
            )

        global_out = self.dhg(x, level_outputs)
        h = self.norm1(x + self.dropout(self.attn_output(global_out)))
        h = self.norm2(h + self.ffn(h))

        # Paper Eq. (20)-(21): optional ADDITIVE local structure branch.
        if self.gcn is not None:
            h = h + self.gcn(x, adj_t)
        return h


class GlobalModel(nn.Module):
    """Full-batch MGHA. Output logits are suitable for BCEWithLogitsLoss."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        out_channels: int,
        num_layers: int,
        dropout: float,
        num_heads: int = 4,
        num_levels: int = 3,
        max_dist: int = 3,
        attn_dropout: float = 0.1,
        attn_chunk_size: int = 1024,
        checkpoint_attention: bool = True,
        use_gcn: bool = True,
        gate_dim: int = 128,
        ff_dropout: float = 0.2,
    ):
        super().__init__()
        if num_layers < 1 or num_levels < 1:
            raise ValueError("num_layers and num_levels must be positive")
        self.dropout = dropout
        self.input_proj = nn.Linear(in_channels, hidden_channels)
        self.input_norm = nn.LayerNorm(hidden_channels)
        self.layers = nn.ModuleList([
            MGHALayer(
                hidden_channels, num_heads, num_levels, max_dist,
                dropout, attn_dropout, attn_chunk_size,
                checkpoint_attention, use_gcn, gate_dim, ff_dropout,
            )
            for _ in range(num_layers)
        ])
        self.output_proj = nn.Linear(hidden_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        self.input_proj.reset_parameters()
        self.input_norm.reset_parameters()
        for layer in self.layers:
            layer.reset_parameters()
        self.output_proj.reset_parameters()

    def global_forward(
        self, x: Tensor, adj_t, community_data: List[Dict]
    ) -> Tensor:
        x = F.relu(self.input_norm(self.input_proj(x)))
        x = F.dropout(x, p=self.dropout, training=self.training)
        for layer in self.layers:
            x = layer(x, adj_t, community_data)
        return self.output_proj(x)

    def forward(self, x: Tensor, adj_t, community_data: List[Dict]) -> Tensor:
        return self.global_forward(x, adj_t, community_data)

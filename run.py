"""
Single-file ogbn-arxiv experiment for the supplied multi-level model.

Dependencies (install in your existing PyTorch/PyG environment):
    pip install ogb einops scipy pymetis tqdm

Examples
--------
Sanity run:
    python run_ogbn_arxiv.py --runs 1 --epochs 100 --eval_every 10 --display_step 50

Formal run:
    python run_ogbn_arxiv.py --runs 5 --epochs 1000 --eval_every 10 --display_step 50

Only build/rebuild hierarchy:
    python run_ogbn_arxiv.py --prepare_only
    python run_ogbn_arxiv.py --rebuild_hierarchy --prepare_only
"""

import argparse
import json
import math
import random
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

import torch
import torch.nn as nn
import torch.nn.functional as F

from einops import rearrange
from ogb.nodeproppred import Evaluator, PygNodePropPredDataset
import pymetis
from tqdm import tqdm

from torch_geometric.nn import GCNConv
from torch_geometric.nn.conv import MessagePassing
from torch_geometric.nn.dense.linear import Linear
from torch_geometric.typing import OptTensor
from torch_geometric.utils import to_undirected



warnings.filterwarnings(
    "ignore",
    category=FutureWarning,
    message=r".*torch\.load.*weights_only=False.*",
)

# ============================================================
# MODEL CORE
# ============================================================

class MLP(nn.Module):
    def __init__(self, embedding_dim, num_embeddings):
        super(MLP, self).__init__()
        self.embedding = nn.Embedding(
            num_embeddings=num_embeddings,
            embedding_dim=embedding_dim,
        )
        self.fc = nn.Linear(embedding_dim, 1)

    def forward(self, x):
        # Exactly equivalent to:
        # self.fc(self.embedding(x)).squeeze(-1)
        # but avoids the huge [N, K, hidden] temporary tensor on ogbn-arxiv.
        bias_table = self.fc(self.embedding.weight).squeeze(-1)
        return bias_table[x.long()]

    def reset_parameters(self):
        self.fc.reset_parameters()
        self.embedding.reset_parameters()


class GCN(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        num_layers=2,
        dropout=0.5,
        save_mem=True,
        use_bn=False,
    ):
        super(GCN, self).__init__()

        if num_layers < 2:
            raise ValueError("gnum_layers must be >= 2.")

        self.convs = nn.ModuleList()
        self.convs.append(
            GCNConv(in_channels, hidden_channels, cached=not save_mem)
        )

        self.bns = nn.ModuleList()
        self.bns.append(nn.BatchNorm1d(hidden_channels))

        for _ in range(num_layers - 2):
            self.convs.append(
                GCNConv(hidden_channels, hidden_channels, cached=not save_mem)
            )
            self.bns.append(nn.BatchNorm1d(hidden_channels))

        self.convs.append(
            GCNConv(hidden_channels, out_channels, cached=not save_mem)
        )

        self.dropout = dropout
        self.activation = F.relu
        self.use_bn = use_bn

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()
        for bn in self.bns:
            bn.reset_parameters()

    def forward(self, data):
        x = data.graph["node_feat"]
        edge_index = data.graph["edge_index"]
        edge_weight = data.graph["edge_weight"] if "edge_weight" in data.graph else None

        for i, conv in enumerate(self.convs[:-1]):
            if edge_weight is None:
                x = conv(x, edge_index)
            else:
                x = conv(x, edge_index, edge_weight)

            if self.use_bn:
                x = self.bns[i](x)

            x = self.activation(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if edge_weight is None:
            x = self.convs[-1](x, edge_index)
        else:
            x = self.convs[-1](x, edge_index, edge_weight)

        return x


def community_average(x, nodes_to_community_tensor, num_centroids):
    """
    Memory-safe equivalent of:
        P = one_hot(assignments, K).float()
        community_avg = (P.T @ x) / P.sum(0)
    """
    comm = nodes_to_community_tensor.view(-1).long()

    community_sums = x.new_zeros(num_centroids, x.size(-1))
    community_sums.index_add_(0, comm, x)

    community_count = torch.bincount(
        comm,
        minlength=num_centroids,
    ).to(dtype=x.dtype, device=x.device)

    community_avg = (
        community_sums
        / community_count.clamp(min=1).view(-1, 1)
    )

    return community_avg, community_count


class TransformerConv(MessagePassing):
    _alpha: OptTensor

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        global_dim: int,
        heads: int = 1,
        dropout: float = 0.0,
        num_centroids: Optional[int] = None,
        **kwargs,
    ):
        kwargs.setdefault("aggr", "add")
        super(TransformerConv, self).__init__(node_dim=0, **kwargs)

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.num_centroids = num_centroids

        self.fc_dis = MLP(out_channels, 31)
        self.attn_fn = F.softmax

        self.lin_proj_g = Linear(in_channels, global_dim)
        self.lin_key_g = Linear(global_dim, out_channels)
        self.lin_query_g = Linear(global_dim, out_channels)
        self.lin_value_g = Linear(global_dim, out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin_proj_g.reset_parameters()
        self.lin_key_g.reset_parameters()
        self.lin_query_g.reset_parameters()
        self.lin_value_g.reset_parameters()
        self.fc_dis.reset_parameters()

    def global_forward(self, x, distance_matrix, nodes_to_community_tensor):
        distance_matrix = self.fc_dis(distance_matrix.long())

        d, h = self.out_channels // self.heads, self.heads
        scale = 1.0 / math.sqrt(d)

        q_x = self.lin_proj_g(x)

        community_avg, centroid_count = community_average(
            x,
            nodes_to_community_tensor,
            self.num_centroids,
        )

        q = self.lin_query_g(q_x)
        k = self.lin_key_g(community_avg)
        v = self.lin_value_g(community_avg)

        q, k, v = map(
            lambda t: rearrange(t, "n (h d) -> h n d", h=h),
            (q, k, v),
        )

        dots = torch.einsum("h i d, h j d -> h i j", q, k) * scale

        dots += torch.log(
            centroid_count.clamp(min=1).view(1, 1, -1)
        )

        dots += distance_matrix.unsqueeze(0)

        attn = self.attn_fn(dots, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)

        out = torch.einsum("h i j, h j d -> h i d", attn, v)
        out = rearrange(out, "h n d -> n (h d)")

        return out


class Transformer(torch.nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        global_dim,
        num_layers,
        heads,
        ff_dropout,
        attn_dropout,
        num_centroids,
        no_bn,
        norm_type,
        gnum_layers,
        ghidden_channels,
        gdropout,
        no_gnn,
    ):
        super(Transformer, self).__init__()

        self.num_centroids = num_centroids
        self.gnn = GCN(
            in_channels,
            ghidden_channels,
            ghidden_channels,
            gnum_layers,
            gdropout,
        )
        self.no_gnn = no_gnn

        if norm_type == "batch_norm":
            norm_func = nn.BatchNorm1d
        elif norm_type == "layer_norm":
            norm_func = nn.LayerNorm
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        if no_bn:
            self.fc_in = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(ff_dropout),
                nn.Linear(hidden_channels, hidden_channels),
            )
        else:
            self.fc_in = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                norm_func(hidden_channels),
                nn.ReLU(),
                nn.Dropout(ff_dropout),
                nn.Linear(hidden_channels, hidden_channels),
            )

        self.convs = torch.nn.ModuleList()
        self.ffs = torch.nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(
                TransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    global_dim=global_dim,
                    heads=heads,
                    dropout=attn_dropout,
                    num_centroids=num_centroids,
                )
            )

            if no_bn:
                self.ffs.append(
                    nn.Sequential(
                        nn.Linear(hidden_channels, hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                        nn.Linear(hidden_channels, hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                    )
                )
            else:
                self.ffs.append(
                    nn.Sequential(
                        nn.Linear(hidden_channels, hidden_channels),
                        norm_func(hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                        nn.Linear(hidden_channels, hidden_channels),
                        norm_func(hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                    )
                )

        self.fc_out = torch.nn.Linear(hidden_channels, out_channels)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.fc_in:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        self.gnn.reset_parameters()

        for conv in self.convs:
            conv.reset_parameters()

        for ff in self.ffs:
            for module in ff:
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()

        self.fc_out.reset_parameters()

    def forward(self, data):
        x = data.graph["node_feat"]
        distance_matrix = data.graph["distance_matrix"]
        nodes_to_community_tensor = data.graph["nodes_to_community_tensor"]

        x_ = self.fc_in(x)

        for i, conv in enumerate(self.convs):
            x_ = conv.global_forward(
                x_,
                distance_matrix,
                nodes_to_community_tensor,
            )
            x_ = self.ffs[i](x_)

        if self.no_gnn:
            x = x_
        else:
            x = x_ + self.gnn(data)

        x = self.fc_out(x)
        return x


class SingleLevelAttention(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        global_dim,
        heads=1,
        dropout=0.0,
        num_centroids=64,
        no_dist_bias=False,
        no_size_bias=False,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.heads = heads
        self.dropout = dropout
        self.num_centroids = num_centroids
        self.no_dist_bias = no_dist_bias
        self.no_size_bias = no_size_bias

        self.fc_dis = MLP(out_channels, 31)
        self.attn_fn = F.softmax

        self.lin_proj_g = Linear(in_channels, global_dim)
        self.lin_key_g = Linear(global_dim, out_channels)
        self.lin_query_g = Linear(global_dim, out_channels)
        self.lin_value_g = Linear(global_dim, out_channels)

    def reset_parameters(self):
        self.lin_proj_g.reset_parameters()
        self.lin_key_g.reset_parameters()
        self.lin_query_g.reset_parameters()
        self.lin_value_g.reset_parameters()
        self.fc_dis.reset_parameters()

    def forward(self, x, distance_matrix, nodes_to_community_tensor):
        d, h = self.out_channels // self.heads, self.heads
        scale = 1.0 / math.sqrt(d)

        q_x = self.lin_proj_g(x)

        community_avg, community_count = community_average(
            x,
            nodes_to_community_tensor,
            self.num_centroids,
        )

        q = self.lin_query_g(q_x)
        k = self.lin_key_g(community_avg)
        v = self.lin_value_g(community_avg)

        q, k, v = map(
            lambda t: rearrange(t, "n (h d) -> h n d", h=h),
            (q, k, v),
        )

        dots = torch.einsum(
            "h i d, h j d -> h i j",
            q,
            k,
        ) * scale

        if not self.no_size_bias:
            dots += torch.log(
                community_count.clamp(min=1).view(1, 1, -1)
            )

        if not self.no_dist_bias:
            distance_bias = self.fc_dis(distance_matrix.long())
            dots += distance_bias.unsqueeze(0)

        attn = self.attn_fn(dots, dim=-1)
        attn = F.dropout(
            attn,
            p=self.dropout,
            training=self.training,
        )

        out = torch.einsum(
            "h i j, h j d -> h i d",
            attn,
            v,
        )
        out = rearrange(out, "h n d -> n (h d)")

        return out


class DynamicHierarchyGate(nn.Module):
    def __init__(self, hidden_channels, num_levels):
        super().__init__()
        self.num_levels = num_levels

        self.gate_net = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels // 2),
            nn.ReLU(),
            nn.Linear(hidden_channels // 2, num_levels),
        )

        self.level_bias = nn.Parameter(torch.zeros(num_levels))

    def reset_parameters(self):
        for module in self.gate_net:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        nn.init.zeros_(self.level_bias)

    def forward(self, x, level_outputs):
        gate_logits = self.gate_net(x) + self.level_bias
        gates = F.softmax(gate_logits, dim=-1)

        stacked = torch.stack(level_outputs, dim=1)
        fused = (gates.unsqueeze(-1) * stacked).sum(dim=1)

        return fused, gates


class MultiLevelTransformerConv(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        global_dim,
        heads,
        dropout,
        num_centroids_list,
        use_dynamic_gate=True,
        no_dist_bias=False,
        no_size_bias=False,
    ):
        super().__init__()

        self.num_levels = len(num_centroids_list)
        self.use_dynamic_gate = use_dynamic_gate
        self.no_dist_bias = no_dist_bias
        self.no_size_bias = no_size_bias

        self.level_attentions = nn.ModuleList(
            [
                SingleLevelAttention(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    global_dim=global_dim,
                    heads=heads,
                    dropout=dropout,
                    num_centroids=num_centroids_list[l],
                    no_dist_bias=no_dist_bias,
                    no_size_bias=no_size_bias,
                )
                for l in range(self.num_levels)
            ]
        )

        if use_dynamic_gate:
            self.hierarchy_gate = DynamicHierarchyGate(
                hidden_channels=out_channels,
                num_levels=self.num_levels,
            )
        else:
            self.fusion_weight = nn.Parameter(
                torch.ones(self.num_levels) / self.num_levels
            )

    def reset_parameters(self):
        for attn in self.level_attentions:
            attn.reset_parameters()

        if self.use_dynamic_gate:
            self.hierarchy_gate.reset_parameters()

    def forward(self, x, hierarchy_data):
        level_outputs = []

        for l in range(self.num_levels):
            dist_matrix = hierarchy_data["distance_matrices"][l]
            comm_tensor = hierarchy_data["nodes_to_community"][l]

            out_l = self.level_attentions[l](
                x,
                dist_matrix,
                comm_tensor,
            )
            level_outputs.append(out_l)

        if self.use_dynamic_gate:
            fused, gates = self.hierarchy_gate(x, level_outputs)
        else:
            weights = F.softmax(self.fusion_weight, dim=0)
            stacked = torch.stack(level_outputs, dim=1)
            fused = (weights.view(1, -1, 1) * stacked).sum(dim=1)
            gates = weights.unsqueeze(0).expand(x.size(0), -1)

        return fused, gates


class MultiLevelTransformer(nn.Module):
    def __init__(
        self,
        in_channels,
        hidden_channels,
        out_channels,
        global_dim,
        num_layers,
        heads,
        ff_dropout,
        attn_dropout,
        num_centroids_list,
        no_bn,
        norm_type,
        gnum_layers,
        ghidden_channels,
        gdropout,
        no_gnn,
        use_dynamic_gate=True,
        no_dist_bias=False,
        no_size_bias=False,
    ):
        super().__init__()

        self.num_centroids_list = num_centroids_list
        self.use_dynamic_gate = use_dynamic_gate
        self.no_gnn = no_gnn
        self.no_dist_bias = no_dist_bias
        self.no_size_bias = no_size_bias

        self.gnn = GCN(
            in_channels,
            ghidden_channels,
            ghidden_channels,
            gnum_layers,
            gdropout,
        )

        if norm_type == "batch_norm":
            norm_func = nn.BatchNorm1d
        elif norm_type == "layer_norm":
            norm_func = nn.LayerNorm
        else:
            raise ValueError(f"Unknown norm_type: {norm_type}")

        if no_bn:
            self.fc_in = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.ReLU(),
                nn.Dropout(ff_dropout),
                nn.Linear(hidden_channels, hidden_channels),
            )
        else:
            self.fc_in = nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                norm_func(hidden_channels),
                nn.ReLU(),
                nn.Dropout(ff_dropout),
                nn.Linear(hidden_channels, hidden_channels),
            )

        self.convs = nn.ModuleList()
        self.ffs = nn.ModuleList()

        for _ in range(num_layers):
            self.convs.append(
                MultiLevelTransformerConv(
                    in_channels=hidden_channels,
                    out_channels=hidden_channels,
                    global_dim=global_dim,
                    heads=heads,
                    dropout=attn_dropout,
                    num_centroids_list=num_centroids_list,
                    use_dynamic_gate=use_dynamic_gate,
                    no_dist_bias=no_dist_bias,
                    no_size_bias=no_size_bias,
                )
            )

            if no_bn:
                self.ffs.append(
                    nn.Sequential(
                        nn.Linear(hidden_channels, hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                        nn.Linear(hidden_channels, hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                    )
                )
            else:
                self.ffs.append(
                    nn.Sequential(
                        nn.Linear(hidden_channels, hidden_channels),
                        norm_func(hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                        nn.Linear(hidden_channels, hidden_channels),
                        norm_func(hidden_channels),
                        nn.ReLU(),
                        nn.Dropout(ff_dropout),
                    )
                )

        self.fc_out = nn.Linear(hidden_channels, out_channels)
        self.last_gates = None
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.fc_in:
            if hasattr(module, "reset_parameters"):
                module.reset_parameters()

        self.gnn.reset_parameters()

        for conv in self.convs:
            conv.reset_parameters()

        for ff in self.ffs:
            for module in ff:
                if hasattr(module, "reset_parameters"):
                    module.reset_parameters()

        self.fc_out.reset_parameters()

    def forward(self, data):
        x = data.graph["node_feat"]
        hierarchy_data = data.graph["hierarchy_data"]

        x_ = self.fc_in(x)

        all_gates = []

        for i, conv in enumerate(self.convs):
            x_, gates = conv(x_, hierarchy_data)
            x_ = self.ffs[i](x_)
            all_gates.append(gates)

        self.last_gates = all_gates

        if self.no_gnn:
            x = x_
        else:
            x = x_ + self.gnn(data)

        x = self.fc_out(x)
        return x


# ============================================================
# DATA
# ============================================================

@dataclass
class GraphData:
    graph: Dict


def load_ogbn_arxiv(data_dir):
    dataset = PygNodePropPredDataset(
        name="ogbn-arxiv",
        root=data_dir,
    )

    pyg_data = dataset[0]
    split_idx = dataset.get_idx_split()

    x = pyg_data.x.float()
    y = pyg_data.y.view(-1).long()

    # Same graph is used by hierarchy construction and the GCN branch.
    edge_index = to_undirected(
        pyg_data.edge_index.long(),
        num_nodes=pyg_data.num_nodes,
    )

    data = GraphData(
        graph={
            "node_feat": x,
            "edge_index": edge_index,
        }
    )

    return dataset, data, y, split_idx


# ============================================================
# PROGRESSIVE HIERARCHY
# ============================================================

def edge_index_to_csr(edge_index, num_nodes):
    edge_index = edge_index.detach().cpu()

    row = edge_index[0].numpy().astype(np.int64, copy=False)
    col = edge_index[1].numpy().astype(np.int64, copy=False)

    values = np.ones(row.shape[0], dtype=np.int32)

    adj = sp.coo_matrix(
        (values, (row, col)),
        shape=(num_nodes, num_nodes),
        dtype=np.int32,
    ).tocsr()

    adj.sum_duplicates()
    adj.setdiag(0)
    adj.eliminate_zeros()

    if adj.nnz > 0:
        adj.data[:] = 1

    adj.sort_indices()
    return adj


def metis_partition(
    graph,
    num_parts,
    seed,
    vertex_weights=None,
    use_edge_weights=True,
):
    n = graph.shape[0]

    if num_parts > n:
        raise ValueError(
            f"Cannot split {n} nodes into {num_parts} non-empty parts."
        )

    if num_parts == n:
        return np.arange(n, dtype=np.int64)

    xadj = np.asarray(graph.indptr, dtype=np.int64)
    adjncy = np.asarray(graph.indices, dtype=np.int64)

    eweights = None
    if use_edge_weights:
        eweights = np.asarray(
            np.maximum(graph.data, 1),
            dtype=np.int64,
        )

    vweights = None
    if vertex_weights is not None:
        vweights = np.asarray(
            np.maximum(vertex_weights, 1),
            dtype=np.int64,
        )

    try:
        options = pymetis.Options(seed=int(seed))
        _, membership = pymetis.part_graph(
            num_parts,
            xadj=xadj,
            adjncy=adjncy,
            vweights=vweights,
            eweights=eweights,
            recursive=False,
            options=options,
        )
    except TypeError:
        _, membership = pymetis.part_graph(
            num_parts,
            xadj=xadj,
            adjncy=adjncy,
            vweights=vweights,
            eweights=eweights,
            recursive=False,
        )

    membership = np.asarray(membership, dtype=np.int64)
    unique = np.unique(membership)

    if unique.size != num_parts:
        raise RuntimeError(
            f"METIS created {unique.size} non-empty communities, "
            f"expected {num_parts}."
        )

    if not np.array_equal(unique, np.arange(num_parts)):
        remap = {
            int(old): int(new)
            for new, old in enumerate(unique.tolist())
        }
        membership = np.asarray(
            [remap[int(v)] for v in membership],
            dtype=np.int64,
        )

    return membership


def build_supergraph(graph, membership, num_parts):
    n = graph.shape[0]

    row_nodes = np.repeat(
        np.arange(n, dtype=np.int64),
        np.diff(graph.indptr),
    )
    col_nodes = graph.indices.astype(np.int64, copy=False)

    src = membership[row_nodes]
    dst = membership[col_nodes]

    mask = src != dst

    if not np.any(mask):
        return sp.csr_matrix(
            (num_parts, num_parts),
            dtype=np.int64,
        )

    weights = graph.data.astype(np.int64, copy=False)

    super_graph = sp.coo_matrix(
        (
            weights[mask],
            (src[mask], dst[mask]),
        ),
        shape=(num_parts, num_parts),
        dtype=np.int64,
    ).tocsr()

    super_graph.sum_duplicates()
    super_graph.setdiag(0)
    super_graph.eliminate_zeros()
    super_graph.sort_indices()

    return super_graph


def node_to_community_distances(
    original_graph,
    original_assignment,
    num_communities,
    max_distance=30,
    level=0,
):
    """
    Exact original-node -> hierarchy-community shortest-hop distance:
        dist(v, C) = min_{u in C} shortest_path_G(v, u)
    """
    n = original_graph.shape[0]

    dist_matrix = np.empty(
        (n, num_communities),
        dtype=np.uint8,
    )

    for community_id in tqdm(
        range(num_communities),
        desc=f"Level {level} distances",
        leave=False,
    ):
        sources = np.flatnonzero(
            original_assignment == community_id
        ).astype(np.int64, copy=False)

        if sources.size == 0:
            dist_matrix[:, community_id] = max_distance
            continue

        dist = dijkstra(
            original_graph,
            directed=True,  # original_graph already contains both directions
            indices=sources,
            unweighted=True,
            limit=float(max_distance),
            min_only=True,
            return_predecessors=False,
        )

        dist = np.asarray(dist)
        dist[~np.isfinite(dist)] = max_distance

        dist = np.minimum(
            dist,
            max_distance,
        ).astype(np.uint8, copy=False)

        dist_matrix[:, community_id] = dist

    return torch.from_numpy(dist_matrix)


def print_hierarchy_summary(hierarchy):
    print("=== Hierarchy summary ===")

    for level, (dist, k) in enumerate(
        zip(
            hierarchy["distance_matrices"],
            hierarchy["num_centroids_list"],
        )
    ):
        print(
            f"  Level {level}: dist_matrix {dist.shape}, "
            f"num_communities {k}"
        )


def build_progressive_hierarchy(
    edge_index,
    num_nodes,
    num_centroids_list,
    max_distance=30,
    seed=0,
):
    for prev_k, next_k in zip(
        num_centroids_list[:-1],
        num_centroids_list[1:],
    ):
        if next_k >= prev_k:
            raise ValueError(
                "Hierarchy must be progressively coarsened, "
                "for example [64, 16, 4]."
            )

    original_graph = edge_index_to_csr(
        edge_index,
        num_nodes,
    )

    current_graph = original_graph
    current_original_assignment = None
    current_vertex_weights = np.ones(num_nodes, dtype=np.int64)

    distance_matrices = []
    nodes_to_community = []
    level_info = []

    print(
        f"Building {len(num_centroids_list)}-level hierarchy: "
        f"{list(num_centroids_list)}"
    )
    print()

    for level, num_parts in enumerate(num_centroids_list):
        current_num_nodes = current_graph.shape[0]

        membership_current = metis_partition(
            graph=current_graph,
            num_parts=num_parts,
            seed=seed + level,
            vertex_weights=current_vertex_weights,
            use_edge_weights=(level > 0),
        )

        if level == 0:
            original_assignment = membership_current
        else:
            # Progressive composition:
            # original node -> previous supernode -> current community.
            original_assignment = membership_current[
                current_original_assignment
            ]

        original_assignment = np.asarray(
            original_assignment,
            dtype=np.int64,
        )

        super_graph = build_supergraph(
            current_graph,
            membership_current,
            num_parts,
        )

        # Graph is stored symmetrically.
        super_edges = int(super_graph.nnz // 2)

        print(
            f"  Level {level}: {current_num_nodes} nodes "
            f"-> {num_parts} communities"
        )
        print(
            f"    Super graph: {num_parts} nodes, "
            f"{super_edges} edges"
        )

        dist_matrix = node_to_community_distances(
            original_graph=original_graph,
            original_assignment=original_assignment,
            num_communities=num_parts,
            max_distance=max_distance,
            level=level,
        )

        print(
            f"    Distance matrix: {tuple(dist_matrix.shape)}"
        )
        print()

        distance_matrices.append(dist_matrix.contiguous())
        nodes_to_community.append(
            torch.from_numpy(original_assignment.copy()).long()
        )

        original_counts = np.bincount(
            original_assignment,
            minlength=num_parts,
        ).astype(np.int64)

        level_info.append(
            {
                "level": int(level),
                "input_num_nodes": int(current_num_nodes),
                "num_communities": int(num_parts),
                "super_graph_edges": int(super_edges),
            }
        )

        current_graph = super_graph
        current_original_assignment = original_assignment
        current_vertex_weights = original_counts

    hierarchy = {
        "distance_matrices": distance_matrices,
        "nodes_to_community": nodes_to_community,
        "num_centroids_list": list(num_centroids_list),
        "max_distance": int(max_distance),
        "seed": int(seed),
        "level_info": level_info,
        "num_nodes": int(num_nodes),
        "dataset": "ogbn-arxiv",
    }

    print_hierarchy_summary(hierarchy)

    return hierarchy


# ============================================================
# TRAIN / EVALUATION
# ============================================================

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def clone_state_dict_to_cpu(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def move_all_to_device(
    data,
    y,
    split_idx,
    hierarchy,
    device,
):
    data.graph["node_feat"] = data.graph["node_feat"].to(device)
    data.graph["edge_index"] = data.graph["edge_index"].to(device)

    data.graph["hierarchy_data"] = {
        "distance_matrices": [
            dist.to(device=device, dtype=torch.uint8)
            for dist in hierarchy["distance_matrices"]
        ],
        "nodes_to_community": [
            comm.to(device=device, dtype=torch.long)
            for comm in hierarchy["nodes_to_community"]
        ],
    }

    y = y.to(device)

    split_idx = {
        key: value.to(device)
        for key, value in split_idx.items()
    }

    return data, y, split_idx


@torch.no_grad()
def evaluate(model, data, y, split_idx, evaluator):
    model.eval()
    logits = model(data)

    result = {}

    for split in ["train", "valid", "test"]:
        idx = split_idx[split]

        result[split] = float(
            evaluator.eval(
                {
                    "y_true": y[idx].view(-1, 1),
                    "y_pred": logits[idx].argmax(
                        dim=-1,
                        keepdim=True,
                    ),
                }
            )["acc"]
        )

    return result


def build_model(args, in_channels, out_channels):
    if args.global_dim != args.hidden_channels:
        raise ValueError(
            "--global_dim must equal --hidden_channels "
            "for the supplied core implementation."
        )

    if args.ghidden_channels != args.hidden_channels:
        raise ValueError(
            "--ghidden_channels must equal --hidden_channels "
            "because the model uses x_ + GCN(x)."
        )

    if args.hidden_channels % args.num_heads != 0:
        raise ValueError(
            "--hidden_channels must be divisible by --num_heads."
        )

    return MultiLevelTransformer(
        in_channels=in_channels,
        hidden_channels=args.hidden_channels,
        out_channels=out_channels,
        global_dim=args.global_dim,
        num_layers=args.num_layers,
        heads=args.num_heads,
        ff_dropout=args.ff_dropout,
        attn_dropout=args.attn_dropout,
        num_centroids_list=args.num_centroids_list,
        no_bn=args.no_bn,
        norm_type=args.norm_type,
        gnum_layers=args.gnum_layers,
        ghidden_channels=args.ghidden_channels,
        gdropout=args.gdropout,
        no_gnn=args.no_gnn,
        use_dynamic_gate=args.use_dynamic_gate,
        no_dist_bias=args.no_dist_bias,
        no_size_bias=args.no_size_bias,
    )



def get_epoch_lr(
    epoch,
    total_epochs,
    base_lr,
    lr_schedule="constant",
    warmup_epochs=0,
    min_lr=1e-5,
):
    """
    Return the learning rate used at the START of a zero-based epoch.

    constant:
        lr = base_lr for every epoch.

    warmup_cosine:
        1) Linear warmup for `warmup_epochs`.
        2) Cosine decay from base_lr to min_lr for the remaining epochs.

    This helper changes only the optimizer LR. It does not alter the model,
    checkpoint rule, evaluation protocol, logging format, or timing output.
    """

    if lr_schedule == "constant":
        return float(base_lr)

    if lr_schedule != "warmup_cosine":
        raise ValueError(
            f"Unknown lr_schedule: {lr_schedule}"
        )

    if warmup_epochs <= 0:
        raise ValueError(
            "warmup_epochs must be > 0 when "
            "lr_schedule='warmup_cosine'."
        )

    if warmup_epochs >= total_epochs:
        raise ValueError(
            "warmup_epochs must be smaller than total_epochs."
        )

    if min_lr < 0:
        raise ValueError("min_lr must be >= 0.")

    if min_lr > base_lr:
        raise ValueError("min_lr must be <= base_lr.")

    # Linear warmup: epoch 0 starts at base_lr / warmup_epochs and the
    # final warmup epoch reaches exactly base_lr.
    if epoch < warmup_epochs:
        return (
            float(base_lr)
            * float(epoch + 1)
            / float(warmup_epochs)
        )

    # Cosine decay. The final training epoch reaches exactly min_lr.
    decay_epochs = total_epochs - warmup_epochs
    denominator = max(1, decay_epochs - 1)

    progress = (
        float(epoch - warmup_epochs)
        / float(denominator)
    )
    progress = max(0.0, min(1.0, progress))

    cosine = 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )

    return float(
        min_lr
        + (base_lr - min_lr) * cosine
    )


def train_one_run(
    args,
    run_id,
    data,
    y,
    split_idx,
    evaluator,
    in_channels,
    out_channels,
    device,
):
    run_seed = args.seed + run_id
    set_seed(run_seed)

    model = build_model(
        args,
        in_channels,
        out_channels,
    ).to(device)

    if args.optimizer == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizers = [optimizer]
        
    elif args.optimizer == "adamw":
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
        )
        optimizers = [optimizer]
        
    elif args.optimizer == "mix":
        muon_params = [p for p in model.parameters() if p.ndim == 2]
        other_params = [p for p in model.parameters() if p.ndim != 2]
        optimizer_muon = torch.optim.Muon(
            muon_params,
            lr=args.muon_lr,
            momentum=args.muon_momentum,
            weight_decay=args.weight_decay
        )
        optimizer_adam = torch.optim.Adam(
            other_params,
            lr=args.lr,
            weight_decay=args.weight_decay
        )
        optimizers = [optimizer_muon, optimizer_adam]
        print("\n=== Optimizer settings ===")

        for i, group in enumerate(optimizer_muon.param_groups):
            print(
                f"Muon group {i}:",
                "lr =", group["lr"],
                "weight_decay =", group["weight_decay"],
                "momentum =", group["momentum"],
                "nesterov =", group["nesterov"],
        )

        for i, group in enumerate(optimizer_adam.param_groups):
            print(
                f"Adam group {i}:",
                "lr =", group["lr"],
                "weight_decay =", group["weight_decay"],
        )

    best_valid = -1.0
    best_valid_epoch = -1
    best_state = None
    best_state_metrics = None

    highest_train = -1.0
    highest_test = -1.0

    # History is only kept for epochs at which evaluation actually happens.
    evaluated_epochs = []

    start = time.time()

    # Match the style of the existing experiments: epochs are 0...(epochs-1).
    for epoch in range(args.epochs):
        current_lr = get_epoch_lr(
            epoch=epoch,
            total_epochs=args.epochs,
            base_lr=args.lr,
            lr_schedule=args.lr_schedule,
            warmup_epochs=args.warmup_epochs,
            min_lr=args.min_lr,
        )

        if args.optimizer == "mix":

            for param_group in optimizer_adam.param_groups:
                param_group["lr"] = current_lr

            current_muon_lr = get_epoch_lr(
                epoch=epoch,
                total_epochs=args.epochs,
                base_lr=args.muon_lr,
                lr_schedule=args.lr_schedule,
                warmup_epochs=args.warmup_epochs,
                min_lr=args.min_lr,
            )
  
            for param_group in optimizer_muon.param_groups:
                param_group["lr"] = current_muon_lr
            
        else:
            for param_group in optimizer.param_groups:
                param_group["lr"] = current_lr

        model.train()
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)   

        logits = model(data)

        loss = F.cross_entropy(
            logits[split_idx["train"]],
            y[split_idx["train"]],
        )

        loss.backward()
        for opt in optimizers:
            opt.step()

        # display_step only controls logging style.
        # eval_every controls validation/model-selection cost.
        # A display epoch is always evaluated so the printed metrics are real.
        do_eval = (
            epoch == 0
            or epoch == args.epochs - 1
            or epoch % args.eval_every == 0
            or epoch % args.display_step == 0
        )

        if do_eval:
            metrics = evaluate(
                model,
                data,
                y,
                split_idx,
                evaluator,
            )

            evaluated_epochs.append(
                {
                    "epoch": int(epoch),
                    "train": float(metrics["train"]),
                    "valid": float(metrics["valid"]),
                    "test": float(metrics["test"]),
                }
            )

            highest_train = max(
                highest_train,
                metrics["train"],
            )
            highest_test = max(
                highest_test,
                metrics["test"],
            )

            # Chosen epoch is based ONLY on validation accuracy.
            if metrics["valid"] > best_valid:
                best_valid = metrics["valid"]
                best_valid_epoch = epoch
                best_state = clone_state_dict_to_cpu(model)
                best_state_metrics = dict(metrics)

            if (
                epoch == 0
                or epoch % args.display_step == 0
            ):
                print(
                    f"Epoch: {epoch:02d}, "
                    f"Loss: {loss.item():.4f}, "
                    f"Train: {metrics['train'] * 100:.2f}%, "
                    f"Valid: {metrics['valid'] * 100:.2f}%, "
                    f"Test: {metrics['test'] * 100:.2f}%"
                )

    if best_state is None:
        raise RuntimeError("No validation checkpoint was selected.")

    # Load validation-selected checkpoint and report its metrics.
    model.load_state_dict(best_state)

    final_metrics = evaluate(
        model,
        data,
        y,
        split_idx,
        evaluator,
    )

    print(
        f"Run {run_id + 1:02d}:"
        f"Highest Train: {highest_train * 100:.2f} "
        f"Highest Valid: {best_valid * 100:.2f} "
        f"Highest Test: {highest_test * 100:.2f} "
        f"Chosen epoch: {best_valid_epoch}"
    )
    print(
        f"Final Train: {final_metrics['train'] * 100:.2f} "
        f"Final Test: {final_metrics['test'] * 100:.2f}"
    )

    elapsed = time.time() - start

    result = {
        "run": int(run_id + 1),
        "seed": int(run_seed),
        "highest_train": float(highest_train),
        "highest_valid": float(best_valid),
        "highest_test": float(highest_test),
        "chosen_epoch": int(best_valid_epoch),
        "final_train": float(final_metrics["train"]),
        "final_valid": float(final_metrics["valid"]),
        "final_test": float(final_metrics["test"]),
        "elapsed_seconds": float(elapsed),
        "evaluated_epochs": evaluated_epochs,
    }

    del model

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return result


# ============================================================
# ARGUMENTS / MAIN ENTRY
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser()

    # Keep argument names/order close to the user's existing experiment logs.
    parser.add_argument("--data_dir", type=str, default="../data/")
    parser.add_argument("--dataset", type=str, default="ogbn-arxiv")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu", action="store_true")

    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--runs", type=int, default=10)

    # These split descriptors are printed for log compatibility.
    # ogbn-arxiv itself always uses the official temporal split below.
    parser.add_argument("--protocol", type=str, default="ogb")
    parser.add_argument("--rand_split", action="store_true", default=False)

    parser.add_argument("--method", type=str, default="ml_hd")
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--num_heads", type=int, default=1)
    parser.add_argument("--no_gnn", action="store_true")

    parser.add_argument("--attn_dropout", type=float, default=0.5)
    parser.add_argument("--ff_dropout", type=float, default=0.5)

    # Kept for log compatibility with the existing experiments.
    parser.add_argument("--num_centroids", type=int, default=64)
    parser.add_argument(
        "--num_centroids_list",
        type=int,
        nargs="+",
        #default=[64, 16, 4],
    )

    parser.add_argument(
        "--use_dynamic_gate",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no_dynamic_gate",
        action="store_true",
        default=False,
    )

    parser.add_argument("--no_bn", action="store_true")
    parser.add_argument(
        "--norm_type",
        type=str,
        choices=["batch_norm", "layer_norm"],
        default="batch_norm",
    )

    parser.add_argument("--gnum_layers", type=int, default=2)
    parser.add_argument("--ghidden_channels", type=int, default=128)
    parser.add_argument("--gdropout", type=float, default=0.5)

    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--muon_lr", type=float, default=0.01)
    parser.add_argument("--muon_momentum", type=float, default=0.95)

    # Optional LR scheduling. Defaults preserve every previous experiment:
    # constant LR = args.lr for all epochs.
    parser.add_argument(
        "--lr_schedule",
        type=str,
        choices=["constant", "warmup_cosine"],
        default="constant",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--min_lr",
        type=float,
        default=1e-5,
    )

    # Kept in Namespace because the user's existing logs contain it.
    # Core model still uses ff_dropout / attn_dropout / gdropout separately.
    parser.add_argument("--dropout", type=float, default=0.5)

    parser.add_argument("--display_step", type=int, default=50)

    # Keep feature normalization off by default, matching the provided style.
    parser.add_argument(
        "--no_feat_norm",
        action="store_true",
        default=True,
    )

    parser.add_argument("--global_dim", type=int, default=128)

    # ogbn-arxiv-specific runtime options.
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument(
        "--optimizer",
        choices=["adam", "adamw", "mix"],
        default="mix",
    )
    parser.add_argument("--max_distance", type=int, default=30)
    parser.add_argument("--hierarchy_seed", type=int, default=0)
    parser.add_argument("--cache_dir", type=str, default="./cache")
    parser.add_argument("--result_dir", type=str, default="./results")
    parser.add_argument("--rebuild_hierarchy", action="store_true")
    parser.add_argument("--prepare_only", action="store_true")

    # Existing ablations.
    parser.add_argument("--no_dist_bias", action="store_true")
    parser.add_argument("--no_size_bias", action="store_true")

    args = parser.parse_args()

    # Resolve the two dynamic-gate flags into one explicit boolean.
    if args.no_dynamic_gate:
        args.use_dynamic_gate = False
    else:
        args.use_dynamic_gate = True

    # Keep the single-value field synchronized with level 0 for logging.
    args.num_centroids = args.num_centroids_list[0]

    return args


def main():
    args = parse_args()

    if args.dataset != "ogbn-arxiv":
        raise ValueError(
            "This single-entry script is specifically for dataset='ogbn-arxiv'."
        )

    if args.max_distance > 30:
        raise ValueError(
            "The core model has 31 distance embeddings (0..30), "
            "so --max_distance cannot exceed 30."
        )

    if args.eval_every <= 0:
        raise ValueError("--eval_every must be > 0.")

    if args.display_step <= 0:
        raise ValueError("--display_step must be > 0.")

    if args.lr_schedule == "warmup_cosine":
        if args.warmup_epochs <= 0:
            raise ValueError(
                "--warmup_epochs must be > 0 when "
                "--lr_schedule warmup_cosine."
            )

        if args.warmup_epochs >= args.epochs:
            raise ValueError(
                "--warmup_epochs must be smaller than --epochs."
            )

        if args.min_lr < 0:
            raise ValueError("--min_lr must be >= 0.")

        if args.min_lr > args.lr:
            raise ValueError("--min_lr must be <= --lr.")

    # Match the user's existing log style.
    print(args)
    print(args.dataset)

    dataset_path = Path(args.data_dir) / "ogbn_arxiv"
    print(dataset_path)

    dataset, data, y, split_idx = load_ogbn_arxiv(args.data_dir)

    num_nodes = data.graph["node_feat"].size(0)
    num_feats = data.graph["node_feat"].size(1)
    num_classes = int(dataset.num_classes)

    print(f"Num nodes: {num_nodes}")
    print(
        f"train:{split_idx['train'].shape}, "
        f"valid:{split_idx['valid'].shape}, "
        f"test:{split_idx['test'].shape}"
    )
    print(
        f"features shape={data.graph['node_feat'].shape}"
    )
    print()

    cache_dir = Path(args.cache_dir)
    result_dir = Path(args.result_dir)

    cache_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    hierarchy_name = (
        "ogbn_arxiv_hierarchy_"
        + "_".join(str(k) for k in args.num_centroids_list)
        + ".pt"
    )
    hierarchy_path = cache_dir / hierarchy_name

    if args.rebuild_hierarchy or not hierarchy_path.exists():
        hierarchy = build_progressive_hierarchy(
            edge_index=data.graph["edge_index"],
            num_nodes=num_nodes,
            num_centroids_list=args.num_centroids_list,
            max_distance=args.max_distance,
            seed=args.hierarchy_seed,
        )

        torch.save(hierarchy, hierarchy_path)
    else:
        hierarchy = torch.load(
            hierarchy_path,
            map_location="cpu",
        )

        # Keep cached hierarchy loading quiet, matching the cleaned log format.
        print_hierarchy_summary(hierarchy)

    print(
        f"num nodes {num_nodes} | "
        f"num classes {num_classes} | "
        f"num node feats {num_feats}"
    )

    if args.prepare_only:
        return

    if list(hierarchy["num_centroids_list"]) != list(args.num_centroids_list):
        raise ValueError(
            "Cached hierarchy does not match --num_centroids_list. "
            "Use --rebuild_hierarchy."
        )

    if int(hierarchy.get("num_nodes", num_nodes)) != num_nodes:
        raise ValueError(
            "Cached hierarchy has a different number of nodes. "
            "Use --rebuild_hierarchy."
        )

    if args.cpu:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA is unavailable. Add --cpu to run on CPU."
            )
        device = torch.device(f"cuda:{args.device}")

    data, y, split_idx = move_all_to_device(
        data,
        y,
        split_idx,
        hierarchy,
        device,
    )

    evaluator = Evaluator(name="ogbn-arxiv")

    all_runs = []

    for run_id in range(args.runs):
        run_result = train_one_run(
            args=args,
            run_id=run_id,
            data=data,
            y=y,
            split_idx=split_idx,
            evaluator=evaluator,
            in_channels=num_feats,
            out_channels=num_classes,
            device=device,
        )

        all_runs.append(run_result)

    highest_train = np.asarray(
        [r["highest_train"] for r in all_runs],
        dtype=np.float64,
    )
    highest_test = np.asarray(
        [r["highest_test"] for r in all_runs],
        dtype=np.float64,
    )
    final_test = np.asarray(
        [r["final_test"] for r in all_runs],
        dtype=np.float64,
    )
    chosen_epochs = np.asarray(
        [r["chosen_epoch"] for r in all_runs],
        dtype=np.float64,
    )

    ddof = 1 if args.runs > 1 else 0

    mean_chosen_epoch = int(chosen_epochs.mean())

    print(
        f"{args.runs} runs: "
        f"Highest Train: {highest_train.mean() * 100:.2f} "
        f"+- {highest_train.std(ddof=ddof) * 100:.2f} "
        f"Highest val epoch:{mean_chosen_epoch}"
    )
    print(
        f"Highest Test: {highest_test.mean() * 100:.2f} "
        f"+- {highest_test.std(ddof=ddof) * 100:.2f} "
        f"Final Test: {final_test.mean() * 100:.2f} "
        f"+- {final_test.std(ddof=ddof) * 100:.2f}"
    )

    summary = {
        "dataset": args.dataset,
        "split": "official OGB temporal split",
        "metric": "accuracy",
        "runs": int(args.runs),
        "highest_train_mean": float(highest_train.mean()),
        "highest_train_std": float(highest_train.std(ddof=ddof)),
        "highest_test_mean": float(highest_test.mean()),
        "highest_test_std": float(highest_test.std(ddof=ddof)),
        "final_test_mean": float(final_test.mean()),
        "final_test_std": float(final_test.std(ddof=ddof)),
        "mean_chosen_epoch": float(chosen_epochs.mean()),
        "run_results": all_runs,
        "args": vars(args),
    }

    result_path = result_dir / "ogbn_arxiv_results.json"

    with result_path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )


if __name__ == "__main__":
    main()

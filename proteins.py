"""
Faithful MGHA adaptation for ogbn-proteins.

IMPORTANT: Distances use original-graph multi-source BFS, NOT quotient-graph
distances. For every node i and community C:
  shortest_original_graph_distance(i, C), truncated at max_dist;
  max_dist + 1 only if genuinely unreachable.
This implements the PDF Eq. (4), including the disconnected case.

Level 0 applies METIS to the original graph; each higher level applies METIS
to the PREVIOUS quotient graph and maps communities back to original nodes.
Exact distance for EVERY level is still computed on the ORIGINAL graph.
"""

import argparse
import random
from pathlib import Path
import time
import hashlib
import os
import uuid

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import torch
import torch.nn.functional as F
import torch_geometric.transforms as T
from torch_geometric.data.data import DataEdgeAttr
from ogb.nodeproppred import PygNodePropPredDataset, Evaluator

from logger import Logger
from model import GlobalModel

if hasattr(torch.serialization, "add_safe_globals"):
    torch.serialization.add_safe_globals([DataEdgeAttr])

CACHE_VERSION = 6  # Nested hierarchies + exact original-graph distances.


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def validate_num_centroids_list(values):
    """Validate argparse's native list[int] for a nested hierarchy."""
    if len(values) < 2:
        raise ValueError(
            "--num_centroids_list needs at least two levels, e.g. 32 8"
        )
    if any(k < 1 for k in values):
        raise ValueError("Every community count must be positive")
    if any(a <= b for a, b in zip(values, values[1:])):
        raise ValueError(
            "Community counts must be strictly decreasing, e.g. 32 8 2"
        )
    return values


def metis_partition(rowptr, col, num_parts):
    """
    METIS on the input graph (original graph at level 0, supergraph later).

    Try another METIS backend if the first one fails OR returns the wrong
    number of non-empty partitions. Never substitute random partitions.
    """
    n = rowptr.numel() - 1
    if not 1 <= num_parts <= n:
        raise ValueError(f"Invalid METIS community count: {num_parts}")
    if num_parts == 1:
        return torch.zeros(n, dtype=torch.long)

    reasons = []

    def validate(result, backend):
        if not isinstance(result, torch.Tensor):
            reasons.append(f"{backend}: expected Tensor, got {type(result).__name__}")
            return None
        if result.ndim != 1 or result.numel() != n:
            reasons.append(
                f"{backend}: expected [{n}] labels, got {tuple(result.shape)}"
            )
            return None
        labels = result.long().cpu()
        if labels.numel() == 0 or bool((labels < 0).any()):
            reasons.append(f"{backend}: negative/empty labels")
            return None
        _, labels = labels.unique(sorted=True, return_inverse=True)
        actual = int(labels.max()) + 1
        if actual != num_parts:
            reasons.append(
                f"{backend}: returned {actual} non-empty communities "
                f"(requested {num_parts})"
            )
            return None
        return labels.contiguous()

    try:
        import torch_sparse  # noqa: F401; register torch.ops.torch_sparse.partition
        result = torch.ops.torch_sparse.partition(
            rowptr.contiguous(), col.contiguous(), None, num_parts, False,
        )
        valid = validate(result, "torch-sparse METIS")
        if valid is not None:
            return valid
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        reasons.append("torch-sparse METIS: " + str(exc))

    # A second METIS implementation is worth trying on nearly complete
    # supergraphs; it is NOT a non-METIS/random fallback.
    try:
        import pyg_lib
        result = pyg_lib.partition.metis(
            rowptr.contiguous(), col.contiguous(),
            num_parts, recursive=False,
        )
        valid = validate(result, "pyg-lib METIS")
        if valid is not None:
            print(
                "  Using pyg-lib METIS after torch-sparse could not "
                "produce the requested community count.",
                flush=True,
            )
            return valid
    except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
        reasons.append("pyg-lib METIS: " + str(exc))

    raise RuntimeError(
        f"METIS failed to construct {num_parts} non-empty communities "
        f"from {n} nodes. This is NOT a num_centroids_list parsing error. "
        "A dense supergraph can make METIS partitioning problematic. "
        "No random/equal-size fallback was used, to preserve your method.\n"
        + "\n".join(reasons)
    )



def _exact_bfs_scipy(adjacency, seeds, component, present, max_dist):
    """
    Exact BFS using SciPy sparse-matrix/frontier multiplication.

    SciPy-only exact BFS (no Numba). On a large graph, the first build can
    take substantial time. int32 avoids uint8 overflow when
    a vertex is incident to >=256 frontier vertices.
    """
    n = adjacency.shape[0]
    result = np.where(
        present[component], max_dist, max_dist + 1
    ).astype(np.uint8)

    seen = np.zeros(n, dtype=np.bool_)
    frontier = np.zeros(n, dtype=np.int32)
    frontier[seeds] = 1
    seen[seeds] = True
    result[seeds] = 0

    for hop in range(1, max_dist + 1):
        neighbors = (adjacency @ frontier) != 0
        new_nodes = neighbors & ~seen
        if not new_nodes.any():
            break
        result[new_nodes] = hop
        seen[new_nodes] = True
        frontier.fill(0)
        frontier[new_nodes] = 1
    return result


def exact_node_to_community_distances(
    rowptr, col, assignment, max_dist, *,
    adjacency=None, components=None, component_count=None,
    log_every=16,
):
    """
    Paper Eq. (4): EXACT node -> community distance in the ORIGINAL graph.

    Community nodes are simultaneous BFS sources. Distances are clipped to
    max_dist; max_dist+1 denotes genuinely disconnected node-community pairs.
    The connected-component labels make these two cases distinguishable even
    after truncated BFS. No quotient-graph distance and no Numba.
    """
    if not 1 <= max_dist <= 254:
        raise ValueError("max_dist must be in [1,254] for uint8 storage")
    rowptr = np.ascontiguousarray(np.asarray(rowptr, dtype=np.int64))
    col = np.ascontiguousarray(np.asarray(col, dtype=np.int64))
    assignment = np.ascontiguousarray(np.asarray(assignment, dtype=np.int64))
    n = rowptr.size - 1
    if n <= 0 or assignment.size != n or rowptr[-1] != col.size:
        raise ValueError("Inconsistent original-graph CSR / assignment")
    if assignment.min() < 0 or assignment.max() >= n:
        raise ValueError("Invalid community assignment")
    k = int(assignment.max()) + 1
    sizes = np.bincount(assignment, minlength=k)
    if np.any(sizes == 0):
        raise ValueError("Empty community in assignment")

    if adjacency is None:
        adjacency = sp.csr_matrix(
            (np.ones(len(col), dtype=np.int8), col, rowptr),
            shape=(n, n), copy=False,
        )
    if components is None or component_count is None:
        component_count, components = connected_components(
            adjacency, directed=False, return_labels=True,
        )
    components = np.asarray(components, dtype=np.int32)
    if adjacency.shape != (n, n) or components.shape != (n,):
        raise ValueError("Cached graph structure has the wrong shape")

    # Each original node is included in exactly one community.
    order = np.argsort(assignment, kind="stable").astype(np.int32)
    offsets = np.zeros(k + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(sizes)
    result = np.empty((n, k), dtype=np.uint8)
    begin = time.monotonic()

    for community_id in range(k):
        seeds = order[offsets[community_id]:offsets[community_id + 1]]
        present = np.zeros(component_count, dtype=np.bool_)
        present[components[seeds]] = True
        result[:, community_id] = _exact_bfs_scipy(
            adjacency, seeds, components, present, max_dist,
        )
        if log_every > 0 and (
            (community_id + 1) % log_every == 0 or community_id + 1 == k
        ):
            print(
                f"  Original-graph SciPy BFS: {community_id + 1}/{k}; "
                f"elapsed {time.monotonic() - begin:.1f}s",
                flush=True,
            )
    return torch.from_numpy(result)


def graph_fingerprint(rowptr, col):
    """Hash FULL original CSR topology without a giant tobytes() copy."""
    if rowptr.device.type != "cpu" or col.device.type != "cpu":
        raise ValueError("Graph fingerprint requires CPU CSR")
    h = hashlib.blake2b(digest_size=16)
    for tensor in (rowptr.contiguous(), col.contiguous()):
        values = tensor.numpy()
        h.update(str(values.shape).encode("ascii"))
        h.update(str(values.dtype).encode("ascii"))
        h.update(memoryview(values).cast("B"))
    return h.hexdigest()


def partition_fingerprint(assignment):
    h = hashlib.blake2b(digest_size=12)
    h.update(memoryview(assignment.contiguous().numpy()).cast("B"))
    return h.hexdigest()


def atomic_save(payload, path):
    """Save a single completed level before starting another."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def quotient_counts_from_original(
    rowptr, col, assignment, k, node_chunk_size=4096
):
    """
    Original graph --> first-level community supergraph.

    Count inter-community original CSR edges in bounded node chunks, without
    creating a NetworkX graph / full COO / E-sized extra array. The final
    counts are only [k,k], so 128 communities use very little CPU RAM.
    """
    rowptr = np.asarray(rowptr, dtype=np.int64)
    col = np.asarray(col, dtype=np.int64)
    assignment = np.asarray(assignment, dtype=np.int64)
    n = len(assignment)
    if len(rowptr) != n + 1 or rowptr[-1] != len(col):
        raise ValueError("Malformed CSR for supergraph construction")
    flat = np.zeros(k * k, dtype=np.int64)
    for lo in range(0, n, node_chunk_size):
        hi = min(lo + node_chunk_size, n)
        edge_lo, edge_hi = int(rowptr[lo]), int(rowptr[hi])
        if edge_lo == edge_hi:
            continue
        original_rows = np.repeat(
            np.arange(lo, hi, dtype=np.int64),
            np.diff(rowptr[lo:hi + 1]),
        )
        encoded = (assignment[original_rows] * k
                   + assignment[col[edge_lo:edge_hi]])
        flat += np.bincount(encoded, minlength=k * k).astype(np.int64)
    counts = flat.reshape((k, k))
    np.fill_diagonal(counts, 0)
    # Each supergraph edge is undirected. proteins' input CSR already
    # stores both directions; maximum also protects against asymmetry.
    return np.maximum(counts, counts.T)


def quotient_csr(counts):
    """Unweighted undirected connectivity for the NEXT METIS step."""
    k = counts.shape[0]
    rr, cc = np.nonzero(counts)
    return sp.csr_matrix(
        (np.ones(len(rr), dtype=np.uint8), (rr, cc)),
        shape=(k, k),
    )


def coarsen_quotient_counts(previous_counts, local_mapping, k):
    """
    Contract the PREVIOUS supergraph, not the original graph again.
    Sum previous inter-community edge multiplicities into new superedges.
    """
    rr, cc = np.nonzero(previous_counts)
    mapped_r = local_mapping[rr]
    mapped_c = local_mapping[cc]
    new_counts = np.zeros((k, k), dtype=np.int64)
    np.add.at(
        new_counts, (mapped_r, mapped_c), previous_counts[rr, cc],
    )
    np.fill_diagonal(new_counts, 0)
    return np.maximum(new_counts, new_counts.T)


def supergraph_edges(counts):
    """Undirected edge count, excluding self-loops."""
    return int(np.count_nonzero(np.triu(counts, k=1)))


def hierarchy_state_hash(original_assignment, counts):
    """Parent identity includes BOTH the node membership and supergraph."""
    h = hashlib.blake2b(digest_size=16)
    for values in (
        original_assignment.contiguous().numpy(),
        np.ascontiguousarray(counts),
    ):
        h.update(str(values.shape).encode("ascii"))
        h.update(str(values.dtype).encode("ascii"))
        h.update(memoryview(values).cast("B"))
    return h.hexdigest()


def get_community_data(
    rowptr, col, num_centroids_list, max_dist, seed, cache_dir, *,
    rebuild_cache=False,
):
    """
    One flat .pt file per (level, K, seed):
        mgha_cache_exact/L0_K1024_S42.pt
        mgha_cache_exact/L1_K64_S42.pt

    Each file contains partition, supergraph, and exact distances. To avoid
    collisions, its 'variants' are indexed by FULL original-graph and parent
    structure hashes, and its distances by max_dist. The same L1/K/seed from
    two DIFFERENT parent hierarchies is stored as two variants in one file.

    Existing v6 nested long/compact partition & distance caches are migrated
    (when their FULL metadata matches) without rerunning METIS or BFS.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    n, e = rowptr.numel() - 1, col.numel()
    graph_hash = graph_fingerprint(rowptr, col)
    ptr_np, col_np = rowptr.numpy(), col.numpy()
    previous_assignment = None
    previous_counts = None
    previous_state_hash = "ORIGINAL"
    adjacency = components = component_count = None
    levels = []

    print(
        f"Building {len(num_centroids_list)}-level hierarchy: "
        f"{num_centroids_list}", flush=True,
    )

    for level_i, requested_k in enumerate(num_centroids_list):
        parent_hash = previous_state_hash
        input_num_nodes = n if level_i == 0 else len(previous_counts)
        if not 1 <= requested_k <= input_num_nodes:
            raise ValueError(
                f"Level {level_i}: requested K={requested_k} from "
                f"{input_num_nodes} nodes"
            )

        # The displayed and actual filename remains simple. Internal full
        # hashes prevent incorrect reuse across graph/parent variants.
        level_path = cache_dir / f"L{level_i}_K{requested_k}_S{seed}.pt"
        variant_key = graph_hash + "_" + parent_hash
        if level_path.exists():
            bundle = torch.load(
                level_path, map_location="cpu", weights_only=True
            )
            if (bundle.get("format") != "mgha_flat_levels_v1"
                    or not isinstance(bundle.get("variants"), dict)):
                raise ValueError(
                    f"Unexpected cache format in {level_path}. "
                    "Please move aside this file before retrying."
                )
        else:
            bundle = {"format": "mgha_flat_levels_v1", "variants": {}}

        part_meta = dict(
            version=CACHE_VERSION,
            graph_hash=graph_hash, num_nodes=n, num_edges=e,
            level=level_i, input_num_nodes=input_num_nodes,
            k=requested_k, seed=seed, parent_hash=parent_hash,
            kind="nested_original_to_supergraph_METIS",
        )
        variant = (
            None if rebuild_cache
            else bundle["variants"].get(variant_key)
        )

        # Exact backwards compatibility with previous v6 files.
        old_part_name = (
            f"nested_METIS_v{CACHE_VERSION}_level{level_i}_"
            f"in{input_num_nodes}_k{requested_k}_seed{seed}_"
            f"parent{parent_hash}.pt"
        )
        legacy_part_paths = (
            cache_dir / "p" / graph_hash[:12] /
            (f"L{level_i}_K{requested_k}_S{seed}"
             + (f"_P{parent_hash[:12]}" if level_i else "")
             + ".pt"),
            cache_dir / "partitions" / graph_hash / old_part_name,
        )

        if variant is not None:
            if any(variant.get(key) != value
                   for key, value in part_meta.items()):
                raise ValueError(f"Cache metadata mismatch: {level_path}")
            local_mapping = variant["local_mapping"]
            assignment = variant["assignment"]
            sizes = variant["sizes"]
            counts = variant["supergraph_counts"].numpy()
            print(
                f"  Level {level_i}: reused K={requested_k} "
                f"({level_path.name})", flush=True,
            )
        else:
            part = None
            if not rebuild_cache:
                for legacy in legacy_part_paths:
                    if not legacy.is_file():
                        continue
                    possible = torch.load(
                        legacy, map_location="cpu", weights_only=True
                    )
                    if all(possible.get(key) == value
                           for key, value in part_meta.items()):
                        part = possible
                        print(
                            f"  Level {level_i}: importing existing partition "
                            f"({level_path.name})", flush=True,
                        )
                        break

            if part is not None:
                local_mapping = part["local_mapping"]
                assignment = part["assignment"]
                sizes = part["sizes"]
                counts = part["supergraph_counts"].numpy()
            else:
                print(
                    f"  Level {level_i}: {input_num_nodes} nodes -> "
                    f"{requested_k} communities", flush=True,
                )
                if level_i == 0:
                    local_mapping = metis_partition(
                        rowptr, col, requested_k,
                    )
                    assignment = local_mapping.clone()
                    counts = quotient_counts_from_original(
                        ptr_np, col_np, assignment.numpy(),
                        requested_k,
                    )
                else:
                    super_csr = quotient_csr(previous_counts)
                    local_mapping = metis_partition(
                        torch.from_numpy(
                            super_csr.indptr.astype(np.int64)
                        ),
                        torch.from_numpy(
                            super_csr.indices.astype(np.int64)
                        ),
                        requested_k,
                    )
                    assignment = local_mapping[previous_assignment]
                    counts = coarsen_quotient_counts(
                        previous_counts, local_mapping.numpy(),
                        requested_k,
                    )
                sizes = torch.bincount(
                    assignment, minlength=requested_k,
                ).long()

            # Preserve other graph/parent variants of this filename.
            variant = {
                **part_meta,
                "local_mapping": local_mapping.cpu().long().contiguous(),
                "assignment": assignment.cpu().long().contiguous(),
                "sizes": sizes.cpu().long().contiguous(),
                "supergraph_counts": torch.from_numpy(
                    np.ascontiguousarray(counts, dtype=np.int64)
                ),
                "distances": {},
            }
            bundle["variants"][variant_key] = variant
            # Persist partition BEFORE potentially lengthy exact BFS.
            atomic_save(bundle, level_path)
            print(f"    Saved level: {level_path.name}", flush=True)

        # Match original graph node count and composed nested membership.
        if (
            tuple(local_mapping.shape) != (input_num_nodes,)
            or tuple(assignment.shape) != (n,)
            or tuple(sizes.shape) != (requested_k,)
            or counts.shape != (requested_k, requested_k)
            or local_mapping.dtype != torch.long
            or assignment.dtype != torch.long
            or int(local_mapping.min()) < 0
            or int(local_mapping.max()) >= requested_k
            or int(assignment.min()) < 0
            or int(assignment.max()) >= requested_k
            or not bool(torch.all(sizes > 0))
            or not torch.equal(
                torch.bincount(assignment, minlength=requested_k),
                sizes,
            )
        ):
            raise ValueError(
                f"Invalid cached hierarchy: {level_path.name}"
            )
        if previous_assignment is not None and not torch.equal(
            assignment, local_mapping[previous_assignment]
        ):
            raise ValueError(
                f"Incorrect parent/child mapping: {level_path.name}"
            )

        actual_k = int(assignment.max()) + 1
        if actual_k != requested_k:
            raise RuntimeError(
                f"Level {level_i}: METIS produced {actual_k}, "
                f"requested {requested_k}"
            )
        print(
            f"    Super graph: {actual_k} nodes, "
            f"{supergraph_edges(counts)} edges", flush=True,
        )

        dist_key = str(max_dist)
        distances = (
            None if rebuild_cache
            else variant["distances"].get(dist_key)
        )
        if distances is not None:
            print(
                f"    Reused exact D={max_dist}: "
                f"{level_path.name}", flush=True,
            )
        else:
            part_hash = partition_fingerprint(assignment)
            old_dist_name = (
                f"original_exact_v{CACHE_VERSION}_level{level_i}_"
                f"parent{parent_hash}_k{actual_k}_seed{seed}_"
                f"part{part_hash}_d{max_dist}.pt"
            )
            compact_name = (
                f"L{level_i}_K{actual_k}_D{max_dist}_S{seed}"
                f"_H{part_hash[:12]}"
                + (f"_P{parent_hash[:12]}" if level_i else "")
                + ".pt"
            )
            old_dist_paths = (
                cache_dir / "d" / graph_hash[:12] / compact_name,
                cache_dir / "distances" / graph_hash / old_dist_name,
            )
            dist_meta = dict(
                version=CACHE_VERSION, graph_hash=graph_hash,
                num_nodes=n, num_edges=e, level=level_i,
                parent_hash=parent_hash, k=actual_k, seed=seed,
                partition_hash=part_hash, max_dist=max_dist,
                kind="original_graph_exact_distance_for_nested_hierarchy",
            )
            for legacy in old_dist_paths if not rebuild_cache else ():
                if not legacy.is_file():
                    continue
                candidate = torch.load(
                    legacy, map_location="cpu", weights_only=True,
                )
                if all(candidate.get(key) == value
                       for key, value in dist_meta.items()):
                    distances = candidate["dist_matrix"]
                    print(
                        f"    Importing existing exact distance: "
                        f"{level_path.name}", flush=True,
                    )
                    break

            if distances is None:
                if adjacency is None:
                    adjacency = sp.csr_matrix(
                        (np.ones(e, dtype=np.int8), col_np, ptr_np),
                        shape=(n, n), copy=False,
                    )
                    component_count, components = connected_components(
                        adjacency, directed=False, return_labels=True,
                    )
                distances = exact_node_to_community_distances(
                    ptr_np, col_np, assignment.numpy(), max_dist,
                    adjacency=adjacency, components=components,
                    component_count=component_count,
                )
            if (tuple(distances.shape) != (n, actual_k)
                    or distances.dtype != torch.uint8):
                raise ValueError(
                    f"Invalid exact distance shape: {level_path.name}"
                )
            variant["distances"][dist_key] = distances
            atomic_save(bundle, level_path)
            print(
                f"    Saved dist D={max_dist}: "
                f"{level_path.name}", flush=True,
            )

        if (tuple(distances.shape) != (n, actual_k)
                or distances.dtype != torch.uint8):
            raise ValueError(
                f"Invalid cached distance: {level_path.name}"
            )
        print(
            f"    Distance matrix: {tuple(distances.shape)}",
            flush=True,
        )
        levels.append({
            "assignment": assignment,
            "sizes": sizes,
            "dist_matrix": distances,
        })
        previous_assignment = assignment
        previous_counts = counts
        previous_state_hash = hierarchy_state_hash(
            assignment, counts,
        )

    print("\n=== Hierarchy summary ===", flush=True)
    for i, level in enumerate(levels):
        print(
            f"  Level {i}: dist_matrix "
            f"{level['dist_matrix'].shape}, "
            f"num_communities {level['sizes'].numel()}",
            flush=True,
        )
    return levels


def prepare_levels_on_device(levels, device):
    """Keep [N,K] uint8 distances on CPU; move only small metadata to GPU."""
    return [{
        "assignment": level["assignment"].to(
            device=device, dtype=torch.long
        ),
        "sizes": level["sizes"].to(
            device=device, dtype=torch.float32
        ),
        "log_sizes": level["sizes"].to(
            device=device, dtype=torch.float32
        ).log(),
        "dist_matrix": level["dist_matrix"].contiguous(),
    } for level in levels]


def train(
    model, x, adj_t, levels, train_idx, train_labels,
    optimizer, use_amp, scaler,
):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", enabled=use_amp):
        logits = model(x, adj_t, levels)[train_idx]
        # Matches OGB's multi-label classification setting.
        finite = torch.isfinite(train_labels)
        loss = F.binary_cross_entropy_with_logits(
            logits[finite], train_labels[finite]
        )
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss.item()


@torch.no_grad()
def evaluate(
    model, x, adj_t, levels,
    split_idx, labels_cpu, evaluator, use_amp, names,
):
    model.eval()
    with torch.autocast(device_type="cuda", enabled=use_amp):
        logits_cpu = model(x, adj_t, levels).float().cpu()
    return tuple(
        float(evaluator.eval({
            "y_true": labels_cpu[split_idx[name]],
            "y_pred": logits_cpu[split_idx[name]],
        })["rocauc"])
        for name in names
    )


def main():
    parser = argparse.ArgumentParser(
        description="Exact-paper MGHA for ogbn-proteins"
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(__file__).resolve().parent / "dataset",
        help="OGB 数据根目录；默认 proteins.py 同级的 dataset 文件夹",
    )
    parser.add_argument("--cache-dir", type=Path, default=Path("mgha_cache_exact"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--eval-steps", type=int, default=5)
    parser.add_argument("--log-steps", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--hidden-channels", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--gate-dim", type=int, default=128)
    parser.add_argument("--attn-dropout", type=float, default=0.1)
    parser.add_argument("--ff-dropout", type=float, default=0.2)
    parser.add_argument(
        "--num_centroids_list", type=int, nargs="+",
        default=[32, 8, 2],
        metavar="K",
        help="递归层级社区数，例如两层: 32 8，三层: 32 8 2；"
             "各级在上一层超级图上执行 METIS",
    )
    parser.add_argument("--max-dist", type=int, default=3)
    parser.add_argument(
        "--rebuild-cache", action="store_true",
        help="Recompute METIS partitions and exact distances, overwriting caches",
    )
    parser.add_argument("--attn-chunk-size", type=int, default=512)
    parser.add_argument(
        "--no-checkpoint-attention", dest="checkpoint_attention",
        action="store_false",
    )
    parser.add_argument(
        "--no-gcn", dest="use_gcn", action="store_false",
        help="Ablation ONLY: disables the paper's optional local branch",
    )
    parser.add_argument(
        "--amp", action="store_true",
        help="CUDA AMP; only floating-point roundoff changes",
    )
    args = parser.parse_args()

    try:
        num_centroids_list = validate_num_centroids_list(args.num_centroids_list)
    except ValueError as exc:
        parser.error(str(exc))
    if not 1 <= args.max_dist <= 254:
        parser.error("--max-dist must be within 1..254")
    if args.hidden_channels % args.num_heads:
        parser.error("--hidden-channels must be divisible by --num-heads")
    if (args.eval_steps < 1 or args.log_steps < 1
            or args.epochs < 1 or args.runs < 1):
        parser.error("epochs, runs, eval-steps and log-steps must be positive")
    if args.attn_chunk_size < 1:
        parser.error("--attn-chunk-size must be positive")

    set_seed(args.seed)
    device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    )
    use_amp = args.amp and device.type == "cuda"
    print(f"Device: {device}. Configuration: {args}", flush=True)

    data_root = args.data_root.expanduser().resolve()
    expected_dataset_dir = data_root / "ogbn_proteins"
    if not expected_dataset_dir.is_dir():
        raise FileNotFoundError(
            f"未找到本地数据集目录: {expected_dataset_dir}。"
            "请将已下载的 ogbn_proteins 文件夹放到 dataset 中，"
            "或通过 --data-root 指定 ogbn_proteins 的上一级目录。"
            "为避免重复下载，程序已在 OGB 初始化前停止。"
        )
    print(f"Using local OGB dataset: {expected_dataset_dir}", flush=True)
    dataset = PygNodePropPredDataset(
        name="ogbn-proteins", root=str(data_root),
        transform=T.ToSparseTensor(attr="edge_attr"),
    )
    data = dataset[0]
    if data.adj_t.storage.value() is None:
        raise RuntimeError(
            "Missing edge features: cannot construct proteins node features"
        )

    # OGB proteins: mean of original 8-D incident edge features, not labels.
    x_cpu = data.adj_t.mean(dim=1).float()
    rowptr, col, _ = data.adj_t.csr()
    if rowptr.device.type != "cpu" or col.device.type != "cpu":
        raise RuntimeError("Preprocessing requires original CPU CSR")
    labels_cpu = data.y.float().cpu()
    splits_cpu = {
        key: idx.long().cpu()
        for key, idx in dataset.get_idx_split().items()
    }
    n, feature_dim = x_cpu.shape
    num_tasks = labels_cpu.shape[1]
    print(
        f"Proteins: {n} nodes; {col.numel()} CSR entries; "
        f"{feature_dim} input dims; {num_tasks} tasks",
        flush=True,
    )

    levels_cpu = get_community_data(
        rowptr, col, num_centroids_list, args.max_dist, args.seed,
        args.cache_dir, rebuild_cache=args.rebuild_cache,
    )

    # GCN branch uses unweighted sparse topology. All edge attrs have
    # already been used to construct node features.
    data.adj_t.set_value_(None)
    x = x_cpu.to(device)
    adj_t = data.adj_t.to(device)
    levels = prepare_levels_on_device(levels_cpu, device)
    del levels_cpu, data, x_cpu, rowptr, col

    train_idx = splits_cpu["train"].to(device)
    train_labels = labels_cpu[splits_cpu["train"]].to(device)
    evaluator = Evaluator(name="ogbn-proteins")
    logger = Logger(args.runs, args)

    model = GlobalModel(
        in_channels=feature_dim,
        hidden_channels=args.hidden_channels,
        out_channels=num_tasks,
        num_layers=args.num_layers,
        dropout=args.dropout,
        num_heads=args.num_heads,
        num_levels=len(num_centroids_list),
        max_dist=args.max_dist,
        attn_dropout=args.attn_dropout,
        attn_chunk_size=args.attn_chunk_size,
        checkpoint_attention=args.checkpoint_attention,
        use_gcn=args.use_gcn,
        gate_dim=args.gate_dim,
        ff_dropout=args.ff_dropout,
    ).to(device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    for run in range(args.runs):
        set_seed(args.seed + run)
        model.reset_parameters()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        best_valid, best_epoch = float("-inf"), -1
        best_state, best_record = None, -1

        for epoch in range(1, args.epochs + 1):
            loss = train(
                model, x, adj_t, levels, train_idx, train_labels,
                optimizer, use_amp, scaler,
            )
            if epoch % args.eval_steps == 0 or epoch == args.epochs:
                # Log all three metrics at every evaluation epoch.
                # The test metric is reported only; model selection is based
                # exclusively on validation ROC-AUC below.
                train_auc, valid_auc, test_auc = evaluate(
                    model, x, adj_t, levels,
                    splits_cpu, labels_cpu, evaluator, use_amp,
                    names=("train", "valid", "test"),
                )
                logger.add_result(
                    run, (train_auc, valid_auc, test_auc)
                )
                if valid_auc > best_valid:
                    best_valid = valid_auc
                    best_epoch = epoch
                    best_record = len(logger.results[run]) - 1
                    best_state = {
                        key: val.detach().cpu().clone()
                        for key, val in model.state_dict().items()
                    }
                # Print every evaluation, even if --log-steps is larger.
                print(
                    f"Run {run + 1:02d} epoch {epoch:04d} "
                    f"loss {loss:.4f} train {100 * train_auc:.2f}% "
                    f"valid {100 * valid_auc:.2f}% "
                    f"test {100 * test_auc:.2f}%",
                    flush=True,
                )

        if best_state is None:
            raise RuntimeError("No valid validation checkpoint was obtained")
        model.load_state_dict(best_state)
        final_metrics = evaluate(
            model, x, adj_t, levels, splits_cpu, labels_cpu,
            evaluator, use_amp, names=("train", "valid", "test"),
        )
        logger.results[run][best_record] = final_metrics
        print(f"Selected epoch: {best_epoch}, by validation ROC-AUC")
        logger.print_statistics(run)
    logger.print_statistics()


if __name__ == "__main__":
    main()

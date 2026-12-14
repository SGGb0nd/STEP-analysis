"""Brain MicroArchitecture (MA) analysis, cross-dataset WL graph-kernel transfer,
and publication-grade visualization toolkit for STEP tutorials.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import anndata as ad
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
import seaborn as sns
from grakel import VertexHistogram, WeisfeilerLehman
from matplotlib.lines import Line2D
from scipy.spatial import KDTree
from scipy.spatial.distance import pdist, squareform
from scipy.stats import fisher_exact, mannwhitneyu, norm, pearsonr, spearmanr
from sklearn.cluster import SpectralClustering
from sklearn.metrics import roc_auc_score
from statsmodels.stats.multitest import multipletests



# ---------------------------------------------------------------------------
# Color palettes & style helpers
# ---------------------------------------------------------------------------
MA_PALETTE = [
    "#E64B35",  # MA 1 - vermilion
    "#3C5488",  # MA 2 - deep blue
    "#00A087",  # MA 3 - teal
    "#F39B7F",  # MA 4 - salmon/amber
    "#8491B4",  # MA 5 - slate violet
    "#91D1C2",  # MA 6 - mint
    "#DC0000",  # MA 7
    "#7E6148",  # MA 8
]


def set_pub_style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "figure.dpi": 130,
            "savefig.dpi": 220,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def get_cell_type_palette(cell_types: Sequence[str]) -> Dict[str, tuple]:
    cts = sorted(set(str(c) for c in cell_types))
    base = list(sns.color_palette("tab20", 20)) + list(sns.color_palette("Set3", 12))
    return {ct: base[i % len(base)] for i, ct in enumerate(cts)}


# ---------------------------------------------------------------------------
# 1. STEP dual embedding & spatial coherence
# ---------------------------------------------------------------------------
def compute_cosine_coherence(z_nograph: np.ndarray, z_graph: np.ndarray) -> np.ndarray:
    a = np.asarray(z_nograph, dtype=np.float32)
    b = np.asarray(z_graph, dtype=np.float32)
    num = np.sum(a * b, axis=1)
    den = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-12
    return (num / den).astype(np.float32)


def run_step_dual_embedding(
    adata: ad.AnnData,
    batch_key: Optional[str] = None,
    layer_key: Optional[str] = None,
    n_modules: int = 20,
    hidden_dim: int = 64,
    module_dim: int = 30,
    beta: float = 0.01,
    n_iterations: int = 800,
    sample_rate: int = 2048,
    max_neighbors: int = 11,
    edge_clip: Optional[str] = None,
    log_transformed: bool = False,
    n_top_genes: Optional[int] = None,
    seed: int = 42,
    cache_path: Optional[str] = None,
) -> ad.AnnData:
    """Train STEP stModel on GPU and attach X_unsmoothed, X_smoothed, spatial_coherence."""
    import os
    import torch
    from step import stModel

    if cache_path and os.path.exists(cache_path):
        print(f"[cache] Loading cached STEP embeddings from {cache_path}")
        return ad.read_h5ad(cache_path)

    torch.manual_seed(seed)
    np.random.seed(seed)

    ad_work = adata.copy()
    if batch_key is not None:
        ad_work.obs[batch_key] = ad_work.obs[batch_key].astype(str).astype("category")
        if ad_work.obs[batch_key].nunique() == 1:
            use_batch = None
        else:
            use_batch = batch_key
    else:
        use_batch = None

    # Ensure array_row / array_col exist for StDataset
    if "spatial" not in ad_work.obsm:
        raise ValueError("adata.obsm['spatial'] is required")
    ad_work.obs["array_row"] = np.asarray(ad_work.obsm["spatial"][:, 0], dtype=np.float32)
    ad_work.obs["array_col"] = np.asarray(ad_work.obsm["spatial"][:, 1], dtype=np.float32)

    geneset = list(ad_work.var_names) if (n_top_genes is None or n_top_genes >= ad_work.n_vars) else None

    model = stModel(
        adata=ad_work,
        batch_key=use_batch,
        layer_key=layer_key,
        geneset=geneset,
        n_top_genes=n_top_genes if geneset is None else ad_work.n_vars,
        n_modules=n_modules,
        hidden_dim=hidden_dim,
        module_dim=module_dim,
        beta=beta,
        max_neighbors=max_neighbors,
        edge_clip=edge_clip,
        log_transformed=log_transformed,
        variational=True,
        filtered=True,
        logarithm_first=False,
    )

    n_nodes = ad_work.n_obs
    sr = min(sample_rate, max(256, int(n_nodes * 0.5)))
    model.run(
        e2e=True,
        contrast=True,
        sampling="saint",
        n_iterations=n_iterations,
        sample_rate=sr,
        graph_batch_size=1,
        n_samples=1 if use_batch is not None else sr,
        beta=beta,
        lr=1e-3,
        key_added="X_smoothed",
        batch_inference=(n_nodes > 35000),
        inference_batch_size=512,
    )

    # Extract no-graph (cell-intrinsic) embedding and graph-aggregated embedding from model.adata
    torch.cuda.empty_cache()
    model.model.to(model._functional.device)
    with torch.no_grad():
        z_nograph = model.embed(as_numpy=True, batch_size=512)
    z_graph = model.adata.obsm["X_smoothed"]

    ad_out = model.adata.copy()
    ad_out.obsm["X_unsmoothed"] = np.asarray(z_nograph, dtype=np.float32)
    ad_out.obsm["X_smoothed"] = np.asarray(z_graph, dtype=np.float32)
    ad_out.obs["spatial_coherence"] = compute_cosine_coherence(z_nograph, z_graph)
    del model
    torch.cuda.empty_cache()
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        ad_out.write_h5ad(cache_path)
    return ad_out


# ---------------------------------------------------------------------------
# 2. Local physical niche graph construction
# ---------------------------------------------------------------------------
def estimate_median_nn_distance(
    coords: np.ndarray, batches: Optional[np.ndarray] = None, max_sample: int = 8000
) -> float:
    dists = []
    if batches is None:
        batches = np.zeros(len(coords), dtype=int)
    for b in pd.unique(batches):
        sub = coords[batches == b]
        if len(sub) < 10:
            continue
        if len(sub) > max_sample:
            rng = np.random.default_rng(42)
            sub = sub[rng.choice(len(sub), max_sample, replace=False)]
        d, _ = KDTree(sub).query(sub, k=2)
        dists.append(d[:, 1])
    return float(np.median(np.concatenate(dists)))


def build_niche_graphs(
    adata: ad.AnnData,
    label_col: str,
    batch_col: str,
    coherence_col: str = "spatial_coherence",
    quantile: float = 0.20,
    radius: Optional[float] = None,
    edge_threshold: Optional[float] = None,
    radius_nn_mult: float = 4.0,
    edge_nn_mult: float = 2.0,
    max_graphs: int = 2400,
    min_nodes: int = 6,
    min_edges: int = 6,
    max_nodes: int = 80,
    seed: int = 42,
) -> dict:
    """Build local spatial niche graphs around low-coherence focal cells."""
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=np.float64)
    batches = adata.obs[batch_col].astype(str).to_numpy()
    labels = adata.obs[label_col].astype(str).to_numpy()
    coherence = adata.obs[coherence_col].to_numpy(dtype=np.float64)
    obs_names = adata.obs_names.to_numpy()

    med_nn = estimate_median_nn_distance(coords, batches)
    if radius is None:
        radius = radius_nn_mult * med_nn
    if edge_threshold is None:
        edge_threshold = edge_nn_mult * med_nn

    # Select bottom quantile low-coherence focal cells per batch so all slices are balanced
    cand_indices = []
    rng = np.random.default_rng(seed)
    unique_batches = list(pd.unique(batches))
    per_batch_cap = max(200, int(np.ceil(max_graphs / max(1, len(unique_batches)))))

    for b in unique_batches:
        b_idx = np.where(batches == b)[0]
        thresh = np.quantile(coherence[b_idx], quantile)
        low_idx = b_idx[coherence[b_idx] <= thresh]
        if len(low_idx) > per_batch_cap * 2:
            low_idx = rng.choice(low_idx, size=per_batch_cap * 2, replace=False)
        cand_indices.append((b, b_idx, low_idx, float(thresh)))

    graphs: List[nx.Graph] = []
    center_pos: List[int] = []
    neighbor_pos: List[np.ndarray] = []
    graph_batches: List[str] = []

    for b, b_idx, low_idx, _ in cand_indices:
        b_coords = coords[b_idx]
        tree = KDTree(b_coords)
        q_coords = coords[low_idx]
        nbr_lists = tree.query_ball_point(q_coords, r=radius)

        kept_in_batch = 0
        # Shuffle order if subsampling to avoid spatial sweep bias
        order = rng.permutation(len(low_idx))
        for k in order:
            if kept_in_batch >= per_batch_cap:
                break
            c_global = int(low_idx[k])
            local_nbrs = np.asarray(nbr_lists[k], dtype=int)
            if len(local_nbrs) < min_nodes:
                continue
            if len(local_nbrs) > max_nodes:
                # Keep closest max_nodes neighbors to focal cell
                d_to_c = np.linalg.norm(b_coords[local_nbrs] - coords[c_global], axis=1)
                local_nbrs = local_nbrs[np.argsort(d_to_c)[:max_nodes]]

            g_nbrs = b_idx[local_nbrs]
            pts = coords[g_nbrs]
            dmat = squareform(pdist(pts))
            r_i, c_i = np.where((dmat <= edge_threshold) & (dmat > 0))
            m = r_i < c_i
            if int(m.sum()) < min_edges:
                continue

            G = nx.Graph()
            for loc_i, gi in enumerate(g_nbrs):
                G.add_node(
                    int(gi),
                    cell_type=labels[gi],
                    x=float(coords[gi, 0]),
                    y=float(coords[gi, 1]),
                    is_center=(int(gi) == c_global),
                )
            G.add_edges_from(zip(g_nbrs[r_i[m]].tolist(), g_nbrs[c_i[m]].tolist()))

            graphs.append(G)
            center_pos.append(c_global)
            neighbor_pos.append(g_nbrs)
            graph_batches.append(b)
            kept_in_batch += 1

    return {
        "graphs": graphs,
        "center_pos": np.asarray(center_pos, dtype=int),
        "center_names": obs_names[center_pos],
        "neighbor_pos": neighbor_pos,
        "batches": np.asarray(graph_batches),
        "radius": float(radius),
        "edge_threshold": float(edge_threshold),
        "median_nn": float(med_nn),
        "label_col": label_col,
        "batch_col": batch_col,
    }


def nx_to_grakel(graphs: Sequence[nx.Graph]) -> list:
    out = []
    for G in graphs:
        edges = list(G.edges())
        node_labels = {n: G.nodes[n]["cell_type"] for n in G.nodes()}
        out.append((edges, node_labels))
    return out


# ---------------------------------------------------------------------------
# 3. WL Graph Kernel MA discovery (Dataset A) & Cross-Dataset Transfer (A -> B)
# ---------------------------------------------------------------------------
def fit_wl_ma_discovery(
    niche_A: dict,
    n_clusters: int = 5,
    n_iter: int = 3,
    random_state: int = 42,
) -> dict:
    """Fit WL graph kernel on Dataset A niche graphs and discover recurring MAs."""
    gk_A = nx_to_grakel(niche_A["graphs"])
    wl = WeisfeilerLehman(n_iter=n_iter, base_graph_kernel=VertexHistogram, normalize=True)
    K_AA = wl.fit_transform(gk_A)
    K_AA = np.nan_to_num(K_AA, nan=0.0, posinf=1.0, neginf=0.0)
    K_AA = np.clip(0.5 * (K_AA + K_AA.T), 0.0, 1.0)

    sc_model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="precomputed",
        random_state=random_state,
        assign_labels="kmeans",
    )
    raw_labels = sc_model.fit_predict(K_AA)

    # Re-order MA IDs 1..K by descending cluster size for clean readability
    counts = pd.Series(raw_labels).value_counts()
    order_map = {old: new_idx for new_idx, old in enumerate(counts.index)}
    clusters = np.array([order_map[c] for c in raw_labels], dtype=int)

    # Compute intra-cluster prototype scores (each graph's mean WL similarity to its own MA)
    intra_sim = np.zeros(len(clusters), dtype=np.float32)
    for c in range(n_clusters):
        idx = np.where(clusters == c)[0]
        if len(idx) > 1:
            subK = K_AA[np.ix_(idx, idx)]
            intra_sim[idx] = (subK.sum(axis=1) - np.diag(subK)) / (len(idx) - 1)
        elif len(idx) == 1:
            intra_sim[idx] = 1.0

    return {
        "wl": wl,
        "K_AA": K_AA.astype(np.float32),
        "clusters": clusters,
        "n_clusters": n_clusters,
        "intra_sim": intra_sim,
    }


def transfer_wl_to_target(
    wl_discovery: dict,
    niche_B: dict,
    top_k: int = 25,
    seed: int = 42,
    n_null_perms: int = 10,
    q_cutoff: float = 0.95,
) -> dict:
    """Project Dataset B candidate graphs into Dataset A's fitted WL graph-kernel space
    and evaluate reproducibility & per-MA specificity against a multi-permutation
    topology-preserving node-label permutation null.
    """
    wl = wl_discovery["wl"]
    clusters_A = wl_discovery["clusters"]
    n_clusters = wl_discovery["n_clusters"]

    gk_B = nx_to_grakel(niche_B["graphs"])
    K_BA = wl.transform(gk_B)
    K_BA = np.nan_to_num(K_BA, nan=0.0, posinf=1.0, neginf=0.0)
    K_BA = np.clip(K_BA, 0.0, 1.0).astype(np.float32)

    # Score each Dataset B graph against each Dataset A MA using top-k mean WL similarity
    n_B = K_BA.shape[0]
    scores_topk = np.zeros((n_B, n_clusters), dtype=np.float32)
    scores_mean = np.zeros((n_B, n_clusters), dtype=np.float32)
    best_template_idx = np.zeros(n_B, dtype=int)
    idx_by_c = [np.where(clusters_A == c)[0] for c in range(n_clusters)]

    for c in range(n_clusters):
        idx_c = idx_by_c[c]
        sub = K_BA[:, idx_c]
        scores_mean[:, c] = sub.mean(axis=1)
        k_use = min(top_k, sub.shape[1])
        if k_use < sub.shape[1]:
            part = np.partition(sub, -k_use, axis=1)[:, -k_use:]
            scores_topk[:, c] = part.mean(axis=1)
        else:
            scores_topk[:, c] = sub.mean(axis=1)

    pred_clusters = np.argmax(scores_topk, axis=1)
    best_sim = scores_topk[np.arange(n_B), pred_clusters]
    sorted_scores = np.sort(scores_topk, axis=1)
    sim_margin = sorted_scores[:, -1] - sorted_scores[:, -2] if n_clusters > 1 else best_sim

    for j in range(n_B):
        c = pred_clusters[j]
        idx_c = idx_by_c[c]
        best_template_idx[j] = idx_c[int(np.argmax(K_BA[j, idx_c]))]

    # Multi-permutation topology-preserving null: preserve exact edges of every Dataset B graph,
    # shuffle cell-type labels globally across nodes in Dataset B
    rng = np.random.default_rng(seed)
    all_labels_B = [
        G.nodes[n]["cell_type"] for G in niche_B["graphs"] for n in G.nodes()
    ]
    graph_nodes_edges = [(list(G.nodes()), list(G.edges())) for G in niche_B["graphs"]]

    null_scores_perms = []
    null_best_perms = []
    for _ in range(max(1, int(n_null_perms))):
        perm_labels = rng.permutation(all_labels_B)
        gk_B_null = []
        cursor = 0
        for nodes, edges in graph_nodes_edges:
            n_n = len(nodes)
            lbl_map = dict(zip(nodes, perm_labels[cursor : cursor + n_n]))
            cursor += n_n
            gk_B_null.append((edges, lbl_map))

        K_BA_null = wl.transform(gk_B_null)
        K_BA_null = np.nan_to_num(K_BA_null, nan=0.0, posinf=1.0, neginf=0.0).astype(np.float32)
        ns = np.zeros((n_B, n_clusters), dtype=np.float32)
        for c in range(n_clusters):
            idx_c = idx_by_c[c]
            sub = K_BA_null[:, idx_c]
            k_use = min(top_k, sub.shape[1])
            if k_use < sub.shape[1]:
                ns[:, c] = np.partition(sub, -k_use, axis=1)[:, -k_use:].mean(axis=1)
            else:
                ns[:, c] = sub.mean(axis=1)
        null_scores_perms.append(ns)
        null_best_perms.append(ns.max(axis=1))

    null_scores_all = np.vstack(null_scores_perms)  # (n_null_perms * n_B, n_clusters)
    null_best_all = np.concatenate(null_best_perms)  # (n_null_perms * n_B,)
    null_best_sim = null_best_perms[0]  # length n_B for exact 1-to-1 KDE & overall AUROC

    # Null-calibrated specificity cutoffs (global & per-MA)
    global_null_q95 = float(np.quantile(null_best_all, q_cutoff))
    null_median_per_ma = np.median(null_scores_all, axis=0).astype(np.float32)
    null_mean_per_ma = np.mean(null_scores_all, axis=0).astype(np.float32)
    null_std_per_ma = np.maximum(np.std(null_scores_all, axis=0), 1e-6).astype(np.float32)
    null_q95_per_ma = np.quantile(null_scores_all, q_cutoff, axis=0).astype(np.float32)

    perm_z = np.zeros(n_B, dtype=np.float32)
    passes_ma_q95 = np.zeros(n_B, dtype=bool)
    for j in range(n_B):
        c = pred_clusters[j]
        perm_z[j] = (scores_topk[j, c] - null_mean_per_ma[c]) / null_std_per_ma[c]
        passes_ma_q95[j] = scores_topk[j, c] >= null_q95_per_ma[c]
    passes_global_q95 = best_sim >= global_null_q95

    mwu = mannwhitneyu(best_sim, null_best_sim, alternative="greater")
    y_true = np.concatenate([np.ones(n_B), np.zeros(n_B)])
    y_score = np.concatenate([best_sim, null_best_sim])
    auroc = float(roc_auc_score(y_true, y_score))

    return {
        "K_BA": K_BA,
        "scores_topk": scores_topk,
        "scores_mean": scores_mean,
        "pred_clusters": pred_clusters,
        "best_sim": best_sim,
        "sim_margin": sim_margin,
        "best_template_idx": best_template_idx,
        "null_best_sim": null_best_sim,
        "null_best_all": null_best_all,
        "null_scores_all": null_scores_all,
        "global_null_q95": global_null_q95,
        "null_median_per_ma": null_median_per_ma,
        "null_mean_per_ma": null_mean_per_ma,
        "null_std_per_ma": null_std_per_ma,
        "null_q95_per_ma": null_q95_per_ma,
        "perm_z": perm_z,
        "passes_ma_q95": passes_ma_q95,
        "passes_global_q95": passes_global_q95,
        "q_cutoff": float(q_cutoff),
        "n_null_perms": int(n_null_perms),
        "mwu_pvalue": float(mwu.pvalue),
        "auroc": auroc,
        "real_median_sim": float(np.median(best_sim)),
        "null_median_sim": float(np.median(null_best_sim)),
    }


# ---------------------------------------------------------------------------
# 4. Quantitative summaries (composition, edges, regions, DEGs)
# ---------------------------------------------------------------------------
def compute_ma_composition_and_edges(
    adata: ad.AnnData, niche: dict, clusters: np.ndarray, n_clusters: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return (neighbor_comp_df, focal_enrichment_df, edge_freq_df)."""
    label_col = niche["label_col"]
    labels = adata.obs[label_col].astype(str).to_numpy()
    all_cts = sorted(pd.unique(labels))
    bg_freq = pd.Series(labels).value_counts(normalize=True).reindex(all_cts, fill_value=0.0)

    comp_rows = {}
    focal_log2fc = {}
    edge_rows = {}

    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        m_idx = np.where(clusters == c)[0]
        if len(m_idx) == 0:
            comp_rows[ma_name] = pd.Series(0.0, index=all_cts)
            focal_log2fc[ma_name] = pd.Series(0.0, index=all_cts)
            edge_rows[ma_name] = Counter()
            continue

        nbr_all = np.concatenate([niche["neighbor_pos"][i] for i in m_idx])
        comp_rows[ma_name] = pd.Series(labels[nbr_all]).value_counts(normalize=True).reindex(all_cts, fill_value=0.0)

        foc_all = niche["center_pos"][m_idx]
        foc_freq = pd.Series(labels[foc_all]).value_counts(normalize=True).reindex(all_cts, fill_value=0.0)
        focal_log2fc[ma_name] = np.log2((foc_freq + 1e-3) / (bg_freq + 1e-3))

        ec = Counter()
        total_e = 0
        for i in m_idx:
            G = niche["graphs"][i]
            for u, v in G.edges():
                pair = tuple(sorted((G.nodes[u]["cell_type"], G.nodes[v]["cell_type"])))
                ec[pair] += 1
                total_e += 1
        if total_e > 0:
            edge_rows[ma_name] = {k: v / total_e for k, v in ec.items()}
        else:
            edge_rows[ma_name] = {}

    comp_df = pd.DataFrame(comp_rows).T
    focal_df = pd.DataFrame(focal_log2fc).T
    all_pairs = sorted({p for d in edge_rows.values() for p in d.keys()})
    edge_df = pd.DataFrame(
        {ma: [edge_rows[ma].get(p, 0.0) for p in all_pairs] for ma in edge_rows},
        index=[f"{a}--{b}" for a, b in all_pairs],
    ).T
    return comp_df, focal_df, edge_df


def compute_ma_molecular_degs(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    layer_key: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute per-MA gene log2FC, BH-FDR p-values, and mean log1p expression."""
    # Prepare log1p expression matrix for all cells
    X_raw = adata.layers[layer_key] if (layer_key and layer_key in adata.layers) else adata.X
    if sp.issparse(X_raw):
        X = X_raw.astype(np.float32).copy()
        if X.max() > 25.0:
            # Normalize per cell + log1p
            row_sums = np.asarray(X.sum(axis=1)).ravel()
            scale = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1e-8), 0.0)
            X = sp.diags(scale) @ X
            X.data = np.log1p(X.data)
    else:
        X = np.asarray(X_raw, dtype=np.float32).copy()
        if X.max() > 25.0:
            row_sums = X.sum(axis=1, keepdims=True)
            X = np.log1p(X / np.maximum(row_sums, 1e-8) * 1e4)

    genes = list(adata.var_names)
    # Assign each niche member cell (unique per MA) to its MA
    ma_cell_sets = {}
    all_ma_cells = set()
    for c in range(n_clusters):
        m_idx = np.where(clusters == c)[0]
        if len(m_idx) == 0:
            ma_cell_sets[c] = np.array([], dtype=int)
        else:
            cells = np.unique(np.concatenate([niche["neighbor_pos"][i] for i in m_idx]))
            ma_cell_sets[c] = cells
            all_ma_cells.update(cells.tolist())
    all_ma_cells = np.array(sorted(all_ma_cells), dtype=int)

    mean_expr = {}
    frac_expr = {}
    log2fc = {}
    deg_records = []

    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        idx_in = ma_cell_sets[c]
        if len(idx_in) < 15:
            mean_expr[ma_name] = np.zeros(len(genes))
            frac_expr[ma_name] = np.zeros(len(genes))
            log2fc[ma_name] = np.zeros(len(genes))
            continue
        in_mask = np.zeros(adata.n_obs, dtype=bool)
        in_mask[idx_in] = True
        idx_out = all_ma_cells[~in_mask[all_ma_cells]]
        if len(idx_out) < 15:
            idx_out = np.where(~in_mask)[0]

        Xin = X[idx_in].toarray() if sp.issparse(X) else X[idx_in]
        Xout = X[idx_out].toarray() if sp.issparse(X) else X[idx_out]

        m_in = Xin.mean(axis=0)
        m_out = Xout.mean(axis=0)
        f_in = (Xin > 0).mean(axis=0)
        lfc = (m_in - m_out) / np.log(2.0)

        mean_expr[ma_name] = m_in
        frac_expr[ma_name] = f_in
        log2fc[ma_name] = lfc

        # Fast Welch / Mann-Whitney on top candidates (and exact vectorised t-stat)
        v_in = Xin.var(axis=0) / max(1, len(idx_in))
        v_out = Xout.var(axis=0) / max(1, len(idx_out))
        t_stat = (m_in - m_out) / np.sqrt(v_in + v_out + 1e-8)
        from scipy.stats import norm

        pvals = 2.0 * norm.sf(np.abs(t_stat))
        _, qvals, _, _ = multipletests(pvals, method="fdr_bh")
        for g_i, g in enumerate(genes):
            deg_records.append(
                {
                    "MA": ma_name,
                    "gene": g,
                    "mean_expr": float(m_in[g_i]),
                    "frac_expr": float(f_in[g_i]),
                    "log2fc": float(lfc[g_i]),
                    "z_stat": float(t_stat[g_i]),
                    "pval": float(pvals[g_i]),
                    "fdr": float(qvals[g_i]),
                }
            )

    mean_df = pd.DataFrame(mean_expr, index=genes).T
    lfc_df = pd.DataFrame(log2fc, index=genes).T
    deg_df = pd.DataFrame(deg_records)
    return deg_df, mean_df, lfc_df


# ---------------------------------------------------------------------------
# 5. Publication Visualizations
# ---------------------------------------------------------------------------
def plot_macro_spatial_overview(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    ct_palette: Dict[str, tuple],
    title_prefix: str = "",
    region_col: Optional[str] = None,
    slice_to_show: Optional[str] = None,
    save_path: Optional[str] = None,
):
    """4-panel macro overview: Cell types | Spatial coherence | MA spatial locations | Region enrichment."""
    set_pub_style()
    batch_col = niche["batch_col"]
    label_col = niche["label_col"]
    batches = adata.obs[batch_col].astype(str).to_numpy()
    if slice_to_show is None:
        # Pick batch with most MA centers
        slice_to_show = pd.Series(niche["batches"]).value_counts().index[0]

    mask_s = batches == str(slice_to_show)
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)
    c_s = coords[mask_s]
    ct_s = adata.obs[label_col].astype(str).to_numpy()[mask_s]
    coh_s = adata.obs["spatial_coherence"].to_numpy()[mask_s]

    n_cols = 4 if (region_col and region_col in adata.obs.columns) else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.8), constrained_layout=True)

    # Panel A: Cell types
    ax = axes[0]
    top_cts = pd.Series(ct_s).value_counts().head(10).index.tolist()
    colors_ct = [ct_palette.get(ct, (0.7, 0.7, 0.7)) for ct in ct_s]
    ax.scatter(c_s[:, 0], c_s[:, 1], c=colors_ct, s=1.8, alpha=0.85, linewidths=0, rasterized=True)
    ax.set_title(f"{title_prefix}Cell Types ({slice_to_show})")
    ax.set_aspect("equal")
    ax.axis("off")
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ct_palette[ct], markersize=5, label=ct[:20])
        for ct in top_cts
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.88, fontsize=6.8, ncol=2)

    # Panel B: STEP Spatial Coherence
    ax = axes[1]
    order = np.argsort(coh_s)[::-1]  # draw low-coherence spots on top
    vmin, vmax = np.quantile(coh_s, [0.02, 0.98])
    sc_plot = ax.scatter(
        c_s[order, 0], c_s[order, 1], c=coh_s[order], cmap="magma", vmin=vmin, vmax=vmax,
        s=2.0, alpha=0.9, linewidths=0, rasterized=True
    )
    ax.set_title("STEP Spatial Coherence")
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(sc_plot, ax=ax, fraction=0.042, pad=0.02)
    cb.set_label("Cosine coherence", fontsize=8.5)

    # Panel C: Macro MA Spatial Locations
    ax = axes[2]
    ax.scatter(c_s[:, 0], c_s[:, 1], c="#E4E7EC", s=1.2, alpha=0.55, linewidths=0, rasterized=True)
    m_slice = niche["batches"] == str(slice_to_show)
    ma_handles = []
    for c in range(n_clusters):
        sel = np.where(m_slice & (clusters == c))[0]
        if len(sel) == 0:
            continue
        pts = coords[niche["center_pos"][sel]]
        ax.scatter(
            pts[:, 0], pts[:, 1], c=MA_PALETTE[c % len(MA_PALETTE)],
            s=10, alpha=0.88, edgecolors="white", linewidths=0.25, rasterized=True
        )
        ma_handles.append(
            Line2D([0], [0], marker="o", color="w", markerfacecolor=MA_PALETTE[c % len(MA_PALETTE)],
                   markersize=6, label=f"MA {c+1} (n={len(sel)})")
        )
    ax.set_title("Discovered MA Spatial Positions")
    ax.set_aspect("equal")
    ax.axis("off")
    ax.legend(handles=ma_handles, loc="lower left", frameon=True, framealpha=0.9, fontsize=7.5)

    # Panel D: Anatomical Region Enrichment Heatmap
    if n_cols == 4:
        ax = axes[3]
        reg_all = adata.obs[region_col].astype(str).to_numpy()
        valid_regs = [r for r in pd.Series(reg_all).value_counts().head(10).index if r not in ("nan", "None", "unassigned", "Unannotated")]
        bg_r = pd.Series(reg_all).value_counts(normalize=True).reindex(valid_regs, fill_value=1e-4)
        mat = np.zeros((n_clusters, len(valid_regs)))
        for c in range(n_clusters):
            sel = np.where(clusters == c)[0]
            if len(sel) == 0:
                continue
            r_c = pd.Series(reg_all[niche["center_pos"][sel]]).value_counts(normalize=True).reindex(valid_regs, fill_value=0.0)
            mat[c] = np.log2((r_c + 1e-3) / (bg_r + 1e-3))
        df_r = pd.DataFrame(mat, index=[f"MA {i+1}" for i in range(n_clusters)], columns=[r[:16] for r in valid_regs])
        sns.heatmap(
            df_r, ax=ax, cmap="RdBu_r", center=0.0, vmin=-2.5, vmax=2.5,
            annot=True, fmt=".1f", annot_kws={"size": 7.2}, linewidths=0.4,
            cbar_kws={"label": "log2 enrichment vs tissue"}
        )
        ax.set_title(f"Anatomical Localization ({region_col[:18]})")
        ax.tick_params(axis="x", rotation=40)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_ma_structure_summary(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    ct_palette: Dict[str, tuple],
    title_prefix: str = "",
    save_path: Optional[str] = None,
):
    """Top: Circular average MA interaction graphs; Bottom: Composition + Focal-cell enrichment."""
    set_pub_style()
    comp_df, focal_df, edge_df = compute_ma_composition_and_edges(adata, niche, clusters, n_clusters)

    # Select top-12 most prevalent cell types across MAs for crystal-clear circular layouts
    top_cts = comp_df.mean(axis=0).sort_values(ascending=False).head(12).index.tolist()
    angles = np.linspace(0, 2 * np.pi, len(top_cts), endpoint=False)
    pos = {ct: (np.cos(a), np.sin(a)) for ct, a in zip(top_cts, angles)}

    fig = plt.figure(figsize=(3.8 * n_clusters, 8.8), constrained_layout=True)
    outer_gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.0], hspace=0.12)
    top_gs = outer_gs[0].subgridspec(1, n_clusters, wspace=0.06)
    bot_gs = outer_gs[1].subgridspec(1, 2, wspace=0.14)

    for c in range(n_clusters):
        ax = fig.add_subplot(top_gs[0, c])
        ma_name = f"MA {c + 1}"
        n_m = int((clusters == c).sum())
        ax.set_title(f"{title_prefix}{ma_name}\n(n={n_m} graphs)", color=MA_PALETTE[c % len(MA_PALETTE)])

        # Draw edges among top_cts
        e_series = edge_df.loc[ma_name]
        # Filter to pairs within top_cts and top 18 strongest contacts
        pair_weights = []
        for k_str, w in e_series.items():
            if w <= 0:
                continue
            a_ct, b_ct = k_str.split("--")
            if a_ct in pos and b_ct in pos and a_ct != b_ct:
                pair_weights.append((a_ct, b_ct, w))
        pair_weights.sort(key=lambda x: x[2], reverse=True)
        pair_weights = pair_weights[:18]
        max_w = max([w for _, _, w in pair_weights], default=1e-6)

        for a_ct, b_ct, w in pair_weights:
            lw = 0.6 + 4.2 * (w / max_w)
            alpha = 0.25 + 0.65 * (w / max_w)
            patch = patches.FancyArrowPatch(
                pos[a_ct], pos[b_ct],
                connectionstyle="arc3,rad=0.18",
                arrowstyle="-",
                linewidth=lw,
                alpha=alpha,
                color=MA_PALETTE[c % len(MA_PALETTE)],
                zorder=1,
            )
            ax.add_patch(patch)

        # Draw nodes
        freqs = comp_df.loc[ma_name, top_cts]
        max_f = max(float(freqs.max()), 1e-6)
        for ct in top_cts:
            x, y = pos[ct]
            sz = 45 + 380 * (freqs[ct] / max_f)
            ax.scatter(x, y, s=sz, color=ct_palette[ct], edgecolors="#222222", linewidths=0.8, zorder=3)
            # Radial label outside circle
            lx, ly = 1.24 * x, 1.24 * y
            ha = "left" if x > 0.15 else ("right" if x < -0.15 else "center")
            va = "bottom" if y > 0.15 else ("top" if y < -0.15 else "center")
            ax.text(lx, ly, ct[:14], fontsize=6.8, ha=ha, va=va, zorder=4)

        ax.set_xlim(-1.68, 1.68)
        ax.set_ylim(-1.55, 1.55)
        ax.set_aspect("equal")
        ax.axis("off")

    # Bottom-left: Neighbor cell-type composition (%)
    ax_comp = fig.add_subplot(bot_gs[0, 0])
    sns.heatmap(
        comp_df[top_cts] * 100.0, ax=ax_comp, cmap="YlGnBu", annot=True, fmt=".1f",
        annot_kws={"size": 7.2}, linewidths=0.4, cbar_kws={"label": "Mean niche composition (%)"}
    )
    ax_comp.set_title("MA Neighborhood Cell-Type Composition (%)")
    ax_comp.tick_params(axis="x", rotation=40)

    # Bottom-right: Focal-cell log2 fold-enrichment
    ax_foc = fig.add_subplot(bot_gs[0, 1])
    sns.heatmap(
        focal_df[top_cts], ax=ax_foc, cmap="RdBu_r", center=0.0, vmin=-2.5, vmax=2.5,
        annot=True, fmt=".1f", annot_kws={"size": 7.2}, linewidths=0.4,
        cbar_kws={"label": "Focal-cell log2 enrichment"}
    )
    ax_foc.set_title("Low-Coherence Focal Anchor Enrichment (log2FC)")
    ax_foc.tick_params(axis="x", rotation=40)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, comp_df, focal_df, edge_df


def _draw_single_physical_niche(
    ax: plt.Axes,
    G: nx.Graph,
    ct_palette: Dict[str, tuple],
    ma_color: str,
    title: str,
    unit_label: str = "units",
):
    """Plot a single physical local MA graph in actual tissue (x, y) coordinates."""
    xs = np.array([G.nodes[n]["x"] for n in G.nodes()])
    ys = np.array([G.nodes[n]["y"] for n in G.nodes()])
    cx = float(np.mean([G.nodes[n]["x"] for n in G.nodes() if G.nodes[n].get("is_center")]))
    cy = float(np.mean([G.nodes[n]["y"] for n in G.nodes() if G.nodes[n].get("is_center")]))

    # Center coordinates around focal cell for crisp physical scale reading
    rx = xs - cx
    ry = ys - cy
    node_pos = {n: (G.nodes[n]["x"] - cx, G.nodes[n]["y"] - cy) for n in G.nodes()}

    # Draw physical spatial edges
    for u, v in G.edges():
        x0, y0 = node_pos[u]
        x1, y1 = node_pos[v]
        ax.plot([x0, x1], [y0, y1], color="#98A2B3", lw=0.75, alpha=0.55, zorder=1)

    # Draw neighbor cells
    for n in G.nodes():
        px, py = node_pos[n]
        ct = G.nodes[n]["cell_type"]
        if G.nodes[n].get("is_center"):
            ax.scatter(
                px, py, s=135, marker="*", color=ct_palette.get(ct, ma_color),
                edgecolors="#111111", linewidths=1.1, zorder=5
            )
        else:
            ax.scatter(
                px, py, s=42, marker="o", color=ct_palette.get(ct, "#666666"),
                edgecolors="#222222", linewidths=0.45, alpha=0.92, zorder=3
            )

    # Subtle outer radius ring
    rad = float(np.max(np.sqrt(rx**2 + ry**2))) * 1.08 + 1e-6
    circ = plt.Circle((0, 0), rad, fill=False, edgecolor=ma_color, linestyle="--", linewidth=1.1, alpha=0.7)
    ax.add_patch(circ)
    ax.set_xlim(-rad * 1.15, rad * 1.15)
    ax.set_ylim(-rad * 1.15, rad * 1.15)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=8.5, color="#1D2939")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp_name in ("left", "bottom", "top", "right"):
        ax.spines[sp_name].set_visible(True)
        ax.spines[sp_name].set_color("#D0D5DD")
        ax.spines[sp_name].set_linewidth(0.7)

    # Scale bar
    sb_len = rad * 0.6
    sb_txt = f"{sb_len:.1f} {unit_label}" if sb_len < 10 else f"{sb_len:.0f} {unit_label}"
    ax.plot([-rad * 0.95, -rad * 0.95 + sb_len], [-rad * 1.02, -rad * 1.02], color="#111111", lw=1.8)
    ax.text(-rad * 0.95 + sb_len / 2, -rad * 0.95, sb_txt, fontsize=6.5, ha="center", va="bottom")


def plot_paired_physical_niches(
    niche_A: dict,
    wl_disc: dict,
    niche_B: dict,
    transfer: dict,
    ct_palette: Dict[str, tuple],
    name_A: str = "Dataset A",
    name_B: str = "Dataset B",
    unit_A: str = "um",
    unit_B: str = "um",
    save_path: Optional[str] = None,
):
    """Show actual zoomed physical spatial locations of cells & edges:
    2 exemplars from Dataset A paired side-by-side with their top WL-kernel matched exemplars in Dataset B!
    """
    set_pub_style()
    n_clusters = wl_disc["n_clusters"]
    clusters_A = wl_disc["clusters"]
    intra_A = wl_disc["intra_sim"]
    pred_B = transfer["pred_clusters"]
    sim_B = transfer["best_sim"]

    fig, axes = plt.subplots(n_clusters, 4, figsize=(13.6, 3.15 * n_clusters), constrained_layout=True)
    if n_clusters == 1:
        axes = axes[None, :]

    used_cts = set()
    for c in range(n_clusters):
        ma_col = MA_PALETTE[c % len(MA_PALETTE)]
        # Top 2 prototype exemplars from Dataset A
        idx_a = np.where(clusters_A == c)[0]
        top_a = idx_a[np.argsort(intra_A[idx_a])[::-1][:2]]
        # Top 2 WL-matched exemplars from Dataset B
        idx_b = np.where(pred_B == c)[0]
        top_b = idx_b[np.argsort(sim_B[idx_b])[::-1][:2]]

        for j in range(2):
            ax = axes[c, j]
            if j < len(top_a):
                G = niche_A["graphs"][top_a[j]]
                used_cts.update(G.nodes[n]["cell_type"] for n in G.nodes())
                _draw_single_physical_niche(
                    ax, G, ct_palette, ma_col,
                    title=f"MA {c+1} | {name_A} #{j+1}\n(N={G.number_of_nodes()}, E={G.number_of_edges()})",
                    unit_label=unit_A,
                )
            else:
                ax.axis("off")

        for j in range(2):
            ax = axes[c, 2 + j]
            if j < len(top_b):
                gi = top_b[j]
                G = niche_B["graphs"][gi]
                used_cts.update(G.nodes[n]["cell_type"] for n in G.nodes())
                _draw_single_physical_niche(
                    ax, G, ct_palette, ma_col,
                    title=f"MA {c+1} | {name_B} match #{j+1}\n(WL={sim_B[gi]:.2f}, N={G.number_of_nodes()})",
                    unit_label=unit_B,
                )
            else:
                ax.axis("off")

        axes[c, 0].set_ylabel(f"MA {c+1}", fontsize=11, fontweight="bold", color=ma_col)

    # Shared cell-type legend at bottom
    sorted_cts = sorted(used_cts)[:16]
    handles = [
        Line2D([0], [0], marker="*", color="w", markerfacecolor="#444444", markeredgecolor="#111111", markersize=9, label="Focal low-coherence cell")
    ] + [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=ct_palette[ct], markeredgecolor="#222222", markersize=6.5, label=ct[:22])
        for ct in sorted_cts
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.025), ncol=min(6, len(handles)), frameon=True, fontsize=8.0)
    fig.suptitle(f"Physical Micro-Scale MA Spatial Locations: {name_A} Prototypes vs WL-Matched {name_B} Instances", fontsize=12.5, fontweight="bold", y=1.01)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_ma_molecular_features(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    deg_df: pd.DataFrame,
    mean_df: pd.DataFrame,
    layer_key: Optional[str] = None,
    slice_to_show: Optional[str] = None,
    top_n_genes: int = 5,
    title_prefix: str = "",
    save_path: Optional[str] = None,
):
    """Top: Z-scored MA marker gene heatmap; Bottom: Spatial expression maps of #1 marker per MA."""
    set_pub_style()
    selected_genes = []
    top1_per_ma = []
    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        sub = deg_df[(deg_df["MA"] == ma_name) & (deg_df["log2fc"] > 0)].sort_values(["z_stat", "log2fc"], ascending=False)
        picked = []
        for g in sub["gene"]:
            if g not in selected_genes:
                selected_genes.append(g)
                picked.append(g)
            if len(picked) >= top_n_genes:
                break
        top1_per_ma.append(picked[0] if picked else (sub["gene"].iloc[0] if len(sub) else adata.var_names[0]))

    z_mat = mean_df[selected_genes].copy()
    z_mat = (z_mat - z_mat.mean(axis=0)) / (z_mat.std(axis=0) + 1e-6)

    fig = plt.figure(figsize=(3.3 * n_clusters, 7.6), constrained_layout=True)
    gs = fig.add_gridspec(2, n_clusters, height_ratios=[1.05, 1.0])

    ax_hm = fig.add_subplot(gs[0, :])
    sns.heatmap(
        z_mat, ax=ax_hm, cmap="RdBu_r", center=0.0, vmin=-2.0, vmax=2.0,
        linewidths=0.35, cbar_kws={"label": "Row-wise Z-score (mean log1p expr)"}
    )
    ax_hm.set_title(f"{title_prefix}MA-Specific Molecular Signatures (Top {top_n_genes} DEGs per MA)")
    ax_hm.tick_params(axis="x", rotation=45, labelsize=8.0)

    # Bottom row: spatial expression maps of #1 marker per MA on representative slice
    batch_col = niche["batch_col"]
    if slice_to_show is None:
        slice_to_show = pd.Series(niche["batches"]).value_counts().index[0]
    mask_s = adata.obs[batch_col].astype(str).to_numpy() == str(slice_to_show)
    coords = np.asarray(adata.obsm["spatial"][:, :2], dtype=float)[mask_s]
    X_raw = adata.layers[layer_key] if (layer_key and layer_key in adata.layers) else adata.X
    X_s = X_raw[mask_s]

    for c, gene in enumerate(top1_per_ma):
        ax = fig.add_subplot(gs[1, c])
        g_idx = adata.var_names.get_loc(gene)
        vals = X_s[:, g_idx].toarray().ravel() if sp.issparse(X_s) else np.asarray(X_s[:, g_idx]).ravel()
        if vals.max() > 25.0:
            vals = np.log1p(vals)
        ord_i = np.argsort(vals)
        vmax = np.quantile(vals, 0.99) if np.quantile(vals, 0.99) > 0 else vals.max() + 1e-3
        sc_g = ax.scatter(coords[ord_i, 0], coords[ord_i, 1], c=vals[ord_i], cmap="viridis", vmin=0, vmax=vmax, s=2.2, linewidths=0, rasterized=True)
        ax.set_title(f"MA {c+1} Marker: {gene}", color=MA_PALETTE[c % len(MA_PALETTE)])
        ax.set_aspect("equal")
        ax.axis("off")
        fig.colorbar(sc_g, ax=ax, fraction=0.045, pad=0.02)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig, top1_per_ma


def plot_reproducibility_dashboard(
    adata_A: ad.AnnData,
    niche_A: dict,
    wl_disc: dict,
    adata_B: ad.AnnData,
    niche_B: dict,
    transfer: dict,
    comp_A: pd.DataFrame,
    edge_A: pd.DataFrame,
    lfc_A: pd.DataFrame,
    name_A: str = "Dataset A",
    name_B: str = "Dataset B",
    layer_B: Optional[str] = None,
    slice_A: Optional[str] = None,
    slice_B: Optional[str] = None,
    save_path: Optional[str] = None,
) -> Tuple[plt.Figure, dict]:
    """2x3 Cross-Dataset WL Graph-Kernel Reproducibility Dashboard."""
    set_pub_style()
    n_clusters = wl_disc["n_clusters"]
    clusters_A = wl_disc["clusters"]
    pred_B = transfer["pred_clusters"]

    comp_B, _, edge_B = compute_ma_composition_and_edges(adata_B, niche_B, pred_B, n_clusters)
    _, _, lfc_B = compute_ma_molecular_degs(adata_B, niche_B, pred_B, n_clusters, layer_key=layer_B)

    shared_cts = sorted(set(comp_A.columns) & set(comp_B.columns))
    shared_genes = sorted(set(lfc_A.columns) & set(lfc_B.columns))
    shared_edges = sorted(set(edge_A.columns) & set(edge_B.columns))

    # Composition correlation matrix (MA_A x MA_B)
    corr_comp = np.zeros((n_clusters, n_clusters))
    corr_mol = np.zeros((n_clusters, n_clusters))
    for i in range(n_clusters):
        for j in range(n_clusters):
            vA = comp_A.iloc[i][shared_cts].to_numpy(dtype=float)
            vB = comp_B.iloc[j][shared_cts].to_numpy(dtype=float)
            corr_comp[i, j] = pearsonr(vA, vB)[0] if (vA.std() > 0 and vB.std() > 0) else 0.0
            gA = lfc_A.iloc[i][shared_genes].to_numpy(dtype=float)
            gB = lfc_B.iloc[j][shared_genes].to_numpy(dtype=float)
            corr_mol[i, j] = pearsonr(gA, gB)[0] if (gA.std() > 0 and gB.std() > 0) else 0.0

    diag_comp = float(np.mean(np.diag(corr_comp)))
    off_comp = float(np.mean(corr_comp[~np.eye(n_clusters, dtype=bool)])) if n_clusters > 1 else 0.0
    diag_mol = float(np.mean(np.diag(corr_mol)))
    off_mol = float(np.mean(corr_mol[~np.eye(n_clusters, dtype=bool)])) if n_clusters > 1 else 0.0

    # Edge contact correlation across matched MAs
    ea_vec, eb_vec = [], []
    for c in range(n_clusters):
        if len(shared_edges) > 0:
            ea_vec.append(edge_A.iloc[c][shared_edges].to_numpy(dtype=float))
            eb_vec.append(edge_B.iloc[c][shared_edges].to_numpy(dtype=float))
    ea_flat = np.concatenate(ea_vec) if ea_vec else np.array([0.0, 1.0])
    eb_flat = np.concatenate(eb_vec) if eb_vec else np.array([0.0, 1.0])
    edge_r = float(pearsonr(ea_flat, eb_flat)[0]) if (ea_flat.std() > 0 and eb_flat.std() > 0) else 0.0
    edge_rho = float(spearmanr(ea_flat, eb_flat)[0]) if (ea_flat.std() > 0 and eb_flat.std() > 0) else 0.0

    fig, axes = plt.subplots(2, 3, figsize=(16.2, 9.6), constrained_layout=True)

    # (a) WL kernel similarity: Real vs Topology-Preserving Permutation Null
    ax = axes[0, 0]
    sns.kdeplot(transfer["best_sim"], ax=ax, fill=True, color="#00A087", lw=2.0, label=f"Real {name_B}→{name_A} (med={transfer['real_median_sim']:.3f})")
    sns.kdeplot(transfer["null_best_sim"], ax=ax, fill=True, color="#98A2B3", lw=1.8, linestyle="--", label=f"Permuted-label null (med={transfer['null_median_sim']:.3f})")
    ax.set_xlabel("Matched WL Graph-Kernel Similarity (top-k)")
    ax.set_ylabel("Density")
    ax.set_title(f"a. WL Kernel Transfer vs Null\n(AUROC = {transfer['auroc']:.3f}, MWU p = {transfer['mwu_pvalue']:.1e})")
    ax.legend(frameon=True, fontsize=8.0)

    # (b) Cross-dataset cell-type composition correlation matrix
    ax = axes[0, 1]
    ma_lbls = [f"MA {i+1}" for i in range(n_clusters)]
    sns.heatmap(
        pd.DataFrame(corr_comp, index=[f"{name_A} {m}" for m in ma_lbls], columns=[f"{name_B} {m}" for m in ma_lbls]),
        ax=ax, cmap="RdBu_r", center=0.0, vmin=-1, vmax=1, annot=True, fmt=".2f", linewidths=0.4,
        cbar_kws={"label": "Pearson r"}
    )
    ax.set_title(f"b. Structural Composition Concordance\n(diag r={diag_comp:.2f} vs off-diag {off_comp:.2f})")
    ax.tick_params(axis="x", rotation=35)

    # (c) Cross-dataset contact-edge frequency concordance
    ax = axes[0, 2]
    for c in range(n_clusters):
        if len(shared_edges) == 0:
            continue
        x_e = edge_A.iloc[c][shared_edges].to_numpy(dtype=float)
        y_e = edge_B.iloc[c][shared_edges].to_numpy(dtype=float)
        keep = (x_e > 0.005) | (y_e > 0.005)
        ax.scatter(x_e[keep], y_e[keep], s=22, alpha=0.78, color=MA_PALETTE[c % len(MA_PALETTE)], label=f"MA {c+1}")
    lim = max(float(ea_flat.max()), float(eb_flat.max()), 0.05) * 1.08
    ax.plot([0, lim], [0, lim], "k--", lw=1.0, alpha=0.6)
    ax.set_xlim(-0.005, lim)
    ax.set_ylim(-0.005, lim)
    ax.set_xlabel(f"{name_A} Cell-Pair Contact Frequency")
    ax.set_ylabel(f"{name_B} WL-Matched Contact Frequency")
    ax.set_title(f"c. Spatial Contact-Graph Concordance\n(Pearson r={edge_r:.3f}, Spearman ρ={edge_rho:.3f})")
    ax.legend(frameon=True, fontsize=7.8, ncol=2)

    # (d) Cross-dataset molecular DEG signature concordance
    ax = axes[1, 0]
    sns.heatmap(
        pd.DataFrame(corr_mol, index=[f"{name_A} {m}" for m in ma_lbls], columns=[f"{name_B} {m}" for m in ma_lbls]),
        ax=ax, cmap="RdBu_r", center=0.0, vmin=-1, vmax=1, annot=True, fmt=".2f", linewidths=0.4,
        cbar_kws={"label": f"log2FC Pearson r ({len(shared_genes)} genes)"}
    )
    ax.set_title(f"d. Molecular Signature Concordance\n(diag r={diag_mol:.2f} vs off-diag {off_mol:.2f})")
    ax.tick_params(axis="x", rotation=35)

    # (e) Dataset A Macro Spatial Locations
    if slice_A is None:
        slice_A = pd.Series(niche_A["batches"]).value_counts().index[0]
    if slice_B is None:
        slice_B = pd.Series(niche_B["batches"]).value_counts().index[0]

    for ax, ad_cur, ni_cur, cl_cur, sl_cur, label_str in [
        (axes[1, 1], adata_A, niche_A, clusters_A, slice_A, f"e. {name_A} Discovered MAs ({slice_A})"),
        (axes[1, 2], adata_B, niche_B, pred_B, slice_B, f"f. {name_B} WL-Matched MAs ({slice_B})"),
    ]:
        b_arr = ad_cur.obs[ni_cur["batch_col"]].astype(str).to_numpy()
        coords = np.asarray(ad_cur.obsm["spatial"][:, :2], dtype=float)
        c_bg = coords[b_arr == str(sl_cur)]
        ax.scatter(c_bg[:, 0], c_bg[:, 1], c="#E4E7EC", s=1.2, alpha=0.55, linewidths=0, rasterized=True)
        m_s = ni_cur["batches"] == str(sl_cur)
        hs = []
        for c in range(n_clusters):
            sel = np.where(m_s & (cl_cur == c))[0]
            if len(sel) == 0:
                continue
            pts = coords[ni_cur["center_pos"][sel]]
            ax.scatter(pts[:, 0], pts[:, 1], c=MA_PALETTE[c % len(MA_PALETTE)], s=9.5, alpha=0.88, edgecolors="white", linewidths=0.22, rasterized=True)
            hs.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=MA_PALETTE[c % len(MA_PALETTE)], markersize=5.5, label=f"MA {c+1} (n={len(sel)})"))
        ax.set_title(label_str)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.legend(handles=hs, loc="lower left", frameon=True, framealpha=0.9, fontsize=7.5)

    fig.suptitle(f"Cross-Dataset Brain MicroArchitecture Reproducibility: {name_A} → {name_B}", fontsize=13, fontweight="bold", y=1.035)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")

    metrics = {
        "auroc_vs_null": transfer["auroc"],
        "mwu_pvalue": transfer["mwu_pvalue"],
        "real_median_wl_sim": transfer["real_median_sim"],
        "null_median_wl_sim": transfer["null_median_sim"],
        "comp_diag_r": diag_comp,
        "comp_offdiag_r": off_comp,
        "edge_pearson_r": edge_r,
        "edge_spearman_rho": edge_rho,
        "mol_diag_r": diag_mol,
        "mol_offdiag_r": off_mol,
        "n_shared_cts": len(shared_cts),
        "n_shared_genes": len(shared_genes),
        "n_graphs_A": len(niche_A["graphs"]),
        "n_graphs_B": len(niche_B["graphs"]),
    }
    return fig, metrics


# ---------------------------------------------------------------------------
# 6. Shared Expression Helper & WL Per-MA Specificity Calibration
# ---------------------------------------------------------------------------
def _get_log1p_matrix(
    adata: ad.AnnData, layer_key: Optional[str] = None
) -> Tuple[np.ndarray | sp.spmatrix, List[str]]:
    """Return a non-negative log1p-normalized expression matrix (float32) and gene list."""
    X_raw = adata.layers[layer_key] if (layer_key and layer_key in adata.layers) else adata.X
    if sp.issparse(X_raw):
        X = X_raw.astype(np.float32).tocsr(copy=True)
        if X.nnz > 0 and float(X.data.max()) > 25.0:
            row_sums = np.asarray(X.sum(axis=1)).ravel()
            scale = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1e-8), 0.0)
            X = (sp.diags(scale) @ X).tocsr()
            X.data = np.log1p(np.maximum(X.data, 0.0))
        elif X.nnz > 0 and float(X.data.min()) < 0.0:
            X.data = np.maximum(X.data, 0.0)
    else:
        X = np.asarray(X_raw, dtype=np.float32).copy()
        if X.size > 0 and float(np.nanmax(X)) > 25.0:
            X = np.maximum(np.nan_to_num(X, nan=0.0), 0.0)
            row_sums = X.sum(axis=1, keepdims=True)
            X = np.log1p(X / np.maximum(row_sums, 1e-8) * 1e4)
        else:
            X = np.maximum(np.nan_to_num(X, nan=0.0), 0.0)
    return X, list(adata.var_names)


def _clean_pathway_name(name: str, max_len: int = 58) -> str:
    """Shorten GO/Reactome pathway labels cleanly for figures."""
    s = str(name).strip()
    if s.startswith("REACTOME_"):
        s = s[len("REACTOME_") :].replace("_", " ").title()
    elif " (GO:" in s:
        s = s.split(" (GO:")[0].strip()
    if len(s) > max_len:
        s = s[: max_len - 1].rstrip() + "…"
    return s


def build_wl_transfer_per_ma_table(
    wl_disc: dict,
    transfer: dict,
    comp_A: pd.DataFrame,
    comp_B: pd.DataFrame,
    lfc_A: pd.DataFrame,
    lfc_B: pd.DataFrame,
    min_assigned: int = 20,
    min_wl_sim: float = 0.50,
    null_median_ratio_floor: float = 0.65,
) -> pd.DataFrame:
    """Build per-MA WL transfer & null-calibrated specificity table.

    Note: `transfer_status` ('robust' vs 'unmatched_low_confidence') is determined
    strictly from the WL graph-kernel transfer scores vs the topology-preserving
    node-label permutation null (no peeking at composition or DEG concordance):
      1. Statistical enrichment over per-MA label-shuffled null (mwu_fdr < 0.05 & real_median > null_median)
      2. Adequate query support (n_query_assigned >= min_assigned)
      3. Non-trivial WL kernel fidelity relative to the global null scale
         (real_median_wl_sim >= max(min_wl_sim, null_median_ratio_floor * global_null_median)).
    """
    n_clusters = wl_disc["n_clusters"]
    clusters_A = wl_disc["clusters"]
    pred_B = transfer["pred_clusters"]
    best_sim = transfer["best_sim"]
    perm_z = transfer["perm_z"]
    null_scores_all = transfer["null_scores_all"]
    null_q95_per_ma = transfer["null_q95_per_ma"]
    null_median_per_ma = transfer["null_median_per_ma"]
    global_null_q95 = float(transfer["global_null_q95"])
    global_null_median = float(transfer["null_median_sim"])
    fidelity_floor = float(max(min_wl_sim, null_median_ratio_floor * global_null_median))

    shared_cts = sorted(set(comp_A.columns) & set(comp_B.columns))
    shared_genes = sorted(set(lfc_A.columns) & set(lfc_B.columns))

    rows = []
    raw_pvals = []
    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        n_ref = int((clusters_A == c).sum())
        idx_b = np.where(pred_B == c)[0]
        n_q = int(len(idx_b))
        null_c = null_scores_all[:, c]
        q95_c = float(null_q95_per_ma[c])
        med_null_c = float(null_median_per_ma[c])

        if n_q > 0:
            real_c = best_sim[idx_b]
            real_med = float(np.median(real_c))
            real_mean = float(np.mean(real_c))
            med_z = float(np.median(perm_z[idx_b]))
            n_pass = int(np.sum(real_c >= q95_c))
            frac_pass = float(n_pass / n_q)
            n_pass_glob = int(np.sum(real_c >= global_null_q95))
            frac_pass_glob = float(n_pass_glob / n_q)
            mwu_p = float(mannwhitneyu(real_c, null_c, alternative="greater").pvalue)
            y_t = np.concatenate([np.ones(n_q), np.zeros(len(null_c))])
            y_s = np.concatenate([real_c, null_c])
            auroc_c = float(roc_auc_score(y_t, y_s))
        else:
            real_med = np.nan
            real_mean = np.nan
            med_z = np.nan
            n_pass = 0
            frac_pass = 0.0
            n_pass_glob = 0
            frac_pass_glob = 0.0
            mwu_p = 1.0
            auroc_c = np.nan

        vA = comp_A.iloc[c][shared_cts].to_numpy(dtype=float)
        vB = comp_B.iloc[c][shared_cts].to_numpy(dtype=float)
        comp_r = float(pearsonr(vA, vB)[0]) if (n_q > 0 and vA.std() > 0 and vB.std() > 0) else np.nan
        gA = lfc_A.iloc[c][shared_genes].to_numpy(dtype=float)
        gB = lfc_B.iloc[c][shared_genes].to_numpy(dtype=float)
        mol_r = float(pearsonr(gA, gB)[0]) if (n_q > 0 and gA.std() > 0 and gB.std() > 0) else np.nan

        raw_pvals.append(mwu_p)
        rows.append(
            {
                "MA": ma_name,
                "n_ref_graphs": n_ref,
                "n_query_assigned": n_q,
                "frac_query_assigned": float(n_q / max(1, len(pred_B))),
                "real_median_wl_sim": real_med,
                "real_mean_wl_sim": real_mean,
                "null_median_wl_sim": med_null_c,
                "null_q95_cutoff": q95_c,
                "global_null_median": global_null_median,
                "global_null_q95": global_null_q95,
                "wl_fidelity_floor": fidelity_floor,
                "median_perm_z": med_z,
                "n_pass_null_q95": n_pass,
                "frac_pass_null_q95": frac_pass,
                "n_pass_global_q95": n_pass_glob,
                "frac_pass_global_q95": frac_pass_glob,
                "mwu_pval": mwu_p,
                "auroc_vs_null": auroc_c,
                "comp_pearson_r": comp_r,
                "mol_pearson_r": mol_r,
            }
        )

    df = pd.DataFrame(rows)
    _, fdrs, _, _ = multipletests(raw_pvals, method="fdr_bh")
    df["mwu_fdr"] = fdrs

    statuses = []
    for _, r in df.iterrows():
        ok = (
            r["n_query_assigned"] >= min_assigned
            and r["mwu_fdr"] < 0.05
            and np.isfinite(r["real_median_wl_sim"])
            and r["real_median_wl_sim"] > r["null_median_wl_sim"]
            and r["real_median_wl_sim"] >= fidelity_floor
        )
        statuses.append("robust" if ok else "unmatched_low_confidence")
    df["transfer_status"] = statuses
    return df


# ---------------------------------------------------------------------------
# 7. Fixed LIANA+ Mouse-Consensus Ligand-Receptor Analysis
# ---------------------------------------------------------------------------
def _normalize_var_names_for_liana(
    adata: ad.AnnData, resource_name: str = "mouseconsensus"
) -> Tuple[ad.AnnData, dict]:
    """Normalize gene symbols (e.g. UPPERCASE STARmap PLUS) to canonical mouseconsensus Title-case."""
    import liana as li

    res = li.resource.select_resource(resource_name)
    res_genes = set()
    for col in ("ligand", "receptor"):
        for val in res[col].dropna().astype(str):
            for g in val.split("_"):
                res_genes.add(g)
    upper_to_canonical = {g.upper(): g for g in res_genes}

    ad_norm = adata.copy()
    orig_names = list(ad_norm.var_names)
    mapped_names = [upper_to_canonical.get(str(g).upper(), str(g).capitalize()) for g in orig_names]

    # Deduplicate if case normalization collides
    seen = {}
    keep_idx = []
    final_names = []
    X_log, _ = _get_log1p_matrix(ad_norm)
    means = np.asarray(X_log.mean(axis=0)).ravel()
    for i, nm in enumerate(mapped_names):
        if nm not in seen:
            seen[nm] = (len(keep_idx), means[i])
            keep_idx.append(i)
            final_names.append(nm)
        else:
            prev_pos, prev_m = seen[nm]
            if means[i] > prev_m:
                keep_idx[prev_pos] = i
                seen[nm] = (prev_pos, means[i])

    ad_norm = ad_norm[:, keep_idx].copy()
    ad_norm.var_names = pd.Index(final_names)
    ad_norm.X = X_log[:, keep_idx]

    n_matched_genes = sum(1 for g in final_names if g in res_genes)
    norm_set = set(final_names)
    n_valid_pairs = int(
        (
            res["ligand"].apply(lambda s: all(x in norm_set for x in str(s).split("_")))
            & res["receptor"].apply(lambda s: all(x in norm_set for x in str(s).split("_")))
        ).sum()
    )
    info = {
        "resource": resource_name,
        "n_panel_genes": len(final_names),
        "n_matched_resource_genes": n_matched_genes,
        "n_panel_lr_pairs": n_valid_pairs,
    }
    return ad_norm, info


def run_ma_liana_lr(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    label_col: str,
    resource_name: str = "mouseconsensus",
    min_cells_per_ct: int = 20,
    n_perms: int = 200,
    expr_prop: float = 0.1,
    pval_thresh: float = 0.05,
) -> Tuple[pd.DataFrame, dict]:
    """Run LIANA+ CellPhoneDB per MA with case-normalized mouse gene symbols."""
    from liana.method import cellphonedb

    ad_norm, info = _normalize_var_names_for_liana(adata, resource_name=resource_name)
    lr_rows = []
    per_ma_counts = {}

    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        m_idx = np.where(clusters == c)[0]
        if len(m_idx) == 0:
            per_ma_counts[ma_name] = 0
            continue
        cells = np.unique(np.concatenate([niche["neighbor_pos"][i] for i in m_idx]))
        sub = ad_norm[cells].copy()
        vc = sub.obs[label_col].astype(str).value_counts()
        keep_ct = vc[vc >= min_cells_per_ct].index
        sub = sub[sub.obs[label_col].astype(str).isin(keep_ct)].copy()
        sub.obs[label_col] = sub.obs[label_col].astype(str).astype("category")
        if sub.obs[label_col].nunique() < 2:
            per_ma_counts[ma_name] = 0
            continue

        res = cellphonedb(
            sub,
            groupby=label_col,
            resource_name=resource_name,
            use_raw=False,
            n_perms=n_perms,
            expr_prop=expr_prop,
            inplace=False,
            verbose=False,
        )
        if res is None or len(res) == 0:
            per_ma_counts[ma_name] = 0
            continue
        _, fdr_vals, _, _ = multipletests(res["cellphone_pvals"].to_numpy(dtype=float), method="fdr_bh")
        res = res.copy()
        res["fdr"] = fdr_vals
        res["MA"] = ma_name
        res["lr_pair"] = res["ligand_complex"].astype(str) + " -> " + res["receptor_complex"].astype(str)
        res["sender_receiver"] = res["source"].astype(str) + " -> " + res["target"].astype(str)
        sig = res[res["cellphone_pvals"] <= pval_thresh].copy()
        per_ma_counts[ma_name] = int(len(sig))
        if len(sig) > 0:
            lr_rows.append(sig)

    lr_all = pd.concat(lr_rows, ignore_index=True) if lr_rows else pd.DataFrame()
    info["n_sig_interactions"] = int(len(lr_all))
    info["n_mas_with_lr"] = int(lr_all["MA"].nunique()) if len(lr_all) else 0
    info["n_unique_lr_pairs"] = int(lr_all["lr_pair"].nunique()) if len(lr_all) else 0
    info["per_ma_sig_counts"] = per_ma_counts
    return lr_all, info


def plot_ma_liana_lr(
    lr_all: pd.DataFrame,
    title_prefix: str = "STARmap PLUS sagittal1: ",
    top_n_pairs: int = 20,
    save_path: Optional[str] = None,
) -> Optional[plt.Figure]:
    """2-panel LIANA+ MA Ligand-Receptor communication summary figure."""
    if lr_all is None or len(lr_all) == 0:
        return None
    set_pub_style()
    lr_agg = lr_all.groupby(["MA", "lr_pair"])["lr_means"].max().unstack(fill_value=0.0)
    # Sort MAs in natural order
    ma_order = sorted(lr_agg.index, key=lambda x: int(x.split()[-1]))
    lr_agg = lr_agg.loc[ma_order]

    # Pick top MA-specific + high-magnitude LR pairs (select top per MA first, then global top)
    picked = []
    for ma in ma_order:
        row = lr_agg.loc[ma]
        others = lr_agg.drop(index=ma).max(axis=0) if len(ma_order) > 1 else 0.0
        spec = (row - others).sort_values(ascending=False)
        for p in spec.index:
            if row[p] > 0 and p not in picked:
                picked.append(p)
                if len([x for x in picked if lr_agg.loc[ma, x] >= row.quantile(0.5)]) >= 4:
                    break
            if len(picked) >= top_n_pairs:
                break
    for p in lr_agg.max(axis=0).sort_values(ascending=False).index:
        if len(picked) >= top_n_pairs:
            break
        if p not in picked:
            picked.append(p)

    # Top sender-receiver pairs per MA
    top_sr = (
        lr_all.sort_values(["cellphone_pvals", "lr_means"], ascending=[True, False])
        .groupby("MA")
        .head(3)
        .copy()
    )
    top_sr["label"] = top_sr["MA"] + " | " + top_sr["lr_pair"] + " (" + top_sr["source"].astype(str).str[:12] + "→" + top_sr["target"].astype(str).str[:12] + ")"

    fig, axes = plt.subplots(1, 2, figsize=(16.5, 5.4), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)

    # Left: Heatmap of top MA-specific LR means
    ax = axes[0]
    sns.heatmap(
        lr_agg[picked],
        ax=ax,
        cmap="YlOrRd",
        linewidths=0.4,
        cbar_kws={"label": "Max CellPhoneDB LR mean (p <= 0.05)"},
    )
    ax.set_title(f"{title_prefix}MA-Specific Ligand-Receptor Programs (mouseconsensus)")
    ax.tick_params(axis="x", rotation=45, labelsize=8.0)

    # Right: Horizontal bar of top sender->receiver interactions per MA
    ax = axes[1]
    top_sr = top_sr.iloc[::-1]
    bar_cols = [MA_PALETTE[(int(m.split()[-1]) - 1) % len(MA_PALETTE)] for m in top_sr["MA"]]
    ax.barh(range(len(top_sr)), top_sr["lr_means"].to_numpy(), color=bar_cols, alpha=0.9, edgecolor="#222222", linewidth=0.4)
    ax.set_yticks(range(len(top_sr)))
    ax.set_yticklabels(top_sr["label"].tolist(), fontsize=7.6)
    ax.set_xlabel("CellPhoneDB LR mean expression (p <= 0.05)")
    ax.set_title("Top Significant Cell-Type L-R Axes per MA")

    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------------------
# 8. Panel-Background-Aware Pathway Enrichment (GO BP, Reactome, Curated Modules)
# ---------------------------------------------------------------------------
CURATED_NEURO_PATHWAYS: Dict[str, List[str]] = {
    "Myelination_and_Oligodendrocyte_Sheath": [
        "MBP", "MOG", "MOBP", "PLP1", "CLDN11", "MAG", "ERMN", "OPALIN", "SOX10", "SOX8", "OLIG1", "OLIG2", "CNP", "BCAS1", "GJC3", "NDRG1", "PDGFRA", "CSPG4"
    ],
    "Blood_Brain_Barrier_and_Vascular_Niche": [
        "CLDN5", "FLT1", "PECAM1", "SLCO1A4", "MFSD2A", "ABCG2", "PDGFRB", "RGS5", "ACTA2", "MYH11", "TAGLN", "IGF2", "DCN", "LUM", "COL1A2", "FN1", "VWF", "ACE2"
    ],
    "Astrocyte_Glia_Limitans_and_Homeostasis": [
        "GFAP", "AQP4", "ALDH1L1", "SLC1A2", "SLC1A3", "GJA1", "MLC1", "SOX9", "S100B", "MFGE8", "AGT", "ID3", "NTSR2", "TTYH2", "GLUL"
    ],
    "Ependymal_Ventricular_and_Neurogenic_SVZ": [
        "FOXJ1", "CCDC153", "TTR", "CD24A", "NNAT", "SOX11", "DLX2", "DLX1", "DCX", "ASCL1", "MKI67", "SOX4", "NES", "VIM", "BMP7", "OTX2"
    ],
    "Glutamatergic_Synaptic_Transmission": [
        "SLC17A7", "SLC17A6", "GRIN1", "GRIN2A", "GRIN2B", "GRIA1", "GRIA2", "CAMK2A", "SHANK1", "DLG4", "SYN1", "SYT1", "SYT2", "BDNF", "CBLN1", "CBLN2", "NRGN"
    ],
    "GABAergic_Interneuron_Signaling": [
        "GAD1", "GAD2", "SLC32A1", "PVALB", "SST", "VIP", "LAMP5", "GABRA1", "GABRB2", "GABRG1", "NPY", "CCK", "CRHBP", "LHX6", "SOX6", "DLX5", "DLX6"
    ],
    "Striatal_Dopaminergic_MSN_Signaling": [
        "PPP1R1B", "DRD1", "DRD2", "ADORA2A", "GPR88", "PDE10A", "PENK", "PDYN", "TAC1", "FOXP1", "RGS9", "BCL11B", "ARPP21"
    ],
    "Hippocampal_Dentate_Gyrus_Plasticity": [
        "PROX1", "CALB1", "C1QL2", "DOCK10", "NEUROD1", "EPHA4", "ZBTB20", "NRIP3", "STXBP6", "ARC", "FOS", "EGR1"
    ],
    "Cerebellar_Granule_and_Purkinje_Circuit": [
        "CBLN1", "ZIC1", "ZIC2", "FAT2", "GABRA6", "PCP2", "PCP4", "CALB1", "CAR8", "GRID2", "PVALB", "ITPR1"
    ],
    "Neuroimmune_Microglia_and_Complement": [
        "C1QA", "C1QB", "C1QC", "CX3CR1", "P2RY12", "TMEM119", "CSF1R", "TYROBP", "TREM2", "HEXB", "AIF1", "CD68", "CTSS", "SELPLG", "MPEG1"
    ],
    "Neuropeptide_and_Hormone_Signaling": [
        "ESR1", "AR", "PGR", "OXT", "OXTR", "AVPR1A", "GAL", "GALR1", "TRH", "CRH", "NTS", "TAC1", "TAC2", "PENK", "PNOC", "ADCYAP1", "GNRH1", "VGF", "SCG2", "CYP19A1"
    ],
}

HYPOTHALAMUS_FUNCTIONAL_MODULES: Dict[str, List[str]] = {
    "Sex_steroid_hormone_signaling": [
        "Esr1", "Ar", "Pgr", "Cyp19a1", "Greb1", "Prlr", "Tiparp", "Pcdh11x"
    ],
    "Neuropeptide_neuroendocrine": [
        "Oxt", "Oxtr", "Avpr1a", "Avpr2", "Gal", "Galr1", "Galr2", "Trh", "Trhr",
        "Crh", "Crhbp", "Crhr1", "Crhr2", "Nts", "Ntsr1", "Sst", "Tac1", "Tac2",
        "Tacr1", "Tacr3", "Penk", "Pnoc", "Cck", "Cartpt", "Adcyap1", "Gnrh1",
        "Ucn3", "Vgf", "Scg2",
    ],
    "Ependymal_tanycyte_barrier": [
        "Cd24a", "Nnat", "Aqp4", "Mlc1", "Aldh1l1", "Ttyh2", "Bmp7", "Cspg5", "Cyr61"
    ],
    "Myelin_glial_interface": [
        "Mbp", "Sox8", "Ermn", "Opalin", "Gjc3", "Ndrg1", "Pdgfra", "Sox6", "Lpar1", "Sema4d"
    ],
    "Vascular_BBB_perivascular": [
        "Slco1a4", "Fn1", "Rgs5", "Myh11", "Lmod1", "Ace2", "Selplg", "Serpine1", "Klf4"
    ],
    "GABAergic_transmission": [
        "Gad1", "Gabra1", "Gabrg1", "Glra3", "Sst", "Pnoc", "Penk", "Ndnf", "Npas1", "Sp9"
    ],
    "Glutamatergic_transmission": [
        "Slc17a6", "Slc17a7", "Slc17a8", "Cbln1", "Cbln2", "Bdnf", "Nos1", "Synpr",
        "Syt2", "Syt4", "Cplx3", "Baiap2",
    ],
    "Monoaminergic_neuromodulatory": [
        "Th", "Slc18a2", "Htr2c", "Chat", "Adora2a"
    ],
}


def _read_gmt(path: Path, prefix_filter: Optional[str] = None) -> Dict[str, set]:
    gene_sets: Dict[str, set] = {}
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0].strip()
            if prefix_filter and not name.startswith(prefix_filter):
                continue
            genes = {g.strip().upper() for g in parts[2:] if g.strip()}
            if genes:
                gene_sets[name] = genes
    return gene_sets


def load_pathway_libraries(
    search_dirs: Optional[Sequence[str]] = None,
) -> Dict[str, Dict[str, set]]:
    """Load GO Biological Process & Reactome GMT gene sets (with curated offline fallback)."""
    dirs = [
        Path("/content/gene_sets"),
        Path(__file__).resolve().parent / "gene_sets",
        Path.home() / ".cache" / "gseapy",
        Path("/home/lilounan/data/data"),
    ]
    if search_dirs:
        dirs = [Path(d) for d in search_dirs] + dirs

    libs: Dict[str, Dict[str, set]] = {}
    for d in dirs:
        go_p = d / "Enrichr.GO_Biological_Process_2025.gmt"
        if "GO_BP" not in libs and go_p.exists():
            libs["GO_BP"] = _read_gmt(go_p)
        m2_p = d / "m2.all.v2023.2.Mm.symbols.gmt"
        if "Reactome" not in libs and m2_p.exists():
            libs["Reactome"] = _read_gmt(m2_p, prefix_filter="REACTOME_")

    if "Curated_Neurobiology" not in libs:
        libs["Curated_Neurobiology"] = {
            k: {g.upper() for g in v} for k, v in CURATED_NEURO_PATHWAYS.items()
        }
    return libs


def _fisher_panel_ora(
    query_genes_upper: set,
    panel_genes_upper: set,
    libraries: Dict[str, Dict[str, set]],
    min_panel_genes: int = 5,
    max_panel_frac: float = 0.40,
) -> pd.DataFrame:
    """Exact one-sided Fisher/hypergeometric over-representation strictly within measured panel."""
    N = len(panel_genes_upper)
    Q = query_genes_upper & panel_genes_upper
    n_q = len(Q)
    if N == 0 or n_q < 2:
        return pd.DataFrame()

    max_pw = max(min_panel_genes + 1, int(N * max_panel_frac))
    all_rows = []
    for lib_name, gsets in libraries.items():
        lib_rows = []
        pvals = []
        for pw_name, pw_genes in gsets.items():
            P_u = pw_genes & panel_genes_upper
            m = len(P_u)
            if m < min_panel_genes or m > max_pw:
                continue
            ov = sorted(Q & P_u)
            a = len(ov)
            b = n_q - a
            c = m - a
            d = N - a - b - c
            if d < 0:
                continue
            odds_ratio, pval = fisher_exact([[a, b], [c, d]], alternative="greater")
            expected = (n_q * m) / float(N)
            fold_enr = a / expected if expected > 0 else 0.0
            pvals.append(float(pval))
            lib_rows.append(
                {
                    "library": lib_name,
                    "pathway": pw_name,
                    "pathway_clean": _clean_pathway_name(pw_name),
                    "overlap_count": int(a),
                    "query_size": int(n_q),
                    "pathway_in_panel_size": int(m),
                    "background_size": int(N),
                    "background_type": "measured_gene_panel",
                    "fold_enrichment": float(fold_enr),
                    "odds_ratio": float(odds_ratio) if np.isfinite(odds_ratio) else 999.0,
                    "pval": float(pval),
                    "overlap_genes": ";".join(ov),
                }
            )
        if lib_rows:
            _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")
            for r, qv in zip(lib_rows, fdrs):
                r["fdr"] = float(qv)
            all_rows.extend(lib_rows)
    if not all_rows:
        return pd.DataFrame()
    return pd.DataFrame(all_rows).sort_values(["library", "pval", "fold_enrichment"], ascending=[True, True, False]).reset_index(drop=True)


def run_panel_aware_enrichment(
    deg_df: pd.DataFrame,
    panel_genes: Sequence[str],
    libraries: Dict[str, Dict[str, set]],
    dataset_label: str = "ref",
    lfc_thresh: float = 0.20,
    fdr_thresh: float = 0.05,
    min_panel_genes: int = 5,
    max_panel_frac: float = 0.40,
    top_k_cap: int = 120,
    min_query_genes: int = 10,
) -> pd.DataFrame:
    """Run strictly panel-background-aware GO BP & Reactome over-representation per MA."""
    panel_upper = {str(g).upper() for g in panel_genes}
    dfs = []
    for ma_name in sorted(deg_df["MA"].unique(), key=lambda x: int(x.split()[-1])):
        sub = deg_df[deg_df["MA"] == ma_name].sort_values(["z_stat", "log2fc"], ascending=False)
        sig = sub[(sub["log2fc"] >= lfc_thresh) & (sub["fdr"] < fdr_thresh)]
        if len(sig) > top_k_cap:
            sig = sig.head(top_k_cap)
        elif len(sig) < min_query_genes:
            sig = sub[sub["log2fc"] > 0.05].head(max(min_query_genes, 20))
        q_genes = {str(g).upper() for g in sig["gene"]}
        res = _fisher_panel_ora(
            q_genes,
            panel_upper,
            libraries,
            min_panel_genes=min_panel_genes,
            max_panel_frac=max_panel_frac,
        )
        if len(res) > 0:
            res.insert(0, "MA", ma_name)
            res.insert(0, "dataset", dataset_label)
            dfs.append(res)
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


def compute_pathway_concordance(
    pw_ref: pd.DataFrame,
    pw_query: pd.DataFrame,
    n_clusters: int,
    ma_subset: Optional[Sequence[int]] = None,
) -> dict:
    """Compute cross-section / cross-technology pathway enrichment concordance across MAs."""
    ma_names = [f"MA {i + 1}" for i in range(n_clusters)]
    if pw_ref is None or pw_query is None or len(pw_ref) == 0 or len(pw_query) == 0:
        return {"diag_r": np.nan, "offdiag_r": np.nan, "diag_rho": np.nan, "corr_mat": np.zeros((n_clusters, n_clusters)), "shared_sig": pd.DataFrame()}

    r_piv = (
        pw_ref.assign(score=-np.log10(np.clip(pw_ref["pval"].to_numpy(dtype=float), 1e-15, 1.0)))
        .pivot_table(index="MA", columns=["library", "pathway"], values="score", aggfunc="max", fill_value=0.0)
        .reindex(ma_names, fill_value=0.0)
    )
    q_piv = (
        pw_query.assign(score=-np.log10(np.clip(pw_query["pval"].to_numpy(dtype=float), 1e-15, 1.0)))
        .pivot_table(index="MA", columns=["library", "pathway"], values="score", aggfunc="max", fill_value=0.0)
        .reindex(ma_names, fill_value=0.0)
    )
    shared_cols = r_piv.columns.intersection(q_piv.columns)
    corr_r = np.zeros((n_clusters, n_clusters), dtype=float)
    corr_rho = np.zeros((n_clusters, n_clusters), dtype=float)
    for i in range(n_clusters):
        vr = r_piv.iloc[i][shared_cols].to_numpy(dtype=float)
        for j in range(n_clusters):
            vq = q_piv.iloc[j][shared_cols].to_numpy(dtype=float)
            if vr.std() > 0 and vq.std() > 0:
                corr_r[i, j] = float(pearsonr(vr, vq)[0])
                corr_rho[i, j] = float(spearmanr(vr, vq)[0])
            else:
                corr_r[i, j] = 0.0
                corr_rho[i, j] = 0.0

    idx_use = list(ma_subset) if ma_subset is not None else list(range(n_clusters))
    diag_r = float(np.mean([corr_r[i, i] for i in idx_use])) if idx_use else np.nan
    diag_rho = float(np.mean([corr_rho[i, i] for i in idx_use])) if idx_use else np.nan
    off_vals = [corr_r[i, j] for i in idx_use for j in idx_use if i != j]
    off_r = float(np.mean(off_vals)) if off_vals else np.nan

    # Shared significant pathways per matched MA (fdr < 0.10 or pval < 0.01 in both)
    m_df = pw_ref.merge(
        pw_query,
        on=["MA", "library", "pathway", "pathway_clean"],
        suffixes=("_ref", "_query"),
    )
    shared_sig = m_df[(m_df["pval_ref"] < 0.01) & (m_df["pval_query"] < 0.01)].sort_values(
        ["MA", "pval_ref"]
    )
    return {
        "n_shared_pathways_tested": int(len(shared_cols)),
        "diag_r": diag_r,
        "offdiag_r": off_r,
        "diag_rho": diag_rho,
        "corr_mat": corr_r,
        "per_ma_r": {f"MA {i + 1}": float(corr_r[i, i]) for i in range(n_clusters)},
        "shared_sig": shared_sig,
    }


# ---------------------------------------------------------------------------
# 9. Hypothalamus Curated Functional Modules & Female-vs-Male Within-MA Rewiring
# ---------------------------------------------------------------------------
def _compute_module_scores_matrix(
    adata: ad.AnnData, modules: Dict[str, List[str]], layer_key: Optional[str] = None
) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Compute per-cell z-scored mean module activity across curated functional gene sets."""
    X, genes = _get_log1p_matrix(adata, layer_key=layer_key)
    X_dense = X.toarray() if sp.issparse(X) else np.asarray(X, dtype=np.float32)
    mu = X_dense.mean(axis=0, keepdims=True)
    sd = X_dense.std(axis=0, keepdims=True) + 1e-6
    Z = (X_dense - mu) / sd
    upper_idx = {g.upper(): i for i, g in enumerate(genes)}

    scores = {}
    matched_genes = {}
    for mod_name, g_list in modules.items():
        idxs = [upper_idx[g.upper()] for g in g_list if g.upper() in upper_idx]
        matched = [genes[i] for i in idxs]
        matched_genes[mod_name] = matched
        if idxs:
            scores[mod_name] = Z[:, idxs].mean(axis=1)
        else:
            scores[mod_name] = np.zeros(adata.n_obs, dtype=np.float32)
    return pd.DataFrame(scores, index=adata.obs_names), matched_genes


def compute_curated_module_enrichment(
    adata: ad.AnnData,
    niche: dict,
    clusters: np.ndarray,
    n_clusters: int,
    deg_df: pd.DataFrame,
    modules: Dict[str, List[str]] = HYPOTHALAMUS_FUNCTIONAL_MODULES,
    dataset_label: str = "ref",
    layer_key: Optional[str] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score curated neurobiology functional modules per MA (Welch test + panel-aware Fisher ORA)."""
    score_df, matched_genes = _compute_module_scores_matrix(adata, modules, layer_key=layer_key)
    panel_upper = {g.upper() for g in adata.var_names}
    N = len(panel_upper)

    ma_cell_sets = {}
    all_ma_cells = set()
    for c in range(n_clusters):
        m_idx = np.where(clusters == c)[0]
        cells = np.unique(np.concatenate([niche["neighbor_pos"][i] for i in m_idx])) if len(m_idx) else np.array([], dtype=int)
        ma_cell_sets[c] = cells
        all_ma_cells.update(cells.tolist())
    all_ma_cells = np.array(sorted(all_ma_cells), dtype=int)

    rows = []
    mean_mat = pd.DataFrame(index=[f"MA {c + 1}" for c in range(n_clusters)], columns=list(modules.keys()), dtype=float)
    S = score_df.to_numpy(dtype=np.float64)
    mod_names = list(modules.keys())

    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        idx_in = ma_cell_sets[c]
        if len(idx_in) < 15:
            mean_mat.loc[ma_name] = 0.0
            continue
        in_mask = np.zeros(adata.n_obs, dtype=bool)
        in_mask[idx_in] = True
        idx_out = all_ma_cells[~in_mask[all_ma_cells]]
        if len(idx_out) < 15:
            idx_out = np.where(~in_mask)[0]

        sub_deg = deg_df[(deg_df["MA"] == ma_name) & (deg_df["log2fc"] > 0.15) & (deg_df["fdr"] < 0.05)]
        if len(sub_deg) < 8:
            sub_deg = deg_df[(deg_df["MA"] == ma_name) & (deg_df["log2fc"] > 0.05)].sort_values("z_stat", ascending=False).head(15)
        q_set = {g.upper() for g in sub_deg["gene"]}

        pvals_mod = []
        pvals_ora = []
        ma_rows = []
        for j, mname in enumerate(mod_names):
            v_in = S[idx_in, j]
            v_out = S[idx_out, j]
            mu_in = float(v_in.mean())
            mu_out = float(v_out.mean())
            delta = mu_in - mu_out
            se = float(np.sqrt(v_in.var() / len(v_in) + v_out.var() / len(v_out) + 1e-8))
            z = delta / se
            p_score = float(2.0 * norm.sf(abs(z)))
            mean_mat.loc[ma_name, mname] = mu_in

            # Panel-background-aware Fisher test on MA upregulated DEGs
            P_u = {g.upper() for g in matched_genes[mname]} & panel_upper
            ov = sorted(q_set & P_u)
            a = len(ov)
            b = len(q_set) - a
            cc = len(P_u) - a
            d = N - a - b - cc
            or_val, p_ora = fisher_exact([[a, b], [cc, max(d, 0)]], alternative="greater") if (len(q_set) > 0 and len(P_u) > 0) else (1.0, 1.0)
            exp_ov = (len(q_set) * len(P_u)) / float(N) if N > 0 else 0.0
            fold_enr = a / exp_ov if exp_ov > 0 else 0.0

            pvals_mod.append(p_score)
            pvals_ora.append(float(p_ora))
            ma_rows.append(
                {
                    "dataset": dataset_label,
                    "MA": ma_name,
                    "library": "Curated_Hypothalamus_Module",
                    "pathway": mname,
                    "pathway_clean": mname.replace("_", " "),
                    "module_mean_z": mu_in,
                    "module_delta_z": delta,
                    "module_z_stat": z,
                    "module_pval": p_score,
                    "overlap_count": int(a),
                    "query_size": int(len(q_set)),
                    "pathway_in_panel_size": int(len(P_u)),
                    "background_size": int(N),
                    "background_type": "measured_gene_panel",
                    "fold_enrichment": float(fold_enr),
                    "odds_ratio": float(or_val) if np.isfinite(or_val) else 999.0,
                    "pval": float(p_ora),
                    "overlap_genes": ";".join(ov),
                }
            )
        _, fdr_mod, _, _ = multipletests(pvals_mod, method="fdr_bh")
        _, fdr_ora, _, _ = multipletests(pvals_ora, method="fdr_bh")
        for r, fm, fo in zip(ma_rows, fdr_mod, fdr_ora):
            r["module_fdr"] = float(fm)
            r["fdr"] = float(fo)
        rows.extend(ma_rows)

    return pd.DataFrame(rows), mean_mat


def compute_sex_within_ma_rewiring(
    adata_F: ad.AnnData,
    niche_F: dict,
    clusters_F: np.ndarray,
    adata_M: ad.AnnData,
    niche_M: dict,
    clusters_M: np.ndarray,
    n_clusters: int,
    label_col: str = "Cell_class",
    modules: Dict[str, List[str]] = HYPOTHALAMUS_FUNCTIONAL_MODULES,
    min_cells_ct: int = 25,
) -> pd.DataFrame:
    """Test Female (Animal 1) vs Male (Animal 7) differential molecular & module rewiring
    within conserved hypothalamic MA scaffolds (both MA-overall with difference-in-differences
    controlling for global animal sex baseline, and exact same-cell-class within-MA tests).
    """
    X_F, genes_F = _get_log1p_matrix(adata_F)
    X_M, genes_M = _get_log1p_matrix(adata_M)
    shared_genes = [g for g in genes_F if g in set(genes_M)]
    idx_F_g = [genes_F.index(g) for g in shared_genes]
    idx_M_g = [genes_M.index(g) for g in shared_genes]

    XF = (X_F[:, idx_F_g].toarray() if sp.issparse(X_F) else X_F[:, idx_F_g]).astype(np.float64)
    XM = (X_M[:, idx_M_g].toarray() if sp.issparse(X_M) else X_M[:, idx_M_g]).astype(np.float64)

    # Global animal baseline difference (F - M) for difference-in-differences (DiD)
    glob_mean_F = XF.mean(axis=0)
    glob_mean_M = XM.mean(axis=0)
    glob_var_F = XF.var(axis=0) / max(1, XF.shape[0])
    glob_var_M = XM.var(axis=0) / max(1, XM.shape[0])
    glob_diff = glob_mean_F - glob_mean_M

    ct_F = adata_F.obs[label_col].astype(str).to_numpy()
    ct_M = adata_M.obs[label_col].astype(str).to_numpy()

    # Jointly z-score curated modules on pooled F+M so Female vs Male scores are directly comparable
    pooled = np.vstack([XF, XM])
    p_mu = pooled.mean(axis=0, keepdims=True)
    p_sd = pooled.std(axis=0, keepdims=True) + 1e-6
    ZF = (XF - p_mu) / p_sd
    ZM = (XM - p_mu) / p_sd
    g_upper_map = {g.upper(): i for i, g in enumerate(shared_genes)}

    records = []
    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        m_f = np.where(clusters_F == c)[0]
        m_m = np.where(clusters_M == c)[0]
        if len(m_f) == 0 or len(m_m) == 0:
            continue
        cells_F = np.unique(np.concatenate([niche_F["neighbor_pos"][i] for i in m_f]))
        cells_M = np.unique(np.concatenate([niche_M["neighbor_pos"][i] for i in m_m]))
        if len(cells_F) < 15 or len(cells_M) < 15:
            continue

        # 1) MA-overall gene rewiring (direct F-vs-M AND DiD controlling for global baseline)
        subF = XF[cells_F]
        subM = XM[cells_M]
        mf = subF.mean(axis=0)
        mm = subM.mean(axis=0)
        vf = subF.var(axis=0) / len(cells_F)
        vm = subM.var(axis=0) / len(cells_M)

        diff = mf - mm
        lfc = diff / np.log(2.0)
        z = diff / np.sqrt(vf + vm + 1e-8)
        pvals = 2.0 * norm.sf(np.abs(z))
        _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")

        did = diff - glob_diff
        did_lfc = did / np.log(2.0)
        did_z = did / np.sqrt(vf + vm + glob_var_F + glob_var_M + 1e-8)
        did_p = 2.0 * norm.sf(np.abs(did_z))
        _, did_fdr, _, _ = multipletests(did_p, method="fdr_bh")

        for gi, g in enumerate(shared_genes):
            records.append(
                {
                    "MA": ma_name,
                    "scope": "ma_overall",
                    "cell_class": "ALL",
                    "feature": g,
                    "n_female": int(len(cells_F)),
                    "n_male": int(len(cells_M)),
                    "mean_female": float(mf[gi]),
                    "mean_male": float(mm[gi]),
                    "log2fc_F_vs_M": float(lfc[gi]),
                    "global_log2fc_F_vs_M": float(glob_diff[gi] / np.log(2.0)),
                    "did_log2fc_F_vs_M": float(did_lfc[gi]),
                    "z_stat": float(z[gi]),
                    "pval": float(pvals[gi]),
                    "fdr": float(fdrs[gi]),
                    "did_z_stat": float(did_z[gi]),
                    "did_pval": float(did_p[gi]),
                    "did_fdr": float(did_fdr[gi]),
                }
            )

        # 2) Same-cell-class within-MA sex rewiring (eliminates any cell-type compositional shift)
        cts_shared = sorted(set(ct_F[cells_F]) & set(ct_M[cells_M]))
        for ct in cts_shared:
            cf_idx = cells_F[ct_F[cells_F] == ct]
            cm_idx = cells_M[ct_M[cells_M] == ct]
            if len(cf_idx) < min_cells_ct or len(cm_idx) < min_cells_ct:
                continue
            sF = XF[cf_idx]
            sM = XM[cm_idx]
            m1, m2 = sF.mean(axis=0), sM.mean(axis=0)
            v1, v2 = sF.var(axis=0) / len(cf_idx), sM.var(axis=0) / len(cm_idx)
            # Cell-class global baseline for DiD
            all_cf = XF[ct_F == ct]
            all_cm = XM[ct_M == ct]
            g_diff_ct = all_cf.mean(axis=0) - all_cm.mean(axis=0)
            g_v_ct = all_cf.var(axis=0) / max(1, len(all_cf)) + all_cm.var(axis=0) / max(1, len(all_cm))

            d_ct = m1 - m2
            z_ct = d_ct / np.sqrt(v1 + v2 + 1e-8)
            p_ct = 2.0 * norm.sf(np.abs(z_ct))
            _, q_ct, _, _ = multipletests(p_ct, method="fdr_bh")

            did_ct = d_ct - g_diff_ct
            did_z_ct = did_ct / np.sqrt(v1 + v2 + g_v_ct + 1e-8)
            did_p_ct = 2.0 * norm.sf(np.abs(did_z_ct))
            _, did_q_ct, _, _ = multipletests(did_p_ct, method="fdr_bh")

            for gi, g in enumerate(shared_genes):
                records.append(
                    {
                        "MA": ma_name,
                        "scope": "cell_class_within_ma",
                        "cell_class": ct,
                        "feature": g,
                        "n_female": int(len(cf_idx)),
                        "n_male": int(len(cm_idx)),
                        "mean_female": float(m1[gi]),
                        "mean_male": float(m2[gi]),
                        "log2fc_F_vs_M": float(d_ct[gi] / np.log(2.0)),
                        "global_log2fc_F_vs_M": float(g_diff_ct[gi] / np.log(2.0)),
                        "did_log2fc_F_vs_M": float(did_ct[gi] / np.log(2.0)),
                        "z_stat": float(z_ct[gi]),
                        "pval": float(p_ct[gi]),
                        "fdr": float(q_ct[gi]),
                        "did_z_stat": float(did_z_ct[gi]),
                        "did_pval": float(did_p_ct[gi]),
                        "did_fdr": float(did_q_ct[gi]),
                    }
                )

        # 3) Curated functional module within-MA sex rewiring
        mod_p = []
        mod_did_p = []
        mod_recs = []
        for mname, glist in modules.items():
            gidxs = [g_upper_map[g.upper()] for g in glist if g.upper() in g_upper_map]
            if not gidxs:
                continue
            scF_all = ZF[:, gidxs].mean(axis=1)
            scM_all = ZM[:, gidxs].mean(axis=1)
            scF = scF_all[cells_F]
            scM = scM_all[cells_M]
            dm = float(scF.mean() - scM.mean())
            gd = float(scF_all.mean() - scM_all.mean())
            se_m = float(np.sqrt(scF.var() / len(scF) + scM.var() / len(scM) + 1e-8))
            se_g = float(np.sqrt(scF_all.var() / len(scF_all) + scM_all.var() / len(scM_all) + 1e-8))
            zm = dm / se_m
            pm = float(2.0 * norm.sf(abs(zm)))
            did_m = dm - gd
            did_zm = did_m / float(np.sqrt(se_m**2 + se_g**2))
            did_pm = float(2.0 * norm.sf(abs(did_zm)))
            mod_p.append(pm)
            mod_did_p.append(did_pm)
            mod_recs.append(
                {
                    "MA": ma_name,
                    "scope": "module_within_ma",
                    "cell_class": "ALL",
                    "feature": mname,
                    "n_female": int(len(cells_F)),
                    "n_male": int(len(cells_M)),
                    "mean_female": float(scF.mean()),
                    "mean_male": float(scM.mean()),
                    "log2fc_F_vs_M": dm,
                    "global_log2fc_F_vs_M": gd,
                    "did_log2fc_F_vs_M": did_m,
                    "z_stat": zm,
                    "pval": pm,
                    "did_z_stat": did_zm,
                    "did_pval": did_pm,
                }
            )
        if mod_recs:
            _, fq_m, _, _ = multipletests(mod_p, method="fdr_bh")
            _, fq_did_m, _, _ = multipletests(mod_did_p, method="fdr_bh")
            for r, fm, fd in zip(mod_recs, fq_m, fq_did_m):
                r["fdr"] = float(fm)
                r["did_fdr"] = float(fd)
            records.extend(mod_recs)

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# 10. Same-Cell-Type, Same-Region Low- vs. High-Coherence Reprogramming Test
# ---------------------------------------------------------------------------
def compute_coherence_reprogramming(
    adata: ad.AnnData,
    label_col: str,
    batch_col: str,
    region_col: Optional[str] = None,
    coherence_col: str = "spatial_coherence",
    low_quantile: float = 0.20,
    high_quantile: float = 0.60,
    min_cells_per_stratum: int = 15,
    layer_key: Optional[str] = None,
    libraries: Optional[Dict[str, Dict[str, set]]] = None,
    min_panel_genes: int = 5,
    dataset_label: str = "ref",
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Test whether cells of the EXACT same cell type (stratified within the same broad
    anatomical region/domain via Cochran-Mantel-Haenszel sample-size weighting) at
    low-coherence MA focal anchors (bottom 20%) exhibit systematic transcriptional &
    pathway reprogramming compared to high-coherence homotypic cells (top 40%).

    Per-cell expression is strictly library-size normalized (CP10K + log1p) so total
    transcript detection depth cannot confound low- vs high-coherence comparisons.
    """
    use_layer = layer_key if (layer_key and layer_key in adata.layers) else ("counts" if "counts" in adata.layers else None)
    X_raw = adata.layers[use_layer] if use_layer else adata.X
    genes = list(adata.var_names)
    if sp.issparse(X_raw):
        X = X_raw.astype(np.float32).tocsr(copy=True)
        if X.nnz > 0:
            X.data = np.maximum(X.data, 0.0)
            if float(X.data.max()) <= 25.0 and use_layer is None:
                X.data = np.expm1(X.data)
            row_sums = np.asarray(X.sum(axis=1)).ravel()
            scale = np.where(row_sums > 0, 1e4 / np.maximum(row_sums, 1e-8), 0.0)
            X = (sp.diags(scale) @ X).tocsr()
            X.data = np.log1p(X.data)
    else:
        X = np.maximum(np.nan_to_num(np.asarray(X_raw, dtype=np.float32), nan=0.0), 0.0)
        if X.size > 0 and float(X.max()) <= 25.0 and use_layer is None:
            X = np.expm1(X)
        row_sums = X.sum(axis=1, keepdims=True)
        X = np.log1p(X / np.maximum(row_sums, 1e-8) * 1e4)
    n_genes = len(genes)
    batches = adata.obs[batch_col].astype(str).to_numpy()
    labels = adata.obs[label_col].astype(str).to_numpy()
    coh = adata.obs[coherence_col].to_numpy(dtype=np.float64)

    if region_col and region_col in adata.obs.columns:
        regions = adata.obs[region_col].astype(str).to_numpy()
        invalid_reg = {"nan", "None", "unassigned", "Unannotated", ""}
    else:
        regions = np.full(adata.n_obs, "ALL", dtype=object)
        invalid_reg = set()

    # Define low-coherence MA focal anchors (bottom 20% per batch) vs high-coherence cells (top 40% per batch)
    is_low = np.zeros(adata.n_obs, dtype=bool)
    is_high = np.zeros(adata.n_obs, dtype=bool)
    for b in pd.unique(batches):
        b_idx = np.where(batches == b)[0]
        q_lo = np.quantile(coh[b_idx], low_quantile)
        q_hi = np.quantile(coh[b_idx], high_quantile)
        is_low[b_idx[coh[b_idx] <= q_lo]] = True
        is_high[b_idx[coh[b_idx] >= q_hi]] = True

    deg_records = []
    ct_summary_rows = []
    all_cts = sorted(pd.unique(labels))

    for ct in all_cts:
        ct_mask = labels == ct
        ct_regs = [r for r in pd.unique(regions[ct_mask]) if r not in invalid_reg]
        # Gather valid (ct, region) strata
        strata = []
        for r in ct_regs:
            rmask = ct_mask & (regions == r)
            idx_lo = np.where(rmask & is_low)[0]
            idx_hi = np.where(rmask & is_high)[0]
            if len(idx_lo) >= min_cells_per_stratum and len(idx_hi) >= min_cells_per_stratum:
                strata.append((r, idx_lo, idx_hi))

        # Fallback to unstratified same-cell-type if region_col yields 0 strata (e.g., rare vascular/ependymal cells)
        used_region_strat = len(strata) > 0
        if not strata:
            idx_lo = np.where(ct_mask & is_low)[0]
            idx_hi = np.where(ct_mask & is_high)[0]
            if len(idx_lo) >= min_cells_per_stratum and len(idx_hi) >= min_cells_per_stratum:
                strata = [("ALL", idx_lo, idx_hi)]
            else:
                continue

        num_diff = np.zeros(n_genes, dtype=np.float64)
        var_diff = np.zeros(n_genes, dtype=np.float64)
        w_sum = 0.0
        sum_lo_mean = np.zeros(n_genes, dtype=np.float64)
        sum_hi_mean = np.zeros(n_genes, dtype=np.float64)
        tot_lo = 0
        tot_hi = 0

        for _, idx_lo, idx_hi in strata:
            Xlo = X[idx_lo].toarray() if sp.issparse(X) else X[idx_lo]
            Xhi = X[idx_hi].toarray() if sp.issparse(X) else X[idx_hi]
            n1, n2 = len(idx_lo), len(idx_hi)
            w = (n1 * n2) / float(n1 + n2)
            m1 = Xlo.mean(axis=0)
            m2 = Xhi.mean(axis=0)
            v1 = Xlo.var(axis=0) / n1
            v2 = Xhi.var(axis=0) / n2

            num_diff += w * (m1 - m2)
            var_diff += (w**2) * (v1 + v2)
            sum_lo_mean += w * m1
            sum_hi_mean += w * m2
            w_sum += w
            tot_lo += n1
            tot_hi += n2

        if w_sum <= 0:
            continue
        mean_diff = num_diff / w_sum
        lfc = mean_diff / np.log(2.0)
        z_stat = num_diff / np.sqrt(var_diff + 1e-8)
        pvals = 2.0 * norm.sf(np.abs(z_stat))
        _, fdrs, _, _ = multipletests(pvals, method="fdr_bh")
        m_lo = sum_lo_mean / w_sum
        m_hi = sum_hi_mean / w_sum

        for gi, g in enumerate(genes):
            deg_records.append(
                {
                    "dataset": dataset_label,
                    "cell_type": ct,
                    "gene": g,
                    "n_low": int(tot_lo),
                    "n_high": int(tot_hi),
                    "n_regions_matched": int(len(strata)) if used_region_strat else 0,
                    "region_stratified": bool(used_region_strat),
                    "mean_low": float(m_lo[gi]),
                    "mean_high": float(m_hi[gi]),
                    "log2fc": float(lfc[gi]),
                    "z_stat": float(z_stat[gi]),
                    "pval": float(pvals[gi]),
                    "fdr": float(fdrs[gi]),
                    "direction": "up_low_coh" if lfc[gi] > 0 else "down_low_coh",
                }
            )

        sig_mask = (fdrs < 0.05) & (np.abs(lfc) >= 0.15)
        sig_up = np.where((fdrs < 0.05) & (lfc >= 0.15))[0]
        sig_dn = np.where((fdrs < 0.05) & (lfc <= -0.15))[0]
        top_up = [genes[i] for i in sig_up[np.argsort(z_stat[sig_up])[::-1][:5]]]
        top_dn = [genes[i] for i in sig_dn[np.argsort(z_stat[sig_dn])[:5]]]
        top10_lfc = float(np.mean(np.sort(np.abs(lfc))[-min(10, n_genes) :]))
        ct_summary_rows.append(
            {
                "dataset": dataset_label,
                "cell_type": ct,
                "n_low": int(tot_lo),
                "n_high": int(tot_hi),
                "n_regions_matched": int(len(strata)) if used_region_strat else 0,
                "n_sig_fdr05": int(sig_mask.sum()),
                "n_sig_up": int(len(sig_up)),
                "n_sig_down": int(len(sig_dn)),
                "mean_abs_lfc_top10": top10_lfc,
                "top_up_genes": ";".join(top_up),
                "top_down_genes": ";".join(top_dn),
            }
        )

    deg_df = pd.DataFrame(deg_records)
    if len(deg_df) > 0:
        _, fdr_glob, _, _ = multipletests(deg_df["pval"].to_numpy(dtype=float), method="fdr_bh")
        deg_df["fdr_global"] = fdr_glob
    ct_summary_df = (
        pd.DataFrame(ct_summary_rows).sort_values(["n_sig_fdr05", "mean_abs_lfc_top10"], ascending=False).reset_index(drop=True)
        if ct_summary_rows
        else pd.DataFrame()
    )

    # Panel-background-aware pathway enrichment on low-coherence-reprogrammed genes (up, down, and recurrent)
    pw_dfs = []
    if libraries and len(deg_df) > 0 and len(ct_summary_df) > 0:
        panel_upper = {g.upper() for g in genes}
        top_cts_pw = ct_summary_df.head(6)["cell_type"].tolist()
        for ct in top_cts_pw:
            for dir_lbl, mask_dir in [
                ("up_low_coh", (deg_df["cell_type"] == ct) & (deg_df["fdr"] < 0.05) & (deg_df["log2fc"] >= 0.15)),
                ("down_low_coh", (deg_df["cell_type"] == ct) & (deg_df["fdr"] < 0.05) & (deg_df["log2fc"] <= -0.15)),
            ]:
                sub = deg_df[mask_dir]
                if len(sub) < 6:
                    continue
                q_genes = {g.upper() for g in sub.sort_values("z_stat", key=np.abs, ascending=False).head(120)["gene"]}
                res = _fisher_panel_ora(q_genes, panel_upper, libraries, min_panel_genes=min_panel_genes)
                if len(res) > 0:
                    res.insert(0, "direction", dir_lbl)
                    res.insert(0, "cell_type", ct)
                    res.insert(0, "dataset", dataset_label)
                    pw_dfs.append(res)
        # Also pooled recurrently low-coherence-reprogrammed genes (significant in >= 2 cell types)
        for dir_lbl, mask_dir in [
            ("up_low_coh", (deg_df["fdr"] < 0.05) & (deg_df["log2fc"] >= 0.15)),
            ("down_low_coh", (deg_df["fdr"] < 0.05) & (deg_df["log2fc"] <= -0.15)),
        ]:
            sub_sig = deg_df[mask_dir]
            rec_counts = sub_sig.groupby("gene")["cell_type"].nunique()
            rec_genes = {g.upper() for g in rec_counts[rec_counts >= 2].index}
            if len(rec_genes) >= 6:
                res = _fisher_panel_ora(rec_genes, panel_upper, libraries, min_panel_genes=min_panel_genes)
                if len(res) > 0:
                    res.insert(0, "direction", dir_lbl)
                    res.insert(0, "cell_type", "RECURRENT_MULTI_CT")
                    res.insert(0, "dataset", dataset_label)
                    pw_dfs.append(res)

    pw_df = pd.concat(pw_dfs, ignore_index=True) if pw_dfs else pd.DataFrame()
    return deg_df, ct_summary_df, pw_df


# ---------------------------------------------------------------------------
# 11. Reusable CSV Table Builder & Exporter
# ---------------------------------------------------------------------------
def build_ma_summary_table(
    adata_A: ad.AnnData,
    niche_A: dict,
    wl_disc: dict,
    comp_A: pd.DataFrame,
    focal_A: pd.DataFrame,
    deg_A: pd.DataFrame,
    adata_B: ad.AnnData,
    niche_B: dict,
    transfer: dict,
    wl_per_ma_df: pd.DataFrame,
    region_col_A: Optional[str] = None,
) -> pd.DataFrame:
    """Create a comprehensive per-MA summary CSV joining structure, localization, DEGs, and transfer."""
    n_clusters = wl_disc["n_clusters"]
    clusters_A = wl_disc["clusters"]
    pred_B = transfer["pred_clusters"]
    reg_all = adata_A.obs[region_col_A].astype(str).to_numpy() if (region_col_A and region_col_A in adata_A.obs.columns) else None

    rows = []
    for c in range(n_clusters):
        ma_name = f"MA {c + 1}"
        m_a = np.where(clusters_A == c)[0]
        m_b = np.where(pred_B == c)[0]
        cells_a = np.unique(np.concatenate([niche_A["neighbor_pos"][i] for i in m_a])) if len(m_a) else np.array([], dtype=int)
        cells_b = np.unique(np.concatenate([niche_B["neighbor_pos"][i] for i in m_b])) if len(m_b) else np.array([], dtype=int)

        top_comp = comp_A.loc[ma_name].sort_values(ascending=False).head(3)
        top_comp_str = "; ".join(f"{ct} ({v*100:.1f}%)" for ct, v in top_comp.items() if v > 0.01)
        top_foc = focal_A.loc[ma_name].sort_values(ascending=False).head(3)
        top_foc_str = "; ".join(f"{ct} ({v:+.2f})" for ct, v in top_foc.items())

        if reg_all is not None and len(m_a) > 0:
            rc = pd.Series(reg_all[niche_A["center_pos"][m_a]]).value_counts(normalize=True)
            rc = rc[~rc.index.isin(["nan", "None", "unassigned", "Unannotated"])]
            top_reg_str = "; ".join(f"{r} ({v*100:.1f}%)" for r, v in rc.head(3).items())
        else:
            top_reg_str = ""

        sub_deg = deg_A[(deg_A["MA"] == ma_name) & (deg_A["log2fc"] > 0)].sort_values(["z_stat", "log2fc"], ascending=False)
        top_mk = "; ".join(sub_deg["gene"].head(6).tolist())
        n_sig_deg = int(((deg_A["MA"] == ma_name) & (deg_A["log2fc"] > 0.20) & (deg_A["fdr"] < 0.05)).sum())

        wl_row = wl_per_ma_df[wl_per_ma_df["MA"] == ma_name].iloc[0]
        rows.append(
            {
                "MA": ma_name,
                "n_graphs_ref": int(len(m_a)),
                "n_graphs_query": int(len(m_b)),
                "n_unique_cells_ref": int(len(cells_a)),
                "n_unique_cells_query": int(len(cells_b)),
                "top_neighbor_cell_types_ref": top_comp_str,
                "top_focal_enriched_ref": top_foc_str,
                "top_anatomical_regions_ref": top_reg_str,
                "top_marker_genes_ref": top_mk,
                "n_sig_up_degs_ref": n_sig_deg,
                "query_median_wl_sim": float(wl_row["real_median_wl_sim"]) if pd.notna(wl_row["real_median_wl_sim"]) else np.nan,
                "null_q95_cutoff": float(wl_row["null_q95_cutoff"]),
                "median_perm_z": float(wl_row["median_perm_z"]) if pd.notna(wl_row["median_perm_z"]) else np.nan,
                "frac_pass_null_q95": float(wl_row["frac_pass_null_q95"]),
                "transfer_status": str(wl_row["transfer_status"]),
                "comp_pearson_r": float(wl_row["comp_pearson_r"]) if pd.notna(wl_row["comp_pearson_r"]) else np.nan,
                "mol_pearson_r": float(wl_row["mol_pearson_r"]) if pd.notna(wl_row["mol_pearson_r"]) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def export_cohort_tables(
    out_dir: str | Path,
    ma_summary: pd.DataFrame,
    ma_degs_ref: pd.DataFrame,
    ma_degs_query: pd.DataFrame,
    coherence_contrast_degs: pd.DataFrame,
    pathway_enrichment: pd.DataFrame,
    wl_transfer_per_ma: pd.DataFrame,
    liana_lr: Optional[pd.DataFrame] = None,
    sex_within_ma_rewiring: Optional[pd.DataFrame] = None,
    coherence_ct_summary: Optional[pd.DataFrame] = None,
    coherence_pathways: Optional[pd.DataFrame] = None,
) -> Path:
    """Write all reusable CSV tables under `<out_dir>/tables/`."""
    tdir = Path(out_dir) / "tables"
    tdir.mkdir(parents=True, exist_ok=True)
    ma_summary.to_csv(tdir / "ma_summary.csv", index=False)
    ma_degs_ref.to_csv(tdir / "ma_degs_ref.csv", index=False)
    ma_degs_query.to_csv(tdir / "ma_degs_query.csv", index=False)
    coherence_contrast_degs.to_csv(tdir / "coherence_contrast_degs.csv", index=False)
    pathway_enrichment.to_csv(tdir / "pathway_enrichment.csv", index=False)
    wl_transfer_per_ma.to_csv(tdir / "wl_transfer_per_ma.csv", index=False)
    if liana_lr is not None and len(liana_lr) > 0:
        liana_lr.to_csv(tdir / "liana_lr.csv", index=False)
    if sex_within_ma_rewiring is not None and len(sex_within_ma_rewiring) > 0:
        sex_within_ma_rewiring.to_csv(tdir / "sex_within_ma_rewiring.csv", index=False)
    if coherence_ct_summary is not None and len(coherence_ct_summary) > 0:
        coherence_ct_summary.to_csv(tdir / "coherence_contrast_ct_summary.csv", index=False)
    if coherence_pathways is not None and len(coherence_pathways) > 0:
        coherence_pathways.to_csv(tdir / "coherence_contrast_pathways.csv", index=False)
    return tdir


# ---------------------------------------------------------------------------
# 12. Dedicated Functional, Pathway, Rewiring & Coherence Reprogramming Figures
# ---------------------------------------------------------------------------
def plot_starmap_functional_pathways(
    pw_ref: pd.DataFrame,
    pw_query: pd.DataFrame,
    pw_conc: dict,
    n_clusters: int = 5,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """STARmap PLUS: Panel-background-aware GO BP & Reactome enrichment + sagittal1->2 concordance."""
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.5, 6.2), gridspec_kw={"width_ratios": [1.35, 1.35, 0.95]}, constrained_layout=True)

    for ax, lib_name, panel_title in [
        (axes[0], "GO_BP", "a. Panel-Aware GO Biological Process (N=1,022 bg)"),
        (axes[1], "Reactome", "b. Panel-Aware Reactome Pathways (N=1,022 bg)"),
    ]:
        sub = pw_ref[pw_ref["library"] == lib_name].copy()
        if len(sub) == 0:
            ax.set_title(panel_title + "\n(no terms)")
            ax.axis("off")
            continue
        # Select top 3 terms per MA
        picked = []
        for c in range(n_clusters):
            ma = f"MA {c + 1}"
            s_ma = sub[(sub["MA"] == ma) & (sub["overlap_count"] >= 2)].sort_values(["pval", "fold_enrichment"], ascending=[True, False])
            cnt = 0
            for pw in s_ma["pathway_clean"]:
                if pw not in picked:
                    picked.append(pw)
                    cnt += 1
                if cnt >= 3:
                    break
        sub_p = sub[sub["pathway_clean"].isin(picked)].copy()
        sub_p["neglog10p"] = -np.log10(np.clip(sub_p["pval"].to_numpy(dtype=float), 1e-12, 1.0))
        piv = sub_p.pivot_table(index="pathway_clean", columns="MA", values="neglog10p", aggfunc="max", fill_value=0.0)
        piv_fdr = sub_p.pivot_table(index="pathway_clean", columns="MA", values="fdr", aggfunc="min", fill_value=1.0)
        ma_cols = [f"MA {i + 1}" for i in range(n_clusters) if f"MA {i + 1}" in piv.columns]
        piv = piv.reindex(index=picked, columns=ma_cols, fill_value=0.0)
        piv_fdr = piv_fdr.reindex(index=picked, columns=ma_cols, fill_value=1.0)

        annot = pd.DataFrame(
            np.where(piv_fdr.to_numpy() < 0.01, "**", np.where(piv_fdr.to_numpy() < 0.05, "*", "")),
            index=piv_fdr.index,
            columns=piv_fdr.columns,
        )
        sns.heatmap(
            piv, ax=ax, cmap="YlGnBu", linewidths=0.4, vmin=0, vmax=max(5.0, float(piv.to_numpy().max()) * 0.9),
            annot=annot, fmt="", annot_kws={"size": 9.5, "color": "black"},
            cbar_kws={"label": "-log10(p)  (* FDR<0.05, ** <0.01)"},
        )
        ax.set_title(panel_title)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelsize=8.0)

    # Panel c: Cross-section pathway enrichment concordance (sagittal1 vs sagittal2)
    ax = axes[2]
    ma_lbls = [f"MA {i + 1}" for i in range(n_clusters)]
    sns.heatmap(
        pd.DataFrame(pw_conc["corr_mat"], index=[f"sag1 {m}" for m in ma_lbls], columns=[f"sag2 {m}" for m in ma_lbls]),
        ax=ax, cmap="RdBu_r", center=0.0, vmin=-0.5, vmax=1.0, annot=True, fmt=".2f", linewidths=0.4,
        cbar_kws={"label": "Pathway -log10(p) Pearson r"},
    )
    ax.set_title(
        f"c. Cross-Section Pathway Concordance\n(diag r={pw_conc['diag_r']:.2f} vs off-diag {pw_conc['offdiag_r']:.2f})"
    )
    ax.tick_params(axis="x", rotation=35)

    fig.suptitle("STARmap PLUS Whole-Brain MAs: Panel-Background-Controlled Pathway Enrichment", fontsize=12.5, fontweight="bold", y=1.02)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_starmap_coherence_reprogramming(
    coh_deg: pd.DataFrame,
    coh_ct_sum: pd.DataFrame,
    coh_pw: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """STARmap PLUS: Same-cell-type, same-region low- vs high-coherence transcriptional & pathway reprogramming."""
    set_pub_style()
    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.8), gridspec_kw={"width_ratios": [1.0, 1.35, 1.25]}, constrained_layout=True)

    # Panel a: Top reprogrammed cell types (stacked up/down BH-FDR DEGs)
    ax = axes[0]
    top_ct = coh_ct_sum.head(12).iloc[::-1]
    y = np.arange(len(top_ct))
    ax.barh(y, top_ct["n_sig_up"], color="#E64B35", alpha=0.9, label="Up at low-coh MA anchor")
    ax.barh(y, -top_ct["n_sig_down"], color="#3C5488", alpha=0.9, label="Down at low-coh MA anchor")
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{ct[:22]} (R={r})" for ct, r in zip(top_ct["cell_type"], top_ct["n_regions_matched"])], fontsize=8.0)
    ax.set_xlabel("BH-FDR < 0.05 DEGs (|log2FC| >= 0.15)")
    ax.set_title("a. Same-Cell-Type, Same-Region\nCoherence Reprogramming")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel b: Top reprogrammed genes heatmap across top 8 cell types
    ax = axes[1]
    top8_cts = coh_ct_sum.head(8)["cell_type"].tolist()
    sub = coh_deg[coh_deg["cell_type"].isin(top8_cts)].copy()
    sig_g = sub[(sub["fdr"] < 0.05) & (sub["log2fc"].abs() >= 0.20)].sort_values("z_stat", key=np.abs, ascending=False)
    picked_genes = []
    for g in sig_g["gene"]:
        if g not in picked_genes:
            picked_genes.append(g)
        if len(picked_genes) >= 18:
            break
    piv = sub[sub["gene"].isin(picked_genes)].pivot_table(index="gene", columns="cell_type", values="log2fc", fill_value=0.0)
    piv = piv.reindex(index=picked_genes, columns=top8_cts, fill_value=0.0)
    piv.columns = [c[:16] for c in piv.columns]
    sns.heatmap(
        piv, ax=ax, cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0, linewidths=0.35,
        cbar_kws={"label": "Low vs High Coherence log2FC"},
    )
    ax.set_title("b. Top Coherence-Reprogrammed Genes\n(Stratified Within Cell Type & Region)")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=40, labelsize=8.0)
    ax.tick_params(axis="y", labelsize=8.0)

    # Panel c: Panel-background-aware pathways enriched among coherence-reprogrammed genes
    ax = axes[2]
    if coh_pw is not None and len(coh_pw) > 0:
        sub_pw = coh_pw[coh_pw["overlap_count"] >= 3].sort_values(["fdr", "pval"]).drop_duplicates("pathway_clean").head(12)
        if len(sub_pw) < 4:
            sub_pw = coh_pw[coh_pw["overlap_count"] >= 2].sort_values(["fdr", "pval"]).drop_duplicates("pathway_clean").head(12)
        sub_pw = sub_pw.iloc[::-1]
        if len(sub_pw) > 0:
            vals = -np.log10(np.clip(sub_pw["fdr"].to_numpy(dtype=float), 1e-12, 1.0))
            dirs = sub_pw["direction"].tolist() if "direction" in sub_pw.columns else ["up_low_coh"] * len(sub_pw)
            cols = ["#E64B35" if d == "up_low_coh" else "#3C5488" for d in dirs]
            lbls = [f"{r['pathway_clean'][:34]} [{r['cell_type'][:10]}]" for _, r in sub_pw.iterrows()]
            ax.barh(range(len(sub_pw)), vals, color=cols, alpha=0.9, edgecolor="#222222", lw=0.4)
            ax.axvline(-np.log10(0.05), color="#111111", ls="--", lw=1.0, label="FDR = 0.05")
            ax.set_yticks(range(len(sub_pw)))
            ax.set_yticklabels(lbls, fontsize=7.5)
            ax.set_xlabel("-log10(BH-FDR) [panel N=1,022 bg]")
            ax.set_title("c. Enriched Reprogramming Pathways\n(Red: Up / Blue: Down at Low-Coh)")
            ax.legend(fontsize=7.6, frameon=True)
        else:
            ax.axis("off")
    else:
        ax.axis("off")

    fig.suptitle("STARmap PLUS sagittal1: Coherence-Dependent Same-Cell-Type Transcriptional Reprogramming", fontsize=12.5, fontweight="bold", y=1.02)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_hypothalamus_functional_and_coherence(
    mod_mean_F: pd.DataFrame,
    mod_mean_M: pd.DataFrame,
    sex_df: pd.DataFrame,
    coh_deg: pd.DataFrame,
    coh_ct_sum: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Hypothalamus: (a) Curated functional modules (F & M), (b) Female vs Male within-MA rewiring,
    (c) Same-cell-type, same-nucleus coherence reprogramming counts, (d) Top coherence-reprogrammed genes."""
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.6), constrained_layout=True)

    # Panel a: Curated functional module activity across MAs (Animal 1 F) with F-vs-M concordance annotation
    ax = axes[0, 0]
    m_show = mod_mean_F.copy()
    m_show.columns = [c.replace("_", " ") for c in m_show.columns]
    v_f = mod_mean_F.to_numpy(dtype=float).ravel()
    v_m = mod_mean_M.to_numpy(dtype=float).ravel()
    mod_r = float(pearsonr(v_f, v_m)[0]) if (v_f.std() > 0 and v_m.std() > 0) else 0.0
    sns.heatmap(
        m_show, ax=ax, cmap="RdBu_r", center=0.0, vmin=-0.9, vmax=0.9, annot=True, fmt=".2f",
        annot_kws={"size": 7.6}, linewidths=0.4, cbar_kws={"label": "Mean module z-score (Animal 1 F)"},
    )
    ax.set_title(f"a. Hypothalamus Curated Functional Modules (155-gene panel)\n(Animal 1 F vs Animal 7 M concordance r = {mod_r:.3f})")
    ax.tick_params(axis="x", rotation=32, labelsize=8.0)

    # Panel b: Female vs Male within-MA differential rewiring (MA-specific DiD + key hormone/neuropeptide genes)
    ax = axes[0, 1]
    sub_sex = sex_df[sex_df["scope"] == "ma_overall"].copy()
    # Focus on top sex-rewired genes by max |did_log2fc| with did_fdr < 0.05
    sig_sex = sub_sex[sub_sex["did_fdr"] < 0.05].copy()
    if len(sig_sex) == 0:
        sig_sex = sub_sex.copy()
    top_sex_genes = (
        sig_sex.assign(abs_did=sig_sex["did_log2fc_F_vs_M"].abs())
        .groupby("feature")["abs_did"]
        .max()
        .sort_values(ascending=False)
        .head(14)
        .index.tolist()
    )
    # Always include Esr1 / Ar / Pgr / Oxtr if present in panel
    for key_g in ("Esr1", "Ar", "Pgr", "Gal", "Oxt"):
        if key_g in sub_sex["feature"].values and key_g not in top_sex_genes:
            top_sex_genes[-1] = key_g
    piv_sex = sub_sex[sub_sex["feature"].isin(top_sex_genes)].pivot_table(
        index="MA", columns="feature", values="did_log2fc_F_vs_M", fill_value=0.0
    )
    piv_fdr = sub_sex[sub_sex["feature"].isin(top_sex_genes)].pivot_table(
        index="MA", columns="feature", values="did_fdr", fill_value=1.0
    )
    ma_ord = sorted(piv_sex.index, key=lambda x: int(x.split()[-1]))
    piv_sex = piv_sex.loc[ma_ord, top_sex_genes]
    piv_fdr = piv_fdr.loc[ma_ord, top_sex_genes]
    ann_s = pd.DataFrame(
        np.where(piv_fdr.to_numpy() < 0.01, "*", ""),
        index=piv_fdr.index,
        columns=piv_fdr.columns,
    )
    sns.heatmap(
        piv_sex, ax=ax, cmap="PiYG", center=0.0, vmin=-0.8, vmax=0.8, linewidths=0.4,
        annot=ann_s, fmt="", annot_kws={"size": 9.0, "color": "black"},
        cbar_kws={"label": "MA-Specific F vs M DiD log2FC (* FDR<0.01)"},
    )
    ax.set_title("b. Female (A1) vs Male (A7) Within-MA Molecular Rewiring\n(Controlling for Global Sex Baseline)")
    ax.tick_params(axis="x", rotation=40, labelsize=8.2)

    # Panel c: Same-cell-class, same-nucleus low- vs high-coherence reprogramming
    ax = axes[1, 0]
    top_ct = coh_ct_sum.head(12).iloc[::-1]
    y = np.arange(len(top_ct))
    ax.barh(y, top_ct["n_sig_up"], color="#E64B35", alpha=0.9, label="Up at low-coh MA anchor")
    ax.barh(y, -top_ct["n_sig_down"], color="#3C5488", alpha=0.9, label="Down at low-coh MA anchor")
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{ct} (Nuc={r})" for ct, r in zip(top_ct["cell_type"], top_ct["n_regions_matched"])], fontsize=8.2)
    ax.set_xlabel("BH-FDR < 0.05 DEGs (|log2FC| >= 0.15, of 155 genes)")
    ax.set_title("c. Same-Cell-Class, Same-Nucleus Coherence Reprogramming")
    ax.legend(loc="lower right", fontsize=7.8, frameon=True)

    # Panel d: Top coherence-reprogrammed genes across top 8 hypothalamic cell classes
    ax = axes[1, 1]
    top8 = coh_ct_sum.head(8)["cell_type"].tolist()
    sub_c = coh_deg[coh_deg["cell_type"].isin(top8)].copy()
    sig_cg = sub_c[(sub_c["fdr"] < 0.05) & (sub_c["log2fc"].abs() >= 0.15)].sort_values("z_stat", key=np.abs, ascending=False)
    picked_g = []
    for g in sig_cg["gene"]:
        if g not in picked_g:
            picked_g.append(g)
        if len(picked_g) >= 16:
            break
    if picked_g:
        piv_c = sub_c[sub_c["gene"].isin(picked_g)].pivot_table(index="gene", columns="cell_type", values="log2fc", fill_value=0.0)
        piv_c = piv_c.reindex(index=picked_g, columns=top8, fill_value=0.0)
        sns.heatmap(
            piv_c, ax=ax, cmap="RdBu_r", center=0.0, vmin=-0.9, vmax=0.9, linewidths=0.35,
            cbar_kws={"label": "Low vs High Coherence log2FC"},
        )
    ax.set_title("d. Top Coherence-Reprogrammed Genes Across Cell Classes")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=38, labelsize=8.0)
    ax.tick_params(axis="y", labelsize=8.2)

    fig.suptitle("MERFISH Hypothalamus: Curated Functional Modules, Sex-Specific Within-MA Rewiring & Coherence Reprogramming", fontsize=12.5, fontweight="bold", y=1.015)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig


def plot_cross_platform_functional_specificity_coherence(
    wl_per_ma_df: pd.DataFrame,
    transfer: dict,
    pw_conc_all: dict,
    pw_conc_robust: dict,
    coh_deg_A: pd.DataFrame,
    coh_ct_A: pd.DataFrame,
    coh_deg_B: pd.DataFrame,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Cross-Platform: (a) WL null-calibrated specificity cutoff flagging posterior well06 MA 5,
    (b) Cross-technology panel-aware pathway concordance, (c) Same-cell-type coherence reprogramming,
    (d) Cross-platform concordance of same-cell-type coherence reprogramming."""
    set_pub_style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.6), constrained_layout=True)

    # Panel a: WL null-calibrated specificity cutoff per MA
    ax = axes[0, 0]
    n_ma = len(wl_per_ma_df)
    x = np.arange(n_ma)
    bar_cols = [
        "#00A087" if st == "robust" else "#D97706"
        for st in wl_per_ma_df["transfer_status"]
    ]
    real_vals = wl_per_ma_df["real_median_wl_sim"].fillna(0.0).to_numpy()
    q95_vals = wl_per_ma_df["null_q95_cutoff"].to_numpy()
    null_meds = wl_per_ma_df["null_median_wl_sim"].to_numpy()

    ax.bar(x - 0.16, real_vals, width=0.32, color=bar_cols, edgecolor="#222222", lw=0.6, label="Real STARmap well06 median WL sim")
    ax.bar(x + 0.16, null_meds, width=0.32, color="#CBD5E1", edgecolor="#475569", lw=0.6, label="Permuted-label null median")
    for i in range(n_ma):
        ax.plot([i - 0.36, i + 0.36], [q95_vals[i], q95_vals[i]], color="#E64B35", lw=2.2, ls="--")
        st_lbl = "ROBUST" if wl_per_ma_df["transfer_status"].iloc[i] == "robust" else "UNMATCHED\n(low-conf)"
        ax.text(
            i,
            max(real_vals[i], q95_vals[i]) + 0.025,
            f"{st_lbl}\nz={wl_per_ma_df['median_perm_z'].iloc[i]:.1f}\nn={int(wl_per_ma_df['n_query_assigned'].iloc[i])}",
            ha="center", va="bottom", fontsize=7.6,
            color="#065F46" if wl_per_ma_df["transfer_status"].iloc[i] == "robust" else "#B45309",
            fontweight="bold",
        )
    ax.plot([], [], color="#E64B35", lw=2.2, ls="--", label="Per-MA 95th-pct permutation null")
    if "wl_fidelity_floor" in wl_per_ma_df.columns:
        floor_v = float(wl_per_ma_df["wl_fidelity_floor"].iloc[0])
        ax.axhline(floor_v, color="#1D4ED8", lw=1.6, ls=":", label=f"Null-calibrated fidelity floor ({floor_v:.2f})")
    ax.set_xticks(x)
    ax.set_xticklabels(wl_per_ma_df["MA"].tolist())
    ax.set_ylim(0, min(1.18, float(max(real_vals.max(), q95_vals.max())) + 0.22))
    ax.set_ylabel("Top-k WL Graph-Kernel Similarity")
    ax.set_title("a. WL Null-Calibrated Specificity Thresholding\n(Flags Absent Posterior well06 V-SVZ MA 5)")
    ax.legend(loc="lower left", fontsize=7.6, frameon=True)

    # Panel b: Cross-technology panel-background-aware pathway concordance
    ax = axes[0, 1]
    ma_lbls = [f"MA {i + 1}" for i in range(n_ma)]
    sns.heatmap(
        pd.DataFrame(pw_conc_all["corr_mat"], index=[f"MERFISH {m}" for m in ma_lbls], columns=[f"STARmap {m}" for m in ma_lbls]),
        ax=ax, cmap="RdBu_r", center=0.0, vmin=-0.5, vmax=1.0, annot=True, fmt=".2f", linewidths=0.4,
        cbar_kws={"label": "Pathway -log10(p) Pearson r (N=432 bg)"},
    )
    ax.set_title(
        f"b. Cross-Technology Pathway Concordance\n(Robust MAs diag r={pw_conc_robust['diag_r']:.2f} vs off-diag {pw_conc_robust['offdiag_r']:.2f})"
    )
    ax.tick_params(axis="x", rotation=35)

    # Panel c: Same-cell-type, same-domain coherence reprogramming counts in MERFISH
    ax = axes[1, 0]
    top_ct = coh_ct_A.head(10).iloc[::-1]
    y = np.arange(len(top_ct))
    ax.barh(y, top_ct["n_sig_up"], color="#E64B35", alpha=0.9, label="Up at low-coh MA anchor")
    ax.barh(y, -top_ct["n_sig_down"], color="#3C5488", alpha=0.9, label="Down at low-coh MA anchor")
    ax.axvline(0, color="#222222", lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{ct[:22]} (Dom={r})" for ct, r in zip(top_ct["cell_type"], top_ct["n_regions_matched"])], fontsize=8.0)
    ax.set_xlabel("BH-FDR < 0.05 DEGs (|log2FC| >= 0.15, of 432 genes)")
    ax.set_title("c. Same-Cell-Type, Same-Domain Coherence Reprogramming\n(MERFISH C57BL6J-1.050)")
    ax.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel d: Cross-technology concordance of same-cell-type coherence reprogramming log2FC
    ax = axes[1, 1]
    merged_coh = coh_deg_A.merge(coh_deg_B, on=["cell_type", "gene"], suffixes=("_mer", "_star"))
    if len(merged_coh) > 5:
        r_coh, p_coh = pearsonr(merged_coh["log2fc_mer"], merged_coh["log2fc_star"])
        rho_coh, _ = spearmanr(merged_coh["log2fc_mer"], merged_coh["log2fc_star"])
        both_sig = (merged_coh["fdr_mer"] < 0.05) & (merged_coh["fdr_star"] < 0.05)
        ax.scatter(merged_coh.loc[~both_sig, "log2fc_mer"], merged_coh.loc[~both_sig, "log2fc_star"], s=10, alpha=0.28, color="#94A3B8", linewidths=0, rasterized=True)
        ax.scatter(merged_coh.loc[both_sig, "log2fc_mer"], merged_coh.loc[both_sig, "log2fc_star"], s=18, alpha=0.82, color="#E64B35", linewidths=0, label=f"Both FDR<0.05 (n={int(both_sig.sum())})")
        lim = max(0.8, float(np.quantile(np.abs(np.concatenate([merged_coh["log2fc_mer"], merged_coh["log2fc_star"]])), 0.995)) * 1.1)
        ax.axhline(0, color="#64748B", lw=0.6, ls=":")
        ax.axvline(0, color="#64748B", lw=0.6, ls=":")
        ax.plot([-lim, lim], [-lim, lim], "k--", lw=0.9, alpha=0.5)
        # Annotate top 6 concordant cell-type/gene pairs
        top_ann = merged_coh[both_sig].assign(prod=merged_coh["log2fc_mer"] * merged_coh["log2fc_star"]).sort_values("prod", ascending=False).head(6)
        for _, row in top_ann.iterrows():
            ax.text(row["log2fc_mer"], row["log2fc_star"], f" {row['gene']} ({row['cell_type'][:6]})", fontsize=7.0, color="#1E293B")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("MERFISH Low- vs High-Coherence log2FC")
        ax.set_ylabel("STARmap PLUS Low- vs High-Coherence log2FC")
        ax.set_title(f"d. Cross-Platform Reprogramming Concordance\n(Pearson r={r_coh:.3f}, Spearman ρ={rho_coh:.3f}, p={p_coh:.1e})")
        ax.legend(loc="upper left", fontsize=7.8, frameon=True)
    else:
        ax.axis("off")

    fig.suptitle("Cross-Technology Transfer (MERFISH → STARmap PLUS): Specificity Control, Pathway Concordance & Coherence Reprogramming", fontsize=12.2, fontweight="bold", y=1.015)
    if save_path:
        fig.savefig(save_path, bbox_inches="tight")
    return fig

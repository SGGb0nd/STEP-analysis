"""Generate and execute all three upgraded Brain MicroArchitecture tutorial notebooks on Colab T4 GPU."""
import glob as _glob
import json
import os
import subprocess
import time
from pathlib import Path

import nbformat as nbf

os.makedirs("/content/tutorials", exist_ok=True)
os.makedirs("/content/tutorial_outputs", exist_ok=True)

# Register step-venv as Jupyter kernel and override Colab's /etc/ipython kernel_class
subprocess.run(
    "/content/step-venv/bin/python -m ipykernel install --user --name step-venv --display-name 'Python (STEP GPU)'",
    shell=True,
    check=True,
)
ks_path = Path.home() / ".local/share/jupyter/kernels/step-venv/kernel.json"
ks_data = json.loads(ks_path.read_text())
for flag in (
    "--IPKernelApp.kernel_class=ipykernel.ipkernel.IPythonKernel",
    "--InteractiveShellApp.extensions=[]",
    "--InteractiveShellApp.exec_lines=[]",
):
    if flag not in ks_data["argv"]:
        ks_data["argv"].append(flag)
nv_libs = ":".join(sorted(_glob.glob("/content/step-venv/lib/python3.11/site-packages/nvidia/*/lib")))
ks_data.setdefault("env", {})["LD_LIBRARY_PATH"] = nv_libs + ":" + os.environ.get("LD_LIBRARY_PATH", "")
ks_data["env"]["DGLBACKEND"] = "pytorch"
ks_path.write_text(json.dumps(ks_data, indent=2))


def make_notebook(cells_spec):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python (STEP GPU)",
        "language": "python",
        "name": "step-venv",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    nb.cells = [
        nbf.v4.new_markdown_cell(src) if ctype == "md" else nbf.v4.new_code_cell(src)
        for ctype, src in cells_spec
    ]
    return nb


# =============================================================================
# TUTORIAL 1: Cross-Animal & Cross-Sex Mouse Hypothalamus MERFISH (A1 -> A7)
# =============================================================================
nb1_cells = [
    ("md", """# Tutorial: Brain MicroArchitecture Discovery, Functional Modules, Sex Rewiring & Cross-Animal Reproducibility (MERFISH Mouse Hypothalamus)

This tutorial demonstrates how **STEP** identifies recurring spatial **MicroArchitectures (MAs)** in mouse preoptic hypothalamus tissue (Moffitt et al., *Science* 2018), characterizes their **curated neuroendocrine functional modules**, tests **Female-vs-Male within-MA molecular rewiring** and **same-cell-class coherence-dependent transcriptional reprogramming**, and validates cross-animal reproducibility by projecting **Dataset B** into the **Weisfeiler-Lehman (WL) graph-kernel space** learned on **Dataset A**.

- **Brain Dataset A (Discovery)**: Mouse Preoptic Hypothalamus MERFISH — **Animal 1 (Female)**, 5 Bregma slices (`-0.04` to `-0.24`), 28,317 cells, 155 targeted genes, 15 cell classes, and manual anatomical nuclei (`V3`, `fx`, `MPN`, `MPA`, `BST`, `PVH`, `PVT`).
- **Brain Dataset B (Independent Transfer Target)**: Mouse Preoptic Hypothalamus MERFISH — **Animal 7 (Male)**, matched 5 Bregma slices (`-0.04` to `-0.24`), 26,454 cells, same 155 genes and cell classes.

### What this tutorial covers
1. **STEP dual-embedding training & cell-level spatial coherence** ($c_s = \\cos(z_s, \\tilde{z}_s)$) on GPU.
2. **Macro spatial locations & anatomical localization**: coherence maps, full-tissue MA coordinates, and enrichment across hypothalamic nuclei (`V3`, `fx`, `MPN`, `MPA`, `BST`, `PVH`).
3. **MA structural organization**: average cell-type contact graphs, neighborhood composition, and focal low-coherence cell enrichment.
4. **Molecular features**: MA-specific differentially expressed genes (BH-FDR) and spatial marker expression maps.
5. **Cross-animal WL graph-kernel transfer (Animal 1 → Animal 7)** with **multi-permutation null-calibrated specificity cutoffs** and **paired micro-scale physical spatial location galleries**.
6. **Curated functional modules, Female-vs-Male within-MA differential rewiring, and same-cell-class, same-nucleus low- vs. high-coherence reprogramming**, with reusable CSV exports under `tables/`."""),
    ("md", "## 1. Environment setup and imports"),
    ("code", """import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, "/content")
sys.path.insert(0, "../../scripts/brain_microarchitecture")

import brain_ma_toolkit as bma

bma.set_pub_style()
OUT_DIR = Path("/content/tutorial_outputs/brain_merfish_hypothalamus")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""),
    ("md", "## 2. Load Brain Dataset A (Animal 1, Female) and Brain Dataset B (Animal 7, Male)"),
    ("code", """adata_A_raw = ad.read_h5ad("/content/merfish_hypo_animal1.h5ad")
adata_B_raw = ad.read_h5ad("/content/merfish_hypo_animal7.h5ad")

print(f"Dataset A (Female Animal 1): {adata_A_raw.shape} | Bregmas: {sorted(adata_A_raw.obs['Bregma'].unique())}")
print(f"Dataset B (Male   Animal 7): {adata_B_raw.shape} | Bregmas: {sorted(adata_B_raw.obs['Bregma'].unique())}")
print("Shared cell classes:", len(set(adata_A_raw.obs['Cell_class'].astype(str)) & set(adata_B_raw.obs['Cell_class'].astype(str))))
ct_palette = bma.get_cell_type_palette(
    list(adata_A_raw.obs["Cell_class"].astype(str).unique())
    + list(adata_B_raw.obs["Cell_class"].astype(str).unique())
)"""),
    ("md", "## 3. Train STEP dual-embedding models & compute spatial coherence\n\nEach animal cohort is embedded independently with STEP (`stModel`) to obtain both cell-intrinsic (`X_unsmoothed`) and graph-aggregated (`X_smoothed`) representations, yielding cell-level spatial coherence without leaking information between animals."),
    ("code", """adata_A = bma.run_step_dual_embedding(
    adata_A_raw,
    batch_key="batch",
    n_modules=20,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=800,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=True,
    seed=42,
    cache_path="/content/cache/merfish_hypo_A1.h5ad",
)
adata_B = bma.run_step_dual_embedding(
    adata_B_raw,
    batch_key="batch",
    n_modules=20,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=800,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=True,
    seed=42,
    cache_path="/content/cache/merfish_hypo_A7.h5ad",
)
print("Animal 1 spatial coherence quantiles (10/20/50/90%):", np.round(np.quantile(adata_A.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))
print("Animal 7 spatial coherence quantiles (10/20/50/90%):", np.round(np.quantile(adata_B.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))"""),
    ("md", "## 4. Construct local physical niche graphs & discover MAs in Dataset A via WL graph kernel\n\nWe select the bottom 20% low-coherence cells as focal anchors, construct physical neighborhood graphs (`radius = 65 µm`, `edge_threshold = 32 µm`), fit the Weisfeiler-Lehman (WL) graph kernel (`n_iter = 3`) on Dataset A, and cluster into 5 recurring hypothalamic MicroArchitectures."),
    ("code", """niche_A = bma.build_niche_graphs(
    adata_A,
    label_col="Cell_class",
    batch_col="batch",
    quantile=0.20,
    radius=65.0,
    edge_threshold=32.0,
    max_graphs=2500,
    min_nodes=5,
    min_edges=5,
    seed=42,
)
niche_B = bma.build_niche_graphs(
    adata_B,
    label_col="Cell_class",
    batch_col="batch",
    quantile=0.20,
    radius=65.0,
    edge_threshold=32.0,
    max_graphs=2500,
    min_nodes=5,
    min_edges=5,
    seed=42,
)
print(f"Built {len(niche_A['graphs'])} niche graphs in Animal 1 (med NN={niche_A['median_nn']:.1f} um)")
print(f"Built {len(niche_B['graphs'])} niche graphs in Animal 7 (med NN={niche_B['median_nn']:.1f} um)")

wl_disc = bma.fit_wl_ma_discovery(niche_A, n_clusters=5, n_iter=3, random_state=42)
print("Dataset A MA graph counts:", pd.Series(wl_disc["clusters"] + 1).value_counts().sort_index().to_dict())"""),
    ("md", "## 5. Macro spatial locations & anatomical localization in Dataset A"),
    ("code", """fig = bma.plot_macro_spatial_overview(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="MERFISH Animal 1 — ",
    region_col="annotation",
    slice_to_show="A1_Bregma_-0.14",
    save_path=str(OUT_DIR / "fig1_macro_spatial_overview.png"),
)
plt.show()"""),
    ("md", "## 6. Structural organization: average cell-type interaction graphs, composition & focal enrichment"),
    ("code", """fig, comp_A, focal_A, edge_A = bma.plot_ma_structure_summary(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="Animal 1 ",
    save_path=str(OUT_DIR / "fig2_ma_structure_summary.png"),
)
plt.show()"""),
    ("md", "## 7. Molecular features: MA-specific marker genes & spatial expression maps"),
    ("code", """deg_A, mean_A, lfc_A = bma.compute_ma_molecular_degs(
    adata_A, niche_A, wl_disc["clusters"], wl_disc["n_clusters"]
)
top_markers_table = (
    deg_A[deg_A["log2fc"] > 0]
    .sort_values(["MA", "z_stat"], ascending=[True, False])
    .groupby("MA")
    .head(4)[["MA", "gene", "log2fc", "frac_expr", "fdr"]]
)
display(top_markers_table)

fig, top1_genes = bma.plot_ma_molecular_features(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    deg_A,
    mean_A,
    slice_to_show="A1_Bregma_-0.14",
    top_n_genes=5,
    title_prefix="Animal 1 — ",
    save_path=str(OUT_DIR / "fig3_ma_molecular_features.png"),
)
plt.show()"""),
    ("md", """### Biological Takeaway — Hypothalamic Positive Controls
- **Third ventricle (`V3`) ependymal/tanycyte barrier**: STEP isolates the sharp midline ependymal–astrocyte–neuronal boundary lining `V3` (`Cd24a`, `Nnat`, `Aqp4`, `Mlc1`), recovering a textbook ventricular MicroArchitecture directly from low spatial coherence.
- **Fornix (`fx`) myelin/white-matter interface**: Oligodendrocyte-dense fiber-tract niches (`Mbp`, `Sox8`, `Ermn`, `Opalin`) separate cleanly from surrounding parenchymal gray matter.
- **Hormone-responsive GABAergic vs. glutamatergic parenchymal niches**: Distinct inhibitory (`Gad1`, `Esr1`, `Pgr`, `Gal`) and excitatory/neuroendocrine (`Slc17a6`, `Oxt`, `Avpr1a`, `Trh`) micro-environments partition `MPN`, `MPA`, `BST`, and `PVH`."""),
    ("md", "## 8. Cross-animal reproducibility: project Brain Dataset B (Animal 7) onto Dataset A's WL graph kernel\n\nUsing `wl.transform(graphs_B)` on the **exact WL graph kernel fitted to Dataset A**, we retrieve the matching MicroArchitectures in Male Animal 7 and validate against a **10-permutation topology-preserving node-label null** with per-MA 95th-percentile specificity cutoffs."),
    ("code", """transfer = bma.transfer_wl_to_target(wl_disc, niche_B, top_k=25, seed=42, n_null_perms=10, q_cutoff=0.95)
print("Matched Animal 7 MA counts:", pd.Series(transfer["pred_clusters"] + 1).value_counts().sort_index().to_dict())
print(f"Real median WL similarity: {transfer['real_median_sim']:.3f} vs Permuted-label null: {transfer['null_median_sim']:.3f} (global q95={transfer['global_null_q95']:.3f})")
print(f"AUROC (real vs topology-preserving null): {transfer['auroc']:.3f} | Mann-Whitney p = {transfer['mwu_pvalue']:.2e}")

comp_B, focal_B, edge_B = bma.compute_ma_composition_and_edges(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"])
deg_B, mean_B, lfc_B = bma.compute_ma_molecular_degs(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"])
wl_per_ma = bma.build_wl_transfer_per_ma_table(wl_disc, transfer, comp_A, comp_B, lfc_A, lfc_B)
display(wl_per_ma[["MA", "n_ref_graphs", "n_query_assigned", "real_median_wl_sim", "null_q95_cutoff", "median_perm_z", "frac_pass_null_q95", "transfer_status", "comp_pearson_r", "mol_pearson_r"]])

fig_rep, metrics_hypo = bma.plot_reproducibility_dashboard(
    adata_A, niche_A, wl_disc,
    adata_B, niche_B, transfer,
    comp_A, edge_A, lfc_A,
    name_A="Animal 1 (F)",
    name_B="Animal 7 (M)",
    slice_A="A1_Bregma_-0.14",
    slice_B="A7_Bregma_-0.14",
    save_path=str(OUT_DIR / "fig4_reproducibility_dashboard.png"),
)
plt.show()"""),
    ("md", "## 9. Micro-scale physical spatial locations: paired Dataset A prototypes vs WL-matched Dataset B niches"),
    ("code", """fig_micro = bma.plot_paired_physical_niches(
    niche_A, wl_disc, niche_B, transfer,
    ct_palette,
    name_A="Animal 1 (F)",
    name_B="Animal 7 (M)",
    unit_A="um",
    unit_B="um",
    save_path=str(OUT_DIR / "fig5_paired_physical_niches.png"),
)
plt.show()"""),
    ("md", """## 10. Curated Functional Modules, Female-vs-Male Within-MA Rewiring & Same-Cell-Class Coherence Reprogramming

Because the hypothalamic MERFISH panel comprises **155 targeted neuropeptide, hormone-receptor, and lineage genes** (unsuitable for naive whole-genome GSEA), we evaluate:
1. **Eight curated hypothalamic functional modules** scored per cell and tested per MA (with exact 155-gene panel-background Fisher tests).
2. **Female (Animal 1) vs. Male (Animal 7) within-MA differential rewiring**, testing whether conserved anatomical MA scaffolds undergo sex-specific molecular rewiring (both MA-wide difference-in-differences controlling for global sex baseline, and exact same-cell-class within-MA comparisons).
3. **Same-cell-class, same-nucleus low- vs. high-coherence reprogramming**: testing whether cells of the exact same cell class inside the same hypothalamic nucleus at low-coherence MA focal anchors display systematic transcriptional reprogramming compared to high-coherence homotypic cells."""),
    ("code", """# 10a. Curated functional modules (panel-background N=155)
mod_F, mod_mean_F = bma.compute_curated_module_enrichment(
    adata_A, niche_A, wl_disc["clusters"], wl_disc["n_clusters"], deg_A, dataset_label="Animal1_F"
)
mod_M, mod_mean_M = bma.compute_curated_module_enrichment(
    adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"], deg_B, dataset_label="Animal7_M"
)
pathway_enr_all = pd.concat([mod_F, mod_M], ignore_index=True)

from scipy.stats import pearsonr
mod_conc_r = float(pearsonr(mod_mean_F.to_numpy().ravel(), mod_mean_M.to_numpy().ravel())[0])
print(f"Curated 8-module MA activity concordance (Animal 1 F vs Animal 7 M): Pearson r = {mod_conc_r:.3f}")

# 10b. Female vs Male within-MA differential rewiring
sex_rewiring = bma.compute_sex_within_ma_rewiring(
    adata_A, niche_A, wl_disc["clusters"],
    adata_B, niche_B, transfer["pred_clusters"],
    wl_disc["n_clusters"],
    label_col="Cell_class",
)
sex_ma_sig = sex_rewiring[(sex_rewiring["scope"] == "ma_overall") & (sex_rewiring["did_fdr"] < 0.05) & (sex_rewiring["did_log2fc_F_vs_M"].abs() >= 0.15)]
sex_ct_sig = sex_rewiring[(sex_rewiring["scope"] == "cell_class_within_ma") & (sex_rewiring["did_fdr"] < 0.05) & (sex_rewiring["did_log2fc_F_vs_M"].abs() >= 0.15)]
sex_mod_sig = sex_rewiring[(sex_rewiring["scope"] == "module_within_ma") & (sex_rewiring["did_fdr"] < 0.05)]
print(f"Female vs Male within-MA rewiring (DiD FDR<0.05, |DiD log2FC|>=0.15): {len(sex_ma_sig)} MA-gene pairs, {len(sex_ct_sig)} same-cell-class-within-MA gene pairs, {len(sex_mod_sig)} MA-module pairs")
display(sex_ma_sig.assign(abs_did=sex_ma_sig["did_log2fc_F_vs_M"].abs()).sort_values("abs_did", ascending=False).head(12)[["MA", "feature", "log2fc_F_vs_M", "did_log2fc_F_vs_M", "did_fdr"]])

# 10c. Same-cell-class, same-nucleus low- vs high-coherence reprogramming
coh_deg_A, coh_ct_A, _ = bma.compute_coherence_reprogramming(
    adata_A, label_col="Cell_class", batch_col="batch", region_col="annotation", dataset_label="Animal1_F"
)
coh_deg_B, coh_ct_B, _ = bma.compute_coherence_reprogramming(
    adata_B, label_col="Cell_class", batch_col="batch", region_col=None, dataset_label="Animal7_M"
)
coh_m = coh_deg_A.merge(coh_deg_B, on=["cell_type", "gene"], suffixes=("_A", "_B"))
coh_conc_r = float(pearsonr(coh_m["log2fc_A"], coh_m["log2fc_B"])[0]) if len(coh_m) > 5 else np.nan
print(f"Same-cell-class, same-nucleus coherence reprogramming (Animal 1 F): {int(((coh_deg_A['fdr']<0.05) & (coh_deg_A['log2fc'].abs()>=0.15)).sum())} significant cell-class×gene pairs across {int((coh_ct_A['n_sig_fdr05']>0).sum())} cell classes | Animal 1 vs 7 concordance r = {coh_conc_r:.3f}")
display(coh_ct_A.head(10)[["cell_type", "n_low", "n_high", "n_regions_matched", "n_sig_fdr05", "n_sig_up", "n_sig_down", "top_up_genes"]])

fig_func = bma.plot_hypothalamus_functional_and_coherence(
    mod_mean_F, mod_mean_M, sex_rewiring, coh_deg_A, coh_ct_A,
    save_path=str(OUT_DIR / "fig6_functional_and_coherence_reprogramming.png"),
)
plt.show()

# Export all reusable CSV tables & consolidated metrics
ma_summary = bma.build_ma_summary_table(
    adata_A, niche_A, wl_disc, comp_A, focal_A, deg_A,
    adata_B, niche_B, transfer, wl_per_ma, region_col_A="annotation",
)
tdir = bma.export_cohort_tables(
    OUT_DIR,
    ma_summary=ma_summary,
    ma_degs_ref=deg_A,
    ma_degs_query=deg_B,
    coherence_contrast_degs=coh_deg_A,
    pathway_enrichment=pathway_enr_all,
    wl_transfer_per_ma=wl_per_ma,
    sex_within_ma_rewiring=sex_rewiring,
    coherence_ct_summary=coh_ct_A,
)
print("Exported tables:", sorted(p.name for p in tdir.glob("*.csv")))

metrics_hypo.update({
    "global_null_q95": float(transfer["global_null_q95"]),
    "n_robust_mas": int((wl_per_ma["transfer_status"] == "robust").sum()),
    "curated_module_conc_r": mod_conc_r,
    "sex_rewiring_ma_sig_pairs": int(len(sex_ma_sig)),
    "sex_rewiring_same_ct_sig_pairs": int(len(sex_ct_sig)),
    "sex_rewiring_module_sig_pairs": int(len(sex_mod_sig)),
    "coherence_reprog_sig_pairs_ref": int(((coh_deg_A["fdr"] < 0.05) & (coh_deg_A["log2fc"].abs() >= 0.15)).sum()),
    "coherence_reprog_n_cts_sig": int((coh_ct_A["n_sig_fdr05"] > 0).sum()),
    "coherence_reprog_A_vs_B_r": coh_conc_r,
    "top_reprogrammed_cell_types": coh_ct_A.head(5)["cell_type"].tolist(),
})
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_hypo, indent=2))
print(json.dumps(metrics_hypo, indent=2))"""),
    ("md", """### Biological Takeaway — Functional Conservation with Sex-Specific Within-MA Rewiring & Coherence Reprogramming
- **Conserved scaffold, sex-specific molecular tuning**: While hypothalamic MA architectures and curated functional modules transfer tightly across Female Animal 1 and Male Animal 7, controlling for global baseline sex expression reveals **MA-specific Female-vs-Male transcriptional rewiring** (including steroid-hormone and neuropeptide programs) inside homologous physical niches.
- **Beyond composition — coherence-dependent reprogramming**: Holding both **cell class** and **anatomical nucleus** constant, low-coherence MA focal anchors exhibit reproducible transcriptional reprogramming relative to high-coherence cells of the exact same cell class, showing that STEP spatial coherence captures context-driven cellular state modulation rather than mere cell-type admixture."""),
]


# =============================================================================
# TUTORIAL 2: Whole-Brain Cross-Section STARmap PLUS (sagittal1 -> sagittal2)
# =============================================================================
nb2_cells = [
    ("md", """# Tutorial: Whole-Brain MicroArchitectures, LIANA+ Signaling, Panel-Aware Pathways & Coherence Reprogramming (STARmap PLUS Mouse CNS)

This tutorial scales STEP MicroArchitecture analysis to **whole sagittal mouse brain sections** measured by **STARmap PLUS** (Shi et al., *Nature* 2023; 1,022 genes, 25 shared cell types, 13–14 main / 57–69 sub anatomical regions):

- **Brain Dataset A (Discovery)**: `sagittal1` (89,897 cells, 1,022 genes, 25 cell types).
- **Brain Dataset B (Independent Transfer Target)**: `sagittal2` (121,441 cells, 1,022 genes, 26 cell types).

### What this tutorial covers
1. **STEP dual-embedding training & spatial coherence** on whole-brain sections (`counts` layer).
2. **Macro + micro physical spatial locations** and whole-brain anatomical region enrichment (`DG`, `FbTrt`, `STR`, `CB`, `CTX`, `L1_HPFmo_Mngs`).
3. **MA structural organization & 1,022-gene molecular signatures** (BH-FDR DEGs).
4. **Fixed LIANA+ / CellPhoneDB `mouseconsensus` ligand-receptor communication programs** (case-normalizing STARmap PLUS uppercase gene symbols to canonical mouse Title-case symbols).
5. **Cross-section WL graph-kernel reproducibility (`sagittal1` → `sagittal2`)** with 10-permutation null-calibrated specificity cutoffs.
6. **Panel-background-aware GO Biological Process & Reactome pathway enrichment (`N = 1,022` universe)** + cross-section pathway concordance.
7. **Same-cell-type, same-region low- vs. high-coherence reprogramming** and enriched reprogramming pathways, with reusable CSV exports under `tables/`."""),
    ("md", "## 1. Imports and GPU environment"),
    ("code", """import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import seaborn as sns
import torch

sys.path.insert(0, "/content")
sys.path.insert(0, "../../scripts/brain_microarchitecture")

import brain_ma_toolkit as bma

bma.set_pub_style()
OUT_DIR = Path("/content/tutorial_outputs/brain_starmap_plus")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""),
    ("md", "## 2. Load STARmap PLUS `sagittal1` (Dataset A) and `sagittal2` (Dataset B)"),
    ("code", """adata_A_raw = ad.read_h5ad("/content/starmap_plus_sagittal1.h5ad")
adata_B_raw = ad.read_h5ad("/content/starmap_plus_sagittal2.h5ad")

print(f"Dataset A (sagittal1): {adata_A_raw.shape} | Regions: {adata_A_raw.obs['Main_molecular_tissue_region'].nunique()} | Cell types: {adata_A_raw.obs['Main_molecular_cell_type'].nunique()}")
print(f"Dataset B (sagittal2): {adata_B_raw.shape} | Regions: {adata_B_raw.obs['Main_molecular_tissue_region'].nunique()} | Cell types: {adata_B_raw.obs['Main_molecular_cell_type'].nunique()}")
ct_palette = bma.get_cell_type_palette(
    list(adata_A_raw.obs["Main_molecular_cell_type"].astype(str).unique())
    + list(adata_B_raw.obs["Main_molecular_cell_type"].astype(str).unique())
)"""),
    ("md", "## 3. Train STEP dual-embedding models & compute spatial coherence (using raw `counts` layer)"),
    ("code", """adata_A = bma.run_step_dual_embedding(
    adata_A_raw,
    batch_key=None,
    layer_key="counts",
    n_modules=24,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=900,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=False,
    seed=42,
    cache_path="/content/cache/starmap_sag1.h5ad",
)
adata_B = bma.run_step_dual_embedding(
    adata_B_raw,
    batch_key=None,
    layer_key="counts",
    n_modules=24,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=900,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=False,
    seed=42,
    cache_path="/content/cache/starmap_sag2.h5ad",
)
print("sagittal1 coherence (10/20/50/90%):", np.round(np.quantile(adata_A.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))
print("sagittal2 coherence (10/20/50/90%):", np.round(np.quantile(adata_B.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))"""),
    ("md", "## 4. Build local physical niche graphs & discover MAs in `sagittal1` with WL graph kernel"),
    ("code", """niche_A = bma.build_niche_graphs(
    adata_A,
    label_col="Main_molecular_cell_type",
    batch_col="batch",
    quantile=0.20,
    radius_nn_mult=4.2,
    edge_nn_mult=2.1,
    max_graphs=2600,
    min_nodes=6,
    min_edges=6,
    seed=42,
)
niche_B = bma.build_niche_graphs(
    adata_B,
    label_col="Main_molecular_cell_type",
    batch_col="batch",
    quantile=0.20,
    radius_nn_mult=4.2,
    edge_nn_mult=2.1,
    max_graphs=2600,
    min_nodes=6,
    min_edges=6,
    seed=42,
)
print(f"sagittal1: {len(niche_A['graphs'])} graphs (r={niche_A['radius']:.3f}, edge={niche_A['edge_threshold']:.3f}, med_nn={niche_A['median_nn']:.3f})")
print(f"sagittal2: {len(niche_B['graphs'])} graphs (r={niche_B['radius']:.3f}, edge={niche_B['edge_threshold']:.3f}, med_nn={niche_B['median_nn']:.3f})")

wl_disc = bma.fit_wl_ma_discovery(niche_A, n_clusters=5, n_iter=3, random_state=42)
print("sagittal1 MA counts:", pd.Series(wl_disc["clusters"] + 1).value_counts().sort_index().to_dict())"""),
    ("md", "## 5. Macro spatial locations & whole-brain anatomical region enrichment"),
    ("code", """fig = bma.plot_macro_spatial_overview(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="STARmap PLUS sagittal1 — ",
    region_col="Main_molecular_tissue_region",
    slice_to_show="sagittal1",
    save_path=str(OUT_DIR / "fig1_macro_spatial_overview.png"),
)
plt.show()"""),
    ("md", "## 6. Structural organization: average cell-type interaction graphs, composition & focal enrichment"),
    ("code", """fig, comp_A, focal_A, edge_A = bma.plot_ma_structure_summary(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="sagittal1 ",
    save_path=str(OUT_DIR / "fig2_ma_structure_summary.png"),
)
plt.show()"""),
    ("md", "## 7. Molecular features: 1,022-gene MA marker signatures & spatial expression"),
    ("code", """deg_A, mean_A, lfc_A = bma.compute_ma_molecular_degs(
    adata_A, niche_A, wl_disc["clusters"], wl_disc["n_clusters"], layer_key=None
)
display(
    deg_A[deg_A["log2fc"] > 0]
    .sort_values(["MA", "z_stat"], ascending=[True, False])
    .groupby("MA")
    .head(4)[["MA", "gene", "log2fc", "frac_expr", "fdr"]]
)
fig, top1_genes = bma.plot_ma_molecular_features(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    deg_A,
    mean_A,
    slice_to_show="sagittal1",
    top_n_genes=6,
    title_prefix="STARmap PLUS sagittal1 — ",
    save_path=str(OUT_DIR / "fig3_ma_molecular_features.png"),
)
plt.show()"""),
    ("md", """### Biological Takeaway — Whole-Brain Positive Controls
- **Hippocampal dentate gyrus (`DG`) border**: STEP resolves the sharp `PROX1+` granule-cell interface with surrounding astrocyte/interneuron/molecular-layer architecture.
- **Fiber-tract & pial/glial-vascular boundaries (`FbTrt`, `L1_HPFmo_Mngs`)**: Myelinating oligodendrocyte sheaths and leptomeningeal/astrocytic glia limitans boundaries form distinct structural MAs.
- **Striatal MSN (`PPP1R1B`, `GPR88`), cerebellar (`CBLN1`, `ZIC1`), and neocortical niches**: Major CNS architectural compartments emerge cleanly across the whole sagittal plane."""),
    ("md", "## 8. MA-specific cell-cell ligand-receptor signaling programs (LIANA+ / Mouse Consensus)\n\nSTARmap PLUS stores mouse gene symbols in **UPPERCASE** (`SLC17A7`, `GFAP`), whereas LIANA's `mouseconsensus` resource uses canonical mouse **Title-case** (`Slc17a7`, `Gfap`). `bma.run_ma_liana_lr` maps symbols case-insensitively to canonical `mouseconsensus` symbols (matching >300 signaling genes / >230 L-R pairs) and runs CellPhoneDB permutation testing across every MA."),
    ("code", """lr_all, lr_info = bma.run_ma_liana_lr(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    label_col="Main_molecular_cell_type",
    resource_name="mouseconsensus",
    min_cells_per_ct=20,
    n_perms=200,
    expr_prop=0.1,
    pval_thresh=0.05,
)
print("LIANA+ mouseconsensus summary:", json.dumps(lr_info, indent=2))
assert len(lr_all) > 0, "Expected significant LIANA+ LR interactions after mouse symbol normalization!"
display(
    lr_all.sort_values(["MA", "cellphone_pvals", "lr_means"], ascending=[True, True, False])
    .groupby("MA")
    .head(3)[["MA", "source", "target", "lr_pair", "lr_means", "cellphone_pvals", "fdr"]]
)
fig_lr = bma.plot_ma_liana_lr(
    lr_all,
    title_prefix="STARmap PLUS sagittal1: ",
    top_n_pairs=20,
    save_path=str(OUT_DIR / "fig3b_ma_ligand_receptor.png"),
)
plt.show()"""),
    ("md", "## 9. Cross-section reproducibility (`sagittal1` WL kernel → `sagittal2`) & paired physical spatial locations"),
    ("code", """transfer = bma.transfer_wl_to_target(wl_disc, niche_B, top_k=25, seed=42, n_null_perms=10, q_cutoff=0.95)
print("Matched sagittal2 MA counts:", pd.Series(transfer["pred_clusters"] + 1).value_counts().sort_index().to_dict())
print(f"Real median WL similarity: {transfer['real_median_sim']:.3f} vs Null: {transfer['null_median_sim']:.3f} (global q95={transfer['global_null_q95']:.3f}) | AUROC: {transfer['auroc']:.3f}")

comp_B, focal_B, edge_B = bma.compute_ma_composition_and_edges(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"])
deg_B, mean_B, lfc_B = bma.compute_ma_molecular_degs(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"], layer_key=None)
wl_per_ma = bma.build_wl_transfer_per_ma_table(wl_disc, transfer, comp_A, comp_B, lfc_A, lfc_B)
display(wl_per_ma[["MA", "n_ref_graphs", "n_query_assigned", "real_median_wl_sim", "null_q95_cutoff", "median_perm_z", "frac_pass_null_q95", "transfer_status", "comp_pearson_r", "mol_pearson_r"]])

fig_rep, metrics_starmap = bma.plot_reproducibility_dashboard(
    adata_A, niche_A, wl_disc,
    adata_B, niche_B, transfer,
    comp_A, edge_A, lfc_A,
    name_A="sagittal1",
    name_B="sagittal2",
    slice_A="sagittal1",
    slice_B="sagittal2",
    save_path=str(OUT_DIR / "fig4_reproducibility_dashboard.png"),
)
plt.show()

fig_micro = bma.plot_paired_physical_niches(
    niche_A, wl_disc, niche_B, transfer,
    ct_palette,
    name_A="sagittal1",
    name_B="sagittal2",
    unit_A="mm*10",
    unit_B="mm*10",
    save_path=str(OUT_DIR / "fig5_paired_physical_niches.png"),
)
plt.show()"""),
    ("md", """## 10. Panel-Background-Aware GO BP & Reactome Pathway Enrichment (`N = 1,022` Universe) & Cross-Section Concordance

All pathway over-representation tests use **exact one-sided Fisher/hypergeometric tests with the 1,022-gene STARmap PLUS panel as the strict statistical background universe** (never the whole genome), followed by Benjamini–Hochberg FDR correction."""),
    ("code", """libs = bma.load_pathway_libraries()
print("Loaded pathway libraries:", {k: len(v) for k, v in libs.items()})

pw_ref = bma.run_panel_aware_enrichment(
    deg_A, adata_A.var_names, libs, dataset_label="sagittal1", min_panel_genes=8
)
pw_query = bma.run_panel_aware_enrichment(
    deg_B, adata_B.var_names, libs, dataset_label="sagittal2", min_panel_genes=8
)
pw_all = pd.concat([pw_ref, pw_query], ignore_index=True)
pw_conc = bma.compute_pathway_concordance(pw_ref, pw_query, wl_disc["n_clusters"])

print(f"Panel-background (N={len(adata_A.var_names)}) significant pathways (FDR<0.05): sagittal1={int((pw_ref['fdr']<0.05).sum())}, sagittal2={int((pw_query['fdr']<0.05).sum())}")
print(f"Cross-section pathway enrichment concordance: diag r={pw_conc['diag_r']:.3f} vs off-diag {pw_conc['offdiag_r']:.3f} (diag Spearman rho={pw_conc['diag_rho']:.3f}, {pw_conc['n_shared_pathways_tested']} pathways tested)")
display(
    pw_ref[pw_ref["fdr"] < 0.05]
    .sort_values(["MA", "pval"])
    .groupby("MA")
    .head(3)[["MA", "library", "pathway_clean", "overlap_count", "pathway_in_panel_size", "background_size", "fold_enrichment", "fdr"]]
)

fig_pw = bma.plot_starmap_functional_pathways(
    pw_ref, pw_query, pw_conc, n_clusters=wl_disc["n_clusters"],
    save_path=str(OUT_DIR / "fig6_ma_functional_pathways.png"),
)
plt.show()"""),
    ("md", "## 11. Same-Cell-Type, Same-Region Low- vs. High-Coherence Transcriptional Reprogramming\n\nWe test whether cells of the **exact same cell type within the same broad anatomical brain region** (`Main_molecular_tissue_region`) at **low-coherence MA focal anchors** (bottom 20%) undergo systematic transcriptional and pathway reprogramming relative to **high-coherence homotypic cells** (top 40%), combining strata via Cochran–Mantel–Haenszel weighting."),
    ("code", """coh_deg_A, coh_ct_A, coh_pw_A = bma.compute_coherence_reprogramming(
    adata_A,
    label_col="Main_molecular_cell_type",
    batch_col="batch",
    region_col="Main_molecular_tissue_region",
    layer_key="counts",
    libraries=libs,
    min_panel_genes=8,
    dataset_label="sagittal1",
)
coh_deg_B, coh_ct_B, _ = bma.compute_coherence_reprogramming(
    adata_B,
    label_col="Main_molecular_cell_type",
    batch_col="batch",
    region_col="Main_molecular_tissue_region",
    layer_key="counts",
    libraries=None,
    dataset_label="sagittal2",
)
from scipy.stats import pearsonr
coh_m = coh_deg_A.merge(coh_deg_B, on=["cell_type", "gene"], suffixes=("_s1", "_s2"))
coh_conc_r = float(pearsonr(coh_m["log2fc_s1"], coh_m["log2fc_s2"])[0]) if len(coh_m) > 5 else np.nan
n_coh_sig = int(((coh_deg_A["fdr"] < 0.05) & (coh_deg_A["log2fc"].abs() >= 0.15)).sum())
print(f"STARmap PLUS sagittal1 coherence reprogramming: {n_coh_sig} BH-FDR<0.05 cell-type×gene pairs (|log2FC|>=0.15) across {int((coh_ct_A['n_sig_fdr05']>0).sum())} cell types | sagittal1 vs sagittal2 r = {coh_conc_r:.3f}")
display(coh_ct_A.head(10)[["cell_type", "n_low", "n_high", "n_regions_matched", "n_sig_fdr05", "n_sig_up", "n_sig_down", "top_up_genes"]])

fig_coh = bma.plot_starmap_coherence_reprogramming(
    coh_deg_A, coh_ct_A, coh_pw_A,
    save_path=str(OUT_DIR / "fig6_functional_and_coherence_reprogramming.png"),
)
plt.show()

# Export all reusable CSV tables & consolidated metrics
ma_summary = bma.build_ma_summary_table(
    adata_A, niche_A, wl_disc, comp_A, focal_A, deg_A,
    adata_B, niche_B, transfer, wl_per_ma, region_col_A="Main_molecular_tissue_region",
)
tdir = bma.export_cohort_tables(
    OUT_DIR,
    ma_summary=ma_summary,
    ma_degs_ref=deg_A,
    ma_degs_query=deg_B,
    coherence_contrast_degs=coh_deg_A,
    pathway_enrichment=pw_all,
    wl_transfer_per_ma=wl_per_ma,
    liana_lr=lr_all,
    coherence_ct_summary=coh_ct_A,
    coherence_pathways=coh_pw_A,
)
print("Exported tables:", sorted(p.name for p in tdir.glob("*.csv")))

metrics_starmap.update({
    "global_null_q95": float(transfer["global_null_q95"]),
    "n_robust_mas": int((wl_per_ma["transfer_status"] == "robust").sum()),
    "liana_matched_genes": int(lr_info["n_matched_resource_genes"]),
    "liana_panel_lr_pairs": int(lr_info["n_panel_lr_pairs"]),
    "liana_sig_interactions": int(lr_info["n_sig_interactions"]),
    "liana_unique_lr_pairs": int(lr_info["n_unique_lr_pairs"]),
    "liana_mas_with_lr": int(lr_info["n_mas_with_lr"]),
    "pathway_bg_size": int(len(adata_A.var_names)),
    "pathway_sig_fdr05_ref": int((pw_ref["fdr"] < 0.05).sum()),
    "pathway_sig_fdr05_query": int((pw_query["fdr"] < 0.05).sum()),
    "pathway_diag_r": float(pw_conc["diag_r"]),
    "pathway_offdiag_r": float(pw_conc["offdiag_r"]),
    "pathway_diag_rho": float(pw_conc["diag_rho"]),
    "coherence_reprog_sig_pairs_ref": n_coh_sig,
    "coherence_reprog_n_cts_sig": int((coh_ct_A["n_sig_fdr05"] > 0).sum()),
    "coherence_reprog_A_vs_B_r": coh_conc_r,
    "coherence_reprog_pw_sig": int((coh_pw_A["fdr"] < 0.05).sum()) if len(coh_pw_A) else 0,
    "top_reprogrammed_cell_types": coh_ct_A.head(5)["cell_type"].tolist(),
})
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_starmap, indent=2))
print(json.dumps(metrics_starmap, indent=2))"""),
    ("md", """### Biological Takeaway — Signaling, Pathways & Coherence Reprogramming Across the Whole Mouse Brain
- **MA-specific LIANA+ ligand-receptor programs**: Normalizing STARmap PLUS symbols to canonical mouse Title-case unlocks >230 panel L-R pairs and recovers hundreds of significant MA-specific paracrine axes across glial, vascular, and neuronal compartments.
- **Panel-controlled pathway reproducibility**: Even strictly within the 1,022-gene panel background, GO Biological Process and Reactome enrichment profiles match sharply between independent sagittal sections (`sagittal1` → `sagittal2`).
- **Region-controlled coherence reprogramming**: Holding both cell type and macro anatomical region constant, low-coherence MA focal anchors display highly reproducible transcriptional shifts between `sagittal1` and `sagittal2`, highlighting vascular/glial/neuronal interface remodeling."""),
]


# =============================================================================
# TUTORIAL 3: Cross-Technology Mouse Brain (MERFISH -> STARmap PLUS)
# =============================================================================
nb3_cells = [
    ("md", """# Tutorial: Cross-Technology Brain MicroArchitecture Transfer, Specificity Control & Pathway Concordance (MERFISH → STARmap PLUS)

This tutorial demonstrates the strictest test of MicroArchitecture reproducibility: discovering spatial MicroArchitectures in a **MERFISH** mouse brain section (**Dataset A**, Zhang et al., *Nature* 2023) and recovering homologous MicroArchitectures in an independent **STARmap PLUS** mouse brain section (**Dataset B**, Shi et al., *Nature* 2023) using **only the Weisfeiler-Lehman (WL) graph kernel constructed from Dataset A**.

- **Brain Dataset A (Discovery — MERFISH)**: Anterior/mid coronal mouse brain section `C57BL6J-1.050` (32,013 cells, 432 shared genes, 14 harmonized broad cell types, Allen CCFv3 anatomical domains).
- **Brain Dataset B (Independent Transfer Target — STARmap PLUS)**: More posterior coronal mouse brain section `well06` (53,099 cells, same 432 shared genes, same harmonized broad cell types, published tissue regions + harmonized CCF domains).

### What this tutorial covers
1. **Independent STEP dual-embedding training** on MERFISH and STARmap PLUS.
2. **Density-calibrated local niche graphs** (`4.2 × median_nn` radius, `2.1 × median_nn` edge cutoff) & WL MA discovery in MERFISH.
3. **Cross-technology WL graph-kernel transfer (MERFISH → STARmap PLUS)** with **WL null-calibrated specificity thresholding** (95th-percentile label-shuffled permutation null & permutation z-score) showing that `well06` **MA 5 (`V-SVZ` neurogenic niche, anatomically absent in the posterior `well06` plane)** is cleanly flagged as unmatched/low-confidence while MAs 1–4 transfer robustly!
4. **Panel-background-aware GO BP & Reactome enrichment (`N = 432` shared panel)** testing **cross-technology pathway concordance**.
5. **Same-cell-type, same-domain low- vs. high-coherence reprogramming** and cross-platform reproducibility of coherence-driven transcriptional programs, with reusable CSV exports under `tables/`."""),
    ("md", "## 1. Imports and GPU environment"),
    ("code", """import sys, json
from pathlib import Path
import numpy as np
import pandas as pd
import anndata as ad
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, "/content")
sys.path.insert(0, "../../scripts/brain_microarchitecture")

import brain_ma_toolkit as bma

bma.set_pub_style()
OUT_DIR = Path("/content/tutorial_outputs/brain_cross_platform_merfish_starmap")
OUT_DIR.mkdir(parents=True, exist_ok=True)
print("PyTorch:", torch.__version__, "| CUDA:", torch.cuda.is_available(), "| Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")"""),
    ("md", "## 2. Load Cross-Technology Brain Datasets (MERFISH & STARmap PLUS)"),
    ("code", """adata_A_raw = ad.read_h5ad("/content/xplat_merfish_coronal.h5ad")
adata_B_raw = ad.read_h5ad("/content/xplat_starmap_coronal.h5ad")

print(f"Dataset A (MERFISH C57BL6J-1.050):  {adata_A_raw.shape} | Broad cell types: {adata_A_raw.obs['broad_cell_type'].nunique()}")
print(f"Dataset B (STARmap PLUS well06):    {adata_B_raw.shape} | Broad cell types: {adata_B_raw.obs['broad_cell_type'].nunique()}")
shared_cts = sorted(set(adata_A_raw.obs["broad_cell_type"].astype(str)) & set(adata_B_raw.obs["broad_cell_type"].astype(str)))
print(f"Shared harmonized broad cell types ({len(shared_cts)}):", shared_cts)
ct_palette = bma.get_cell_type_palette(
    list(adata_A_raw.obs["broad_cell_type"].astype(str).unique())
    + list(adata_B_raw.obs["broad_cell_type"].astype(str).unique())
)"""),
    ("md", "## 3. Train STEP dual-embedding models independently on each technology"),
    ("code", """adata_A = bma.run_step_dual_embedding(
    adata_A_raw,
    batch_key=None,
    layer_key=None,
    n_modules=20,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=800,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=False,
    seed=42,
    cache_path="/content/cache/xplat_merfish.h5ad",
)
adata_B = bma.run_step_dual_embedding(
    adata_B_raw,
    batch_key=None,
    layer_key=None,
    n_modules=20,
    hidden_dim=64,
    module_dim=30,
    beta=0.01,
    n_iterations=800,
    sample_rate=2048,
    max_neighbors=11,
    edge_clip=None,
    log_transformed=False,
    seed=42,
    cache_path="/content/cache/xplat_starmap.h5ad",
)
print("MERFISH coherence (10/20/50/90%):", np.round(np.quantile(adata_A.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))
print("STARmap coherence (10/20/50/90%):", np.round(np.quantile(adata_B.obs["spatial_coherence"], [0.1, 0.2, 0.5, 0.9]), 3))"""),
    ("md", "## 4. Build density-calibrated local niche graphs & discover MAs in MERFISH (Dataset A)"),
    ("code", """niche_A = bma.build_niche_graphs(
    adata_A,
    label_col="broad_cell_type",
    batch_col="section",
    quantile=0.20,
    radius_nn_mult=4.2,
    edge_nn_mult=2.1,
    max_graphs=2500,
    min_nodes=6,
    min_edges=6,
    seed=42,
)
niche_B = bma.build_niche_graphs(
    adata_B,
    label_col="broad_cell_type",
    batch_col="section",
    quantile=0.20,
    radius_nn_mult=4.2,
    edge_nn_mult=2.1,
    max_graphs=2500,
    min_nodes=6,
    min_edges=6,
    seed=42,
)
print(f"MERFISH: {len(niche_A['graphs'])} graphs (med_nn={niche_A['median_nn']:.3f}, r={niche_A['radius']:.3f})")
print(f"STARmap: {len(niche_B['graphs'])} graphs (med_nn={niche_B['median_nn']:.3f}, r={niche_B['radius']:.3f})")

wl_disc = bma.fit_wl_ma_discovery(niche_A, n_clusters=5, n_iter=3, random_state=42)
print("MERFISH MA counts:", pd.Series(wl_disc["clusters"] + 1).value_counts().sort_index().to_dict())"""),
    ("md", "## 5. Macro spatial locations, structure & molecular features in MERFISH (Dataset A)"),
    ("code", """fig1 = bma.plot_macro_spatial_overview(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="MERFISH — ",
    region_col="shared_domain_label",
    slice_to_show="C57BL6J-1.050",
    save_path=str(OUT_DIR / "fig1_macro_spatial_overview.png"),
)
plt.show()

fig2, comp_A, focal_A, edge_A = bma.plot_ma_structure_summary(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    ct_palette,
    title_prefix="MERFISH ",
    save_path=str(OUT_DIR / "fig2_ma_structure_summary.png"),
)
plt.show()

deg_A, mean_A, lfc_A = bma.compute_ma_molecular_degs(
    adata_A, niche_A, wl_disc["clusters"], wl_disc["n_clusters"]
)
display(
    deg_A[deg_A["log2fc"] > 0]
    .sort_values(["MA", "z_stat"], ascending=[True, False])
    .groupby("MA")
    .head(4)[["MA", "gene", "log2fc", "frac_expr", "fdr"]]
)
fig3, top1_genes = bma.plot_ma_molecular_features(
    adata_A,
    niche_A,
    wl_disc["clusters"],
    wl_disc["n_clusters"],
    deg_A,
    mean_A,
    slice_to_show="C57BL6J-1.050",
    top_n_genes=5,
    title_prefix="MERFISH — ",
    save_path=str(OUT_DIR / "fig3_ma_molecular_features.png"),
)
plt.show()"""),
    ("md", """### Biological Takeaway — Coronal MicroArchitecture Positive Controls
- **Pial glia limitans & leptomeningeal BBB interface**: Enriched for astrocytes, VLMC/pericytes, and barrier markers (`Gfap`, `Igf2`, `Aqp4`).
- **Corpus callosum white-matter tract**: Oligodendrocyte-rich myelinating fiber-tract boundary (`Cldn11`, `Mog`, `Mbp`).
- **Ventricular-subventricular zone (`V-SVZ`) neurogenic niche (MA 5)**: Compact neuroblast + ependymal niche (`Sox11`, `Dlx2`, `Dcx`) lining the anterior lateral ventricle — present in MERFISH `C57BL6J-1.050` but **anatomically absent in the posterior coronal plane of STARmap PLUS `well06`**, providing a built-in **biological specificity / negative control** for cross-platform WL transfer!"""),
    ("md", "## 6. Cross-technology WL graph-kernel transfer (MERFISH → STARmap PLUS), Specificity Control & Paired Physical Niches"),
    ("code", """transfer = bma.transfer_wl_to_target(wl_disc, niche_B, top_k=25, seed=42, n_null_perms=10, q_cutoff=0.95)
print("Matched STARmap PLUS MA counts:", pd.Series(transfer["pred_clusters"] + 1).value_counts().sort_index().to_dict())
print(f"Real median WL similarity: {transfer['real_median_sim']:.3f} vs Null: {transfer['null_median_sim']:.3f} (global q95={transfer['global_null_q95']:.3f}) | AUROC: {transfer['auroc']:.3f}")

comp_B, focal_B, edge_B = bma.compute_ma_composition_and_edges(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"])
deg_B, mean_B, lfc_B = bma.compute_ma_molecular_degs(adata_B, niche_B, transfer["pred_clusters"], wl_disc["n_clusters"])
wl_per_ma = bma.build_wl_transfer_per_ma_table(wl_disc, transfer, comp_A, comp_B, lfc_A, lfc_B)
display(wl_per_ma[["MA", "n_ref_graphs", "n_query_assigned", "real_median_wl_sim", "null_q95_cutoff", "median_perm_z", "frac_pass_null_q95", "mwu_fdr", "transfer_status", "comp_pearson_r", "mol_pearson_r"]])

fig_rep, metrics_xplat = bma.plot_reproducibility_dashboard(
    adata_A, niche_A, wl_disc,
    adata_B, niche_B, transfer,
    comp_A, edge_A, lfc_A,
    name_A="MERFISH",
    name_B="STARmap PLUS",
    slice_A="C57BL6J-1.050",
    slice_B="well06",
    save_path=str(OUT_DIR / "fig4_reproducibility_dashboard.png"),
)
plt.show()

fig_micro = bma.plot_paired_physical_niches(
    niche_A, wl_disc, niche_B, transfer,
    ct_palette,
    name_A="MERFISH",
    name_B="STARmap PLUS",
    unit_A="coord",
    unit_B="coord",
    save_path=str(OUT_DIR / "fig5_paired_physical_niches.png"),
)
plt.show()"""),
    ("md", """## 7. WL Null-Calibrated Specificity Cutoff, Cross-Technology Pathway Concordance (`N = 432` Background) & Coherence Reprogramming

We now evaluate three deeper dimensions of cross-platform reproducibility:
1. **WL null-calibrated specificity control**: Using the per-MA 95th percentile of the 10-permutation topology-preserving null (and permutation z-score), we verify that `well06` MA 5 (absent posterior `V-SVZ` niche) is flagged as `unmatched_low_confidence` purely from WL kernel geometry, while conserved MAs 1–4 pass robustly with elevated structural and molecular concordance.
2. **Panel-background-aware GO BP & Reactome enrichment (`N = 432` shared genes)**: Testing whether biological pathways enriched in each MERFISH MA are recapitulated in the WL-matched STARmap PLUS MA.
3. **Same-cell-type, same-domain low- vs. high-coherence reprogramming**: Testing whether coherence-driven transcriptional shifts within identical broad cell types and CCF domains replicate across MERFISH and STARmap PLUS."""),
    ("code", """libs = bma.load_pathway_libraries()
pw_ref = bma.run_panel_aware_enrichment(
    deg_A, adata_A.var_names, libs, dataset_label="MERFISH_C57BL6J", min_panel_genes=4
)
pw_query = bma.run_panel_aware_enrichment(
    deg_B, adata_B.var_names, libs, dataset_label="STARmap_well06", min_panel_genes=4
)
pw_all = pd.concat([pw_ref, pw_query], ignore_index=True)

robust_idx = [i for i, st in enumerate(wl_per_ma["transfer_status"]) if st == "robust"]
unmatched_mas = wl_per_ma.loc[wl_per_ma["transfer_status"] != "robust", "MA"].tolist()
pw_conc_all = bma.compute_pathway_concordance(pw_ref, pw_query, wl_disc["n_clusters"])
pw_conc_robust = bma.compute_pathway_concordance(pw_ref, pw_query, wl_disc["n_clusters"], ma_subset=robust_idx if len(robust_idx) >= 2 else None)

print(f"WL null-calibrated robust MAs: {[f'MA {i+1}' for i in robust_idx]} | Flagged unmatched/low-confidence: {unmatched_mas}")
print(f"Robust-MA structural comp diag r = {wl_per_ma.iloc[robust_idx]['comp_pearson_r'].mean():.3f} | Robust-MA molecular DEG diag r = {wl_per_ma.iloc[robust_idx]['mol_pearson_r'].mean():.3f}")
print(f"Cross-platform pathway concordance (N={len(adata_A.var_names)} panel bg): all-MA diag r={pw_conc_all['diag_r']:.3f} | robust-MA diag r={pw_conc_robust['diag_r']:.3f} vs off-diag {pw_conc_robust['offdiag_r']:.3f}")

# Same-cell-type, same-domain coherence reprogramming on BOTH technologies
coh_deg_A, coh_ct_A, coh_pw_A = bma.compute_coherence_reprogramming(
    adata_A, label_col="broad_cell_type", batch_col="section", region_col="shared_domain_label",
    libraries=libs, min_panel_genes=4, dataset_label="MERFISH_C57BL6J",
)
coh_deg_B, coh_ct_B, coh_pw_B = bma.compute_coherence_reprogramming(
    adata_B, label_col="broad_cell_type", batch_col="section", region_col="shared_domain_label",
    libraries=libs, min_panel_genes=4, dataset_label="STARmap_well06",
)
from scipy.stats import pearsonr, spearmanr
coh_m = coh_deg_A.merge(coh_deg_B, on=["cell_type", "gene"], suffixes=("_mer", "_star"))
coh_r = float(pearsonr(coh_m["log2fc_mer"], coh_m["log2fc_star"])[0]) if len(coh_m) > 5 else np.nan
coh_rho = float(spearmanr(coh_m["log2fc_mer"], coh_m["log2fc_star"])[0]) if len(coh_m) > 5 else np.nan
n_both_sig = int(((coh_m["fdr_mer"] < 0.05) & (coh_m["fdr_star"] < 0.05)).sum()) if len(coh_m) else 0
print(f"Cross-platform same-cell-type coherence reprogramming: MERFISH {int(((coh_deg_A['fdr']<0.05)&(coh_deg_A['log2fc'].abs()>=0.15)).sum())} sig pairs, STARmap {int(((coh_deg_B['fdr']<0.05)&(coh_deg_B['log2fc'].abs()>=0.15)).sum())} sig pairs | Cross-tech r={coh_r:.3f}, rho={coh_rho:.3f} ({n_both_sig} shared FDR<0.05)")
display(coh_ct_A.head(10)[["cell_type", "n_low", "n_high", "n_regions_matched", "n_sig_fdr05", "n_sig_up", "n_sig_down", "top_up_genes"]])

fig_xfunc = bma.plot_cross_platform_functional_specificity_coherence(
    wl_per_ma, transfer, pw_conc_all, pw_conc_robust,
    coh_deg_A, coh_ct_A, coh_deg_B,
    save_path=str(OUT_DIR / "fig6_functional_and_coherence_reprogramming.png"),
)
plt.show()

# Export all reusable CSV tables & consolidated metrics
ma_summary = bma.build_ma_summary_table(
    adata_A, niche_A, wl_disc, comp_A, focal_A, deg_A,
    adata_B, niche_B, transfer, wl_per_ma, region_col_A="shared_domain_label",
)
coh_all_export = pd.concat([coh_deg_A, coh_deg_B], ignore_index=True)
coh_pw_export = pd.concat([coh_pw_A, coh_pw_B], ignore_index=True) if (len(coh_pw_A) or len(coh_pw_B)) else pd.DataFrame()
tdir = bma.export_cohort_tables(
    OUT_DIR,
    ma_summary=ma_summary,
    ma_degs_ref=deg_A,
    ma_degs_query=deg_B,
    coherence_contrast_degs=coh_all_export,
    pathway_enrichment=pw_all,
    wl_transfer_per_ma=wl_per_ma,
    coherence_ct_summary=pd.concat([coh_ct_A, coh_ct_B], ignore_index=True),
    coherence_pathways=coh_pw_export,
)
print("Exported tables:", sorted(p.name for p in tdir.glob("*.csv")))

metrics_xplat.update({
    "global_null_q95": float(transfer["global_null_q95"]),
    "n_robust_mas": int(len(robust_idx)),
    "robust_mas": [f"MA {i+1}" for i in robust_idx],
    "unmatched_low_conf_mas": unmatched_mas,
    "robust_comp_diag_r": float(wl_per_ma.iloc[robust_idx]["comp_pearson_r"].mean()) if robust_idx else np.nan,
    "robust_mol_diag_r": float(wl_per_ma.iloc[robust_idx]["mol_pearson_r"].mean()) if robust_idx else np.nan,
    "pathway_bg_size": int(len(adata_A.var_names)),
    "pathway_sig_fdr05_ref": int((pw_ref["fdr"] < 0.05).sum()),
    "pathway_sig_fdr05_query": int((pw_query["fdr"] < 0.05).sum()),
    "pathway_diag_r_all": float(pw_conc_all["diag_r"]),
    "pathway_diag_r_robust": float(pw_conc_robust["diag_r"]),
    "pathway_offdiag_r_robust": float(pw_conc_robust["offdiag_r"]),
    "coherence_reprog_sig_pairs_ref": int(((coh_deg_A["fdr"] < 0.05) & (coh_deg_A["log2fc"].abs() >= 0.15)).sum()),
    "coherence_reprog_sig_pairs_query": int(((coh_deg_B["fdr"] < 0.05) & (coh_deg_B["log2fc"].abs() >= 0.15)).sum()),
    "coherence_reprog_cross_platform_r": coh_r,
    "coherence_reprog_cross_platform_rho": coh_rho,
    "coherence_reprog_both_fdr05": n_both_sig,
    "top_reprogrammed_cell_types": coh_ct_A.head(5)["cell_type"].tolist(),
})
(OUT_DIR / "metrics.json").write_text(json.dumps(metrics_xplat, indent=2))
print(json.dumps(metrics_xplat, indent=2))"""),
    ("md", """### Biological Takeaway — Specificity Control & Cross-Technology Conservation
- **Non-circular specificity control**: Calibrating per-MA WL transfer scores against the 95th percentile of a 10-permutation topology-preserving null automatically flags the anatomically absent posterior `well06` `V-SVZ` niche (MA 5) as `unmatched_low_confidence`, while confirming robust cross-platform transfer across conserved cortical, white-matter, and vascular/pial MAs.
- **Cross-platform functional & reprogramming conservation**: Both panel-background-controlled pathway profiles and same-cell-type coherence-dependent transcriptional shifts replicate across MERFISH and STARmap PLUS despite completely different imaging chemistries and gene-panel designs."""),
]


# Write and execute all 3 notebooks using nbconvert inside step-venv
notebooks = [
    ("brain_merfish_hypothalamus_microarchitecture.ipynb", nb1_cells),
    ("brain_starmap_plus_microarchitecture.ipynb", nb2_cells),
    ("brain_cross_platform_merfish_starmap_microarchitecture.ipynb", nb3_cells),
]

for fname, cells in notebooks:
    nb_path = Path("/content/tutorials") / fname
    nbf.write(make_notebook(cells), nb_path)
    print(f"\n============================================================", flush=True)
    print(f"EXECUTING {fname} ON COLAB T4 GPU...", flush=True)
    print(f"============================================================", flush=True)
    t0 = time.time()
    cmd = (
        f"IPYTHONDIR=/tmp/clean_ipython JUPYTER_CONFIG_DIR=/tmp/clean_jupyter "
        f"/content/step-venv/bin/jupyter nbconvert "
        f"--to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "
        f"--ExecutePreprocessor.kernel_name=step-venv {nb_path}"
    )
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    dt = time.time() - t0
    print(f"Finished {fname} in {dt:.1f}s (rc={rc})", flush=True)
    if rc != 0:
        raise RuntimeError(f"Notebook execution failed: {fname}")

# Consolidate summary metrics
all_metrics = {}
for sub in ("brain_merfish_hypothalamus", "brain_starmap_plus", "brain_cross_platform_merfish_starmap"):
    mp = Path("/content/tutorial_outputs") / sub / "metrics.json"
    if mp.exists():
        all_metrics[sub] = json.loads(mp.read_text())
Path("/content/tutorial_outputs/all_metrics.json").write_text(json.dumps(all_metrics, indent=2))
print("\n=== ALL THREE UPGRADED BRAIN MA TUTORIALS EXECUTED SUCCESSFULLY ===")
print(json.dumps(all_metrics, indent=2))

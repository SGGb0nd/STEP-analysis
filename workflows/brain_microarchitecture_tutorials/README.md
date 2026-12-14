# Brain MicroArchitecture Tutorials & Cross-Dataset WL Graph-Kernel Reproducibility

Reusable analysis and visualization code: [`../../scripts/brain_microarchitecture/brain_ma_toolkit.py`](../../scripts/brain_microarchitecture/brain_ma_toolkit.py).

All three tutorial notebooks were executed end-to-end on a Google Colab Tesla T4 GPU (`step-kit 0.3.0`, PyTorch 2.2.1+cu121, DGL 2.3.0+cu121, GraKeL Weisfeiler-Lehman kernel `n_iter=3`). Each tutorial evaluates:
1. **Macro spatial locations & anatomical localization** (STEP spatial coherence, full-tissue MA coordinates, and region log2-enrichment).
2. **Micro-scale physical spatial locations** (paired zoomed local cell coordinates & spatial edges in physical space: Dataset A prototypes vs WL-matched Dataset B instances).
3. **MA structural organization** (average cell-type contact graphs, neighborhood composition, focal-anchor enrichment).
4. **Molecular features** (MA-specific BH-FDR DEGs, z-scored marker heatmaps, and spatial expression maps).
5. **Cross-dataset WL graph-kernel reproducibility** (fit `WeisfeilerLehman` on Dataset A MAs -> `wl.transform(graphs_B)` on Dataset B, benchmarked against a topology-preserving node-label permutation null).

## Quantitative Summary (`all_metrics.json`)

| Tutorial | Discovery (Dataset A) -> Target (Dataset B) | Shared Cell Types / Genes | WL Transfer vs Null (MWU *p*, AUROC) | Structural Comp. Diag *r* (vs off-diag) | Contact-Graph Edge *r* / $\rho$ | Molecular DEG Diag *r* (vs off-diag) |
|---|---|---:|---:|---:|---:|---:|
| `brain_merfish_hypothalamus_microarchitecture.ipynb` | MERFISH Animal 1 (F) -> Animal 7 (M) | 15 / 155 | $7.4 \times 10^{-8}$ (0.543) | **0.972** (0.421) | **0.985** / **0.819** | **0.907** (-0.048) |
| `brain_starmap_plus_microarchitecture.ipynb` | STARmap PLUS `sagittal1` -> `sagittal2` | 25 / 1,022 | $1.3 \times 10^{-198}$ (0.741) | **0.949** (-0.011) | **0.975** / **0.780** | **0.876** (-0.192) |
| `brain_cross_platform_merfish_starmap_microarchitecture.ipynb` | MERFISH `C57BL6J-1.050` -> STARmap PLUS `well06` | 14 / 432 | $1.6 \times 10^{-17}$ (0.569) | **0.739** (0.091) | **0.633** / **0.566** | **0.620** (0.021) |

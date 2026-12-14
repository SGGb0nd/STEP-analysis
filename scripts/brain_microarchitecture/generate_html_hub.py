"""Regenerate local HTML hub (index.html + 3 notebook HTMLs) for Brain MicroArchitecture tutorials."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/home/lilounan/Work/STEP-analysis")
NB_DIR = ROOT / "notebooks" / "tutorials"
WF_DIR = ROOT / "workflows" / "brain_microarchitecture_tutorials"
HTML_DIR = WF_DIR / "html"
HTML_DIR.mkdir(parents=True, exist_ok=True)


def convert_notebooks():
    nbconvert = ROOT / ".venv" / "bin" / "jupyter"
    cmd_base = [str(nbconvert)] if nbconvert.exists() else [sys.executable, "-m", "jupyter"]
    for nb_name in (
        "brain_merfish_hypothalamus_microarchitecture.ipynb",
        "brain_starmap_plus_microarchitecture.ipynb",
        "brain_cross_platform_merfish_starmap_microarchitecture.ipynb",
    ):
        nb_path = NB_DIR / nb_name
        if not nb_path.exists():
            raise FileNotFoundError(f"Missing notebook: {nb_path}")
        print(f"[nbconvert] Converting {nb_name} -> HTML...")
        subprocess.run(
            cmd_base + ["nbconvert", "--to", "html", "--output-dir", str(HTML_DIR), str(nb_path)],
            check=True,
        )


def build_index_html():
    all_metrics = json.loads((WF_DIR / "all_metrics.json").read_text())

    cohorts = [
        {
            "id": "merfish_hypothalamus",
            "metrics_key": "brain_merfish_hypothalamus",
            "title": "1. Cross-Animal & Cross-Sex Mouse Hypothalamus (MERFISH)",
            "subtitle": "Female Animal 1 (5 Bregmas, 28,317 cells) → Male Animal 7 (matched 5 Bregmas, 26,454 cells) · 15 cell classes · 155 targeted genes",
            "nb_html": "brain_merfish_hypothalamus_microarchitecture.html",
            "figures": [
                ("fig1_macro_spatial_overview.png", "Macro Spatial Positions & Anatomical Localization"),
                ("fig2_ma_structure_summary.png", "MA Structure: Average Contact Graphs, Composition & Focal Anchor Enrichment"),
                ("fig3_ma_molecular_features.png", "Molecular Features: MA-Specific DEGs & Spatial Marker Maps"),
                ("fig4_reproducibility_dashboard.png", "Cross-Dataset WL Graph-Kernel Reproducibility Dashboard"),
                ("fig5_paired_physical_niches.png", "Micro-Scale Physical Spatial Locations (Animal 1 Prototypes vs WL-Matched Animal 7)"),
                ("fig6_functional_and_coherence_reprogramming.png", "Curated Functional Modules, Female-vs-Male Within-MA Rewiring & Same-Cell-Class Coherence Reprogramming"),
            ],
        },
        {
            "id": "starmap_plus",
            "metrics_key": "brain_starmap_plus",
            "title": "2. Whole-Brain Cross-Section Mouse CNS (STARmap PLUS)",
            "subtitle": "sagittal1 (89,897 cells) → sagittal2 (121,441 cells) · 25 shared cell types · 1,022 genes",
            "nb_html": "brain_starmap_plus_microarchitecture.html",
            "figures": [
                ("fig1_macro_spatial_overview.png", "Macro Spatial Positions & Whole-Brain Anatomical Localization"),
                ("fig2_ma_structure_summary.png", "MA Structure: Average Contact Graphs, Composition & Focal Anchor Enrichment"),
                ("fig3_ma_molecular_features.png", "Molecular Features: 1,022-Gene MA-Specific DEGs & Spatial Marker Maps"),
                ("fig3b_ma_ligand_receptor.png", "MA-Specific Cell-Cell Ligand-Receptor Signaling Programs (LIANA+ mouseconsensus)"),
                ("fig4_reproducibility_dashboard.png", "Cross-Section WL Graph-Kernel Reproducibility Dashboard (sagittal1 → sagittal2)"),
                ("fig5_paired_physical_niches.png", "Micro-Scale Physical Spatial Locations (sagittal1 Prototypes vs WL-Matched sagittal2)"),
                ("fig6_ma_functional_pathways.png", "Panel-Background-Controlled GO Biological Process & Reactome Enrichment (N=1,022 Universe)"),
                ("fig6_functional_and_coherence_reprogramming.png", "Same-Cell-Type, Same-Region Low- vs High-Coherence Transcriptional & Pathway Reprogramming"),
            ],
        },
        {
            "id": "cross_platform_merfish_starmap",
            "metrics_key": "brain_cross_platform_merfish_starmap",
            "title": "3. Cross-Technology Mouse Brain Transfer (MERFISH → STARmap PLUS)",
            "subtitle": "MERFISH C57BL6J-1.050 (32,013 cells) → STARmap PLUS well06 (53,099 cells) · 14 shared broad cell types · 432 shared genes",
            "nb_html": "brain_cross_platform_merfish_starmap_microarchitecture.html",
            "figures": [
                ("fig1_macro_spatial_overview.png", "Macro Spatial Positions & Anatomical Localization (MERFISH)"),
                ("fig2_ma_structure_summary.png", "MA Structure: Average Contact Graphs, Composition & Focal Anchor Enrichment"),
                ("fig3_ma_molecular_features.png", "Molecular Features: MA-Specific DEGs & Spatial Marker Maps"),
                ("fig4_reproducibility_dashboard.png", "Cross-Technology WL Graph-Kernel Reproducibility Dashboard"),
                ("fig5_paired_physical_niches.png", "Micro-Scale Physical Spatial Locations (MERFISH Prototypes vs WL-Matched STARmap PLUS)"),
                ("fig6_functional_and_coherence_reprogramming.png", "WL Null-Calibrated Specificity Control, Cross-Platform Pathway Concordance & Coherence Reprogramming"),
            ],
        },
    ]

    sections_html = []
    missing_assets = []
    for c in cohorts:
        m = all_metrics.get(c["metrics_key"], {})
        c_dir = WF_DIR / c["id"]

        cards = [
            ("WL Transfer vs Null", f"p = {m.get('mwu_pvalue', 1.0):.1e}", f"AUROC {m.get('auroc_vs_null', 0.0):.3f} · {m.get('n_robust_mas', '?')}/5 robust"),
            ("Composition Diag r", f"{m.get('comp_diag_r', 0.0):.3f}", f"off-diag {m.get('comp_offdiag_r', 0.0):.3f}"),
            ("Contact-Edge Concordance", f"r = {m.get('edge_pearson_r', 0.0):.3f}", f"Spearman ρ = {m.get('edge_spearman_rho', 0.0):.3f}"),
            ("Molecular DEG Diag r", f"{m.get('mol_diag_r', 0.0):.3f}", f"off-diag {m.get('mol_offdiag_r', 0.0):.3f} ({m.get('n_shared_genes', '?')} genes)"),
        ]

        if c["id"] == "merfish_hypothalamus":
            cards.extend([
                ("Curated Modules (F vs M)", f"r = {m.get('curated_module_conc_r', 0.0):.3f}", "8 neuroendocrine modules (155-gene bg)"),
                ("Sex Within-MA Rewiring", f"{m.get('sex_rewiring_ma_sig_pairs', 0)} MA-gene", f"{m.get('sex_rewiring_same_ct_sig_pairs', 0)} same-cell-class (DiD FDR<0.05)"),
                ("Coherence Reprogramming", f"{m.get('coherence_reprog_sig_pairs_ref', 0)} DEGs", f"A1 vs A7 r = {m.get('coherence_reprog_A_vs_B_r', 0.0):.3f}"),
            ])
        elif c["id"] == "starmap_plus":
            cards.extend([
                ("LIANA+ L-R Signaling", f"{m.get('liana_sig_interactions', 0)} axes", f"{m.get('liana_unique_lr_pairs', 0)} unique pairs across {m.get('liana_mas_with_lr', 0)}/5 MAs"),
                ("Panel-Aware Pathways", f"diag r = {m.get('pathway_diag_r', 0.0):.3f}", f"{m.get('pathway_sig_fdr05_ref', 0)} FDR<0.05 (N={m.get('pathway_bg_size', 1022)} bg)"),
                ("Coherence Reprogramming", f"{m.get('coherence_reprog_sig_pairs_ref', 0)} DEGs", f"sag1 vs sag2 r = {m.get('coherence_reprog_A_vs_B_r', 0.0):.3f}"),
            ])
        else:
            unmatched = ", ".join(m.get("unmatched_low_conf_mas", [])) or "None"
            cards.extend([
                ("WL Specificity Control", f"{m.get('n_robust_mas', '?')}/5 robust", f"Flagged: {unmatched} · robust comp r={m.get('robust_comp_diag_r', 0.0):.3f}"),
                ("Cross-Tech Pathways", f"diag r = {m.get('pathway_diag_r_robust', 0.0):.3f}", f"off-diag {m.get('pathway_offdiag_r_robust', 0.0):.3f} (N={m.get('pathway_bg_size', 432)} bg)"),
                ("Coherence Reprogramming", f"r = {m.get('coherence_reprog_cross_platform_r', 0.0):.3f}", f"{m.get('coherence_reprog_both_fdr05', 0)} shared FDR<0.05 pairs"),
            ])

        metrics_html = "\n".join(
            f'        <div class="metric"><span class="label">{lbl}</span><span class="val">{val}</span><span class="sub">{sub}</span></div>'
            for lbl, val, sub in cards
        )

        # Reusable CSV links
        tdir = c_dir / "tables"
        csv_files = sorted(tdir.glob("*.csv")) if tdir.exists() else []
        csv_links = " ".join(
            f'<a class="csv-pill" href="../{c["id"]}/tables/{p.name}" target="_blank">{p.name}</a>'
            for p in csv_files
        )

        fig_cards = []
        for fname, ftitle in c["figures"]:
            fpath = c_dir / fname
            if not fpath.exists() or fpath.stat().st_size == 0:
                missing_assets.append(str(fpath))
                continue
            rel = f"../{c['id']}/{fname}"
            fig_cards.append(
                f'        <div class="fig-card">\n'
                f'          <h4>{ftitle}</h4>\n'
                f'          <a href="{rel}" target="_blank"><img src="{rel}" alt="{ftitle}" loading="lazy"/></a>\n'
                f'        </div>'
            )

        sections_html.append(
            f'    <section id="{c["id"]}" class="cohort">\n'
            f'      <div class="cohort-header">\n'
            f'        <div>\n'
            f'          <h2>{c["title"]}</h2>\n'
            f'          <p class="subtitle">{c["subtitle"]}</p>\n'
            f'        </div>\n'
            f'        <a class="btn" href="{c["nb_html"]}" target="_blank">Open Full Executed Tutorial HTML →</a>\n'
            f'      </div>\n'
            f'      <div class="metrics-grid">\n{metrics_html}\n      </div>\n'
            f'      <div class="csv-bar"><strong>Exported CSV Tables:</strong> {csv_links}</div>\n'
            f'      <div class="fig-stack">\n' + "\n".join(fig_cards) + "\n      </div>\n"
            f'    </section>'
        )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>STEP Brain MicroArchitecture Tutorials — Local Results Hub</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; background: #f8fafc; color: #0f172a; line-height: 1.5; }}
  header {{ background: #0b3d62; color: white; padding: 24px 36px; }}
  header h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  header p {{ margin: 0; opacity: 0.9; font-size: 14px; }}
  nav {{ background: #ffffff; border-bottom: 1px solid #e2e8f0; padding: 12px 36px; position: sticky; top: 0; z-index: 10; display: flex; gap: 12px; flex-wrap: wrap; }}
  nav a {{ text-decoration: none; color: #0b3d62; font-weight: 600; font-size: 13px; padding: 6px 12px; border-radius: 6px; background: #eef4f8; }}
  nav a:hover {{ background: #dbeafe; }}
  main {{ max-width: 1440px; margin: 24px auto; padding: 0 24px 60px; }}
  .cohort {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 24px; margin-bottom: 32px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .cohort-header {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; border-bottom: 1px solid #e2e8f0; padding-bottom: 14px; margin-bottom: 18px; }}
  .cohort-header h2 {{ margin: 0 0 4px 0; font-size: 19px; color: #0b3d62; }}
  .subtitle {{ margin: 0; color: #475569; font-size: 13.5px; }}
  .btn {{ background: #00A087; color: white; text-decoration: none; padding: 9px 16px; border-radius: 8px; font-weight: 600; font-size: 13.5px; white-space: nowrap; }}
  .btn:hover {{ background: #00826d; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 16px; }}
  .metric {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px 14px; display: flex; flex-direction: column; }}
  .metric .label {{ font-size: 11.5px; color: #64748b; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }}
  .metric .val {{ font-size: 19px; font-weight: 700; color: #0f172a; margin: 2px 0; }}
  .metric .sub {{ font-size: 11.8px; color: #475569; }}
  .csv-bar {{ background: #f1f5f9; border: 1px solid #e2e8f0; border-radius: 8px; padding: 10px 14px; margin-bottom: 18px; font-size: 12.5px; display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .csv-pill {{ background: #ffffff; border: 1px solid #cbd5e1; color: #0f172a; text-decoration: none; padding: 3px 9px; border-radius: 999px; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 11.5px; }}
  .csv-pill:hover {{ background: #dbeafe; border-color: #60a5fa; }}
  .fig-stack {{ display: flex; flex-direction: column; gap: 18px; }}
  .fig-card {{ border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; background: #fff; }}
  .fig-card h4 {{ margin: 0 0 10px 0; font-size: 14px; color: #1e293b; }}
  .fig-card img {{ width: 100%; height: auto; display: block; border-radius: 4px; }}
</style>
</head>
<body>
<header>
  <h1>STEP Brain MicroArchitecture Tutorials — Local Results Viewer</h1>
  <p>Macro &amp; micro-scale physical spatial locations, graph structure, LIANA+ ligand-receptor signaling, panel-background-aware pathways, coherence reprogramming, sex rewiring, and WL graph-kernel transfer (executed on Google Colab Tesla T4 GPU).</p>
</header>
<nav>
  <a href="#merfish_hypothalamus">1. MERFISH Hypothalamus (Animal 1 → 7)</a>
  <a href="#starmap_plus">2. STARmap PLUS Whole Brain (sagittal1 → 2)</a>
  <a href="#cross_platform_merfish_starmap">3. Cross-Platform (MERFISH → STARmap PLUS)</a>
  <a href="brain_merfish_hypothalamus_microarchitecture.html" target="_blank">Full Notebook 1 HTML ↗</a>
  <a href="brain_starmap_plus_microarchitecture.html" target="_blank">Full Notebook 2 HTML ↗</a>
  <a href="brain_cross_platform_merfish_starmap_microarchitecture.html" target="_blank">Full Notebook 3 HTML ↗</a>
</nav>
<main>
{chr(10).join(sections_html)}
</main>
</body>
</html>
"""
    (HTML_DIR / "index.html").write_text(html)
    print(f"Wrote {HTML_DIR / 'index.html'}")
    if missing_assets:
        raise RuntimeError(f"Missing figure assets: {missing_assets}")


if __name__ == "__main__":
    convert_notebooks()
    build_index_html()
    print("HTML hub regenerated and all figure links verified!")

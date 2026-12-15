import base64
import html
import json
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
SHOWCASE_DIR = PROJECT_ROOT / "showcase_package"


def df_to_html_table(df: pd.DataFrame) -> str:
    if df is None or df.empty:
        return "<p class='muted'>No rows available.</p>"
    headers = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        cells = "".join(f"<td>{html.escape(str(v))}</td>" for v in row.values)
        body_rows.append(f"<tr>{cells}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{headers}</tr></thead><tbody>{''.join(body_rows)}</tbody></table></div>"


def img_to_tag(img_path: Path, caption: str) -> str:
    if not img_path.exists():
        return ""
    b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
    return (
        f"<figure class='fig-card'>"
        f"<img src='data:image/png;base64,{b64}' alt='{html.escape(caption)}' />"
        f"<figcaption>{html.escape(caption)} — <code>{html.escape(str(img_path.relative_to(PROJECT_ROOT)))}</code></figcaption>"
        f"</figure>"
    )


def main():
    SHOWCASE_DIR.mkdir(parents=True, exist_ok=True)
    sections = []

    # 1. Master 6-Run Summary
    sum6_path = OUTPUTS_DIR / "chexpert_eval" / "chexpert_all_6_summary.csv"
    if sum6_path.exists():
        df6 = pd.read_csv(sum6_path)
        sections.append(
            "<h2>Table 1: CheXpert Replication Summary Across All 6 Models (DenseNet-121 &amp; ResNet-50)</h2>"
            + df_to_html_table(df6)
        )

    # 2. Merged 12-Run Subgroup Classification & Faithfulness & Bootstrap Tables
    merged_specs = [
        ("Table 2: All 12 Runs — Subgroup Classification Metrics (Sex &amp; Age Group)", OUTPUTS_DIR / "analysis_by_run" / "all_12_subgroup_classification_metrics.csv"),
        ("Table 3: All 12 Runs — Subgroup Faithfulness Metrics Across Cohorts", OUTPUTS_DIR / "analysis_by_run" / "all_12_subgroup_faithfulness_metrics.csv"),
        ("Table 4: All 12 Runs — Bootstrap Group Comparisons (Female vs. Male)", OUTPUTS_DIR / "analysis_by_run" / "all_12_bootstrap_group_comparisons.csv"),
    ]
    for heading, csv_p in merged_specs:
        if csv_p.exists():
            sections.append(f"<h2>{heading}</h2>" + df_to_html_table(pd.read_csv(csv_p)))

    # 3. Per-Seed JSON Summaries
    json_cards = []
    for arch in ["densenet121", "resnet50"]:
        for seed in [42, 100, 2026]:
            jp = OUTPUTS_DIR / "chexpert_eval" / arch / f"seed_{seed}" / "chexpert_replication_summary.json"
            if jp.exists():
                pretty = html.escape(json.dumps(json.loads(jp.read_text(encoding="utf-8")), indent=2))
                json_cards.append(f"<div class='card'><h3>{arch} — seed_{seed}</h3><pre>{pretty}</pre></div>")
    if json_cards:
        sections.append("<h2>Per-Seed Replication JSON Summaries</h2><div class='grid-2'>" + "".join(json_cards) + "</div>")

    # 4. Figures (from outputs/analysis_by_run and outputs/analysis_mean_zero / gaussian_blur if present)
    fig_tags = []
    for png in sorted(OUTPUTS_DIR.rglob("*.png")):
        if "localhost_bundle" in png.parts:
            continue
        rel_label = png.relative_to(OUTPUTS_DIR).as_posix()
        fig_tags.append(img_to_tag(png, rel_label))
    if fig_tags:
        sections.append("<h2>Generated Figures</h2><div class='grid-2'>" + "".join(fig_tags) + "</div>")

    # 5. Any Markdown / Audit Reports in outputs/
    md_blocks = []
    for md in sorted(OUTPUTS_DIR.rglob("*.md")):
        if "localhost_bundle" in md.parts:
            continue
        md_blocks.append(
            f"<div class='card'><h3>{html.escape(md.relative_to(OUTPUTS_DIR).as_posix())}</h3>"
            f"<pre>{html.escape(md.read_text(encoding='utf-8'))}</pre></div>"
        )
    if md_blocks:
        sections.append("<h2>Reports &amp; Notes</h2>" + "".join(md_blocks))

    page_html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CheXpert Replication Report</title>
  <style>
    body {{ font-family: "Segoe UI", Roboto, Arial, sans-serif; margin: 0; padding: 24px 32px; background: #f8fafc; color: #0f172a; line-height: 1.45; }}
    h1 {{ margin: 0 0 6px 0; font-size: 1.6rem; }}
    .subtitle {{ color: #475569; margin-bottom: 24px; font-size: 0.95rem; }}
    h2 {{ margin: 32px 0 12px 0; font-size: 1.2rem; border-bottom: 2px solid #cbd5e1; padding-bottom: 6px; }}
    h3 {{ margin: 0 0 8px 0; font-size: 1rem; }}
    .table-wrap {{ overflow-x: auto; background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    table {{ border-collapse: collapse; width: 100%; font-size: 0.84rem; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 6px 9px; text-align: left; white-space: nowrap; }}
    th {{ background: #1e293b; color: #f8fafc; font-weight: 600; position: sticky; top: 0; }}
    tr:nth-child(even) td {{ background: #f8fafc; }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 16px; }}
    .card, .fig-card {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px; margin: 0; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    pre {{ margin: 0; background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; }}
    img {{ max-width: 100%; height: auto; display: block; border-radius: 4px; }}
    figcaption {{ margin-top: 8px; font-size: 0.8rem; color: #475569; word-break: break-all; }}
    .muted {{ color: #64748b; }}
  </style>
</head>
<body>
  <h1>CheXpert Faithfulness &amp; Fairness Replication Report</h1>
  <div class="subtitle">Consolidated HTML view of <code>outputs/</code> (DenseNet-121 &amp; ResNet-50 · Seeds 42, 100, 2026 · Mean-0.0 &amp; Gaussian Blur)</div>
  {''.join(sections)}
</body>
</html>
"""

    showcase_out = SHOWCASE_DIR / "chexpert_replication_report.html"
    outputs_out = OUTPUTS_DIR / "chexpert_replication_report.html"
    showcase_out.write_text(page_html, encoding="utf-8")
    outputs_out.write_text(page_html, encoding="utf-8")
    print(f"Generated: {showcase_out}")
    print(f"Generated: {outputs_out}")


if __name__ == "__main__":
    main()

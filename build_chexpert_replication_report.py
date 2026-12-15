from datetime import datetime
import html
import json
from pathlib import Path
import shutil
import webbrowser
import numpy as np
import pandas as pd
from scipy import stats

ARCHITECTURES = ("densenet121", "resnet50")
SEEDS = (42, 100, 2026)
VALID_PAIRED_SEEDS = (42, 100)


def find_seed_dir(results_root: Path, arch: str, seed: int) -> Path | None:
    rel = Path(arch) / f"seed_{seed}"
    candidates = []
    direct = results_root / rel
    if direct.is_dir():
        candidates.append(direct)
    if results_root.exists():
        for sub in sorted(results_root.iterdir()):
            if sub.is_dir():
                nested = sub / rel
                if nested.is_dir():
                    candidates.append(nested)
    return max(candidates, key=lambda p: p.stat().st_mtime) if candidates else None


def get_per_image_csv(sdir: Path) -> Path | None:
    csvs = [f for f in sorted(sdir.glob("*.csv")) if "summary" not in f.name.lower()]
    return csvs[0] if csvs else None


def tost_paired(diff: np.ndarray, bound: float) -> dict:
    diff = diff[~np.isnan(diff)]
    n = len(diff)
    mean = float(np.mean(diff))
    sd = float(np.std(diff, ddof=1))
    se = sd / np.sqrt(n)
    _, p1 = stats.ttest_1samp(diff, popmean=-bound, alternative="greater")
    _, p2 = stats.ttest_1samp(diff, popmean=bound, alternative="less")
    p_tost = float(max(p1, p2))
    ci90_lo, ci90_hi = stats.t.interval(0.90, df=n - 1, loc=mean, scale=se)
    return {
        "n": int(n),
        "bound": float(bound),
        "mean_diff_dnz_minus_rn50": round(mean, 5),
        "sd_diff": round(sd, 5),
        "ci90_lo": round(float(ci90_lo), 5),
        "ci90_hi": round(float(ci90_hi), 5),
        "p_tost": float(f"{p_tost:.4e}"),
        "equivalent": bool(p_tost < 0.05),
    }


def render_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "<p class='muted'>No rows available.</p>"
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    trs = []
    for _, r in df.iterrows():
        tds = []
        for c in df.columns:
            v = r[c]
            if pd.isna(v):
                tds.append("<td>—</td>")
            elif isinstance(v, float) and c == "p_tost":
                tds.append(f"<td>{v:.3e}</td>")
            elif isinstance(v, float):
                tds.append(f"<td>{v:.5f}</td>" if abs(v) < 0.1 else f"<td>{v:.4f}</td>")
            else:
                tds.append(f"<td>{html.escape(str(v))}</td>")
        trs.append(f"<tr>{''.join(tds)}</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{ths}</tr></thead><tbody>{''.join(trs)}</tbody></table></div>"


def render_figures_grid(pkg_dir: Path, out_html_path: Path) -> str:
    fig_dir = pkg_dir / "figures"
    if not fig_dir.is_dir():
        return "<p class='muted'>No figures directory found under showcase_package/figures.</p>"
    imgs = sorted(
        [p for p in fig_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}]
    )
    if not imgs:
        return "<p class='muted'>No image files found in showcase_package/figures.</p>"
    cards = []
    for img in imgs:
        rel_src = Path(os.path.relpath(img, start=out_html_path.parent)).as_posix()
        cards.append(
            f"<div class='fig-card'><img src='{html.escape(rel_src)}' alt='{html.escape(img.stem)}' />"
            f"<figcaption>{html.escape(img.name)}</figcaption></div>"
        )
    return f"<div class='grid-2'>{''.join(cards)}</div>"


def build_html(
    generated_at: str,
    runs_df: pd.DataFrame,
    dnz_df: pd.DataFrame,
    tost_df: pd.DataFrame,
    pkg_dir: Path,
    out_html_path: Path,
) -> str:
    paper_paragraph = (
        "On patient-disjoint frontal CheXpert (Consolidation, 2,021 / 29,031 test positives across "
        "9,681 patients, ~7.0% prevalence vs. ~18% on NIH Infiltration), DenseNet-121 exhibited tight "
        "cross-seed stability in discrimination (AUROC = 0.7727 ± 0.0012), calibration (Brier = 0.0590 ± 0.0003), "
        "and explanation sparsity (zero-map rate = 78.2% ± 2.6%). Classification stability parallels NIH "
        "Infiltration (AUROC = 0.7154 ± 0.0021), whereas zero-map-rate stability is markedly higher on "
        "CheXpert than on NIH (where DenseNet-121 zero-map rates ranged from 11.8% to 56.9% across the "
        "same seeds). For ResNet-50, seeds 42 and 100 were consistent (AUROC = 0.7489 and 0.7751; "
        "zero-map rate = 72.0% and 70.4%), whereas seed 2026 behaved as an anomalous outlier "
        "(Brier = 0.0804, AUROC = 0.7340, zero-map rate = 0.68%) and was excluded from pooled "
        "cross-architecture comparisons. Defining faithfulness_gain as random_del_auc − gradcam_del_auc "
        "and evaluating paired cross-architecture differences (DenseNet-121 − ResNet-50) on the "
        "double-non-zero cohort across valid seeds 42 and 100 (n = 7,135 paired images) yields a "
        "partial replication of the NIH ±0.010 TOST equivalence finding: Gaussian-blur faithfulness_gain_blur "
        "passes TOST equivalence at ±0.010 (pooled mean +0.00477, 90% CI [+0.00386, +0.00569]), whereas "
        "mean-zero faithfulness_gain does not pass at ±0.010 (pooled mean +0.01505, 90% CI [+0.01397, +0.01612]) "
        "and instead satisfies equivalence at ±0.020. Furthermore, the seed-level direction reversal in "
        "paired faithfulness_gain differences (DenseNet-121 − ResNet-50) observed on NIH Infiltration "
        "reproduces on CheXpert Consolidation (+0.04697 on seed 42 vs. −0.01887 on seed 100)."
    )

    return f"""<!doctype html>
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
    pre {{ margin: 0; background: #0f172a; color: #e2e8f0; padding: 12px; border-radius: 6px; overflow-x: auto; font-size: 0.8rem; white-space: pre-wrap; }}
    img {{ max-width: 100%; height: auto; display: block; border-radius: 4px; }}
    figcaption {{ margin-top: 8px; font-size: 0.8rem; color: #475569; word-break: break-all; }}
    .muted {{ color: #64748b; }}
  </style>
</head>
<body>
  <h1>CheXpert Replication Report</h1>
  <div class="subtitle">Patient-disjoint frontal CheXpert (Consolidation, n = 29,031 test images, 9,681 patients) &bull; Generated {html.escape(generated_at)}</div>

  <h2>1. All 6 Seed Runs</h2>
  {render_table(runs_df)}

  <h2>2. Double-Non-Zero Cohort Means (Seeds 42 &amp; 100, n = 7,135)</h2>
  {render_table(dnz_df)}

  <h2>3. Paired TOST Equivalence (DenseNet-121 &minus; ResNet-50)</h2>
  {render_table(tost_df)}

  <h2>4. Draft Replication Paragraph &amp; Anomaly Note</h2>
  <div class="grid-2">
    <div class="card">
      <h3>Manuscript Paragraph</h3>
      <pre>{html.escape(paper_paragraph)}</pre>
    </div>
    <div class="card">
      <h3>Methodological Notes</h3>
      <pre>resnet50 seed=2026: zero_map_rate=0.0068, threshold_used=0.20152, brier=0.0804, auroc=0.7340.
Positive spatial correlation with seed=42 on shared non-zero maps (+0.1077); excluded from pooled TOST.
faithfulness_gain = random_del_auc - gradcam_del_auc; paired diff = densenet121 - resnet50.</pre>
    </div>
  </div>

  <h2>5. Figures</h2>
  {render_figures_grid(pkg_dir, out_html_path)}
</body>
</html>
"""


def main() -> None:
    root = Path.cwd()
    results_root = root / "results"
    pkg_dir = root / "showcase_package"
    pkg_dir.mkdir(parents=True, exist_ok=True)

    now = datetime.now()
    generated_at = now.isoformat(timespec="seconds")

    run_rows = []
    dfs: dict[tuple[str, int], pd.DataFrame] = {}

    for arch in ARCHITECTURES:
        for seed in SEEDS:
            sdir = find_seed_dir(results_root, arch, seed)
            if not sdir:
                run_rows.append({"arch": arch, "seed": seed, "status": "MISSING"})
                continue
            s_files = sorted(sdir.glob("*summary*.json"))
            s_data = json.loads(s_files[0].read_text(encoding="utf-8")) if s_files else {}
            p_csv = get_per_image_csv(sdir)
            if p_csv:
                dfs[(arch, seed)] = pd.read_csv(p_csv)
            run_rows.append({
                "arch": arch,
                "seed": seed,
                "status": "OK" if s_data else "NO_JSON",
                "n_test": s_data.get("n_test", np.nan),
                "n_nonzero_cam": s_data.get("n_nonzero_cam", np.nan),
                "zero_map_rate": s_data.get("zero_map_rate_pooled", np.nan),
                "threshold_used": s_data.get("threshold_used", np.nan),
                "auroc": s_data.get("auroc", np.nan),
                "brier": s_data.get("brier", np.nan),
                "delta_f_mean_zero": s_data.get("delta_f_mean_zero", np.nan),
                "delta_f_gaussian_blur": s_data.get("delta_f_gaussian_blur", np.nan),
            })

    runs_df = pd.DataFrame(run_rows)

    dnz_rows = []
    tost_rows = []
    pooled: dict[str, list[np.ndarray]] = {"faithfulness_gain": [], "faithfulness_gain_blur": []}

    for seed in VALID_PAIRED_SEEDS:
        df_d = dfs.get(("densenet121", seed))
        df_r = dfs.get(("resnet50", seed))
        if df_d is None or df_r is None:
            continue
        if "image_id" in df_d.columns and "image_id" in df_r.columns:
            df_r = df_r.set_index("image_id").reindex(df_d["image_id"]).reset_index()
        dnz = (~df_d["is_zero_map"].astype(bool).to_numpy()) & (~df_r["is_zero_map"].astype(bool).to_numpy())
        for arch_name, sub in [("densenet121", df_d[dnz]), ("resnet50", df_r[dnz])]:
            dnz_rows.append({
                "seed": seed,
                "arch": arch_name,
                "n_dnz": int(dnz.sum()),
                "faithfulness_gain": round(float(sub["faithfulness_gain"].mean()), 5),
                "faithfulness_gain_blur": round(float(sub["faithfulness_gain_blur"].mean()), 5),
            })
        for col in ("faithfulness_gain", "faithfulness_gain_blur"):
            diff = df_d.loc[dnz, col].to_numpy(dtype=float) - df_r.loc[dnz, col].to_numpy(dtype=float)
            pooled[col].append(diff)
            tost_rows.append({"scope": f"seed_{seed}_dnz", "metric": col, **tost_paired(diff, 0.010)})

    for col in ("faithfulness_gain", "faithfulness_gain_blur"):
        if pooled[col]:
            comb = np.concatenate(pooled[col])
            for bound in (0.010, 0.020):
                tost_rows.append({"scope": "pooled_42_100_dnz", "metric": col, **tost_paired(comb, bound)})

    dnz_df = pd.DataFrame(dnz_rows)
    tost_df = pd.DataFrame(tost_rows)

    out_html = pkg_dir / "chexpert_replication_report.html"
    out_html.write_text(build_html(generated_at, runs_df, dnz_df, tost_df, pkg_dir, out_html), encoding="utf-8")

    # Also copy into latest showcase_archive folder if one exists
    archive_root = root / "showcase_archive"
    if archive_root.is_dir():
        latest_bundles = sorted([d for d in archive_root.iterdir() if d.is_dir()], key=lambda p: p.stat().st_mtime)
        if latest_bundles:
            shutil.copy2(out_html, latest_bundles[-1] / "chexpert_replication_report.html")

    print(f"Wrote: {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    webbrowser.open(out_html.resolve().as_uri())


if __name__ == "__main__":
    main()

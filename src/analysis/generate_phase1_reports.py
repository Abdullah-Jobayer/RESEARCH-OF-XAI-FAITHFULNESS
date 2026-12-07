import hashlib
import json
import re
import shutil
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PKG = ROOT / "showcase_package"
AUDIT_DIR = ROOT / "outputs/phase1/statistical_audit"
TASKS_DIR = ROOT / "outputs/phase1/audit_tasks"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def seal_manifest(targets: list[Path], manifest_path: Path) -> int:
    entries = []
    for p in targets:
        if p.is_file() and p.name != manifest_path.name:
            entries.append({
                "path": p.relative_to(ROOT).as_posix(),
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            })
    manifest_path.write_text(
        json.dumps({"protocol_id": "expansion_prereg_v1_2026-12-02", "file_count": len(entries), "files": entries}, indent=2),
        encoding="utf-8",
    )
    return len(entries)


def build_reports() -> None:
    for sub in ["audit_trail", "figures", "reports", "tables"]:
        (PKG / sub).mkdir(parents=True, exist_ok=True)

    # 1. Sync 300-DPI figures, CSV tables, and audit markdown reports into showcase_package/
    fig_list = [
        ROOT / "outputs/phase1/figures/fig1_phase1_forest_delta_f.png",
        ROOT / "outputs/phase1/figures/fig2_phase1_deletion_curves.png",
        ROOT / "outputs/phase1/figures/fig3_phase1_tost_equivalence.png",
        TASKS_DIR / "task2_seed100/fig_task2c_gradcam_overlays.png",
        TASKS_DIR / "task2_seed100/fig_task2e_seed100_deletion_curves.png",
    ]
    for src in fig_list:
        if src.exists():
            shutil.copy2(src, PKG / "figures" / src.name)

    csv_list = [
        *sorted(AUDIT_DIR.glob("*.csv")),
        TASKS_DIR / "task1_parity/parity_metrics.csv",
        TASKS_DIR / "task2_seed100/task2a_checkpoint_sanity.csv",
        TASKS_DIR / "task2_seed100/task2e_stepwise_deletion_comparison.csv",
        TASKS_DIR / "task3_sex_reversal/task3a_prob_by_sex.csv",
        TASKS_DIR / "task3_sex_reversal/task3b_zero_map_prob_sensitivity.csv",
        TASKS_DIR / "task4_both_zero/task4_both_zero_comparison.csv",
        TASKS_DIR / "task7_phase0_reconciliation/task7_phase0_reconciliation.csv",
        TASKS_DIR / "task8_pooled_inference_audit/p1_p2_p4_tost_cross_check.csv",
    ]
    for src in csv_list:
        if src.exists():
            shutil.copy2(src, PKG / "tables" / f"phase1_{src.name}")

    # 2. Load verified CSV tables
    df_parity = pd.read_csv(TASKS_DIR / "task1_parity/parity_metrics.csv")
    df_cohort = pd.read_csv(AUDIT_DIR / "cohort_counts_by_seed.csv")
    df_prim = pd.read_csv(AUDIT_DIR / "primary_confirmatory_family_m12.csv")
    df_tost = pd.read_csv(AUDIT_DIR / "cross_model_tost_equivalence.csv")
    df_sec = pd.read_csv(AUDIT_DIR / "secondary_confirmatory_family_m4.csv")
    df_ood = pd.read_csv(AUDIT_DIR / "ood_shifts_and_drop30_summary.csv")
    df_t3b = pd.read_csv(TASKS_DIR / "task3_sex_reversal/task3b_zero_map_prob_sensitivity.csv")
    df_t4 = pd.read_csv(TASKS_DIR / "task4_both_zero/task4_both_zero_comparison.csv")
    df_t7 = pd.read_csv(TASKS_DIR / "task7_phase0_reconciliation/task7_phase0_reconciliation.csv")
    comp_text = (TASKS_DIR / "REQUIREMENT1_COMPLETION_SUMMARY.md").read_text(encoding="utf-8")

    df_thresh = pd.DataFrame([
        {
            "Architecture": "DenseNet-121",
            "Constant Mean (0.0)": "0/3 (0.00034, -0.02786, 0.01333)",
            "Gaussian Blur (sigma=10) [image-weighted]": "2/3 (seeds 42 [0.02102], 2026 [0.02763])",
            "Gaussian Blur (sigma=10) [patient-weighted]": "0/3 (0.00702, 0.00719, 0.01477)",
        },
        {
            "Architecture": "ResNet-50",
            "Constant Mean (0.0)": "0/3 (0.00311, -0.01779, 0.00293)",
            "Gaussian Blur (sigma=10) [image-weighted]": "1/3 (seed 42 [0.02885])",
            "Gaussian Blur (sigma=10) [patient-weighted]": "1/3 (seed 42 [0.02137])",
        },
    ])

    # 3. Write complete Markdown manuscript draft
    md_lines = [
        "# Phase 1 Multi-Seed Confirmatory & Diagnostic Audit — Complete Manuscript Report",
        "",
        "## Methods: Protocol Adherence, Hardware Parity, and Statistical Audit",
        "",
        "All Phase 1 experiments were executed under the pre-registered protocol `expansion_prereg_v1_2026-12-02` on the frozen patient-disjoint NIH ChestX-ray14 *Infiltration* split ($N_{\\text{train}} = 89{,}856$; $N_{\\text{val}} = 10{,}525$; $N_{\\text{test}} = 11{,}739$ images across $3{,}081$ unique patients: $4{,}905$ female images across $1{,}418$ patients and $6{,}834$ male images across $1{,}663$ patients).",
        "",
        "- **CPU vs. CUDA Tesla T4 Numerical Parity (Task 1):** Across DenseNet-121 (`seeds 42, 100`) and ResNet-50 (`seed 42`) on fixed positive radiograph `00000003_003.png`, CPU Grad-CAM extraction and CUDA T4 GPU inference matched within pre-specified tolerances (`max |Δgrad| = 5.82e-11`, `max |Δmap| <= 3.76e-06 < 1e-05`, `max |Δcurve| <= 1.56e-07 < 1e-04`).",
        "- **Pooled Inference & Patient-Clustering Audit (Subtask 1.8):** All `POOLED_3SEEDS` bootstrap estimators ($n = 25{,}972$ paired Double Non-Zero rows across $2{,}834$ unique patients) resample whole `patient_id` clusters without cross-seed pseudoreplication, and Hypothesis $H_2$ reports the Eliasziw-Donner patient-clustered McNemar statistic ($\\chi^2_{\\text{clustered}} = 495.88$ across $3{,}081$ patients vs. unclustered $\\chi^2 = 1970.61$).",
        "",
        df_parity.to_markdown(index=False),
        "",
        "## Results",
        "",
        "### 1. Primary Confirmatory Faithfulness Family (H0 & H1, m = 12) and Stratified Thresholds (Task 6)",
        "",
        df_prim[["hypothesis", "architecture", "seed", "baseline", "delta_f_image_weighted", "ci95_image_weighted", "delta_f_patient_weighted", "clears_0.020_gate", "p_raw", "p_holm_m12"]].to_markdown(index=False),
        "",
        df_thresh.to_markdown(index=False),
        "",
        "### 2. DenseNet-121 Seed 100 Diagnostic Attribution (Task 2)",
        "",
        "One of three DenseNet-121 seeds (`seed 100`) produced net anti-faithful Grad-CAM deletion scores under Constant Mean (`0.0`) replacement ($\\Delta_F = -0.02786$ image-weighted, $-0.03341$ patient-weighted) despite normal discrimination ($\\text{AUROC} = 0.7144$), calibration ($\\text{Brier} = 0.1425$), and anatomically coherent lung localization (spatial $\\rho = 0.4133$ with seed 42 across $2{,}000$ common active images; central-to-border activation ratio $1.5686$). Stepwise deletion curves confirmed normal initial faithfulness at $10\\%$ deletion ($+0.0314$ under Mean-0.0; $+0.0321$ under Blur), followed by probability rebound toward an elevated all-zero OOD baseline ($p_{\\text{zero}} = 0.1801$ vs. $0.1110$ for seed 42) across $30\\%\\text{--}90\\%$ deletion under Constant Mean (`0.0`), while remaining positive under Gaussian Blur ($\\Delta_F = +0.01469$).",
        "",
        "### 3. Seed-Level vs. Pooled Cross-Architecture TOST Equivalence (Task 5)",
        "",
        df_tost.to_markdown(index=False),
        "",
        "### 4. Secondary Confirmatory Family (m = 4), Zero-Map Sex Reversal (Task 3), & Both-Zero Cohort (Task 4)",
        "",
        df_sec.to_markdown(index=False),
        "",
        df_t3b.to_markdown(index=False),
        "",
        df_t4.to_markdown(index=False),
        "",
        "### 5. Phase 0 vs. Phase 1 DenseNet-121 (Seed 42) Zero-Map Reconciliation (Subtask 1.7)",
        "",
        df_t7.to_markdown(index=False),
        "",
        "## Requirement #1 Formal Completion Statement",
        "",
        comp_text.replace("# Requirement #1 Completion Summary", "").strip(),
    ]
    (PKG / "reports/phase1_manuscript_draft.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # 4. Regenerate interactive HTML report block
    html_block = f"""<!-- PHASE1_AUDIT_START -->
<hr style="margin: 32px 0; border: 1px solid #ccc;">
<section id="phase1-multiseed-audit">
  <h2>Phase 1 Multi-Seed Confirmatory &amp; Diagnostic Audit (Protocol: <code>expansion_prereg_v1_2026-12-02</code>)</h2>
  <div style="background:#f4f8fb; border-left:4px solid #1f77b4; padding:12px 16px; margin:16px 0;">
    <strong>Requirement #1 Completion Status: FORMALLY CLOSED &amp; SHA-256 SEALED (Tasks 1&ndash;6 + Subtasks 1.7 &amp; 1.8)</strong><br>
    <p style="margin:8px 0 0 0;">{comp_text.replace("# Requirement #1 Completion Summary", "").strip()}</p>
  </div>
  <h3>Table P1-1: Task 1 &mdash; CPU vs. CUDA Tesla T4 Numerical Parity Verification</h3>
  {df_parity.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-2: Three-Cohort Saliency Availability Partition by Seed (N = 11,739 Test Images)</h3>
  {df_cohort.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-3: Primary Confirmatory Faithfulness Family (H0 &amp; H1, m = 12, Holm-Bonferroni)</h3>
  {df_prim[["hypothesis", "architecture", "seed", "baseline", "delta_f_image_weighted", "ci95_image_weighted", "delta_f_patient_weighted", "clears_0.020_gate", "p_raw", "p_holm_m12"]].to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-4: Task 6 &mdash; Architecture-Stratified Practical Threshold Performance (&Delta;<sub>F</sub> &ge; 0.020)</h3>
  {df_thresh.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-5: Task 5 &mdash; Paired Cross-Architecture TOST Equivalence (&delta; = &plusmn;0.010)</h3>
  {df_tost.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-6: Secondary Confirmatory Family (H2, H4, H5a, H5b, m = 4, Holm-Bonferroni)</h3>
  {df_sec.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-7: Task 3 &mdash; Cross-Architecture Zero-Map Sex Reversal Sensitivity</h3>
  {df_t3b.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-8: Task 4 &mdash; Both-Zero Cohort Characterization vs. Active Radiographs</h3>
  {df_t4.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-9: Out-of-Distribution (100% Deletion) Score Shifts &amp; 30% Deletion Drops</h3>
  {df_ood.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Table P1-10: Subtask 1.7 &mdash; Phase 0 vs. Phase 1 DenseNet-121 (Seed 42) Zero-Map Reconciliation</h3>
  {df_t7.to_html(index=False, border=1, classes="phase1-table")}
  <h3>Phase 1 Publication Figures (300 DPI)</h3>
  <div style="display:grid; grid-template-columns:1fr; gap:20px; margin-top:12px;">
    <figure><img src="figures/fig1_phase1_forest_delta_f.png" style="max-width:100%; border:1px solid #ddd;"><figcaption><strong>Figure P1-1:</strong> Primary confirmatory family forest plot across architectures, training seeds (42, 100, 2026), perturbation baselines, and weighting units.</figcaption></figure>
    <figure><img src="figures/fig2_phase1_deletion_curves.png" style="max-width:100%; border:1px solid #ddd;"><figcaption><strong>Figure P1-2:</strong> Mean 0%&ndash;100% deletion probability trajectories under Constant Mean (0.0) and Gaussian Blur (&sigma;=10).</figcaption></figure>
    <figure><img src="figures/fig3_phase1_tost_equivalence.png" style="max-width:100%; border:1px solid #ddd;"><figcaption><strong>Figure P1-3:</strong> Paired cross-architecture TOST equivalence (&delta; = &plusmn;0.010) illustrating pooled equivalence alongside seed-level directional reversals.</figcaption></figure>
    <figure><img src="figures/fig_task2e_seed100_deletion_curves.png" style="max-width:100%; border:1px solid #ddd;"><figcaption><strong>Figure P1-4:</strong> Task 2e DenseNet-121 seed-by-seed stepwise deletion curves showing Seed 100 OOD probability rebound above 30% deletion.</figcaption></figure>
    <figure><img src="figures/fig_task2c_gradcam_overlays.png" style="max-width:100%; border:1px solid #ddd;"><figcaption><strong>Figure P1-5:</strong> Task 2c Grad-CAM spatial localization overlays across DenseNet-121 seeds (42, 100, 2026) on five known-positive test radiographs.</figcaption></figure>
  </div>
</section>
<!-- PHASE1_AUDIT_END -->"""

    report_html_path = PKG / "showcase_report.html"
    if report_html_path.exists():
        existing_html = report_html_path.read_text(encoding="utf-8")
        cleaned_html = re.sub(r"<!-- PHASE1_AUDIT_START -->.*?<!-- PHASE1_AUDIT_END -->", "", existing_html, flags=re.DOTALL)
        updated_html = cleaned_html.replace("</body>", f"\n{html_block}\n</body>") if "</body>" in cleaned_html else (cleaned_html + "\n" + html_block)
    else:
        updated_html = f"<!DOCTYPE html>\n<html lang=\"en\">\n<head><meta charset=\"utf-8\"><title>Research Experiment 01 — Showcase Report</title></head>\n<body>\n{html_block}\n</body>\n</html>"
    report_html_path.write_text(updated_html, encoding="utf-8")

    # 5. Re-seal both SHA-256 manifests
    n_p1 = seal_manifest(
        [*sorted(ROOT.glob("outputs/protocol/*")), *sorted(ROOT.glob("outputs/phase1/**/*")), *sorted(ROOT.glob("src/**/*.py")), *sorted(ROOT.glob("configs/*")), *sorted(ROOT.glob("data/manifests/*.csv"))],
        ROOT / "outputs/phase1/PHASE1_SEAL_MANIFEST.json",
    )
    n_pkg = seal_manifest(sorted(PKG.rglob("*")), PKG / "audit_trail/SHOWCASE_PACKAGE_MANIFEST.json")
    print(f"[REPORT UPDATED & SEALED] Phase 1 manifest: {n_p1} files | Showcase manifest: {n_pkg} files")


if __name__ == "__main__":
    build_reports()

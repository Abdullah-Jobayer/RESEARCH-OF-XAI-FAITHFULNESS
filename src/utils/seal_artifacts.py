import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_ARTIFACTS = [
    "configs/training.yaml",
    "src/data/dataset.py",
    "src/models/densenet121.py",
    "src/training/train.py",
    "src/training/evaluate.py",
    "src/explainability/gradcam.py",
    "src/faithfulness/deletion.py",
    "src/faithfulness/validate_faithfulness.py",
    "src/analysis/bootstrap_analysis.py",
    "src/analysis/demographic_faithfulness_audit.py",
    "src/analysis/robustness_sensitivity_analysis.py",
    "src/analysis/stage5_failure_investigation.py",
    "src/analysis/zero_map_analysis.py",
    "src/analysis/zero_map_regression_sensitivity.py",
    "src/analysis/stage7_stage9_reconciliation.py",
    "src/analysis/make_publication_figures.py",
    "outputs/classification/checkpoints/best_densenet121.pth",
]

OUTPUT_ARTIFACTS = [
    "outputs/classification/validation_metrics.csv",
    "outputs/classification/test_metrics.csv",
    "outputs/classification/test_predictions.csv",
    "outputs/explainability/gradcam_audit.json",
    "outputs/explainability/test_gradcam_index.csv",
    "outputs/faithfulness/deletion_scores.csv",
    "outputs/faithfulness/deletion_summary.json",
    "outputs/faithfulness/validation_perturbation_scores.csv",
    "outputs/faithfulness/stage5_validation_report.json",
    "outputs/faithfulness/stage5_failure_investigation.json",
    "outputs/faithfulness/stage5_failure_investigation_report.md",
    "outputs/faithfulness/perturbation_deletion_curves.csv",
    "outputs/analysis/subgroup_classification_metrics.csv",
    "outputs/analysis/subgroup_faithfulness_metrics.csv",
    "outputs/analysis/bootstrap_group_comparisons.csv",
    "outputs/analysis/stage7_demographic_faithfulness_audit.csv",
    "outputs/analysis/stage8_confounder_regression.csv",
    "outputs/analysis/stage8_confounder_stratified.csv",
    "outputs/analysis/stage9_methodological_sensitivity.csv",
    "outputs/analysis/zero_map_disparity.csv",
    "outputs/analysis/zero_map_adjusted_models.csv",
    "outputs/analysis/zero_map_disparity_report.md",
    "outputs/analysis/zero_map_regression_sensitivity.csv",
    "outputs/analysis/infiltration_prevalence_by_sex.csv",
    "outputs/analysis/zero_map_regression_sensitivity_report.md",
    "outputs/analysis/stage7_stage9_reconciliation.csv",
    "outputs/analysis/stage7_stage9_reconciliation_report.md",
    "outputs/analysis/multiplicity_results.csv",
    "outputs/analysis/equivalence_results.csv",
    "outputs/post_hoc/README.md",
    "outputs/post_hoc/stage5_validation_report_posthoc_0.005.json",
    "outputs/post_hoc/STAGE8_SEAL_MANIFEST_posthoc_0.005.json",
    "outputs/manifests/STAGE8_SEAL_MANIFEST_v1_posthoc_0.005.json",
    "outputs/reports/stage6_decision_memo.md",
    "outputs/reports/manuscript_draft.md",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_list(rel_paths: list[str]) -> tuple[dict, list[str]]:
    records = {}
    missing = []
    for rel in rel_paths:
        p = PROJECT_ROOT / rel
        if p.exists():
            records[rel] = {
                "sha256": sha256_file(p),
                "size_bytes": p.stat().st_size,
            }
        else:
            missing.append(rel)
    return records, missing


def seal() -> None:
    versioned_out = PROJECT_ROOT / "outputs" / "manifests" / "STAGE8_SEAL_MANIFEST_v2_restored_0.02.json"
    active_out = PROJECT_ROOT / "outputs" / "STAGE8_SEAL_MANIFEST.json"

    in_records, in_missing = hash_list(INPUT_ARTIFACTS)
    out_records, out_missing = hash_list(OUTPUT_ARTIFACTS)
    missing = in_missing + out_missing

    manifest = {
        "manifest_version": "v2_restored_0.02",
        "sealed_at_utc": datetime.now(timezone.utc).isoformat(),
        "correction_record": {
            "previous_threshold": 0.005,
            "corrected_threshold": 0.02,
            "reason": "restoration of the original decision criterion",
            "date_of_correction": "2026-11-30",
            "recoverable_previous_manifest": "outputs/manifests/STAGE8_SEAL_MANIFEST_v1_posthoc_0.005.json",
            "recoverable_previous_report": "outputs/post_hoc/stage5_validation_report_posthoc_0.005.json",
        },
        "n_input_artifacts": len(in_records),
        "n_output_artifacts": len(out_records),
        "missing_files": missing,
        "input_artifacts": in_records,
        "output_artifacts": out_records,
    }

    for target in (versioned_out, active_out):
        with open(target, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

    print(f"Final Manifest v2 sealed: {len(in_records)} inputs + {len(out_records)} outputs -> {active_out}")
    if missing:
        print("Missing files:", missing)


if __name__ == "__main__":
    seal()

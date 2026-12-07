import os
from pathlib import Path
import yaml
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str = "configs/dataset.yaml") -> dict:
    full_path = PROJECT_ROOT / config_path
    with open(full_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_audit(config_path: str = "configs/dataset.yaml") -> None:
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    audit_cfg = cfg["audit"]

    csv_path = Path(ds_cfg["metadata_csv"])
    out_dir = PROJECT_ROOT / audit_cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    if not csv_path.exists():
        raise FileNotFoundError(f"Metadata CSV not found at: {csv_path}")

    df = pd.read_csv(csv_path)
    target = ds_cfg["target_finding"]
    sex_col = ds_cfg["primary_demographic"]
    age_col = ds_cfg["secondary_demographic"]

    # Binary target label: 1 if target finding is in Finding Labels, else 0
    df["target_label"] = df["Finding Labels"].fillna("").apply(
        lambda x: 1 if target in x.split("|") else 0
    )

    # Clean numeric age if formatted with trailing characters (e.g., '058Y')
    df["age_numeric"] = pd.to_numeric(
        df[age_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )

    # Check for local image files across subdirectories (images_001/images/, etc.)
    dataset_root = Path(ds_cfg["dataset_dir"])
    found_images = {p.name for p in dataset_root.rglob("*.png")}
    df["image_exists_locally"] = df["Image Index"].isin(found_images)

    # Patient-level aggregation
    patient_df = (
        df.groupby("Patient ID")
        .agg(
            image_count=("Image Index", "count"),
            sex_unique_count=(sex_col, "nunique"),
            sex=(sex_col, "first"),
            age_min=("age_numeric", "min"),
            age_max=("age_numeric", "max"),
            any_positive=("target_label", "max"),
            positive_images=("target_label", "sum"),
        )
        .reset_index()
    )

    inconsistent_sex_patients = int((patient_df["sex_unique_count"] > 1).sum())
    missing_sex = int(df[sex_col].isna().sum())
    missing_age = int(df["age_numeric"].isna().sum())

    # 1. Dataset summary
    summary = pd.DataFrame(
        [
            {"metric": "total_images_in_csv", "value": len(df)},
            {"metric": "images_found_locally", "value": int(df["image_exists_locally"].sum())},
            {"metric": "unique_patients", "value": len(patient_df)},
            {"metric": "mean_images_per_patient", "value": round(patient_df["image_count"].mean(), 3)},
            {"metric": "max_images_per_patient", "value": int(patient_df["image_count"].max())},
            {"metric": "target_finding", "value": target},
            {"metric": "positive_images", "value": int(df["target_label"].sum())},
            {"metric": "positive_image_prevalence", "value": round(df["target_label"].mean(), 4)},
            {"metric": "positive_patients", "value": int(patient_df["any_positive"].sum())},
            {"metric": "missing_sex_records", "value": missing_sex},
            {"metric": "missing_age_records", "value": missing_age},
            {"metric": "patients_with_inconsistent_sex", "value": inconsistent_sex_patients},
        ]
    )
    summary.to_csv(out_dir / "dataset_summary.csv", index=False)

    # 2. Demographic distribution (patient-level)
    demo_dist = (
        patient_df.groupby("sex", dropna=False)
        .agg(
            total_patients=("Patient ID", "count"),
            positive_patients=("any_positive", "sum"),
            total_images=("image_count", "sum"),
            mean_age=("age_min", "mean"),
            median_age=("age_min", "median"),
        )
        .reset_index()
    )
    demo_dist["negative_patients"] = demo_dist["total_patients"] - demo_dist["positive_patients"]
    demo_dist["positive_rate"] = (demo_dist["positive_patients"] / demo_dist["total_patients"]).round(4)

    test_frac = audit_cfg["test_split_fraction"]
    demo_dist["est_test_patients"] = (demo_dist["total_patients"] * test_frac).astype(int)
    demo_dist["est_test_positives"] = (demo_dist["positive_patients"] * test_frac).astype(int)
    demo_dist.to_csv(out_dir / "demographic_distribution.csv", index=False)

    # 3. Label distribution
    label_dist = (
        df.groupby([sex_col, "target_label"], dropna=False)
        .size()
        .reset_index(name="image_count")
    )
    label_dist.to_csv(out_dir / "label_distribution.csv", index=False)

    # 4. Patient image distribution
    patient_df.to_csv(out_dir / "patient_image_distribution.csv", index=False)

    # 5. Feasibility report (Gate 1 check)
    min_pts = audit_cfg["min_test_patients_per_sex"]
    min_pos = audit_cfg["min_test_positives_per_sex"]

    gate_passed = True
    gate_notes = []
    for sex_val in ["F", "M"]:
        row = demo_dist[demo_dist["sex"] == sex_val]
        if row.empty:
            gate_passed = False
            gate_notes.append(f"- FAIL: Sex group `{sex_val}` missing from dataset.")
        else:
            est_pts = int(row["est_test_patients"].iloc[0])
            est_pos = int(row["est_test_positives"].iloc[0])
            pts_ok = est_pts >= min_pts
            pos_ok = est_pos >= min_pos
            if not (pts_ok and pos_ok):
                gate_passed = False
            gate_notes.append(
                f"- Group `{sex_val}`: est. test patients = {est_pts} (min {min_pts}), "
                f"est. test positives = {est_pos} (min {min_pos}) -> "
                f"{'PASS' if (pts_ok and pos_ok) else 'FAIL'}"
            )

    if int(df["image_exists_locally"].sum()) == 0:
        gate_passed = False
        gate_notes.append("- FAIL: 0 local `.png` images found under `dataset_dir`. Check your path.")

    report = f"""# Stage 1 — Dataset Feasibility Report

- **Dataset:** {ds_cfg['name']}
- **Target Finding:** {target}
- **Gate 1 Status:** **{"PASS" if gate_passed else "NEEDS ATTENTION"}**

## Summary Metrics
{summary.to_markdown(index=False)}

## Patient-Level Demographic Distribution (Est. {int(test_frac * 100)}% Test Split)
{demo_dist.to_markdown(index=False)}

## Gate 1 Checks
{os.linesep.join(gate_notes)}
"""
    (out_dir / "feasibility_report.md").write_text(report, encoding="utf-8")
    print(f"Audit complete. Gate 1 status: {'PASS' if gate_passed else 'NEEDS ATTENTION'}")
    print(f"Report saved to: {out_dir / 'feasibility_report.md'}")


if __name__ == "__main__":
    run_audit()
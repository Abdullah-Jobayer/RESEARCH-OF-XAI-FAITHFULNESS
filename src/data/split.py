import hashlib
import json
from pathlib import Path
import yaml
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parents[2]

def load_config(config_path: str = "configs/dataset.yaml") -> dict:
    full_path = PROJECT_ROOT / config_path
    with open(full_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifests(
    config_path: str = "configs/dataset.yaml",
    seed: int = 42,
    train_frac: float = 0.80,
    val_frac: float = 0.10,
    test_frac: float = 0.10,
) -> None:
    assert abs((train_frac + val_frac + test_frac) - 1.0) < 1e-6, "Splits must sum to 1.0"

    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    dataset_root = Path(ds_cfg["dataset_dir"])
    csv_path = Path(ds_cfg["metadata_csv"])
    out_dir = PROJECT_ROOT / "data/manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    target = ds_cfg["target_finding"]
    sex_col = ds_cfg["primary_demographic"]
    age_col = ds_cfg["secondary_demographic"]

    # Map every local .png image to its relative path
    image_map = {p.name: str(p.resolve()) for p in dataset_root.rglob("*.png")}
    df["image_path"] = df["Image Index"].map(image_map)

    # Filter to rows with existing local images and valid recorded sex
    initial_rows = len(df)
    df = df.dropna(subset=["image_path", sex_col]).copy()
    df = df[df[sex_col].isin(["F", "M"])].copy()

    # Clean numeric age
    df["age"] = pd.to_numeric(
        df[age_col].astype(str).str.extract(r"(\d+)")[0], errors="coerce"
    )

    # Explicit binary label rule: 1 = target finding present, 0 = target finding absent (may contain other findings)
    df["label"] = df["Finding Labels"].fillna("").apply(
        lambda x: 1 if target in x.split("|") else 0
    )

    # Build patient-level table for stratified splitting
    patient_df = (
        df.groupby("Patient ID")
        .agg(
            sex=(sex_col, "first"),
            any_positive=("label", "max"),
        )
        .reset_index()
    )
    patient_df["strata"] = patient_df["sex"] + "_" + patient_df["any_positive"].astype(str)

    # 1st split: Train vs (Val + Test)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=(val_frac + test_frac), random_state=seed)
    train_idx, temp_idx = next(sss1.split(patient_df, patient_df["strata"]))
    train_patients = set(patient_df.iloc[train_idx]["Patient ID"])
    temp_df = patient_df.iloc[temp_idx].reset_index(drop=True)

    # 2nd split: Val vs Test
    relative_test_frac = test_frac / (val_frac + test_frac)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=relative_test_frac, random_state=seed)
    val_idx, test_idx = next(sss2.split(temp_df, temp_df["strata"]))
    val_patients = set(temp_df.iloc[val_idx]["Patient ID"])
    test_patients = set(temp_df.iloc[test_idx]["Patient ID"])

    # Gate 2: Hard leakage checks
    assert len(train_patients & val_patients) == 0, "LEAKAGE: Train and Val share patients!"
    assert len(train_patients & test_patients) == 0, "LEAKAGE: Train and Test share patients!"
    assert len(val_patients & test_patients) == 0, "LEAKAGE: Val and Test share patients!"

    def assign_split(pid):
        if pid in train_patients:
            return "Train"
        if pid in val_patients:
            return "Validation"
        return "Test"

    master = pd.DataFrame(
        {
            "image_id": df["Image Index"],
            "image_path": df["image_path"],
            "patient_id": df["Patient ID"],
            "label": df["label"],
            "sex": df[sex_col].map({"F": "Female", "M": "Male"}),
            "age": df["age"],
            "finding_labels": df["Finding Labels"],
            "split": df["Patient ID"].apply(assign_split),
        }
    )

    # Save manifests
    master_path = out_dir / "master_manifest.csv"
    train_path = out_dir / "train_manifest.csv"
    val_path = out_dir / "validation_manifest.csv"
    test_path = out_dir / "test_manifest.csv"

    master.to_csv(master_path, index=False)
    master[master["split"] == "Train"].to_csv(train_path, index=False)
    master[master["split"] == "Validation"].to_csv(val_path, index=False)
    master[master["split"] == "Test"].to_csv(test_path, index=False)

    # Save frozen split metadata & checksums
    metadata = {
        "seed": seed,
        "target_finding": target,
        "label_rule": f"1 if '{target}' in Finding Labels else 0 (negative may contain other findings)",
        "initial_csv_rows": initial_rows,
        "retained_rows": len(master),
        "split_patient_counts": {
            "train": len(train_patients),
            "validation": len(val_patients),
            "test": len(test_patients),
        },
        "split_image_counts": master["split"].value_counts().to_dict(),
        "patient_overlap_verified_zero": True,
        "checksums_sha256": {
            "master_manifest.csv": sha256_file(master_path),
            "train_manifest.csv": sha256_file(train_path),
            "validation_manifest.csv": sha256_file(val_path),
            "test_manifest.csv": sha256_file(test_path),
        },
    }
    with open(out_dir / "split_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Gate 2 PASS: Zero patient overlap verified.")
    print("Patient counts:", metadata["split_patient_counts"])
    print("Image counts:", metadata["split_image_counts"])
    print(f"Manifests frozen in: {out_dir}")


if __name__ == "__main__":
    build_manifests()
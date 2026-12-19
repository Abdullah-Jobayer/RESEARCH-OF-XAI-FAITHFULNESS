import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt


def load_and_verify(cam_path, manifest_path):
    cams = np.load(cam_path, mmap_mode="r")
    manifest = pd.read_csv(manifest_path).reset_index(drop=False).rename(columns={"index": "cam_index"})
    assert cams.shape[0] == len(manifest), f"shape mismatch: {cams.shape} vs {len(manifest)}"
    assert cams.shape[1:] == (7, 7), f"expected 7x7, got {cams.shape[1:]}"
    assert "image_id" in manifest.columns, "missing image_id column"
    return cams, manifest


def find_image(image_id, root):
    matches = list(root.rglob(f"{image_id}*"))
    return matches[0] if matches else None


def upsample_cam_pil(cam_7x7, size=(224, 224)):
    cmin, cmax = float(np.min(cam_7x7)), float(np.max(cam_7x7))
    cam_norm = (cam_7x7 - cmin) / (cmax - cmin) if cmax > cmin else np.zeros_like(cam_7x7, dtype=np.float32)
    img = Image.fromarray(np.clip(cam_norm * 255.0, 0, 255).astype(np.uint8), mode="L").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def make_overlay(img_path, cam_7x7, out_path, title, alpha=0.45):
    img = np.asarray(Image.open(img_path).convert("RGB").resize((224, 224), Image.BILINEAR), dtype=np.float32) / 255.0
    cam_up = upsample_cam_pil(cam_7x7, (224, 224))
    cmap = plt.get_cmap("jet")(cam_up)[..., :3]
    blended = np.clip((1.0 - alpha) * img + alpha * cmap, 0.0, 1.0)

    fig, ax = plt.subplots(1, 1, figsize=(3.5, 3.5))
    ax.imshow(blended)
    ax.set_title(title, fontsize=8)
    ax.axis("off")
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cam-npy", required=True)
    ap.add_argument("--manifest-csv", required=True)
    ap.add_argument("--image-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--sample-ids-csv", required=False)
    ap.add_argument("--max-images", type=int, default=16)
    args = ap.parse_args()

    cams, manifest = load_and_verify(args.cam_npy, args.manifest_csv)
    if args.sample_ids_csv:
        sample = pd.read_csv(args.sample_ids_csv)
        sub = manifest[manifest["image_id"].isin(set(sample["image_id"]))].head(args.max_images).copy()
    else:
        strat_cols = [c for c in ["sex", "label"] if c in manifest.columns]
        if strat_cols:
            sub = (
                manifest.groupby(strat_cols, group_keys=False)
                .apply(lambda g: g.sample(min(2, len(g)), random_state=42))
                .head(args.max_images)
            )
        else:
            sub = manifest.sample(n=min(args.max_images, len(manifest)), random_state=42)

    root = Path(args.image_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    found, missing = 0, []
    for _, row in sub.iterrows():
        img_id = str(row["image_id"])
        cam_index = int(row["cam_index"])
        p = find_image(img_id, root)
        if p is None:
            missing.append(img_id)
            continue
        title_bits = [img_id]
        for k in ["sex", "label", "prob"]:
            if k in row and pd.notna(row[k]):
                title_bits.append(f"{k}={row[k]:.3f}" if isinstance(row[k], float) else f"{k}={row[k]}")
        make_overlay(p, cams[cam_index], out_dir / f"overlay_{img_id}.png", " | ".join(title_bits))
        found += 1

    report = {"requested": int(len(sub)), "found": int(found), "missing": missing}
    (out_dir / "overlay_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

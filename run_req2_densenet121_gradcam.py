import argparse
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.explainability.gradcam import compute_gradcam_batch, get_device
from src.models.densenet121 import build_densenet121


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device, device_label = get_device()
    print(f"Using device: {device_label}")

    tf = transforms.Compose([
        transforms.Resize((args.image_size, args.image_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    img_paths = [Path(p) for p in args.images if Path(p).exists()]
    if not img_paths and not args.smoke_test:
        raise FileNotFoundError(
            "No existing images found. Pass --images path/to/xray.jpg or run with --smoke-test."
        )

    base = PROJECT_ROOT / "outputs" / "requirement2" / "densenet121"
    for seed in [42, 100, 2026]:
        sdir = base / f"seed_{seed}"
        ckpt_path = sdir / "checkpoints" / f"best_densenet121_chexpert_seed{seed}.pth"
        meta_path = sdir / "run_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        thresh = meta.get("frozen_threshold", 0.5)

        model = build_densenet121(pretrained=False, num_classes=1)
        state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state)
        model = model.to(device)
        model.eval()

        out_dir = sdir / "gradcam"
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.smoke_test:
            torch.manual_seed(seed)
            x = torch.randn(1, 3, args.image_size, args.image_size, device=device)
            cams_7x7 = compute_gradcam_batch(model, x)  # (1, 7, 7)
            with torch.no_grad():
                prob = float(torch.sigmoid(model(x).squeeze()).detach().cpu().item())
            np.save(out_dir / "smoke_test_cam_7x7.npy", cams_7x7[0])
            pred_label = int(prob >= thresh)
            print(
                f"[smoke-test] densenet121 seed_{seed}: prob={prob:.4f}, pred={pred_label} "
                f"(thresh={thresh}), shape={cams_7x7[0].shape}, max={cams_7x7[0].max():.3f} -> {out_dir}"
            )

        if img_paths:
            batch_tensors = []
            rgb_list = []
            for p in img_paths:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                rgb_list.append(rgb)
                batch_tensors.append(tf(rgb))

            batch_x = torch.stack(batch_tensors, dim=0).to(device)
            cams_7x7 = compute_gradcam_batch(model, batch_x)
            with torch.no_grad():
                probs = torch.sigmoid(model(batch_x).squeeze(-1)).detach().cpu().numpy()
                probs = np.atleast_1d(probs)

            for i, img_path in enumerate(img_paths):
                cam_map = cams_7x7[i]
                prob = float(probs[i])
                pred_label = int(prob >= thresh)
                np.save(out_dir / f"{img_path.stem}_cam_7x7.npy", cam_map)

                up = torch.nn.functional.interpolate(
                    torch.from_numpy(cam_map)[None, None, :, :],
                    size=(args.image_size, args.image_size),
                    mode="bilinear",
                    align_corners=False,
                )[0, 0].numpy()

                heat_uint8 = (np.clip(up, 0.0, 1.0) * 255).astype(np.uint8)
                base_img = rgb_list[i].resize((args.image_size, args.image_size)).convert("RGBA")
                overlay = Image.new("RGBA", (args.image_size, args.image_size), (255, 0, 0, 0))
                overlay.putalpha(Image.fromarray(heat_uint8))
                blended = Image.alpha_composite(base_img, overlay).convert("RGB")
                blended.save(out_dir / f"{img_path.stem}_p{prob:.3f}_pred{pred_label}.png")
                print(f"Saved {img_path.name} for seed_{seed} (prob={prob:.4f}, pred={pred_label}) -> {out_dir}")


if __name__ == "__main__":
    main()

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms


def build_densenet121(num_classes: int = 1) -> nn.Module:
    model = models.densenet121(weights=None)
    model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    return model


class GradCAM:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_hook = target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def __call__(self, x: torch.Tensor) -> tuple[np.ndarray, float]:
        self.model.zero_grad(set_to_none=True)
        logit = self.model(x).squeeze()
        prob = float(torch.sigmoid(logit).detach().cpu().item())
        logit.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam, size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().detach().cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np, prob

    def remove(self):
        self._fwd_hook.remove()
        self._bwd_hook.remove()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="*", default=[])
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])

    img_paths = [Path(p) for p in args.images if Path(p).exists()]
    if not img_paths and not args.smoke_test:
        raise FileNotFoundError(
            "No existing images found. Pass --images path/to/xray.jpg or run with --smoke-test."
        )

    base = Path("outputs/requirement2/densenet121")
    for seed in [42, 100, 2026]:
        sdir = base / f"seed_{seed}"
        ckpt_path = sdir / "checkpoints" / f"best_densenet121_chexpert_seed{seed}.pth"
        meta_path = sdir / "run_metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        thresh = meta.get("frozen_threshold", 0.5)

        model = build_densenet121(num_classes=1).to(device)
        state = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(state)
        model.eval()

        cam_engine = GradCAM(model, model.features.denseblock4)
        out_dir = sdir / "gradcam"
        out_dir.mkdir(parents=True, exist_ok=True)

        if args.smoke_test:
            torch.manual_seed(seed)
            x = torch.randn(1, 3, 224, 224, device=device)
            cam_map, prob = cam_engine(x)
            np.save(out_dir / "smoke_test_cam.npy", cam_map)
            pred_label = int(prob >= thresh)
            print(
                f"[smoke-test] densenet121 seed_{seed}: prob={prob:.4f}, pred={pred_label} (thresh={thresh}), "
                f"cam_shape={cam_map.shape}, cam_max={cam_map.max():.3f} -> {out_dir}"
            )

        for img_path in img_paths:
            with Image.open(img_path) as im:
                rgb = im.convert("RGB")
            x = tf(rgb).unsqueeze(0).to(device)
            cam_map, prob = cam_engine(x)

            np.save(out_dir / f"{img_path.stem}_cam.npy", cam_map)
            heat_uint8 = (cam_map * 255).astype(np.uint8)
            base_resized = rgb.resize((224, 224)).convert("RGBA")
            red_overlay = Image.new("RGBA", (224, 224), (255, 0, 0, 0))
            red_overlay.putalpha(Image.fromarray(heat_uint8))
            blended = Image.alpha_composite(base_resized, red_overlay).convert("RGB")
            pred_label = int(prob >= thresh)
            blended.save(out_dir / f"{img_path.stem}_p{prob:.3f}_pred{pred_label}.png")
            print(f"Saved {img_path.name} Grad-CAM for seed_{seed} (prob={prob:.4f}, pred={pred_label}) -> {out_dir}")

        cam_engine.remove()


if __name__ == "__main__":
    main()

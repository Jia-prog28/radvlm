"""Backend: load the detector once, then predict and explain one X-ray image."""
import numpy as np
import torch
from PIL import Image

from ..data.datasets import get_transforms
from ..detector.model import build_densenet121
from ..explain.gradcam import grad_cam, overlay

class XrayPredictor:
    def __init__(self, ckpt_path: str, device: str = "cpu"):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)  # our own checkpoint
        self.labels, self.size, self.device = ck["labels"], ck.get("size", 224), device
        self.model = build_densenet121(len(self.labels), pretrained=False).to(device)
        self.model.load_state_dict(ck["model"]); self.model.eval()
        self.tf = get_transforms(train=False, size=self.size)

    def _tensor(self, image: Image.Image):
        return self.tf(image.convert("RGB")).unsqueeze(0).to(self.device)

    def predict(self, image: Image.Image) -> dict:
        with torch.no_grad():
            probs = torch.sigmoid(self.model(self._tensor(image)))[0].cpu().numpy()
        return {lab: float(p) for lab, p in zip(self.labels, probs)}

    def explain(self, image: Image.Image, label: str, show_size: int = 448):
        """Grad-CAM heatmap for one finding, overlaid on the X-ray. Returns (uint8 image, probability)."""
        cam, prob = grad_cam(self.model, self._tensor(image), self.labels.index(label))
        base = np.asarray(image.convert("RGB").resize((show_size, show_size)))
        cam_big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((show_size, show_size), Image.BILINEAR)) / 255.0
        return overlay(base, cam_big), prob

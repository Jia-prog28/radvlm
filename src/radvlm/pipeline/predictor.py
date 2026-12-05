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


from ..data.nih import LABELS as _NIH_LABELS


class TXVPredictor:
    """Pretrained TorchXRayVision DenseNet-121: real predictions with no training.
    Used as a clearly labelled interim baseline (it was trained by other people, not by us)."""

    def __init__(self, weights: str = "densenet121-res224-all", device: str = "cpu"):
        import torchxrayvision as xrv
        self.xrv, self.device = xrv, device
        self.model = xrv.models.DenseNet(weights=weights).to(device).eval()
        self.labels = [l for l in _NIH_LABELS if l in self.model.pathologies]
        self.idx = {l: list(self.model.pathologies).index(l) for l in self.labels}

    def _tensor(self, image: Image.Image):
        img = np.asarray(image.convert("L"), dtype=np.float32)
        img = self.xrv.datasets.normalize(img, 255)[None, ...]          # 1 x H x W in [-1024, 1024]
        img = self.xrv.datasets.XRayCenterCrop()(img)
        img = self.xrv.datasets.XRayResizer(224)(img)
        return torch.from_numpy(img).unsqueeze(0).float().to(self.device)

    def predict(self, image: Image.Image) -> dict:
        with torch.no_grad():
            out = self.model(self._tensor(image))[0].cpu().numpy()
        return {l: float(out[self.idx[l]]) for l in self.labels}

    def explain(self, image: Image.Image, label: str, show_size: int = 448):
        cam, prob = grad_cam(self.model, self._tensor(image), self.idx[label])
        base = np.asarray(image.convert("RGB").resize((show_size, show_size)))
        cam_big = np.asarray(Image.fromarray((cam * 255).astype(np.uint8)).resize((show_size, show_size), Image.BILINEAR)) / 255.0
        return overlay(base, cam_big), prob

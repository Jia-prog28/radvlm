"""Grad-CAM for the DenseNet-121 detector (no extra package needed)."""
import numpy as np
import torch
import torch.nn.functional as F

def grad_cam(model, x, class_idx: int):
    """x: (1,3,H,W) tensor. Returns (cam in [0,1] as HxW numpy at input size, probability)."""
    model.eval()
    model.zero_grad(set_to_none=True)
    act = F.relu(model.features(x))          # same steps as DenseNet.forward, but not in-place
    act.retain_grad()
    logits = model.classifier(F.adaptive_avg_pool2d(act, (1, 1)).flatten(1))
    logits[0, class_idx].backward()
    w = act.grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * act).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    return cam.detach().cpu().numpy(), float(torch.sigmoid(logits[0, class_idx]).item())

def overlay(image_rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """image_rgb: uint8 HxWx3, cam: HxW in [0,1] -> blended uint8 image."""
    import matplotlib
    heat = (matplotlib.colormaps["jet"](cam)[..., :3] * 255).astype(np.uint8)
    return ((1 - alpha) * image_rgb + alpha * heat).astype(np.uint8)

"""PyTorch datasets and transforms for IU X-Ray (reports) and NIH ChestX-ray14 (labels)."""
import os
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

from .nih import LABELS

IMAGENET_MEAN, IMAGENET_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def get_transforms(train: bool, size: int = 224):
    """Mild augmentation only. No horizontal flip: left/right is anatomically meaningful."""
    aug = [T.RandomRotation(5), T.ColorJitter(brightness=0.1, contrast=0.1)] if train else []
    return T.Compose([T.Resize((size, size)), *aug, T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

def _load_rgb(path: str) -> Image.Image:
    return Image.open(path).convert("RGB")  # grayscale X-ray -> 3 channels for ImageNet models

class IUXrayDataset(Dataset):
    def __init__(self, split_csv: str, images_dir: str, transform=None):
        self.df = pd.read_csv(split_csv); self.images_dir = images_dir; self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = _load_rgb(os.path.join(self.images_dir, r["filename"]))
        if self.transform: img = self.transform(img)
        return {"image": img, "report": r["report"], "uid": int(r["uid"]), "filename": r["filename"]}

def build_image_index(root: str) -> dict:
    """NIH images are spread over many folders: map file name -> full path."""
    return {f: os.path.join(d, f) for d, _, fs in os.walk(root) for f in fs if f.lower().endswith(".png")}

class NIHDataset(Dataset):
    def __init__(self, split_csv: str, image_index: dict, transform=None):
        self.df = pd.read_csv(split_csv); self.index = image_index; self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        import torch
        r = self.df.iloc[i]
        img = _load_rgb(self.index[r["image"]])
        if self.transform: img = self.transform(img)
        return {"image": img, "labels": torch.tensor(r[LABELS].astype("float32").values), "image_name": r["image"]}

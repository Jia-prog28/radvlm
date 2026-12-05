"""Check that every image listed in the split CSVs exists, and print a few image sizes.
Usage: python scripts/check_images.py iu --root <.../images/images_normalized>
       python scripts/check_images.py nih --root <folder that contains images_001, images_002, ...>"""
import argparse, os, random
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("dataset", choices=["iu", "nih"]); ap.add_argument("--root", required=True)
ap.add_argument("--splits", default="data/splits")
a = ap.parse_args()

if a.dataset == "iu":
    col, path_of = "filename", lambda n: os.path.join(a.root, n)
else:
    index = {f: os.path.join(d, f) for d, _, fs in os.walk(a.root) for f in fs if f.lower().endswith(".png")}
    print("PNG files found under root:", len(index))
    col, path_of = "image", lambda n: index.get(n, "")

samples = []
for split in ("train", "val", "test"):
    names = pd.read_csv(os.path.join(a.splits, f"{a.dataset}_{split}.csv"))[col].tolist()
    missing = [n for n in names if not os.path.exists(path_of(n))]
    print(f"{split:5s}: {len(names):6d} listed, {len(missing):5d} missing", missing[:3])
    samples += random.Random(0).sample(names, min(3, len(names)))
print("\nSample image sizes (width, height, mode):")
for n in samples[:6]:
    p = path_of(n)
    if os.path.exists(p):
        im = Image.open(p); print(" ", n, im.size, im.mode)

"""Parse NIH ChestX-ray14 labels and write patient-level splits.  Usage: python scripts/prepare_nih.py"""
import os, sys, yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.data.nih import LABELS, load_nih
from radvlm.data.splits import make_splits
from radvlm.utils.seed import set_seed

cfg = yaml.safe_load(open("configs/data.yaml")); set_seed(cfg["seed"])
df = load_nih(cfg["nih"]["labels_csv"])
parts = make_splits(df, "patient_id", cfg["seed"], cfg["split"]["val"], cfg["split"]["test"])
os.makedirs("data/splits", exist_ok=True)
for name, p in parts.items():
    p.to_csv(f"data/splits/nih_{name}.csv", index=False)
    print(f"{name:5s}: {len(p):6d} images, {p['patient_id'].nunique():6d} patients")
print("\nLabel prevalence in train (% of images):")
print((parts["train"][LABELS].mean() * 100).round(2).sort_values(ascending=False).to_string())
print("\nNo Finding (train, %):", round(float((parts["train"][LABELS].sum(axis=1) == 0).mean() * 100), 1))

"""Clean IU X-Ray reports and write train/val/test CSVs.  Usage: python scripts/prepare_iu.py"""
import argparse, os, sys, yaml
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.data.iu_xray import load_iu
from radvlm.data.splits import make_splits
from radvlm.utils.seed import set_seed

ap = argparse.ArgumentParser(); ap.add_argument("--config", default="configs/data.yaml"); ap.add_argument("--out", default="data/splits")
a = ap.parse_args(); cfg = yaml.safe_load(open(a.config)); set_seed(cfg["seed"])
c = cfg["iu_xray"]
df = load_iu(c["reports_csv"], c["projections_csv"], c["frontal_only"])
parts = make_splits(df, "uid", cfg["seed"], cfg["split"]["val"], cfg["split"]["test"])
os.makedirs(a.out, exist_ok=True)
for name, p in parts.items():
    p.to_csv(os.path.join(a.out, f"iu_{name}.csv"), index=False)
    print(f"{name:5s}: {len(p):5d} images, {p['uid'].nunique():5d} studies")
print("Mean report length (words):", round(df["report"].str.split().str.len().mean(), 1))

"""Quick EDA for the IU X-Ray splits.  Usage: python scripts/eda.py"""
import os, sys, yaml, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.data.iu_xray import load_iu

c = yaml.safe_load(open("configs/data.yaml"))["iu_xray"]
df = load_iu(c["reports_csv"], c["projections_csv"], c["frontal_only"])
df["n_words"] = df["report"].str.split().str.len()

rows = []
for name in ("train", "val", "test"):
    p = pd.read_csv(f"data/splits/iu_{name}.csv"); w = p["report"].str.split().str.len()
    rows.append({"split": name, "images": len(p), "studies": p["uid"].nunique(),
                 "mean_words": round(w.mean(), 1), "max_words": int(w.max())})
summary = pd.DataFrame(rows)
print(summary.to_string(index=False))
print("\nReport length (words):"); print(df["n_words"].describe().round(1).to_string())
print("95th percentile (words):", int(df["n_words"].quantile(0.95)), "-> use for max generation length (tokens are ~1.3x words)")
print("Empty findings:", int((df["findings"] == "").sum()), "| Empty impression:", int((df["impression"] == "").sum()))
normal = df["impression"].str.lower().str.contains("no acute|normal|no active", regex=True)
print("Rough share of 'normal-looking' impressions (keyword guess, not a label):", round(float(normal.mean()), 3))
print("Images per study (frontal):", round(len(df) / df["uid"].nunique(), 2))

os.makedirs("results/tables", exist_ok=True); os.makedirs("results/figures", exist_ok=True)
summary.to_csv("results/tables/iu_split_summary.csv", index=False)
plt.figure(figsize=(6, 3.5)); plt.hist(df["n_words"], bins=40, color="#0E8F8A")
plt.xlabel("Words per report"); plt.ylabel("Images"); plt.title("IU X-Ray report length"); plt.tight_layout()
plt.savefig("results/figures/report_length_hist.png", dpi=150)
print("\nSaved: results/tables/iu_split_summary.csv, results/figures/report_length_hist.png")

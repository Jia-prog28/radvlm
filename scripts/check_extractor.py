"""Print what the extractor reads from random IU test reports, for manual review.
Usage: python scripts/check_extractor.py"""
import os, sys
import pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from radvlm.consistency.checker import extract_findings

df = pd.read_csv("data/splits/iu_test.csv").sample(40, random_state=0)
rows = []
for _, r in df.iterrows():
    ex = extract_findings(r["report"])
    rows.append({"filename": r["filename"], "report": r["report"],
                 "extracted": "; ".join(f"{k}:{v['status']}" for k, v in ex.items()), "correct (y/n)": ""})
out = pd.DataFrame(rows)
os.makedirs("results/tables", exist_ok=True)
out.to_csv("results/tables/extractor_review.csv", index=False)
print(f"{len(out)} reports; {(out['extracted'] != '').mean():.0%} mention at least one of the 14 findings")
print(out[["report", "extracted"]].head(8).to_string(max_colwidth=90))
print("\nOpen results/tables/extractor_review.csv and fill the last column (y/n) for each row.")
